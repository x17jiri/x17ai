#pragma once

#include "attn_fwd_i8.cuh"

// Each warp owns 16 receivers. Walk the same packed KV tiles as forward,
// reconstructing the RMS-scaled weights from the saved base-2 offsets.
template<class Forward, usize HEADS, usize Q_STRIDE, usize KV_STRIDE, usize O_STRIDE, f64 QK_SCALE>
struct AttnDQ {
	static constexpr usize DIM = Forward::HEAD_DIM;
	static constexpr usize TILES = DIM / 32;
	static constexpr usize WIDTH = 2 * HEADS * DIM;
	static constexpr usize ROWS = Forward::Q_PER_WARP;
	static constexpr usize STEP = Forward::KV_PER_STEP;
	static constexpr usize PRELOAD = Forward::GMEM_PRELOAD;
	static_assert(ROWS == 16 && STEP == 16 && PRELOAD == 2);
	static_assert(Forward::HEADS_PER_KERNEL % HEADS == 0);

	using Preload = b8::SMatrixEvenOdd<FixedI8, STEP * PRELOAD, WIDTH>;
	using Bytes = b8::Fragment_16x32<FixedI8>;
	using BFloat = b16::Fragment_16x16<bf16>;
	using Half = b16::Fragment_16x16<f16>;
	using Float = b32::Fragment_16x16<f32>;
	static constexpr usize SINK_BASE = STEP * PRELOAD * WIDTH;
	static constexpr usize SMEM_BYTES = SINK_BASE + Forward::WARPS_PER_BLOCK * WIDTH * sizeof(f32);

	// Sum the two receiver rows owned by a lane, then the eight lane groups.
	// The KV preload is already in flight in the first part of shared memory.
	static X17_DEVICE void sink_partials(
		usize h, const Bytes (&q)[TILES], const BFloat (&g)[2*TILES],
		const f32 (&dk)[2], const f32 (&dv)[2]
	) {
		const usize lane = threadIdx.x % WARP_SIZE;
		const usize base = (threadIdx.x / WARP_SIZE) * WIDTH + h * 2 * DIM + (lane % 4) * 4;
		X17_UNROLL for (usize i = 0; i < 2*TILES; ++i) {
			X17_UNROLL for (usize j = 0; j < 4; ++j) {
				f32 k = 0, v = 0;
				X17_UNROLL for (usize r = 0; r < 2; ++r) {
					u32 word = q[i/2].h16x16[i%2].v8x16[r].data;
					k += dk[r] * i8(word >> (8*j));
					auto &pair = g[i].sub[r][j/2];
					v += dv[r] * f32(j%2 ? pair.second() : pair.first());
				}
				X17_UNROLL for (usize d = 16; d >= 4; d >>= 1) {
					k += shuffle_xor_sync(k, d);
					v += shuffle_xor_sync(v, d);
				}
				if (lane < 4) {
					usize c = base + 16*i + j;
					store_shared_1x32b(SINK_BASE + c*sizeof(f32), k);
					store_shared_1x32b(SINK_BASE + (c+DIM)*sizeof(f32), v);
				}
			}
		}
	}

	// Both score and dP use even/odd KV rows, so dS already has exactly
	// the inner dimension order of the transposed K load. Only the diagonal
	// masks need the four adjacent keys in their original order.
	static X17_DEVICE void mask(Float &scores, usize q, usize k, usize window) {
		if (q == k || q == k + window) {
			fix_even_odd_columns_(scores);
			if (q == k) Forward::causal_mask_diagonal(scores);
			else Forward::window_mask_diagonal(scores);
			fix_even_odd_columns_(scores);
		} else if (k > q || k + window < q) {
			fill_(scores, -INFINITY);
		}
	}

	static X17_DEVICE void expand_v(const b8::Fragment_16x16<FixedI8> &v, BFloat &dst) {
		X17_UNROLL for (usize r = 0; r < 2; ++r) {
			u32 word = v.v8x16[r].data;
			dst.sub[r][0].val = b8::unpack_i8_bf16<0,1>(word);
			dst.sub[r][1].val = b8::unpack_i8_bf16<2,3>(word);
		}
	}

	// ldmatrix.trans keeps adjacent channels in pairs. Split each pair
	// between the two 8-row subtiles, just like the GEMM transpose loader.
	static X17_DEVICE void expand_kt(const b8::Fragment_16x16<FixedI8> &kt, Half &dst) {
		X17_UNROLL for (usize c = 0; c < 2; ++c) {
			u32 word = kt.v8x16[c].data;
			dst.sub[0][c].val = b8::unpack_i8_f16<0,2>(word);
			dst.sub[1][c].val = b8::unpack_i8_f16<1,3>(word);
		}
	}

	static X17_DEVICE void run(
		usize tokens, const FixedI8 *q, FixedI8 *kv, const FixedI8 *sink_k, const FixedI8 *sink_v,
		const f32 *temperature, const f32 *saved_m, const bf16 *g,
		bf16 *dqg, f32 *partials, f32 *sinks, usize window
	) {
		const usize head = blockIdx.y * HEADS;
		const usize block = blockIdx.x * Forward::Q_PER_BLOCK;
		const usize start = block + threadIdx.x / WARP_SIZE * ROWS;
		const usize lane = threadIdx.x % WARP_SIZE;
		const usize row = start + lane / 4;
		const usize col = head * DIM + (lane % 4) * 4;
		window = window ? std::min(window, tokens) : tokens;
		const usize begin = (block - std::min(block, window)) / STEP;
		const usize end = (block + Forward::Q_PER_BLOCK) / STEP;
		Preload preload{u32(0)};
		GMatrixDynSize<FixedI8, WIDTH> packed{kv + head * 2 * DIM, KV_STRIDE};
		X17_UNROLL for (usize p = 0; p < PRELOAD; ++p) {
			Forward::async_load_kv(packed, preload, begin + p, end);
			async_load_commit();
		}

		Bytes rQ[HEADS][TILES];
		BFloat rG[HEADS][2*TILES];
		Float accum[HEADS][2*TILES];
		f32 offsets[HEADS][2], beta[HEADS][2], a[2];
		X17_UNROLL for (usize r = 0; r < 2; ++r) {
			usize t = row + 8*r;
			// Sink and three extra positions, as in forward SSMax.
			a[r] = f32(Forward::BASE_TEMPERATURE / QK_SCALE)
				* math::fast::logb(f32(std::min(window, t) + 4));
		}

		// Seed R = dS @ K with the always visible sink. Q and G use four
		// consecutive channels per lane, matching the expanded V layout.
		X17_UNROLL for (usize h = 0; h < HEADS; ++h) {
			f32 dk[2], dv[2];
			X17_UNROLL for (usize r = 0; r < 2; ++r) {
				usize t = row + 8*r;
				offsets[h][r] = saved_m[(head+h)*tokens + t];
				beta[h][r] = a[r] * temperature[head+h];
				i32 score = 0;
				f32 dp = 0;
				u32 keys[2*TILES];
				X17_UNROLL for (usize i = 0; i < 2*TILES; ++i) {
					usize c = col + h*DIM + i*16;
					u32 word = *reinterpret_cast<const u32 *>(q + t*Q_STRIDE + c);
					rQ[h][i/2].h16x16[i%2].v8x16[r].data = word;
					keys[i] = *reinterpret_cast<const u32 *>(sink_k + c);
					score = __dp4a(i32(word), i32(keys[i]), score);
					uint2 grad = *reinterpret_cast<const uint2 *>(g + t*O_STRIDE + c);
					auto &p = rG[h][i].sub[r];
					p[0].val = grad.x;
					p[1].val = grad.y;
					const FixedI8 *v = sink_v + c;
					dp += f32(p[0].first()) * v[0] + f32(p[0].second()) * v[1];
					dp += f32(p[1].first()) * v[2] + f32(p[1].second()) * v[3];
				}
				score += shuffle_xor_sync(score, 1);
				score += shuffle_xor_sync(score, 2);
				dp += shuffle_xor_sync(dp, 1);
				dp += shuffle_xor_sync(dp, 2);
				dv[r] = math::fast::expb(f32(score) * beta[h][r] - offsets[h][r]);
				f32 ds = dp * dv[r];
				// dK uses Q and V codes at ×8, and the natural-log score slope.
				constexpr f64 SCALE = QK_SCALE / (math::fast::logb_e * b8::FIXED_I8_SCALE * b8::FIXED_I8_SCALE);
				dk[r] = t == 0 ? 0.0f : ds * beta[h][r] * f32(SCALE);
				X17_UNROLL for (usize i = 0; i < 2*TILES; ++i) {
					auto &out = accum[h][i].v8x16[r];
					u32 k = keys[i];
					out.h8x8[0].set(ds*i8(k), ds*i8(k >> 16));
					out.h8x8[1].set(ds*i8(k >> 8), ds*i8(k >> 24));
				}
			}
			sink_partials(h, rQ[h], rG[h], dk, dv);
		}

		async_load_wait<PRELOAD-1>();
		sync_threads();
		// One K/V pair per learned head and block of 64 receivers.
		X17_UNROLL for (usize c = threadIdx.x; c < WIDTH; c += Forward::THREADS_PER_BLOCK) {
			f32 sum = 0;
			X17_UNROLL for (usize w = 0; w < Forward::WARPS_PER_BLOCK; ++w)
				sum += load_shared_1x32b<f32>(SINK_BASE + (w*WIDTH+c)*sizeof(f32));
			usize h = head + c/(2*DIM);
			sinks[(h*gridDim.x + blockIdx.x)*2*DIM + c%(2*DIM)] = sum;
		}
		X17_NO_UNROLL for (usize step = begin; step < end; ++step) {
			auto tile = tile_m<STEP>(preload, step % PRELOAD);
			X17_UNROLL for (usize h = 0; h < HEADS; ++h) {
				b32::Fragment_16x16<i32> scores;
				zero_(scores);
				Float dp;
				zero_(dp);
				Bytes kt[TILES];
				X17_UNROLL for (usize i = 0; i < TILES; ++i) {
					usize c = h*2*DIM + i*32;
					Bytes k, v;
					load_fragment(tile, 0, c, k);
					load_fragment(tile, 0, c + DIM, v);
					load_fragment_pretrans(tile, 0, c, kt[i]);
					mma_a_bt(rQ[h][i], k, scores);
					X17_UNROLL for (usize j = 0; j < 2; ++j) {
						BFloat rv;
						expand_v(v.h16x16[j], rv);
						mma_a_bt(rG[h][2*i+j], rv, dp);
					}
				}
				Float s;
				cast(scores, s);
				X17_UNROLL for (usize r = 0; r < 2; ++r) {
					scale_(s.v8x16[r], beta[h][r]);
				}
				mask(s, start, step*STEP, window);
				Half ds;
				X17_UNROLL for (usize r = 0; r < 2; ++r) {
					X17_UNROLL for (usize j = 0; j < 2; ++j) {
						auto &x = s.v8x16[r].h8x8[j];
						auto &y = dp.v8x16[r].h8x8[j];
						ds.sub[r][j].set(
							__float2half_rn(math::fast::expb(x.get0() - offsets[h][r]) * y.get0()),
							__float2half_rn(math::fast::expb(x.get1() - offsets[h][r]) * y.get1())
						);
					}
				}
				X17_UNROLL for (usize i = 0; i < 2*TILES; ++i) {
					Half k;
					expand_kt(kt[i/2].h16x16[i%2], k);
					mma_a_bt(ds, k, accum[h][i]);
				}
			}
			async_load_wait<PRELOAD-2>();
			sync_threads();
			Forward::async_load_kv(packed, preload, step + PRELOAD, end);
			async_load_commit();
		}

		// V and Q share the same fixed-point scale. Thus a already
		// compensates for V and K. Convert log2(n) to ln(n) here once.
		X17_UNROLL for (usize h = 0; h < HEADS; ++h) {
			f32 dt = 0;
			X17_UNROLL for (usize r = 0; r < 2; ++r) {
				usize t = row + 8*r;
				// With the sink as the only source the head is independent of Q.
				f32 factor = t == 0 ? 0.0f : a[r] * f32(1.0 / math::fast::logb_e);
				f32 grad = factor * temperature[head+h];
				f32 dot = 0;
				X17_UNROLL for (usize i = 0; i < 2*TILES; ++i) {
					auto &x = accum[h][i].v8x16[r];
					f32 x0 = x.h8x8[0].get0(), x1 = x.h8x8[1].get0();
					f32 x2 = x.h8x8[0].get1(), x3 = x.h8x8[1].get1();
					u32 word = rQ[h][i/2].h16x16[i%2].v8x16[r].data;
					dot += x0*i8(word) + x1*i8(word >> 8) + x2*i8(word >> 16) + x3*i8(word >> 24);
					struct alignas(8) Four { bf16 x[4]; };
					*reinterpret_cast<Four *>(dqg + t*(Q_STRIDE + Forward::N_HEADS) + col + h*DIM + i*16) =
						Four{{bf16(x0*grad), bf16(x1*grad), bf16(x2*grad), bf16(x3*grad)}};
				}
				dt += dot * factor;
			}
			X17_UNROLL for (usize d = 16; d > 0; d >>= 1) dt += shuffle_xor_sync(dt, d);
			if (lane == 0) partials[((head+h)*tokens + start)/ROWS] = dt / b8::FIXED_I8_SCALE;
		}
	}
};
