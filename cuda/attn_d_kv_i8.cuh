#pragma once

#include "attn_fwd_i8.cuh"

// A warp owns 16 sources in one head. Keep K, V and both FP32 sums in
// registers while all four warps stream the same tiles of later receivers.
template<class Forward, usize LEARNED, usize Q_STRIDE, usize KV_STRIDE, usize O_STRIDE,
	f64 QK_SCALE, f64 OUT_SCALE>
struct AttnDKV {
	static constexpr usize DIM = Forward::HEAD_DIM;
	static constexpr usize CHUNKS = DIM / 16;
	static constexpr usize ROWS = 16;
	static constexpr usize BLOCK = Forward::WARPS_PER_BLOCK * ROWS;
	static constexpr usize THREADS = Forward::THREADS_PER_BLOCK;
	static constexpr usize STEP = 16;
	static constexpr usize PRELOAD = 2;
	static constexpr f64 I8_SCALE = b8::FIXED_I8_SCALE;
	static constexpr f64 K_SCALE = QK_SCALE / I8_SCALE;

	using Bytes = b8::Fragment_16x32<FixedI8>;
	using BFloat = b16::Fragment_16x16<bf16>;
	using Half = b16::Fragment_16x16<f16>;
	using Float = b32::Fragment_16x16<f32>;

	// Q and G share a swizzled row. The FP32 offsets follow both buffers.
	static constexpr usize WIDTH = (3*DIM + 127) / 128 * 128;
	static constexpr usize OFFSETS = STEP * PRELOAD * WIDTH;
	static constexpr usize SMEM_BYTES = OFFSETS + STEP * PRELOAD * sizeof(f32);
	using QTile = b8::SMatrix<FixedI8, STEP * PRELOAD, WIDTH>;
	using GTile = b16::SMatrix<bf16, STEP * PRELOAD, WIDTH / 2>;

	static X17_DEVICE void preload(
		FixedI8 *q, bf16 *g, const f32 *m, usize step, usize end
	) {
		if (step < end) {
			const usize row = step * STEP;
			const usize slot = (step % PRELOAD) * STEP;
			b8::async_load<THREADS, STEP, DIM>(threadIdx.x,
				GMatrixDynSize<FixedI8, Q_STRIDE>(q), row, 0, QTile(u32(0)), slot, 0);
			b16::async_load<THREADS, STEP, DIM>(threadIdx.x,
				GMatrixDynSize<bf16, O_STRIDE>(g), row, 0, GTile(u32(0)), slot, DIM/2);
			if (threadIdx.x < STEP/4) {
				usize p = 4*threadIdx.x;
				sm80::cp_async(m + row + p, OFFSETS + (slot + p)*sizeof(f32));
			}
		}
		async_load_commit();
	}

	// kv_rrms maps an INT32 dot to normalized INT8 codes. Undo the code
	// scale and restore the projection's 1/sqrt(model_dim) convention.
	// Learned dK already carries two factors of 8 from the raw Q and V.
	template<bool POSITIONAL>
	static X17_DEVICE void norm_backward(
		const FixedI8 *x, f32 rrms, f32 sqrt_model_dim, f32 (&d)[CHUNKS][4], bf16 *out
	) {
		constexpr f64 SCALE = POSITIONAL ? OUT_SCALE : K_SCALE;
		constexpr f64 FACTOR = (POSITIONAL ? I8_SCALE * I8_SCALE : 1.0) / SCALE;
		f32 dot = 0;
		X17_UNROLL for (usize i = 0; i < CHUNKS; ++i) {
			X17_UNROLL for (usize j = 0; j < 4; ++j) dot += f32(x[16*i+j]) * d[i][j];
		}
		dot += shuffle_xor_sync(dot, 1);
		dot += shuffle_xor_sync(dot, 2);
		f32 mean = dot * f32(1.0 / (DIM * SCALE * SCALE));
		f32 factor = rrms * sqrt_model_dim * f32(FACTOR);
		X17_UNROLL for (usize i = 0; i < CHUNKS; ++i) {
			struct alignas(8) Four { bf16 x[4]; } result;
			X17_UNROLL for (usize j = 0; j < 4; ++j) {
				result.x[j] = bf16(math::fma(-mean, f32(x[16*i+j]), d[i][j]) * factor);
			}
			*reinterpret_cast<Four *>(out + 16*i) = result;
		}
	}

	static X17_DEVICE void run(
		usize tokens, FixedI8 *q, const FixedI8 *kv, const f32 *temperature, const f32 *saved_m,
		bf16 *g, const f32 *kv_rrms, bf16 *dkv, f32 sqrt_model_dim, usize window
	) {
		const usize head = blockIdx.y;
		const usize block = blockIdx.x * BLOCK;
		const usize start = block + threadIdx.x / WARP_SIZE * ROWS;
		const usize lane = threadIdx.x % WARP_SIZE;
		const usize row = start + lane / 4;
		const usize col = 4 * (lane % 4);
		const usize base = (head + std::min(head, LEARNED)) * DIM;
		g += head * DIM;
		kv += base;
		dkv += base;
		kv_rrms += head;
		if (head >= LEARNED) {
			// A source at s is used only by the receiver at s + lag. The
			// final lag rows are unused. Missing prefix values belong to sinks.
			X17_UNROLL for (usize r = 0; r < 2; ++r) {
				usize s = row + 8*r, t = s + head - LEARNED;
				f32 dv[CHUNKS][4];
				X17_UNROLL for (usize i = 0; i < CHUNKS; ++i) {
					X17_UNROLL for (usize j = 0; j < 4; ++j)
						dv[i][j] = t < tokens ? f32(g[t*O_STRIDE + col + 16*i+j]) : 0.0f;
				}
				norm_backward<true>(kv + s*KV_STRIDE + col, kv_rrms[s*Forward::N_HEADS],
					sqrt_model_dim, dv, dkv + s*KV_STRIDE + col);
			}
			return;
		}

		q += head * DIM;
		saved_m += head * tokens;
		window = window ? std::min(window, tokens) : tokens;
		const usize begin = block / STEP;
		const usize end = std::min(tokens, block + BLOCK + window) / STEP;
		X17_UNROLL for (usize p = 0; p < PRELOAD; ++p) preload(q, g, saved_m, begin + p, end);

		Bytes k[CHUNKS/2];
		BFloat v[CHUNKS];
		Float dk[CHUNKS], dv[CHUNKS];
		const f32 theta = temperature[head];
		X17_UNROLL for (usize i = 0; i < CHUNKS; ++i) {
			zero_(dk[i]);
			zero_(dv[i]);
			X17_UNROLL for (usize r = 0; r < 2; ++r) {
				const FixedI8 *src = kv + (row + 8*r)*KV_STRIDE + 16*i;
				k[i/2].h16x16[i%2].v8x16[r].data = *reinterpret_cast<const u32 *>(src + col);
				X17_UNROLL for (usize j = 0; j < 2; ++j) {
					u32 pair = *reinterpret_cast<const u16 *>(src + DIM + 8*j + col/2);
					v[i].sub[r][j].val = b8::unpack_i8_bf16<0,1>(pair);
				}
			}
		}

		async_load_wait<PRELOAD-1>();
		sync_threads();
		X17_NO_UNROLL for (usize step = begin; step < end; ++step) {
			const usize slot = (step % PRELOAD) * STEP;
			const usize first = step * STEP;
			Bytes query[CHUNKS/2];
			BFloat grad[CHUNKS];
			b32::Fragment_16x16<i32> score;
			Float dp;
			zero_(score);
			zero_(dp);
			X17_UNROLL for (usize i = 0; i < CHUNKS/2; ++i) {
				load_fragment(QTile(u32(0)), slot, 32*i, query[i]);
				mma_a_bt(query[i], k[i], score);
			}
			X17_UNROLL for (usize i = 0; i < CHUNKS; ++i) {
				load_fragment(GTile(u32(0)), slot, DIM/2 + 16*i, grad[i]);
				mma_a_bt(grad[i], v[i], dp);
			}

			// Reconstruct RMS-scaled weights. G already includes the receiver
			// scale and gate. Only dK needs the derivative of the SSMax score.
			BFloat w;
			Half ds;
			X17_UNROLL for (usize r = 0; r < 2; ++r) {
				usize t = first + lane/4 + 8*r;
				f32 m = load_shared_1x32b<f32>(OFFSETS + (slot + lane/4 + 8*r)*sizeof(f32));
				f32 beta = f32(Forward::BASE_TEMPERATURE / QK_SCALE)
					* math::fast::logb(f32(std::min(window, t) + 4)) * theta;
				f32 slope = beta * f32(QK_SCALE / math::fast::logb_e);
				X17_UNROLL for (usize j = 0; j < 2; ++j) {
					const usize s = start + 8*j + col/2;
					auto &x = score.v8x16[r].h8x8[j];
					auto &y = dp.v8x16[r].h8x8[j];
					// Unsigned distance selects exactly 0 < t - s <= window.
					f32 a = t-s-1 < window ? math::fast::expb(f32(x.get0())*beta - m) : 0.0f;
					f32 b = t-s-2 < window ? math::fast::expb(f32(x.get1())*beta - m) : 0.0f;
					w.sub[r][j].set(bf16(a), bf16(b));
					ds.sub[r][j].set(f16(a * slope * y.get0()), f16(b * slope * y.get1()));
				}
			}
			async_load_wait<PRELOAD-2>();
			sync_threads();
			preload(q, g, saved_m, step + PRELOAD, end);

			w.transpose_();
			ds.transpose_();
			X17_UNROLL for (usize i = 0; i < CHUNKS; ++i) {
				grad[i].transpose_();
				mma_a_bt(w, grad[i], dv[i]);
				Half qt;
				X17_UNROLL for (usize r = 0; r < 2; ++r) {
					u32 word = query[i/2].h16x16[i%2].v8x16[r].data;
					qt.sub[r][0].val = b8::unpack_i8_f16<0,1>(word);
					qt.sub[r][1].val = b8::unpack_i8_f16<2,3>(word);
				}
				qt.transpose_();
				mma_a_bt(ds, qt, dk[i]);
			}
		}

		X17_UNROLL for (usize r = 0; r < 2; ++r) {
			const usize s = row + 8*r;
			bf16 *out = dkv + s*KV_STRIDE;
			f32 grad[CHUNKS][4];
			X17_UNROLL for (usize i = 0; i < CHUNKS; ++i) {
				X17_UNROLL for (usize j = 0; j < 2; ++j) {
					// dK inherits Q's four adjacent channels. dV inherits
					// the two pairs eight channels apart in the BF16 G load.
					auto &x = dk[i].v8x16[r].h8x8[j];
					grad[i][2*j] = x.get0();
					grad[i][2*j+1] = x.get1();
					auto &y = dv[i].v8x16[r].h8x8[j];
					*reinterpret_cast<__nv_bfloat162 *>(out + DIM + 16*i + 8*j + col/2) =
						__floats2bfloat162_rn(y.get0(), y.get1());
				}
			}
			norm_backward<false>(kv + s*KV_STRIDE + col, kv_rrms[s*Forward::N_HEADS],
				sqrt_model_dim, grad, out + col);
		}
	}
};
