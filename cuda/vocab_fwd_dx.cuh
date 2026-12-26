#pragma once

#undef NDEBUG
#include <cassert>
#include "utils.cuh"

// Each block scans the full vocabulary. Four warps share the
// same eight tokens, each owning 512 channels of both X and the running O.
namespace vocab {
	constexpr usize D = 2048, V = 32768;
	constexpr usize M = 8, N = 16, WARPS = 4, THREADS = WARPS * WARP_SIZE;
	constexpr usize WIDTH = D / WARPS;
	constexpr usize TILE_BYTES = N * D * sizeof(i8);
	constexpr usize SCORE_BYTES = THREADS * sizeof(int4);
	constexpr usize SMEM_BYTES = 2 * TILE_BYTES + SCORE_BYTES;
	constexpr f32 INV_D = math::constexpr_inv_sqrt(D);
	constexpr f32 SCALE = b8::FIXED_I8_SCALE;
	constexpr f32 LOGIT_SCALE = INV_D / (SCALE * SCALE);
	constexpr f32 PROB_SCALE = 255.0f;

	using WTile = b8::SMatrixEvenOdd<i8, N, D>;

	// The lane owns four consecutive K bytes and two adjacent output columns.
	template<bool UNSIGNED_A>
	X17_DEVICE void mma(u32 a, u32 b, i32 &c0, i32 &c1) {
		if constexpr (UNSIGNED_A) {
			asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 "
				"{%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
		} else {
			asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
				"{%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
		}
	}

	X17_DEVICE void preload(i8 *w, usize row, WTile tile) {
		b8::async_load<THREADS, N, D>(
			threadIdx.x, GMatrixDynSize<i8, D>(w), row, 0, tile, 0, 0
		);
		async_load_commit();
	}

	// Keep the warp offset in the instruction so the four reads share one address register.
	template<usize I>
	X17_DEVICE int4 load_score(u32 ptr) {
		int4 v;
		asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4+%5];"
			: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
			: "r"(ptr), "n"(I * WARP_SIZE * sizeof(int4)));
		return v;
	}

	using Accumulator = f32[WIDTH / 16][4];

	// Keep the weighted sum in registers for the entire scan.
	X17_DEVICE void scan(
		const i8 *x, i8 *weights, Accumulator &o, f32 &m, f32 &sum
	) {
		static_assert(V % N == 0);
		SMemAllocator<SMEM_BYTES> smem;
		const u32 buffers = smem.alloc(2 * TILE_BYTES);
		const u32 scores = smem.alloc(SCORE_BYTES);
		smem.finish();
		const usize warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
		const usize token = blockIdx.x * M + lane / 4;
		const usize col = warp * WIDTH;
		preload(weights, 0, WTile(buffers));

		u32 rx[WIDTH / 16];
		X17_UNROLL for (usize i = 0; i < WIDTH / 16; ++i) {
			rx[i] = reinterpret_cast<const u32 *>(x + token * D + col)[4*i + lane%4];
		}
		X17_NO_UNROLL for (usize t = 0; t < V / N; ++t) {
			// Wait for this tile and release the other buffer after all warps
			// have finished their second (transposed) read of the previous W.
			async_load_wait<0>();
			sync_threads();
			WTile w(buffers + (t % 2) * TILE_BYTES);
			if (t+1 < V / N) {
				preload(weights, (t+1) * N, WTile(buffers + (1 - t%2) * TILE_BYTES));
			}

			int4 s = {};
			X17_UNROLL for (usize i = 0; i < WIDTH / 32; ++i) {
				b8::Fragment_16x32<i8> r;
				b8::load_fragment(w, 0, col + 32*i, r);
				X17_UNROLL for (usize j = 0; j < 2; ++j) {
					const auto &b = r.h16x16[j];
					// Even and odd vocabulary rows are separate MMA operands.
					mma<false>(rx[2*i+j], b.v8x16[0].data, s.x, s.z);
					mma<false>(rx[2*i+j], b.v8x16[1].data, s.y, s.w);
				}
			}
			store_shared_4x32b(scores + threadIdx.x * sizeof(int4), u32(s.x), u32(s.y), u32(s.z), u32(s.w));
			sync_threads();
			static_assert(WARPS == 4);
			const u32 ptr = scores + lane * sizeof(int4);
			s = load_score<0>(ptr);
			auto add = [&](int4 v) { s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; };
			add(load_score<1>(ptr));
			add(load_score<2>(ptr));
			add(load_score<3>(ptr));

			// As in attention, the denominator uses unrounded exponentials.
			constexpr f32 factor = LOGIT_SCALE * math::fast::logb_e;
			f32 p[4] = {s.x*factor, s.y*factor, s.z*factor, s.w*factor};
			f32 peak = fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3]));
			f32 prev_scale = 1.0f;
			// With the running maximum, most tiles need no shuffles or rescaling.
			if (any_sync(peak > m)) {
				peak = fmaxf(peak, shuffle_xor_sync(peak, 1));
				peak = fmaxf(peak, shuffle_xor_sync(peak, 2));
				f32 next = fmaxf(m, peak);
				prev_scale = math::fast::expb(m - next);
				m = next;
				X17_UNROLL for (usize i = 0; i < WIDTH / 16; ++i) {
					X17_UNROLL for (usize k = 0; k < 4; ++k) o[i][k] *= prev_scale;
				}
			}

			X17_UNROLL for (usize j = 0; j < 4; ++j) p[j] = math::fast::expb(p[j] - m);
			sum = sum * prev_scale + ((p[0] + p[1]) + (p[2] + p[3]));

			// Only the weighted sum uses U8 exponentials relative to the running maximum.
			b8::Fragment_8x16<u8> prob;
			prob.set(__float2uint_rn(p[0]*PROB_SCALE), __float2uint_rn(p[1]*PROB_SCALE),
				__float2uint_rn(p[2]*PROB_SCALE), __float2uint_rn(p[3]*PROB_SCALE));

			X17_UNROLL for (usize i = 0; i < WIDTH / 32; ++i) {
				b8::Fragment_16x32<i8> r;
				b8::load_fragment_pretrans(w, 0, col + 32*i, r);
				X17_UNROLL for (usize j = 0; j < 2; ++j) {
					auto &b = r.h16x16[j];
					b.finish_trans_load_();
					i32 v[4] = {};
					mma<true>(prob.data, b.v8x16[0].data, v[0], v[2]);
					mma<true>(prob.data, b.v8x16[1].data, v[1], v[3]);
					X17_UNROLL for (usize k = 0; k < 4; ++k) o[2*i+j][k] += f32(v[k]);
				}
			}
		}

		sum += shuffle_xor_sync(sum, 1);
		sum += shuffle_xor_sync(sum, 2);
	}

	// Write base-2 log-sum-exp, loss in nats and dX for summed cross-entropy.
	X17_KERNEL(THREADS) void forward_dx(
		const i8 *x, i8 *weights, const u16 *targets, f32 *lse, f32 *loss, f32 *dx
	) {
		Accumulator o = {};
		f32 m = -INFINITY, sum = 0;
		scan(x, weights, o, m, sum);

		const usize warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
		const usize token = blockIdx.x * M + lane / 4;
		const usize target = targets[token];
		if (target >= V) {
			if (warp == 0 && lane%4 == 0) assert(target < V);
			return;
		}

		// Each row of O is striped across four lanes per warp. Use the same
		// target bytes for the gradient and the target logit.
		const usize col = warp * WIDTH + (lane%4)*4;
		const f32 norm = math::fast::recip(PROB_SCALE * SCALE * sum);
		i32 dot = 0;
		X17_UNROLL for (usize i = 0; i < WIDTH / 16; ++i) {
			const usize channel = col + 16*i;
			const usize index = token*D + channel;
			const i32 a = *reinterpret_cast<const i32 *>(x + index);
			union { i32 word; i8 bytes[4]; } w;
			w.word = *reinterpret_cast<const i32 *>(weights + target*D + channel);
			dot = __dp4a(a, w.word, dot);
			f32 result[4];
			X17_UNROLL for (usize j = 0; j < 4; ++j) {
				result[j] = (o[i][j]*norm - f32(w.bytes[j])/SCALE) * INV_D;
			}
			store_gmem_Nx32b(dx + index, result);
		}
		dot += shuffle_xor_sync(dot, 1);
		dot += shuffle_xor_sync(dot, 2);
		// Reuse the first weight buffer for one dot product per warp and token.
		static_assert(WARPS == 4);
		const u32 ptr = (lane / 4) * sizeof(int4);
		sync_threads();
		if (lane%4 == 0) store_shared_1x32b(ptr + warp*sizeof(i32), __int_as_float(dot));
		sync_threads();
		if (warp == 0 && lane%4 == 0) {
			int4 v = load_score<0>(ptr);
			i32 target_dot = v.x + v.y + v.z + v.w;
			f32 log_sum = math::fast::logb(sum);
			lse[token] = m + log_sum;
			loss[token] = (m - f32(target_dot)*(LOGIT_SCALE * math::fast::logb_e)
				+ log_sum) * f32(1.0 / math::fast::logb_e);
		}
	}
}
