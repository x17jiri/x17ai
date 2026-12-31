#pragma once

#include "vocab_common.cuh"

namespace vocab {
	constexpr f32 PROB_SCALE = 255.0f;
	constexpr f32 LOGIT_SCALE_BASE2 = LOGIT_SCALE * math::fast::logb_e;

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
		preload(weights, 0, Tile(buffers));
		Row rx;
		load_row(x, token, col, rx);
		X17_NO_UNROLL for (usize t = 0; t < V / N; ++t) {
			Tile w = next_tile(weights, buffers, t, V / N);
			int4 s = score_tile(rx, w, col, scores);

			// As in attention, the denominator uses unrounded exponentials.
			constexpr f32 factor = LOGIT_SCALE_BASE2;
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

			accumulate_tile(prob, w, col, o, 1.0f);
		}

		sum += shuffle_xor_sync(sum, 1);
		sum += shuffle_xor_sync(sum, 2);
	}

	// Write FP32 base-2 log-sum-exp and loss in nats, plus full-magnitude BF16 dX.
	extern "C" X17_KERNEL(THREADS) void forward_dx(
		const i8 *x, i8 *weights, const u16 *targets, f32 *lse, f32 *loss, bf16 *dx,
		u16 *hits = nullptr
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
		// Subtract in accumulator units so a saturated target cancels exactly.
		const f32 denom = PROB_SCALE * sum;
		const f32 factor = math::fast::divide(INV_D / SCALE, denom);
		i32 dot = 0;
		X17_UNROLL for (usize i = 0; i < WIDTH / 16; ++i) {
			const usize channel = col + 16*i;
			const usize index = token*D + channel;
			const i32 a = *reinterpret_cast<const i32 *>(x + index);
			union { i32 word; i8 bytes[4]; } w;
			w.word = *reinterpret_cast<const i32 *>(weights + target*D + channel);
			dot = __dp4a(a, w.word, dot);
			struct alignas(8) Four { bf16 x[4]; } grad;
			X17_UNROLL for (usize j = 0; j < 4; ++j) {
				const f32 g = o[i][j] - f32(w.bytes[j])*denom;
				grad.x[j] = __float2bfloat16_rn(g * factor);
			}
			*reinterpret_cast<Four *>(dx + index) = grad;
		}
		dot += shuffle_xor_sync(dot, 1);
		dot += shuffle_xor_sync(dot, 2);

		// Reuse the first weight buffer to reduce the target logit over four warps.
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
			// Compare in the same units as scan(). A tied maximum counts as a hit.
			if (hits) hits[token] = m == f32(target_dot) * LOGIT_SCALE_BASE2;
			loss[token] = (m - f32(target_dot)*(LOGIT_SCALE * math::fast::logb_e)
				+ log_sum) * f32(1.0 / math::fast::logb_e);
		}
	}
}
