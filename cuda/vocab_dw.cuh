#pragma once

#include "vocab_common.cuh"
#include "lion.cuh"

namespace vocab {
	// One block owns eight vocabulary rows and reduces over the full sequence.
	// L is the base-2 log-sum-exp saved by forward_dx for each token.
	X17_DEVICE void scan_dw(
		usize tokens, i8 *x, const i8 *weights, const u16 *targets, const f32 *lse,
		Row &rw, Accumulator &grad
	) {
		static_assert(V % M == 0);
		SMemAllocator<SMEM_BYTES> smem;
		const u32 buffers = smem.alloc(2 * TILE_BYTES);
		const u32 scores = smem.alloc(SCORE_BYTES);
		smem.finish();
		const usize warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
		const usize word = blockIdx.x * M + lane / 4;
		const usize col = warp * WIDTH;
		preload(x, 0, Tile(buffers));
		load_row(weights, word, col, rw);
		X17_NO_UNROLL for (usize t = 0; t < tokens / N; ++t) {
			// Issue these loads before waiting for X to hide their latency.
			const usize first = t*N + (lane%4)*4;
			f32 l[4];
			load_gmem_Nx32b(lse + first, l);
			const ushort4 ids = *reinterpret_cast<const ushort4 *>(targets + first);
			Tile tile = next_tile(x, buffers, t, tokens / N);
			const int4 s = score_tile(rw, tile, col, scores);

			// Round the score as in forward_dx before subtracting L. A fused
			// multiply-add would leave a spurious gradient when the score equals L.
			constexpr f32 factor = LOGIT_SCALE * math::fast::logb_e;
			f32 g[4] = {
				math::fast::expb(__fmul_rn(s.x, factor) - l[0]) - f32(ids.x == word),
				math::fast::expb(__fmul_rn(s.y, factor) - l[1]) - f32(ids.y == word),
				math::fast::expb(__fmul_rn(s.z, factor) - l[2]) - f32(ids.z == word),
				math::fast::expb(__fmul_rn(s.w, factor) - l[3]) - f32(ids.w == word),
			};
			// Independent scale for each word over 16 tokens, including repeated targets.
			f32 peak = fmaxf(fmaxf(fabsf(g[0]), fabsf(g[1])), fmaxf(fabsf(g[2]), fabsf(g[3])));
			peak = fmaxf(peak, shuffle_xor_sync(peak, 1));
			peak = fmaxf(peak, shuffle_xor_sync(peak, 2));
			// Keep the reciprocal finite even when every gradient is zero.
			peak = fmaxf(peak, 0x1p-120f);
			const f32 scale = math::fast::divide(127.0f, peak);
			b8::Fragment_8x16<i8> ds;
			ds.set(__float2int_rn(g[0]*scale), __float2int_rn(g[1]*scale),
				__float2int_rn(g[2]*scale), __float2int_rn(g[3]*scale));
			accumulate_tile(ds, tile, col, grad, peak);
		}

		// Decode both byte operands and apply the projection's 1/sqrt(D).
		constexpr f32 output_scale = INV_D / (127.0f * SCALE);
		X17_UNROLL for (usize i = 0; i < WIDTH / 16; ++i) {
			X17_UNROLL for (usize j = 0; j < 4; ++j) grad[i][j] *= output_scale;
		}
	}

	X17_DEVICE usize weight_index() {
		const usize word = blockIdx.x * M + (threadIdx.x % WARP_SIZE) / 4;
		return word * D + (threadIdx.x / WARP_SIZE) * WIDTH + (threadIdx.x % 4) * 4;
	}

	// Reference path for gradient checks and standalone timing.
	X17_KERNEL(THREADS) void backward_dw(
		usize tokens, i8 *x, const i8 *weights, const u16 *targets, const f32 *lse, f32 *dw
	) {
		Row rw;
		Accumulator grad = {};
		scan_dw(tokens, x, weights, targets, lse, rw, grad);
		X17_UNROLL for (usize i = 0; i < WIDTH / 16; ++i) {
			store_gmem_Nx32b(dw + weight_index() + 16*i, grad[i]);
		}
	}

	// Run after forward_dx. Each block has exclusive ownership of its eight
	// rows and each lane still has the old codes it used to compute dW.
	extern "C" X17_KERNEL(THREADS) void backward_lion(
		usize tokens, i8 *x, i8 *weights, const u16 *targets, const f32 *lse,
		i16 *remainder, bf16 *momentum, Lion lion
	) {
		Row rw;
		Accumulator grad = {};
		scan_dw(tokens, x, weights, targets, lse, rw, grad);
		X17_UNROLL for (usize i = 0; i < WIDTH / 16; ++i) {
			lion.update4(weights, remainder, momentum, weight_index() + 16*i, rw[i], grad[i]);
		}
	}
}
