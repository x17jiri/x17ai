#pragma once

#include "lion.cuh"

// One warp per master vector, ordered as all learned K followed by all V.
// dQ already summed the learned heads over blocks of 64 receivers.
template<usize DIM, usize LEARNED, usize STRIDE, f64 K_SCALE, f64 OUT_SCALE, f32 EPS>
struct AttnDSinks {
	static constexpr usize CHUNKS = DIM / WARP_SIZE;
	static_assert(DIM % WARP_SIZE == 0);

	static X17_DEVICE f32 mean(f32 sum) {
		X17_UNROLL for (usize d = WARP_SIZE/2; d > 0; d >>= 1)
			sum += shuffle_xor_sync(sum, d);
		return sum * f32(1.0 / DIM);
	}

	static X17_DEVICE void run(
		usize blocks, usize tokens, const f32 *partials, const bf16 *g, f32 *grad,
		FixedI8 *sink_k, FixedI8 *sink_v, f32 *master, bf16 *momentum, Lion lion
	) {
		const bool key = blockIdx.x < LEARNED;
		const usize head = key ? blockIdx.x : blockIdx.x - LEARNED;
		const usize base = blockIdx.x * DIM + threadIdx.x;
		f32 d[CHUNKS] = {};
		if (head < LEARNED) {
			const f32 *src = partials + head*blocks*2*DIM + (key ? 0 : DIM) + threadIdx.x;
			for (usize i = 0; i < blocks; ++i) {
				X17_UNROLL for (usize j = 0; j < CHUNKS; ++j)
					d[j] += src[i*2*DIM + j*WARP_SIZE];
			}
		} else {
			// Only receivers before this lag use the fallback V.
			for (usize t = 0; t < std::min(head - LEARNED, tokens); ++t) {
				X17_UNROLL for (usize j = 0; j < CHUNKS; ++j)
					d[j] += f32(g[t*STRIDE + head*DIM + threadIdx.x + j*WARP_SIZE]);
			}
		}
		// Expose the derivative of the decoded sink for reference checks.
		X17_UNROLL for (usize j = 0; j < CHUNKS; ++j) grad[base + j*WARP_SIZE] = d[j];
		if (!master) return;

		// Differentiate the normalization once, after the token reduction.
		f32 x[CHUNKS], sq = 0, dot = 0;
		X17_UNROLL for (usize j = 0; j < CHUNKS; ++j) {
			x[j] = master[base + j*WARP_SIZE];
			sq += x[j]*x[j];
			dot += x[j]*d[j];
		}
		f32 r = math::fast::rsqrt(mean(sq) + EPS);
		f32 proj = mean(dot) * r*r;
		sq = 0;
		X17_UNROLL for (usize j = 0; j < CHUNKS; ++j) {
			usize i = base + j*WARP_SIZE;
			f32 dx = r * math::fma(-x[j], proj, d[j]);
			f32 prev = f32(momentum[i]);
			f32 u = lion.beta1 * prev + (1.0f - lion.beta1) * dx;
			momentum[i] = bf16(lion.beta2 * prev + (1.0f - lion.beta2) * dx);
			x[j] -= lion.lr * (f32(u > 0) - f32(u < 0) + lion.decay * x[j]);
			master[i] = x[j];
			sq += x[j]*x[j];
		}
		const f32 scale = key ? f32(K_SCALE) : head < LEARNED ? f32(b8::FIXED_I8_SCALE) : f32(OUT_SCALE);
		f32 encode = scale * math::fast::rsqrt(mean(sq) + EPS);
		FixedI8 *codes = (key ? sink_k : sink_v) + head*DIM + threadIdx.x;
		X17_UNROLL for (usize j = 0; j < CHUNKS; ++j)
			codes[j*WARP_SIZE] = b8::f32_to_fixedi8(x[j] * encode);
	}
};
