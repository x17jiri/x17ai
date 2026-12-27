#pragma once

#include "utils.cuh"
#include <type_traits>

namespace attnres {
	// Each vector load covers 16 adjacent features. With one warp per token
	// each lane owns several such vectors, interleaved across the warp.
	union alignas(16) Codes {
		int4 packed;
		i32 words[4];
		i8 bytes[16];
	};

	constexpr usize BLOCK = 128;

	template<usize THREADS, bool MAXIMUM>
	X17_DEVICE f32 reduce_token(f32 x) {
		auto combine = [](f32 a, f32 b) { return MAXIMUM ? fmaxf(a, b) : a+b; };
		static_assert(THREADS == WARP_SIZE || THREADS == BLOCK);
		X17_UNROLL for (int i = WARP_SIZE/2; i; i /= 2) {
			x = combine(x, shuffle_xor_sync(x, i));
		}
		if constexpr (THREADS == BLOCK) {
			__shared__ f32 partial[BLOCK/WARP_SIZE];
			usize lane = threadIdx.x % WARP_SIZE;
			if (lane == 0) partial[threadIdx.x / WARP_SIZE] = x;
			__syncthreads();
			// Replicate the four warp sums in every group of four lanes.
			x = partial[lane % 4];
			__syncthreads();
			x = combine(x, shuffle_xor_sync(x, 2));
			x = combine(x, shuffle_xor_sync(x, 1));
		}
		return x;
	}

	template<usize THREADS>
	X17_DEVICE f32 sum_token(f32 x) {
		return reduce_token<THREADS, false>(x);
	}

	// Shared implementation for the selected kernel and benchmark variants.
	template<usize D, usize THREADS, bool REPLAY = false>
	X17_DEVICE void forward_impl(
		const f32 *query, const i8 *history,
		std::conditional_t<REPLAY, const f32, f32> *rrms,
		std::conditional_t<REPLAY, const f32, f32> *saved_m,
		usize tokens, usize depth, f32 eps, i8 *output
	) {
		constexpr usize VECTORS = D / (16 * THREADS);
		static_assert(D % (16 * THREADS) == 0);
		usize t = blockIdx.x * (BLOCK / THREADS) + threadIdx.x / THREADS;
		if (t >= tokens) return;
		usize lane = threadIdx.x % THREADS;

		f32 q[VECTORS][16];
		f32 acc[VECTORS][16] = {};
		X17_UNROLL for (usize j = 0; j < VECTORS; ++j) {
			usize index = lane + j * THREADS;
			X17_UNROLL for (usize i = 0; i < 16; i += 4) {
				load_gmem_4x32b(query + 16*index + i, q[j][i], q[j][i+1], q[j][i+2], q[j][i+3]);
			}
		}

		constexpr f64 SCALE = b8::FIXED_I8_SCALE;
		constexpr f32 RMS_FACTOR = f32(1.0 / (D*SCALE*SCALE));
		// In the score the INT8 scale cancels between the dot product and RMS.
		constexpr f32 SCORE_RMS_FACTOR = f32(1.0 / (D*math::fast::logb_e*math::fast::logb_e));
		size_t slot = size_t(depth - 1) * tokens + t;
		f32 m = REPLAY ? saved_m[slot] : -INFINITY;
		auto attend = [&](usize h, auto newest) {
			size_t row = size_t(h) * tokens + t;
			f32 inv_rms;
			if constexpr (!decltype(newest)::value) inv_rms = rrms[row];
			Codes y[VECTORS];
			X17_UNROLL for (usize j = 0; j < VECTORS; ++j) {
				y[j].packed = reinterpret_cast<const int4 *>(history + row * D)[lane + j * THREADS];
			}

			f32 sums[4] = {};
			X17_UNROLL for (usize j = 0; j < VECTORS; ++j) {
				X17_UNROLL for (usize i = 0; i < 16; ++i) {
					sums[i%4] += q[j][i] * f32(y[j].bytes[i]);
				}
			}
			f32 dot = (sums[0]+sums[1]) + (sums[2]+sums[3]);

			if constexpr (decltype(newest)::value) {
				// Cache the multiplier for base-b scores computed directly from codes.
				i32 sq = 0;
				X17_UNROLL for (usize j = 0; j < VECTORS; ++j) {
					X17_UNROLL for (usize i = 0; i < 4; ++i) {
						i32 v = y[j].words[i];
						sq = __dp4a(v, v, sq);
					}
				}
				inv_rms = math::fast::rsqrt(
					math::fma(sum_token<THREADS>(f32(sq)), SCORE_RMS_FACTOR, eps)
				);
				if (lane == 0) rrms[row] = inv_rms;
			}
			f32 score = sum_token<THREADS>(dot) * inv_rms;
			f32 a = 1.0f, b;
			if constexpr (REPLAY) {
				b = math::fast::expb(score - m);
			} else {
				f32 next = fmaxf(m, score);
				a = math::fast::expb(m - next);
				b = math::fast::expb(score - next);
				m = next;
			}
			X17_UNROLL for (usize j = 0; j < VECTORS; ++j) {
				X17_UNROLL for (usize i = 0; i < 16; ++i) {
					acc[j][i] = a*acc[j][i] + b*f32(y[j].bytes[i]);
				}
			}
		};

		// Replay reads the complete cache, including the newest history entry.
		const usize cached = REPLAY ? depth : depth - 1;
		for (usize h = 0; h < cached; ++h) attend(h, std::false_type{});
		f32 scale = 1.0f;
		if constexpr (!REPLAY) {
			attend(depth - 1, std::true_type{});

			// Normalize the weighted sum of codes directly. Epsilon guards a zero sum.
			f32 sq = 0;
			X17_UNROLL for (usize j = 0; j < VECTORS; ++j) {
				X17_UNROLL for (usize i = 0; i < 16; ++i) sq += acc[j][i] * acc[j][i];
			}
			scale = math::fast::rsqrt(math::fma(sum_token<THREADS>(sq), RMS_FACTOR, eps));
			// expb(score - saved_m) = expb(score - m) * scale.
			if (lane == 0) saved_m[slot] = m - math::fast::logb(scale);
		}
		X17_UNROLL for (usize j = 0; j < VECTORS; ++j) {
			Codes out;
			X17_UNROLL for (usize i = 0; i < 16; ++i) {
				out.bytes[i] = b8::f32_to_fixedi8(acc[j][i] * scale);
			}
			reinterpret_cast<int4 *>(output + size_t(t) * D)[lane + j * THREADS] = out.packed;
		}
	}

	// Variant A. Launch one 128-thread block per token. The FP32 query [D]
	// is shared across tokens. History [depth, tokens, D] and output [tokens, D]
	// use INT8 x8. For depth >= 1, read rrms[0..depth-1) and write rrms[depth-1].
	template<usize D>
	X17_DEVICE void forward(
		const f32 *query, const i8 *history, f32 *rrms, f32 *saved_m,
		usize depth, f32 eps, i8 *output
	) {
		forward_impl<D, BLOCK>(query, history, rrms, saved_m, gridDim.x, depth, eps, output);
	}

	template<usize D>
	X17_DEVICE void replay(
		const f32 *query, const i8 *history, const f32 *rrms, const f32 *saved_m,
		usize depth, i8 *output
	) {
		forward_impl<D, BLOCK, true>(query, history, rrms, saved_m, gridDim.x, depth, 0.0f, output);
	}
}
