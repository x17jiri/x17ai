#pragma once

#include "utils.cuh"
#include <type_traits>

namespace attnres {
	// Each vector load covers 16 adjacent features. With one warp per token
	// each lane owns several such vectors, interleaved across the warp.
	union alignas(16) Codes {
		int4 packed;
		b8::E4m3 fp8[16];
		i8 bytes[16];
	};

	constexpr usize BLOCK = 128;

	template<usize D>
	constexpr f64 RMS_FACTOR = 1.0 / D;
	template<usize D>
	constexpr f64 SCORE_RMS_FACTOR = 1.0 / (D * math::fast::logb_e * math::fast::logb_e);
	template<usize D>
	constexpr f64 OUTPUT_FACTOR = math::constexpr_inv_sqrt(RMS_FACTOR<D> / SCORE_RMS_FACTOR<D>);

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
		const f32 *query, const b8::E4m3 *history,
		std::conditional_t<REPLAY, const f32, f32> *rrms,
		std::conditional_t<REPLAY, const f32, f32> *saved_m,
		usize tokens, usize depth, f32 eps, i8 *output
	) {
		constexpr usize VECTORS = D / (16 * THREADS);
		static_assert(D % (16 * THREADS) == 0);
		usize t = blockIdx.x * (BLOCK / THREADS) + threadIdx.x / THREADS;
		if (t >= tokens) return;
		usize lane = threadIdx.x % THREADS;

		using Row = f32[VECTORS][16];
		auto load = [&](size_t row, Row &y) {
			X17_UNROLL for (usize j = 0; j < VECTORS; ++j) {
				Codes codes;
				codes.packed = reinterpret_cast<const int4 *>(history + row * D)[lane + j * THREADS];
				X17_UNROLL for (usize i = 0; i < 16; ++i) {
					y[j][i] = b8::e4m3_to_f32(codes.fp8[i]);
				}
			}
		};
		auto squared_norm = [&](const Row &y) {
			f32 sq = 0;
			X17_UNROLL for (usize j = 0; j < VECTORS; ++j) {
				X17_UNROLL for (usize i = 0; i < 16; ++i) sq += y[j][i] * y[j][i];
			}
			return sum_token<THREADS>(sq);
		};
		auto store = [&](const Row &y, f32 scale) {
			X17_UNROLL for (usize j = 0; j < VECTORS; ++j) {
				Codes out;
				X17_UNROLL for (usize i = 0; i < 16; ++i) {
					out.bytes[i] = b8::f32_to_fixedi8(y[j][i] * (scale * b8::FIXED_I8_SCALE));
				}
				reinterpret_cast<int4 *>(output + size_t(t) * D)[lane + j * THREADS] = out.packed;
			}
		};

		Row acc = {};
		f32 scale = 1.0f; // Multi-source replay already folds the scale into its weights.

		if (depth == 1) {
			// The normalized embedding is also the first key. Undo the
			// base-2 score factor for the output, including during replay.
			load(t, acc);
			f32 r;
			if constexpr (REPLAY) {
				r = rrms[t];
			} else {
				r = math::fast::rsqrt(math::fma(squared_norm(acc), f32(SCORE_RMS_FACTOR<D>), eps));
				if (lane == 0) rrms[t] = r;
			}
			scale = r * f32(OUTPUT_FACTOR<D>);
		} else {
			// We need real attention

			Row q = {};
			X17_UNROLL for (usize j = 0; j < VECTORS; ++j) {
				usize index = lane + j * THREADS;
				X17_UNROLL for (usize i = 0; i < 16; i += 4) {
					load_gmem_4x32b(query + 16*index + i, q[j][i], q[j][i+1], q[j][i+2], q[j][i+3]);
				}
			}

			size_t slot = size_t(depth - 2) * tokens + t;
			f32 m = REPLAY ? saved_m[slot] : -INFINITY;
			auto attend = [&](usize h, auto newest) {
				size_t row = size_t(h) * tokens + t;
				f32 inv_rms;
				if constexpr (!decltype(newest)::value) inv_rms = rrms[row];
				Row y;
				load(row, y);

				f32 sums[4] = {};
				X17_UNROLL for (usize j = 0; j < VECTORS; ++j) {
					X17_UNROLL for (usize i = 0; i < 16; ++i) {
						sums[i%4] += q[j][i] * y[j][i];
					}
				}
				f32 dot = (sums[0]+sums[1]) + (sums[2]+sums[3]);

				if constexpr (decltype(newest)::value) {
					// Cache the multiplier for base-b scores computed from decoded values.
					inv_rms = math::fast::rsqrt(
						math::fma(squared_norm(y), f32(SCORE_RMS_FACTOR<D>), eps)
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
						acc[j][i] = a*acc[j][i] + b*y[j][i];
					}
				}
			};

			// Replay reads the complete cache, including the newest history entry.
			const usize cached = REPLAY ? depth : depth - 1;
			for (usize h = 0; h < cached; ++h) attend(h, std::false_type{});
			if constexpr (!REPLAY) {
				attend(depth - 1, std::true_type{});

				// Normalize the weighted sum directly. Epsilon guards a zero sum.
				scale = math::fast::rsqrt(math::fma(squared_norm(acc), f32(RMS_FACTOR<D>), eps));
				// expb(score - saved_m) = expb(score - m) * scale.
				if (lane == 0) saved_m[slot] = m - math::fast::logb(scale);
			}
		}
		store(acc, scale);
	}

	// Variant A. Launch one 128-thread block per token. The FP32 query [D]
	// is shared across tokens. History [depth, tokens, D] uses E4M3. Output [tokens, D]
	// uses INT8 x8. For depth >= 1, read rrms[0..depth-1) and write rrms[depth-1].
	template<usize D>
	X17_DEVICE void forward(
		const f32 *query, const b8::E4m3 *history, f32 *rrms, f32 *saved_m,
		usize depth, f32 eps, i8 *output
	) {
		forward_impl<D, BLOCK>(query, history, rrms, saved_m, gridDim.x, depth, eps, output);
	}

	template<usize D>
	X17_DEVICE void replay(
		const f32 *query, const b8::E4m3 *history, const f32 *rrms, const f32 *saved_m,
		usize depth, i8 *output
	) {
		forward_impl<D, BLOCK, true>(query, history, rrms, saved_m, gridDim.x, depth, 0.0f, output);
	}
}
