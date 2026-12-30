#pragma once

#include "utils.cuh"
#include "utils_b8.cuh"

using b8::FixedI8;

#pragma nv_diag_suppress 186

// =============================================================================
// Fused FlashAttention-style forward kernel (SM80, INT8, tensor-core MMA).
//
// Computes causal sliding-window attention with:
//   - Attention sinks: The sink token is handled separately since it lives outside the sliding window.
//   - Scalable-Softmax (SSMax): per-query temperature = ln(e + n_tokens).
//   - Running-max exponential weights and per-head output RMSNorm.
//   - Strict causal masking for learned heads
//   - Optional trailing heads that select V at lags 0, 1, ...
//   - Sigmoid gating of all normalized heads using the current token.
//
// Grid: (seq_len / Q_PER_BLOCK, HEAD_GROUP_CNT)
// Block: WARPS_PER_BLOCK * 32 threads
//
// Memory pipeline is double-buffered by default (controlled by GMEM_PRELOAD).
// =============================================================================

template<
	const usize _N_HEADS,
	const usize _HEADS_PER_KERNEL,
	const usize _HEAD_DIM,
	const usize Q_STRIDE,
	const usize KV_STRIDE,
	const usize O_STRIDE,
	const f64 QK_SCALE,
	const f64 OUT_SCALE,
	const f32 RMS_EPS,
	const usize LEARNED_HEADS = _N_HEADS
>
struct AttnForward {
	// Expose template parameters needed by dependent kernels.
	static constexpr usize N_HEADS = _N_HEADS;
	static constexpr usize HEADS_PER_KERNEL = _HEADS_PER_KERNEL;
	static constexpr usize HEAD_DIM = _HEAD_DIM;

	static constexpr usize HEAD_GROUP_CNT = N_HEADS / HEADS_PER_KERNEL;
	static constexpr usize GMEM_PRELOAD = 2;

	static constexpr f64 BASE_TEMPERATURE = math::constexpr_inv_sqrt(HEAD_DIM);

	static_assert(HEADS_PER_KERNEL > 0, "HEADS_PER_KERNEL must be > 0");
	static_assert(N_HEADS % HEADS_PER_KERNEL == 0, "N_HEADS must be divisible by HEADS_PER_KERNEL");
	static_assert(LEARNED_HEADS <= N_HEADS);
	static_assert(LEARNED_HEADS % HEADS_PER_KERNEL == 0);
	static_assert(Q_STRIDE >= LEARNED_HEADS * HEAD_DIM);
	static_assert(KV_STRIDE >= (LEARNED_HEADS + N_HEADS) * HEAD_DIM);
	static_assert(O_STRIDE >= N_HEADS * HEAD_DIM);
	static_assert((KV_STRIDE % 16 == 0 && O_STRIDE % 16 == 0));
	static_assert(HEAD_DIM % 32 == 0, "HEAD_DIM must be divisible by 32");

	static constexpr usize HEAD_TILES = HEAD_DIM / 32;
	static constexpr usize HEAD_GROUP_DIM = HEADS_PER_KERNEL * HEAD_DIM;
	static constexpr usize PRELOAD_DIM = 2 * HEAD_GROUP_DIM;
	static_assert(PRELOAD_DIM % 128 == 0, "Grouped KV rows must be a multiple of 128 bytes");
	// The shared-memory swizzle needs a 128-byte stride even when two
	// 32-channel heads only copy 64 bytes of Q per row.
	static constexpr usize Q_SMEM_STRIDE = (HEAD_GROUP_DIM + 127) / 128 * 128;

	static constexpr usize Q_WARPS = 4;
	static constexpr usize KV_WARPS = 1;
	static constexpr usize Q_PER_WARP = 16;
	static constexpr usize Q_PER_BLOCK = Q_PER_WARP * Q_WARPS;
	static constexpr usize KV_PER_WARP = 16;
	static constexpr usize KV_PER_STEP = KV_PER_WARP * KV_WARPS;

	static constexpr usize WARPS_PER_BLOCK = Q_WARPS * KV_WARPS;
	static constexpr usize THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

	static constexpr usize OWNED_ROWS = Q_PER_WARP / 8;

	struct Replay {
		const bf16 *da;
		bf16 *g;
		bf16 *dqg;
	};

	static constexpr usize SMEM_BYTES =
		KV_PER_STEP * PRELOAD_DIM * GMEM_PRELOAD
		+ Q_PER_BLOCK * Q_SMEM_STRIDE;

	// Mask the upper-triangular part of a 16x16 score tile (current key and future keys).
	// A token does NOT attend to itself so the diagonal is masked as well.
	static X17_DEVICE void causal_mask_diagonal(b32::Fragment_16x16<f32> &rS_f32) {
		usize tid = threadIdx.x % WARP_SIZE;

		usize q1 = tid / 4; // 0..7
		usize q2 = q1 + 8;  // 8..15

		usize k1 = 4 * (tid % 4); // 0,4,8,12
		usize k2 = k1 + 1;        // 1,5,9,13
		usize k3 = k1 + 2;        // 2,6,10,14
		usize k4 = k1 + 3;        // 3,7,11,15

		constexpr f32 NEG_INF = -INFINITY;

		f32 top0 = k1 < q1 ? rS_f32.v8x16[0].h8x8[0].get0() : NEG_INF;
		f32 top1 = k2 < q1 ? rS_f32.v8x16[0].h8x8[0].get1() : NEG_INF;
		f32 top2 = k3 < q1 ? rS_f32.v8x16[0].h8x8[1].get0() : NEG_INF;
		f32 top3 = k4 < q1 ? rS_f32.v8x16[0].h8x8[1].get1() : NEG_INF;
		rS_f32.v8x16[0].h8x8[0].set(top0, top1);
		rS_f32.v8x16[0].h8x8[1].set(top2, top3);

		f32 bot0 = k1 < q2 ? rS_f32.v8x16[1].h8x8[0].get0() : NEG_INF;
		f32 bot1 = k2 < q2 ? rS_f32.v8x16[1].h8x8[0].get1() : NEG_INF;
		f32 bot2 = k3 < q2 ? rS_f32.v8x16[1].h8x8[1].get0() : NEG_INF;
		f32 bot3 = k4 < q2 ? rS_f32.v8x16[1].h8x8[1].get1() : NEG_INF;
		rS_f32.v8x16[1].h8x8[0].set(bot0, bot1);
		rS_f32.v8x16[1].h8x8[1].set(bot2, bot3);
	}

	/// This is the exact opposite of the causal mask
	static X17_DEVICE void window_mask_diagonal(b32::Fragment_16x16<f32> &rS_f32) {
		usize tid = threadIdx.x % WARP_SIZE;

		usize q1 = tid / 4; // 0..7
		usize q2 = q1 + 8;  // 8..15

		usize k1 = 4 * (tid % 4); // 0,4,8,12
		usize k2 = k1 + 1;        // 1,5,9,13
		usize k3 = k1 + 2;        // 2,6,10,14
		usize k4 = k1 + 3;        // 3,7,11,15

		constexpr f32 NEG_INF = -INFINITY;

		f32 top0 = k1 >= q1 ? rS_f32.v8x16[0].h8x8[0].get0() : NEG_INF;
		f32 top1 = k2 >= q1 ? rS_f32.v8x16[0].h8x8[0].get1() : NEG_INF;
		f32 top2 = k3 >= q1 ? rS_f32.v8x16[0].h8x8[1].get0() : NEG_INF;
		f32 top3 = k4 >= q1 ? rS_f32.v8x16[0].h8x8[1].get1() : NEG_INF;
		rS_f32.v8x16[0].h8x8[0].set(top0, top1);
		rS_f32.v8x16[0].h8x8[1].set(top2, top3);

		f32 bot0 = k1 >= q2 ? rS_f32.v8x16[1].h8x8[0].get0() : NEG_INF;
		f32 bot1 = k2 >= q2 ? rS_f32.v8x16[1].h8x8[0].get1() : NEG_INF;
		f32 bot2 = k3 >= q2 ? rS_f32.v8x16[1].h8x8[1].get0() : NEG_INF;
		f32 bot3 = k4 >= q2 ? rS_f32.v8x16[1].h8x8[1].get1() : NEG_INF;
		rS_f32.v8x16[1].h8x8[0].set(bot0, bot1);
		rS_f32.v8x16[1].h8x8[1].set(bot2, bot3);
	}

	static constexpr size_t mma_count(size_t seq_len, size_t window_size) {
		seq_len /= 16;
		window_size = std::min(seq_len, window_size > 0 ? window_size / 16 : seq_len);
		usize masked = seq_len - window_size;
		// Count equivalent 16x16x16 MMA ops so flops() can keep using 2 * 16^3.
		// Per visible 16x16 score tile:
		//   - Q * K^T uses HEAD_TILES i8 MMAs with k = 32 => 2 * HEAD_TILES equivalents
		//   - P * V uses 2 bf16 MMAs per 16x32 V tile => 2 * HEAD_TILES equivalents
		constexpr size_t MMA_EQUIVS_PER_SCORE_TILE = 4 * HEAD_TILES;
		return (
			seq_len * seq_len * MMA_EQUIVS_PER_SCORE_TILE
			- masked * masked * MMA_EQUIVS_PER_SCORE_TILE
		) / 2;
	}

	static constexpr double flops(size_t seq_len, size_t window_size) {
		return double(mma_count(seq_len, window_size)) * 2.0 * 16.0 * 16.0 * 16.0;
	}

	X17_DEVICE void calculate_sink_scores(
		b8::Fragment_16x32<FixedI8> const (&rQ)[HEADS_PER_KERNEL][HEAD_TILES],
		u32 const (&rSinkK)[HEAD_GROUP_DIM / 16],
		i32 (&sink_score)[HEADS_PER_KERNEL][OWNED_ROWS]
	) {
		static_assert(OWNED_ROWS == 2);
		X17_UNROLL for (usize h = 0; h < HEADS_PER_KERNEL; ++h) {
			X17_UNROLL for (usize j = 0; j < OWNED_ROWS; ++j) {
				i32 acc = 0;
				X17_UNROLL for (usize i = 0; i < HEAD_TILES; ++i) {
					b8::Fragment_16x32<FixedI8> const &q = rQ[h][i];
					usize sink_idx = h * (HEAD_DIM / 16) + i * 2;

					u32 sink_left = rSinkK[sink_idx + 0];
					acc = __dp4a(
						static_cast<i32>(q.h16x16[0].v8x16[j].data),
						static_cast<i32>(sink_left),
						acc
					);

					u32 sink_right = rSinkK[sink_idx + 1];
					acc = __dp4a(
						static_cast<i32>(q.h16x16[1].v8x16[j].data),
						static_cast<i32>(sink_right),
						acc
					);
				}

				acc += shuffle_xor_sync(acc, 1);
				acc += shuffle_xor_sync(acc, 2);

				sink_score[h][j] = acc;
			}
		}
	}

	X17_DEVICE void load_sink_kv(
		FixedI8 const *gSinkKV_ptr,
		usize i_head_base,
		u32 (&rSinkKV)[HEAD_GROUP_DIM / 4 / 4]
	) {
		usize group_lane = threadIdx.x % 4;
		FixedI8 const *sink_ptr = gSinkKV_ptr + i_head_base * HEAD_DIM;
		constexpr usize LOAD_CNT = HEAD_GROUP_DIM / 16;
		X17_UNROLL for (usize i = 0; i < LOAD_CNT; ++i) {
			usize src_col = i * 16 + group_lane * 4;
			rSinkKV[i] = *reinterpret_cast<u32 const *>(sink_ptr + src_col);
		}
	}

	// Scale max-relative weights by 255 so we can use u8 tensor cores.
	static constexpr f32 PROB_SCALE = 255.0;

	X17_DEVICE void online_weights(
		f32 (&maxima)[OWNED_ROWS],
		b32::Fragment_16x16<f32> &rS_f32,
		b32::Fragment_16x32<f32> (&rO_f32)[HEAD_TILES]
	) {
		static_assert(OWNED_ROWS == 2);
		f32 &top = maxima[0];
		f32 &bot = maxima[1];

		// Step 1: `max` of the owned values
		f32 new_top_max = math::max(
			math::max(rS_f32.v8x16[0].h8x8[0].get0(), rS_f32.v8x16[0].h8x8[0].get1()),
			math::max(rS_f32.v8x16[0].h8x8[1].get0(), rS_f32.v8x16[0].h8x8[1].get1())
		);

		f32 new_bot_max = math::max(
			math::max(rS_f32.v8x16[1].h8x8[0].get0(), rS_f32.v8x16[1].h8x8[0].get1()),
			math::max(rS_f32.v8x16[1].h8x8[1].get0(), rS_f32.v8x16[1].h8x8[1].get1())
		);

		// Step 2: Rescale outputs if needed
		bool top_needs_rescale = new_top_max > top || new_bot_max > bot;
		if (any_sync(top_needs_rescale)) {
			new_top_max = math::max(new_top_max, top);
			new_top_max = math::max(new_top_max, shuffle_xor_sync(new_top_max, 1));
			new_top_max = math::max(new_top_max, shuffle_xor_sync(new_top_max, 2));

			new_bot_max = math::max(new_bot_max, bot);
			new_bot_max = math::max(new_bot_max, shuffle_xor_sync(new_bot_max, 1));
			new_bot_max = math::max(new_bot_max, shuffle_xor_sync(new_bot_max, 2));

			f32 top_rescale = math::fast::expb(top - new_top_max);
			f32 bot_rescale = math::fast::expb(bot - new_bot_max);
			X17_UNROLL for (usize i = 0; i < HEAD_TILES; ++i) {
				X17_UNROLL for (usize j = 0; j < 2; ++j) {
					scale_(rO_f32[i].h16x16[j].v8x16[0], top_rescale);
					scale_(rO_f32[i].h16x16[j].v8x16[1], bot_rescale);
				}
			}

			top = new_top_max;
			bot = new_bot_max;
		}

		// Step 3: Replace scores with expb(score - max)
		// I tried to fold the PROB_SCALE into the exp:
		// - using `exp(value - (max - log(SCALE)))`
		//     - this was a bit faster than the current implementation, but it could cause
		//       precision problems because `log(SCALE)` can be much smaller than `value` and `max`
		// - using `exp((value - max) + log(SCALE))`
		//     - this was actually slower than the current `exp(value - max) * SCALE`
		f32 top0 = math::fast::expb(rS_f32.v8x16[0].h8x8[0].get0() - top) * PROB_SCALE;
		f32 top1 = math::fast::expb(rS_f32.v8x16[0].h8x8[0].get1() - top) * PROB_SCALE;
		f32 top2 = math::fast::expb(rS_f32.v8x16[0].h8x8[1].get0() - top) * PROB_SCALE;
		f32 top3 = math::fast::expb(rS_f32.v8x16[0].h8x8[1].get1() - top) * PROB_SCALE;
		rS_f32.v8x16[0].h8x8[0].set(top0, top1);
		rS_f32.v8x16[0].h8x8[1].set(top2, top3);

		f32 bot0 = math::fast::expb(rS_f32.v8x16[1].h8x8[0].get0() - bot) * PROB_SCALE;
		f32 bot1 = math::fast::expb(rS_f32.v8x16[1].h8x8[0].get1() - bot) * PROB_SCALE;
		f32 bot2 = math::fast::expb(rS_f32.v8x16[1].h8x8[1].get0() - bot) * PROB_SCALE;
		f32 bot3 = math::fast::expb(rS_f32.v8x16[1].h8x8[1].get1() - bot) * PROB_SCALE;
		rS_f32.v8x16[1].h8x8[0].set(bot0, bot1);
		rS_f32.v8x16[1].h8x8[1].set(bot2, bot3);
	}

	// Four lanes share each head row. The accumulator is in units of
	// PROB_SCALE * FIXED_I8_SCALE, including the unrounded sink contribution.
	X17_DEVICE f32 output_rrms(const b32::Fragment_16x32<f32> (&out)[HEAD_TILES], usize row) {
		f32 sq = 0;
		X17_UNROLL for (usize i = 0; i < HEAD_TILES; ++i) {
			X17_UNROLL for (usize j = 0; j < 2; ++j) {
				X17_UNROLL for (usize k = 0; k < 2; ++k) {
					const auto &v = out[i].h16x16[j].v8x16[row].h8x8[k];
					sq = math::fma(v.get0(), v.get0(), sq);
					sq = math::fma(v.get1(), v.get1(), sq);
				}
			}
		}
		sq += shuffle_xor_sync(sq, 1);
		sq += shuffle_xor_sync(sq, 2);
		constexpr f64 SCALE = PROB_SCALE * b8::FIXED_I8_SCALE;
		constexpr f32 FACTOR = f32(1.0 / (HEAD_DIM * SCALE * SCALE));
		return math::fast::rsqrt(math::fma(sq, FACTOR, RMS_EPS));
	}

	// Each group of four lanes owns one head row, four consecutive columns
	// per lane in each 16-column tile. H is the ungated normalized output.
	template<bool LEARNED>
	X17_DEVICE void gate_backward(
		Replay replay, usize token, usize head, f32 gate, const f32 (&h)[HEAD_DIM / 16][4]
	) {
		const usize lane = threadIdx.x % 4;
		const usize base = token * O_STRIDE + head * HEAD_DIM + lane * 4;
		// This lane reads and replaces the same four channels, so G can alias dA.
		struct alignas(8) Four { bf16 x[4]; };
		f32 da[HEAD_DIM / 16][4];
		f32 dot = 0;
		X17_UNROLL for (usize i = 0; i < HEAD_DIM / 16; ++i) {
			const Four grad = *reinterpret_cast<const Four *>(replay.da + base + i * 16);
			X17_UNROLL for (usize j = 0; j < 4; ++j) {
				da[i][j] = f32(grad.x[j]);
				dot = math::fma(da[i][j], h[i][j], dot);
			}
		}
		dot += shuffle_xor_sync(dot, 1);
		dot += shuffle_xor_sync(dot, 2);
		// dQ fills the prefix later. One more BF16 GEMM tile holds all gate logits.
		if (lane == 0) replay.dqg[token * (Q_STRIDE + N_HEADS) + Q_STRIDE + head] =
			__float2bfloat16_rn(dot * gate * (1.0f - gate));

		// The learned head RRMS is already folded into saved_m. Positional
		// V was normalized in the KV projection and only needs the gate here.
		const f32 mean = dot * f32(1.0 / HEAD_DIM);
		X17_UNROLL for (usize i = 0; i < HEAD_DIM / 16; ++i) {
			Four g;
			X17_UNROLL for (usize j = 0; j < 4; ++j) {
				f32 x = da[i][j];
				if constexpr (LEARNED) x = math::fma(-mean, h[i][j], x);
				g.x[j] = __float2bfloat16_rn(x * gate);
			}
			*reinterpret_cast<Four *>(replay.g + base + i * 16) = g;
		}
	}

	template<bool REPLAY>
	X17_DEVICE void combine_and_store(
		b32::Fragment_16x32<f32> (&rO_f32)[HEADS_PER_KERNEL][HEAD_TILES],
		f32 (&maxima)[HEADS_PER_KERNEL][OWNED_ROWS],
		usize q_start,
		usize q_warp_idx,
		GMatrix<FixedI8, Q_PER_BLOCK, HEAD_GROUP_DIM> gOut_block,
		const bf16 *gate_logits,
		f32 *saved_m,
		usize seq_len,
		usize i_head_base,
		Replay replay
	) {
		static_assert(KV_WARPS == 1, "current algorithm doesn't reduce over KV warps");
		static_assert(OWNED_ROWS == 2);
		b8::Fragment_16x32<FixedI8> rO[HEADS_PER_KERNEL * HEAD_TILES];
		f32 top_m[HEADS_PER_KERNEL];
		f32 bot_m[HEADS_PER_KERNEL];
		usize tid = threadIdx.x % WARP_SIZE;

		X17_UNROLL for (usize h = 0; h < HEADS_PER_KERNEL; h++) {
			// RMSNorm cancels the common softmax denominator. Fold the RMS
			// multiplier into the base-2 offset, as in AttnRes.
			const f32 top_rrms = output_rrms(rO_f32[h], 0);
			const f32 bot_rrms = output_rrms(rO_f32[h], 1);
			if constexpr (!REPLAY) {
				top_m[h] = maxima[h][0] - math::fast::logb(top_rrms);
				bot_m[h] = maxima[h][1] - math::fast::logb(bot_rrms);
			}
			// The accumulator uses V codes at ×8. Only the final store uses A's scale.
			constexpr f32 TO_OUTPUT = f32(OUT_SCALE / (PROB_SCALE * b8::FIXED_I8_SCALE));
			// Gate after RMSNorm. Keep the saved offset ungated for backward.
			const bf16 *gate = gate_logits + (q_start + tid / 4) * N_HEADS + i_head_base + h;
			const f32 top_gate = math::fast::sigmoid(f32(gate[0]));
			const f32 bot_gate = math::fast::sigmoid(f32(gate[8 * N_HEADS]));
			const f32 top_rescale = top_rrms * TO_OUTPUT * top_gate;
			const f32 bot_rescale = bot_rrms * TO_OUTPUT * bot_gate;
			if constexpr (REPLAY) {
				X17_UNROLL for (usize row = 0; row < OWNED_ROWS; ++row) {
					const f32 factor = (row ? bot_rrms : top_rrms)
						* f32(1.0 / (PROB_SCALE * b8::FIXED_I8_SCALE));
					f32 norm[HEAD_DIM / 16][4];
					X17_UNROLL for (usize i = 0; i < HEAD_DIM / 16; ++i) {
						const auto &v = rO_f32[h][i / 2].h16x16[i % 2].v8x16[row];
						X17_UNROLL for (usize j = 0; j < 2; ++j) {
							norm[i][2*j] = v.h8x8[j].get0() * factor;
							norm[i][2*j+1] = v.h8x8[j].get1() * factor;
						}
					}
					gate_backward<true>(replay, q_start + tid / 4 + 8 * row,
						i_head_base + h, row ? bot_gate : top_gate, norm);
				}
			}

			X17_UNROLL for (usize i = 0; i < HEAD_TILES; ++i) {
				X17_UNROLL for (usize j = 0; j < 2; ++j) {
					b32::scale_(rO_f32[h][i].h16x16[j].v8x16[0], top_rescale);
					b32::scale_(rO_f32[h][i].h16x16[j].v8x16[1], bot_rescale);
				}
				round_clamp_cast<false>(rO_f32[h][i], rO[h * HEAD_TILES + i]);
			}
		}

		// Store the folded offsets for backward.
		// Each Q row is owned by 4 threads. We split the work as follows:
		//    - tid % 4 == 0: write the offset for "top"
		//    - tid % 4 == 2: write the offset for "bot"
		//    - otherwise: don't write anything
		if (!REPLAY && saved_m != nullptr && (tid & 1) == 0) {
			X17_UNROLL for (usize h = 0; h < HEADS_PER_KERNEL; h++) {
				f32 *head_m = saved_m + seq_len * (i_head_base + h);
				head_m[q_start + (tid / 4) + ((tid & 2) * 4)] =
					((tid & 2) == 0 ? top_m[h] : bot_m[h]);
			}
		}

		b8::store(rO, gOut_block, q_warp_idx * Q_PER_WARP, 0);
	}

	template<usize WIDTH>
	static X17_DEVICE void async_load_kv(
		GMatrixDynSize<FixedI8, WIDTH> gKV,
		b8::SMatrixEvenOdd<FixedI8, KV_PER_STEP * GMEM_PRELOAD, WIDTH> preload,
		usize p, usize kv_end
	) {
		if (p < kv_end) {
			auto preload_tile = tile_m<KV_PER_STEP>(preload, p % GMEM_PRELOAD);
			async_load<THREADS_PER_BLOCK, KV_PER_STEP, WIDTH>(
				threadIdx.x,
				gKV, p * KV_PER_STEP, 0,
				preload_tile, 0, 0
			);
		}
	}

	// Each row ends with [V_0, V_1, ...] in lag order, after the learned KV pairs.
	// Positional V and its fallback sink already use OUT_SCALE.
	X17_DEVICE void gate_positional_heads(
		usize head_base, FixedI8 const *kv, FixedI8 const *sink_v, const bf16 *gate_logits, FixedI8 *out
	) {
		constexpr usize VEC = sizeof(uint4) / sizeof(FixedI8);
		constexpr usize VECS_PER_ROW = HEAD_GROUP_DIM / VEC;
		constexpr usize KV_PREFIX = 2 * LEARNED_HEADS * HEAD_DIM;
		X17_UNROLL for (usize i = threadIdx.x; i < Q_PER_BLOCK * VECS_PER_ROW; i += THREADS_PER_BLOCK) {
			usize row = blockIdx.x * Q_PER_BLOCK + i / VECS_PER_ROW;
			usize col = head_base * HEAD_DIM + (i % VECS_PER_ROW) * VEC;
			usize lag = col / HEAD_DIM - LEARNED_HEADS;
			usize v_col = KV_PREFIX + (col - LEARNED_HEADS * HEAD_DIM);
			const FixedI8 *src = row < lag ? sink_v + col : kv + (row - lag) * KV_STRIDE + v_col;
			// The receiver controls the gate even when the value comes from a sink.
			f32 gate = math::fast::sigmoid(f32(gate_logits[row * N_HEADS + col / HEAD_DIM]));
			union { uint4 packed; i8 codes[VEC]; } v;
			v.packed = *reinterpret_cast<const uint4 *>(src);
			X17_UNROLL for (usize j = 0; j < VEC; ++j) {
				v.codes[j] = b8::f32_to_fixedi8(f32(v.codes[j]) * gate);
			}
			*reinterpret_cast<uint4 *>(out + row * O_STRIDE + col) = v.packed;
		}
	}

	X17_DEVICE void replay_positional_heads(
		usize head_base, const FixedI8 *kv, const FixedI8 *sink_v, const bf16 *gate_logits,
		FixedI8 *out, Replay replay
	) {
		constexpr usize KV_PREFIX = 2 * LEARNED_HEADS * HEAD_DIM;
		X17_UNROLL for (usize i = threadIdx.x / 4; i < Q_PER_BLOCK * HEADS_PER_KERNEL; i += THREADS_PER_BLOCK / 4) {
			const usize token = blockIdx.x * Q_PER_BLOCK + i / HEADS_PER_KERNEL;
			const usize head = head_base + i % HEADS_PER_KERNEL;
			const usize lag = head - LEARNED_HEADS;
			const usize col = head * HEAD_DIM;
			const FixedI8 *src = token < lag ? sink_v + col
				: kv + (token - lag) * KV_STRIDE + KV_PREFIX + lag * HEAD_DIM;
			const f32 gate = math::fast::sigmoid(f32(gate_logits[token * N_HEADS + head]));
			f32 norm[HEAD_DIM / 16][4];
			X17_UNROLL for (usize j = 0; j < HEAD_DIM / 16; ++j) {
				usize offset = 16 * j + (threadIdx.x % 4) * 4;
				union { u32 word; i8 codes[4]; } v;
				v.word = *reinterpret_cast<const u32 *>(src + offset);
				X17_UNROLL for (usize k = 0; k < 4; ++k) {
					norm[j][k] = f32(v.codes[k]) * f32(1.0 / OUT_SCALE);
					v.codes[k] = b8::f32_to_fixedi8(f32(v.codes[k]) * gate);
				}
				*reinterpret_cast<u32 *>(out + token * O_STRIDE + col + offset) = v.word;
			}
			gate_backward<false>(replay, token, head, gate, norm);
		}
	}

	template<bool REPLAY = false>
	X17_DEVICE void run(
		usize seq_len, FixedI8 *gQ_ptr, FixedI8 *gKV_ptr,
		FixedI8 const *gSinkK_ptr,
		FixedI8 const *gSinkV_ptr,
		f32 const *gAttnTemperature_ptr,
		bf16 const *gate_logits,
		FixedI8 *gOut_ptr,
		f32 *saved_m,
		usize window_size,
		Replay replay = {}
	) {
		static_assert(KV_WARPS == 1, "current algorithm doesn't reduce over KV warps");
		usize i_head_group = blockIdx.y;
		usize i_head_base = i_head_group * HEADS_PER_KERNEL;
		if constexpr (LEARNED_HEADS < N_HEADS) {
			if (i_head_base >= LEARNED_HEADS) {
				if constexpr (REPLAY)
					replay_positional_heads(i_head_base, gKV_ptr, gSinkV_ptr, gate_logits, gOut_ptr, replay);
				else
					gate_positional_heads(i_head_base, gKV_ptr, gSinkV_ptr, gate_logits, gOut_ptr);
				return;
			}
		}

		// GMEM Matrices
		GMatrixDynSize<FixedI8, HEAD_GROUP_DIM> gQ{gQ_ptr + HEAD_DIM * i_head_base, Q_STRIDE};
		GMatrixDynSize<FixedI8, 2*HEAD_GROUP_DIM> gKV{gKV_ptr + 2*HEAD_DIM * i_head_base, KV_STRIDE};
		GMatrixDynSize<FixedI8, HEAD_GROUP_DIM> gO{gOut_ptr + HEAD_DIM * i_head_base, O_STRIDE};

		// SMEM layout: KV preload region + Q
		u32 smem = 0;
		usize q_warp_idx = threadIdx.x / WARP_SIZE;
		usize tid = threadIdx.x % WARP_SIZE;
		b8::SMatrixEvenOdd<FixedI8, KV_PER_STEP * GMEM_PRELOAD, PRELOAD_DIM> sPreload{smem};
		b8::SMatrix<FixedI8, Q_PER_BLOCK, Q_SMEM_STRIDE> sQ{sPreload._ptr + sPreload.bytes()};

		// Load Q from GMEM to SMEM (committed with the first KV preload).
		usize q_block_idx = blockIdx.x;
		usize q_block_start = q_block_idx * Q_PER_BLOCK;
		usize q_block_end = q_block_start + Q_PER_BLOCK;
		usize q_start = q_block_start + q_warp_idx * Q_PER_WARP;
		async_load<THREADS_PER_BLOCK, Q_PER_BLOCK, HEAD_GROUP_DIM>(
			threadIdx.x,
			gQ, q_block_start, 0,
			sQ, 0, 0
		);
		u32 rSinkK[HEAD_GROUP_DIM / 4 / 4];
		load_sink_kv(gSinkK_ptr, i_head_base, rSinkK);
		u32 rSinkV[HEAD_GROUP_DIM / 4 / 4];
		load_sink_kv(gSinkV_ptr, i_head_base, rSinkV);

		// round window_size up without overflow (window_size == 0 means disabled)
		usize max_window_size = std::numeric_limits<usize>::max();
		window_size = window_size > 0 ? window_size : max_window_size;
		usize window_steps = std::min((window_size - 1) / KV_PER_STEP + 1, max_window_size / KV_PER_STEP);
		window_size = window_steps * KV_PER_STEP;

		// Sliding-window + causal iteration boundaries (in KV_PER_STEP units).
		// The Q block attends to a trapezoidal region of KV:
		//
		//      |--- window edge ---|--- fully unmasked ---|--- causal edge ---|
		//   kv_begin         kv_begin_full           kv_end_full            kv_end
		usize kv_begin = (q_block_start - std::min(q_block_start, window_size)) / KV_PER_STEP;
		usize kv_begin_full = (q_block_end - std::min(q_block_end, window_size)) / KV_PER_STEP;
		usize kv_end_full = q_block_start / KV_PER_STEP;
		usize kv_end = std::min(seq_len, q_block_end + KV_PER_STEP - 1) / KV_PER_STEP;

		// Start preloading K and V from GMEM to SMEM (first commit also commits Q)
		X17_UNROLL for (usize p = 0; p < GMEM_PRELOAD; ++p) {
			async_load_kv(gKV, sPreload, kv_begin + p, kv_end);
			async_load_commit();
		}

		// Temperature is composed of these factors:
		//     - BASE_TEMPERATURE: used to fix the variance of the dot products
		//     - logb(e): used so we can replace `exp` with `expb` in softmax
		//     - ssmax = ln(n) = logb(n) / logb(e): Scalable Softmax
		//         - Where `n = number of attended tokens + e_approx`
		//         - Each Q attends to:
		//             - at most `window_size` previous tokens
		//             - sink token
		//             - NOT self
		//         - `e_approx` is integer approximation of `e` and is used to ensure `ssmax >= 1`
		//     - 1.0 / QK_SCALE undoes the product of the Q and K scales, including sink K.
		// Since we're multiplying and dividing by logb(e), it cancels out, so:
		//     temperature = BASE_TEMPERATURE * logb(n) / QK_SCALE
		f32 row_temperature[OWNED_ROWS];
		X17_UNROLL for (usize row = 0; row < OWNED_ROWS; ++row) {
			constexpr u32 e_approx = 3;
			u32 n = std::min(window_size + 1 + e_approx, q_start + tid / 4 + (8*row + 1 + e_approx));
			row_temperature[row] = f32(BASE_TEMPERATURE / QK_SCALE) * math::fast::logb(f32(n));
		}

		// Per-head temperature parameter
		f32 head_temperature[HEADS_PER_KERNEL];
		load_gmem_Nx32b(gAttnTemperature_ptr + i_head_base, head_temperature);

		async_load_wait<GMEM_PRELOAD - 1>();
		sync_threads();

		// Load Q from SMEM to registers in the native i8 MMA layout.
		b8::Fragment_16x32<FixedI8> rQ[HEADS_PER_KERNEL][HEAD_TILES];
		X17_UNROLL for (usize h = 0; h < HEADS_PER_KERNEL; h++) {
			X17_UNROLL for (usize i = 0; i < HEAD_TILES; i++) {
				load_fragment(sQ, q_warp_idx * Q_PER_WARP, h * HEAD_DIM + i * 32, rQ[h][i]);
			}
		}
		// Load first KV tile from SMEM to registers
		// `rKV` holds K tiles during S = Q * K^T, then gets overwritten
		// with V tiles for O += P * V within the same loop iteration. The interleaved
		// MMA + SMEM load pattern hides the load latency.
		b8::SMatrixEvenOdd<FixedI8, KV_PER_STEP, PRELOAD_DIM> sKV =
			tile_m<KV_PER_STEP>(sPreload, kv_begin % GMEM_PRELOAD);
		b8::Fragment_16x32<FixedI8> rKV[HEADS_PER_KERNEL][HEAD_TILES];
		X17_UNROLL for (usize h = 0; h < HEADS_PER_KERNEL; h++) {
			X17_UNROLL for (usize i = 0; i < HEAD_TILES; i++) {
				load_fragment(sKV, 0, 2 * h * HEAD_DIM + i * 32, rKV[h][i]);
			}
		}

		// The sink seeds the running maximum and the output accumulator.
		i32 sink_score_i32[HEADS_PER_KERNEL][OWNED_ROWS];
		calculate_sink_scores(rQ, rSinkK, sink_score_i32);

		f32 temperature[HEADS_PER_KERNEL][OWNED_ROWS];
		f32 maxima[HEADS_PER_KERNEL][OWNED_ROWS];
		X17_UNROLL for (usize h = 0; h < HEADS_PER_KERNEL; h++) {
			X17_UNROLL for (usize row = 0; row < OWNED_ROWS; ++row) {
				temperature[h][row] = row_temperature[row] * head_temperature[h];
				maxima[h][row] = f32(sink_score_i32[h][row]) * temperature[h][row];
			}
		}

		// O accumulator
		b32::Fragment_16x32<f32> rO_f32[HEADS_PER_KERNEL][HEAD_TILES];
		X17_UNROLL for (usize h = 0; h < HEADS_PER_KERNEL; ++h) {
			X17_UNROLL for (usize i = 0; i < HEAD_TILES; ++i) {
				u32 packed0 = rSinkV[(h * HEAD_TILES + i) * 2 + 0];
				u32 packed1 = rSinkV[(h * HEAD_TILES + i) * 2 + 1];
				b8::Fragment_16x32<FixedI8> sink_v_i8;
				X17_UNROLL for (usize j = 0; j < OWNED_ROWS; ++j) {
					sink_v_i8.h16x16[0].v8x16[j].data = packed0;
					sink_v_i8.h16x16[1].v8x16[j].data = packed1;
				}
				cast<false, PROB_SCALE>(sink_v_i8, rO_f32[h][i]);
			}
		}

		// Sequential loop over KV
		X17_NO_UNROLL for (usize kv_step = kv_begin; kv_step < kv_end; ++kv_step) {
			// S = Q * K^T, interleaved with V load (rKV: K -> V)
			b32::Fragment_16x16<f32> rS_f32[HEADS_PER_KERNEL];
			X17_UNROLL for (usize h = 0; h < HEADS_PER_KERNEL; h++) {
				b32::Fragment_16x16<i32> rS_i32;
				zero_(rS_i32);
				X17_UNROLL for (usize i = 0; i < HEAD_TILES; i++) {
					mma_a_bt(rQ[h][i], rKV[h][i], rS_i32);
					load_fragment_pretrans(sKV, 0, ((2 * h + 1) * HEAD_TILES + i) * 32, rKV[h][i]);
				}
				fix_even_odd_columns_(rS_i32);
				cast(rS_i32, rS_f32[h]);

				// Scaling must happen before masking to avoid -inf * 0 == NaN when scale == 0.
				X17_UNROLL for (usize row = 0; row < OWNED_ROWS; ++row) {
					scale_(rS_f32[h].v8x16[row], temperature[h][row]);
				}
			}

			// Apply masks
			if (kv_step < kv_begin_full || kv_step >= kv_end_full) {
				// Window mask: mask keys outside the sliding window
				if (kv_step < kv_begin_full) {
					usize diag_warp = Q_WARPS + kv_step - kv_begin_full;
					if (q_warp_idx == diag_warp) {
						X17_UNROLL for (usize h = 0; h < HEADS_PER_KERNEL; h++) {
							window_mask_diagonal(rS_f32[h]);
						}
					} else if (q_warp_idx > diag_warp) {
						X17_UNROLL for (usize h = 0; h < HEADS_PER_KERNEL; h++) {
							fill_(rS_f32[h], -INFINITY);
						}
					}
				}
				// Causal mask: mask future keys
				if (kv_step >= kv_end_full) {
					usize diag_warp = kv_step - kv_end_full;
					if (q_warp_idx == diag_warp) {
						X17_UNROLL for (usize h = 0; h < HEADS_PER_KERNEL; h++) {
							causal_mask_diagonal(rS_f32[h]);
						}
					} else if (q_warp_idx < diag_warp) {
						X17_UNROLL for (usize h = 0; h < HEADS_PER_KERNEL; h++) {
							fill_(rS_f32[h], -INFINITY);
						}
					}
				}
			}

			b8::Fragment_16x16<u8> rP[HEADS_PER_KERNEL];
			X17_UNROLL for (usize h = 0; h < HEADS_PER_KERNEL; h++) {
				online_weights(maxima[h], rS_f32[h], rO_f32[h]);
				round_cast(rS_f32[h], rP[h]);
			}

			{ // Get more data from GMEM
				// Wait for the next batch of GMEM -> SMEM preloads to complete
				async_load_wait<GMEM_PRELOAD - 2>();
				sync_threads();
				sKV = tile_m<KV_PER_STEP>(sPreload, (kv_step + 1) % GMEM_PRELOAD);

				// Preload next KV tiles from GMEM
				usize next_kv = kv_step + GMEM_PRELOAD;
				async_load_kv(gKV, sPreload, next_kv, kv_end);
				async_load_commit();
			}

			// rO += P * V, interleaved with next K load
			X17_UNROLL for (usize h = 0; h < HEADS_PER_KERNEL; h++) {
				X17_UNROLL for (usize i = 0; i < HEAD_TILES; i++) {
					X17_UNROLL for (usize j = 0; j < 2; ++j) {
						rKV[h][i].h16x16[j].finish_trans_load_();

						b32::Fragment_16x16<i32> t;
						zero_(t);
						mma_a_bt(rP[h], rKV[h][i].h16x16[j], t);

						b32::Fragment_16x16<f32> t2;
						cast(t, t2);
						fix_even_odd_columns_(t2);

						acc_(rO_f32[h][i].h16x16[j], t2);
					}
					load_fragment(sKV, 0, ((2 * h) * HEAD_TILES + i) * 32, rKV[h][i]);
				}
			}
		}

		GMatrix<FixedI8, Q_PER_BLOCK, HEAD_GROUP_DIM> gOut_block = gO.template tile_m<Q_PER_BLOCK>(q_block_idx);
		combine_and_store<REPLAY>(
			rO_f32,
			maxima,
			q_start,
			q_warp_idx,
			gOut_block,
			gate_logits,
			saved_m,
			seq_len,
			i_head_base,
			replay
		);
	}
};

template<typename AttnForward>
__global__ __launch_bounds__(AttnForward::THREADS_PER_BLOCK) void
attn_forward(
	usize seq_len, FixedI8 *gQ_ptr,
	FixedI8 *gKV_ptr,
	FixedI8 const *gSinkK_ptr,
	FixedI8 const *gSinkV_ptr,
	f32 const *gAttnTemperature_ptr,
	bf16 const *gate_logits,
	FixedI8 *gOut_ptr,
	f32 *saved_m,
	usize window_size
) {
	AttnForward attn_forward = AttnForward();
	attn_forward.run(seq_len, gQ_ptr, gKV_ptr, gSinkK_ptr, gSinkV_ptr, gAttnTemperature_ptr, gate_logits, gOut_ptr, saved_m, window_size);
}
