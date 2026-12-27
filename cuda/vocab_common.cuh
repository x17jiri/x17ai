#pragma once

#undef NDEBUG
#include <cassert>
#include "utils.cuh"

// Four warps share eight rows, each warp owning 512 channels. Forward
// holds X in registers and streams W. The weight gradient swaps X and W.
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
	using Tile = b8::SMatrixEvenOdd<i8, N, D>;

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

	X17_DEVICE void preload(i8 *matrix, usize row, Tile tile) {
		b8::async_load<THREADS, N, D>(
			threadIdx.x, GMatrixDynSize<i8, D>(matrix), row, 0, tile, 0, 0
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

	using Row = u32[WIDTH / 16];

	X17_DEVICE void load_row(const i8 *matrix, usize row, usize col, Row &r) {
		X17_UNROLL for (usize i = 0; i < WIDTH / 16; ++i) {
			r[i] = reinterpret_cast<const u32 *>(matrix + row*D + col)[4*i + threadIdx.x%4];
		}
	}

	// Wait for the current tile and release the other buffer after all warps
	// have finished their second (transposed) read of the previous tile.
	X17_DEVICE Tile next_tile(i8 *matrix, u32 buffers, usize t, usize count) {
		async_load_wait<0>();
		sync_threads();
		if (t+1 < count) {
			preload(matrix, (t+1) * N, Tile(buffers + (1 - t%2) * TILE_BYTES));
		}
		return Tile(buffers + (t%2) * TILE_BYTES);
	}

	// Reduce the four partial dot products. The four results in each lane
	// correspond to consecutive columns 4*(lane%4) through 4*(lane%4)+3.
	X17_DEVICE int4 score_tile(const Row &row, Tile tile, usize col, u32 scores) {
		int4 s = {};
		X17_UNROLL for (usize i = 0; i < WIDTH / 32; ++i) {
			b8::Fragment_16x32<i8> r;
			b8::load_fragment(tile, 0, col + 32*i, r);
			X17_UNROLL for (usize j = 0; j < 2; ++j) {
				const auto &b = r.h16x16[j];
				// Even and odd tile rows are separate MMA operands.
				mma<false>(row[2*i+j], b.v8x16[0].data, s.x, s.z);
				mma<false>(row[2*i+j], b.v8x16[1].data, s.y, s.w);
			}
		}
		store_shared_4x32b(scores + threadIdx.x * sizeof(int4), u32(s.x), u32(s.y), u32(s.z), u32(s.w));
		sync_threads();
		static_assert(WARPS == 4);
		const u32 ptr = scores + (threadIdx.x % WARP_SIZE) * sizeof(int4);
		s = load_score<0>(ptr);
		auto add = [&](int4 v) { s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; };
		add(load_score<1>(ptr));
		add(load_score<2>(ptr));
		add(load_score<3>(ptr));
		return s;
	}

	// U8 softmax weights for dX, signed I8 score gradients for dW.
	template<typename T>
	X17_DEVICE void accumulate_tile(
		b8::Fragment_8x16<T> a, Tile tile, usize col, Accumulator &o, f32 scale
	) {
		constexpr bool UNSIGNED_A = std::is_same_v<T, u8>;
		X17_UNROLL for (usize i = 0; i < WIDTH / 32; ++i) {
			b8::Fragment_16x32<i8> r;
			b8::load_fragment_pretrans(tile, 0, col + 32*i, r);
			X17_UNROLL for (usize j = 0; j < 2; ++j) {
				auto &b = r.h16x16[j];
				b.finish_trans_load_();
				i32 v[4] = {};
				mma<UNSIGNED_A>(a.data, b.v8x16[0].data, v[0], v[2]);
				mma<UNSIGNED_A>(a.data, b.v8x16[1].data, v[1], v[3]);
				X17_UNROLL for (usize k = 0; k < 4; ++k) o[2*i+j][k] += f32(v[k]) * scale;
			}
		}
	}
}
