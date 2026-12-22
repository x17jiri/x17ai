#pragma once

#include "gemm_b16.cuh"

namespace b16 {
	// Both operands of dW = dP^T F are stored token-major. Load each tile
	// transposed for MMA without materializing either transpose in GMEM.
	template<usize COLS, usize ROWS, usize WIDTH>
	struct WeightGradLoader: E4m3MatrixLoader<COLS, ROWS, WIDTH> {
		using Base = E4m3MatrixLoader<COLS, ROWS, WIDTH>;
		using Base::Base;

		X17_DEVICE void load_fragment_trans(
			usize step, usize m, usize k, Fragment_32x32<bf16> &frag
		) {
			usize row = 32*m + threadIdx.x % WARP_SIZE;
			usize col = WIDTH * (step % Base::GMEM_PRELOAD) + 32*k;
			u32 addr = this->sPreload._ptr + row * Base::SPreload::ROW_BYTES
				+ (col ^ ((row & 7) << 4));

			// ldmatrix.trans moves pairs of adjacent FP8 features together.
			// Keep even/odd features in separate 8-row subtiles until the store.
			X17_UNROLL for (usize j = 0; j < 2; ++j) {
				u32 words[4];
				sm80::ldmatrix_t_8x8xu16_x4(
					addr ^ (16*j), words[0], words[1], words[2], words[3]
				);
				X17_UNROLL for (usize i = 0; i < 4; ++i) {
					auto &tile = frag.v16x32[j].h16x16[i/2];
					X17_UNROLL for (usize p = 0; p < 2; ++p) {
						tile.sub[p][i%2].set(
							b8::e4m3_to_bf16(u8(words[i] >> (8*p))),
							b8::e4m3_to_bf16(u8(words[i] >> (8*p + 16)))
						);
					}
				}
			}
		}
	};

	template<usize M, usize N, f64 SCALE>
	struct WeightGradWriter {
		static constexpr usize M_PER_BLOCK = M;
		static constexpr usize N_PER_BLOCK = N;
		static constexpr usize SMEM_BYTES = 0;

		f32 *out;
		usize stride;

		X17_DEVICE WeightGradWriter(f32 *out, usize stride): out(out), stride(stride) {}

		template<u32 CAP>
		X17_DEVICE void alloc_smem(SMemAllocator<CAP> &) {}

		template<usize THREADS_PER_BLOCK>
		X17_DEVICE void async_load(usize, usize) {}

		template<usize M_TILES, usize N_TILES>
		X17_DEVICE void write(
			usize row, usize col,
			b32::Fragment_32x32<f32> (&acc)[M_TILES][N_TILES]
		) {
			// Undo the even/odd split on both axes once, after the token reduction.
			usize r = row + 2 * ((threadIdx.x % WARP_SIZE) / 4);
			usize c = col + 4 * (threadIdx.x % 4);
			X17_UNROLL for (usize i = 0; i < 2*M_TILES; ++i) {
				X17_UNROLL for (usize j = 0; j < 2*N_TILES; ++j) {
					auto &tile = acc[i/2][j/2].v16x32[i%2].h16x16[j%2];
					X17_UNROLL for (usize p = 0; p < 2; ++p) {
						auto &even = tile.v8x16[p].h8x8[0];
						auto &odd = tile.v8x16[p].h8x8[1];
						store_gmem_4x32b(
							out + (r + 16*i + p) * stride + c + 16*j,
							even.get0() * f32(SCALE), odd.get0() * f32(SCALE),
							even.get1() * f32(SCALE), odd.get1() * f32(SCALE)
						);
					}
				}
			}
		}
	};
}
