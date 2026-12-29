#pragma once

#include "gemm_b16.cuh"

namespace b16 {
	template<typename ALoader, typename BLoader, f64 SCALE>
	struct GeGluBackwardWriter {
		static constexpr usize M_PER_BLOCK = ALoader::M;
		static constexpr usize N_PER_BLOCK = BLoader::K;
		static constexpr usize ROW_BYTES = 2 * N_PER_BLOCK * sizeof(b8::E4m3);
		static constexpr usize INPUT_BYTES = ALoader::SMEM_BYTES + BLoader::SMEM_BYTES;
		static constexpr usize SMEM_BYTES = INPUT_BYTES + M_PER_BLOCK * ROW_BYTES;

		b8::E4m3 *out;
		const b8::E4m3 *backvec;
		usize stride;
		u32 sBackvec;

		X17_DEVICE GeGluBackwardWriter(b8::E4m3 *out, const b8::E4m3 *backvec, usize stride):
			out(out), backvec(backvec), stride(stride) {}

		template<u32 CAP>
		X17_DEVICE void alloc_smem(SMemAllocator<CAP> &smem) {
			// Gemm starts the writer allocator at zero and still reads A/B in the final step.
			smem.alloc(INPUT_BYTES);
			sBackvec = smem.alloc(M_PER_BLOCK * ROW_BYTES);
		}

		// Four adjacent lanes read 32 bytes per row. Spread four rows across the banks.
		X17_DEVICE u32 factor_addr(usize row, usize byte_col) const {
			return sBackvec + row * ROW_BYTES + (byte_col ^ ((row & 3) << 5));
		}

		// preload cached factors
		template<usize THREADS_PER_BLOCK>
		X17_DEVICE void async_load(usize row, usize col) {
			constexpr usize COPIES_PER_ROW = ROW_BYTES / 16;
			constexpr usize ROWS_PER_STEP = THREADS_PER_BLOCK / COPIES_PER_ROW;
			static_assert(ROW_BYTES % 128 == 0);
			static_assert(THREADS_PER_BLOCK % COPIES_PER_ROW == 0);
			static_assert(M_PER_BLOCK % ROWS_PER_STEP == 0);

			// The GEMM passes warp coordinates. All warps copy one block-wide tile.
			usize row0 = row / M_PER_BLOCK * M_PER_BLOCK;
			usize col0 = col / N_PER_BLOCK * N_PER_BLOCK;
			usize x = (threadIdx.x % COPIES_PER_ROW) * 16;
			// Unrolling keeps the preload addresses live across the GEMM loop and causes spills on sm_86.
			X17_NO_UNROLL for (usize t = 0; t < M_PER_BLOCK; t += ROWS_PER_STEP) {
				usize y = t + threadIdx.x / COPIES_PER_ROW;
				sm80::cp_async(backvec + (row0 + y) * stride + 2 * col0 + x, factor_addr(y, x));
			}
		}

		template<usize M_TILES, usize N_TILES>
		X17_DEVICE void write(
			usize row, usize col,
			b32::Fragment_32x32<f32> (&acc)[M_TILES][N_TILES]
		) {
			union Packed8 {
				f32 words[2];
				b8::E4m3 values[8];
			};
			// Each lane owns four consecutive dF values and eight cached factors.
			usize r = row + (threadIdx.x % WARP_SIZE) / 4;
			usize c = col + 4 * (threadIdx.x % 4);
			X17_UNROLL for (usize i = 0; i < 4*M_TILES; ++i) {
				X17_UNROLL for (usize j = 0; j < 2*N_TILES; ++j) {
					auto &tile = acc[i/4][j/2].v16x32[(i/2)%2].h16x16[j%2].v8x16[i%2];
					auto &even = tile.h8x8[0];
					auto &odd = tile.h8x8[1];
					f32 df[4] = {even.get0(), odd.get0(), even.get1(), odd.get1()};
					usize offset = (r + 8*i) * stride + 2 * (c + 16*j);
					Packed8 factors, grads;
					u32 addr = factor_addr(r % M_PER_BLOCK + 8*i, 2 * (c % N_PER_BLOCK + 16*j));
					load_shared_Nx32b(addr, factors.words);
					X17_UNROLL for (usize f = 0; f < 4; ++f) {
						f32 d = df[f] * f32(SCALE);
						X17_UNROLL for (usize p = 0; p < 2; ++p) {
							f32 factor = __bfloat162float(b8::e4m3_to_bf16(factors.values[2*f+p]));
							grads.values[2*f+p] = b8::f32_to_e4m3(d * factor);
						}
					}
					store_gmem_Nx32b(reinterpret_cast<f32 *>(out + offset), grads.words);
				}
			}
		}
	};
}
