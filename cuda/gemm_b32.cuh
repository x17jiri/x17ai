#pragma once

#include "lion.cuh"

namespace b32 {
	struct GradientStore {
		f32 *out;
		usize stride;

		X17_DEVICE GradientStore(f32 *out, usize stride): out(out), stride(stride) {}

		X17_DEVICE void store4(usize index, const f32 (&g)[4]) {
			store_gmem_4x32b(out + index, g[0], g[1], g[2], g[3]);
		}
	};

	struct LionStore {
		i8 *weights;
		usize stride;
		i16 *remainder;
		bf16 *momentum;
		Lion lion;

		X17_DEVICE LionStore(i8 *w, usize stride, i16 *r, bf16 *m, Lion lion):
			weights(w), stride(stride), remainder(r), momentum(m), lion(lion) {}

		X17_DEVICE void store4(usize index, const f32 (&g)[4]) {
			// This lane owns the complete token reduction for these four weights.
			u32 codes = *reinterpret_cast<const u32 *>(weights + index);
			lion.update4(weights, remainder, momentum, index, codes, g);
		}
	};

	// Both transposed byte loads split the accumulator into even and odd
	// rows and columns. Restore row-major order while scaling to FP32.
	template<typename Store, usize M, usize N, f64 SCALE>
	struct WeightGradWriter: Store {
		using Store::Store;
		static constexpr usize M_PER_BLOCK = M;
		static constexpr usize N_PER_BLOCK = N;
		static constexpr usize SMEM_BYTES = 0;

		template<u32 CAP>
		X17_DEVICE void alloc_smem(SMemAllocator<CAP> &) {}

		template<usize THREADS_PER_BLOCK>
		X17_DEVICE void async_load(usize, usize) {}

		template<usize M_TILES, usize N_TILES>
		X17_DEVICE void write(
			usize row, usize col,
			Fragment_32x32<f32> (&acc)[M_TILES][N_TILES]
		) {
			usize r = row + 2 * ((threadIdx.x % WARP_SIZE) / 4);
			usize c = col + 4 * (threadIdx.x % 4);
			X17_UNROLL for (usize i = 0; i < 2*M_TILES; ++i) {
				X17_UNROLL for (usize j = 0; j < 2*N_TILES; ++j) {
					auto &tile = acc[i/2][j/2].v16x32[i%2].h16x16[j%2];
					X17_UNROLL for (usize p = 0; p < 2; ++p) {
						auto &even = tile.v8x16[p].h8x8[0];
						auto &odd = tile.v8x16[p].h8x8[1];
						const f32 g[4] = {
							even.get0() * f32(SCALE), odd.get0() * f32(SCALE),
							even.get1() * f32(SCALE), odd.get1() * f32(SCALE)
						};
						this->store4((r + 16*i + p) * this->stride + c + 16*j, g);
					}
				}
			}
		}
	};

	template<usize M, usize N, f64 SCALE>
	using ScaledMatrixWriter = WeightGradWriter<GradientStore, M, N, SCALE>;

	template<usize M, usize N, f64 SCALE>
	using LionMatrixWriter = WeightGradWriter<LionStore, M, N, SCALE>;
}
