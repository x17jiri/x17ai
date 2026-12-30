#pragma once

#include "utils.cuh"
#include <type_traits>

#pragma nv_diag_suppress 186

namespace b16 {
	template<
		typename T,
		const usize _GN, // number of columns of the input matrix in GMEM
		const usize _M, const usize _K, // size of preload tile
		const usize _GMEM_PRELOAD = 2 // number of preload tiles
	>
	requires(sizeof(T) == 2)
	struct MatrixLoader {
		using Elem = T;

		static constexpr usize GN = _GN;
		static constexpr usize M = _M;
		static constexpr usize K = _K;
		static constexpr usize GMEM_PRELOAD = _GMEM_PRELOAD;

		static_assert(GN % K == 0);
		static_assert(M % 32 == 0);
		static_assert(K % 32 == 0);

		static constexpr usize SMEM_BYTES = M * K * GMEM_PRELOAD * sizeof(T);

		using GInput = GMatrixDynSize<T, GN>;
		using SPreload = SMatrix<T, M * GMEM_PRELOAD, K>;

		usize _m_rows;
		GInput gInput;
		SPreload sPreload;

		X17_DEVICE usize m_rows() const { return _m_rows; }
		X17_DEVICE usize n_cols() const { return GN; }

		X17_DEVICE MatrixLoader(T *gmem_addr, usize m_rows):
			_m_rows(m_rows),
			gInput(gmem_addr),
			sPreload()
		{}

		template<const u32 CAP>
		X17_DEVICE void alloc_smem(SMemAllocator<CAP> &smem_alloc) {
			sPreload._ptr = smem_alloc.alloc(SMEM_BYTES);
		}

		/// `async_load` a tile with size [M, K] at position [m, k] into SMEM.
		template<const usize THREADS_PER_BLOCK>
		X17_DEVICE void async_load(usize step, usize m, usize k) {
			b16::async_load<THREADS_PER_BLOCK, M, K>(
				threadIdx.x,
				gInput, m, k,
				sPreload, M * (step % GMEM_PRELOAD), 0
			);
		}

		/// Load a fragment at tile coordinates [m, k] from the SMEM ring buffer.
		X17_DEVICE void load_fragment(usize step, usize m, usize k, Fragment_32x32<T> &frag) {
			usize first_row = M * (step % GMEM_PRELOAD);
			b16::load_fragment(sPreload, first_row + 32*m, 32*k, frag);
		}

		X17_DEVICE void load_fragment_trans(usize step, usize m, usize k, Fragment_32x32<T> &frag) {
			usize first_row = M * (step % GMEM_PRELOAD);
			b16::load_fragment_trans(sPreload, first_row + 32*m, 32*k, frag);
		}
	};

	template<usize GN, usize M, usize K>
	using Bf16MatrixLoader = MatrixLoader<bf16, GN, M, K>;

	// Lane ownership of the 16 positions in the first row of a BF16 fragment.
	enum class KOrder {
		// Column: 0 1 2 3 4 5 6 7 8 9 A B C D E F
		// Thread: 0 0 0 0 1 1 1 1 2 2 2 2 3 3 3 3
		Natural,

		// Column: 0 1 2 3 4 5 6 7 8 9 A B C D E F
		// Thread: 0 0 1 1 2 2 3 3 0 0 1 1 2 2 3 3
		Interleaved,
	};

	// Each high byte holds an E4M3 code. Multiplying both lanes by 2^120
	// restores the BF16 exponent bias and leaves zero inputs at zero.
	X17_DEVICE u32 unpack_e4m3_bf16(u32 pair) {
		u32 raw = (pair & 0x80008000u) | ((pair & 0x7f007f00u) >> 4);
		constexpr u32 bias = ((127u + 120u) << 7) * 0x10001u;
		u32 result;
		asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(result)
			: "r"(raw), "r"(bias), "r"(0x80008000u));
		return result;
	}

	// Expand two adjacent bytes into an MMA register.
	template<typename T, typename Elem, bool HIGH>
	X17_DEVICE u32 unpack_adjacent(u32 bytes) {
		if constexpr (std::is_same_v<T, b8::E4m3>) {
			u32 x = __byte_perm(bytes, 0, HIGH ? 0x3424 : 0x1404);
			if constexpr (std::is_same_v<Elem, bf16>) {
				return unpack_e4m3_bf16(x);
			} else {
				// FP16 retains the E4M3 bias until the output scale.
				return (x & 0x80008000u) | ((x & 0x7f007f00u) >> 1);
			}
		} else {
			static_assert(std::is_same_v<T, i8> && std::is_same_v<Elem, f16>);
			return b8::unpack_i8_f16<HIGH ? 2 : 0, HIGH ? 3 : 1>(bytes);
		}
	}

	template<
		typename T,
		const usize _GN,
		const usize _M, const usize _K,
		const usize _GMEM_PRELOAD, KOrder TRANS_K_ORDER, typename _Elem = bf16, bool SCALE_ROWS = false
	>
	struct ByteMatrixLoader {
		using Elem = _Elem;
		// Restore the activation exponent bias in the linear epilogue.
		static constexpr f64 DECODE_SCALE =
			std::is_same_v<Elem, f16> && std::is_same_v<T, b8::E4m3> ? b8::E4M3_F16_SCALE : 1.0;
		static_assert(std::is_same_v<T, b8::E4m3> || std::is_same_v<T, i8>);
		static_assert(!SCALE_ROWS || (std::is_same_v<T, b8::E4m3> && std::is_same_v<Elem, bf16>
			&& TRANS_K_ORDER == KOrder::Interleaved));

		static constexpr usize GN = _GN;
		static constexpr usize M = _M;
		static constexpr usize K = _K;
		static constexpr usize GMEM_PRELOAD = _GMEM_PRELOAD;

		static_assert(GN % K == 0);
		static_assert(M % 32 == 0);
		static_assert(K * GMEM_PRELOAD * sizeof(T) % 128 == 0);

		static constexpr usize TILE_BYTES = M * K * GMEM_PRELOAD * sizeof(T);
		static constexpr usize SCALE_BYTES = SCALE_ROWS ? M * GMEM_PRELOAD * sizeof(f32) : 0;
		static constexpr usize SMEM_BYTES = TILE_BYTES + SCALE_BYTES;

		using GInput = GMatrixDynSize<T, GN>;
		using SPreload = b8::SMatrix<T, M, K * GMEM_PRELOAD>;

		usize _m_rows;
		GInput gInput;
		SPreload sPreload;
		const f32 *scales;
		u32 sScales;

		X17_DEVICE usize m_rows() const { return _m_rows; }
		X17_DEVICE usize n_cols() const { return GN; }

		X17_DEVICE ByteMatrixLoader(T *gmem_addr, usize m_rows) requires(!SCALE_ROWS):
			_m_rows(m_rows), gInput(gmem_addr), sPreload()
		{}

		X17_DEVICE ByteMatrixLoader(T *gmem_addr, usize m_rows, const f32 *scale) requires(SCALE_ROWS):
			_m_rows(m_rows), gInput(gmem_addr), sPreload(), scales(scale)
		{}

		template<const u32 CAP>
		X17_DEVICE void alloc_smem(SMemAllocator<CAP> &smem_alloc) {
			sPreload._ptr = smem_alloc.alloc(TILE_BYTES);
			if constexpr (SCALE_ROWS) sScales = smem_alloc.alloc(SCALE_BYTES);
		}

		template<const usize THREADS_PER_BLOCK>
		X17_DEVICE void async_load(usize step, usize m, usize k) {
			b8::async_load<THREADS_PER_BLOCK, M, K>(
				threadIdx.x,
				gInput, m, k,
				sPreload, 0, K * (step % GMEM_PRELOAD)
			);
			if constexpr (SCALE_ROWS) {
				static_assert(M % 4 == 0 && M/4 <= THREADS_PER_BLOCK);
				if (threadIdx.x < M/4) {
					usize offset = 4 * threadIdx.x;
					sm80::cp_async(scales + m + offset, sScales + (M*(step % GMEM_PRELOAD) + offset)*sizeof(f32));
				}
			}
		}

		X17_DEVICE void load_fragment(usize step, usize m, usize k, Fragment_32x32<Elem> &frag) {
			static_assert(!SCALE_ROWS, "Token scales apply to transposed gradients");
			usize first_col = K * (step % GMEM_PRELOAD);
			b8::Fragment_32x32<T> bytes;
			b8::load_fragment(sPreload, 32*m, first_col + 32*k, bytes);
			// Each lane keeps its four adjacent bytes. Within 16 columns the
			// two MMA halves see [0,1,4,5,8,9,12,13] and [2,3,6,7,10,11,14,15].
			if constexpr (std::is_same_v<Elem, f16> || std::is_same_v<T, b8::E4m3>) {
				X17_UNROLL for (usize i = 0; i < 2; ++i) {
					X17_UNROLL for (usize j = 0; j < 2; ++j) {
						auto &dst = frag.v16x32[i].h16x16[j];
						X17_UNROLL for (usize r = 0; r < 2; ++r) {
							u32 x = bytes.v16x32[i].h16x16[j].v8x16[r].data;
							dst.sub[r][0].val = unpack_adjacent<T, Elem, false>(x);
							dst.sub[r][1].val = unpack_adjacent<T, Elem, true>(x);
						}
					}
				}
			} else {
				cast<false>(bytes, frag);
			}
		}

		X17_DEVICE void load_fragment_trans(
			usize step, usize m, usize k, Fragment_32x32<bf16> &frag
		) requires(std::is_same_v<Elem, bf16>) {
			// Two transposed loads use Interleaved. Match Natural when the
			// other operand uses load_fragment() with adjacent pairs.
			usize lane = threadIdx.x % WARP_SIZE;
			if constexpr (TRANS_K_ORDER == KOrder::Natural) {
				lane = (lane & 17) + ((lane & 6) << 1) + ((lane & 8) >> 2);
			}
			usize row = 32*m + lane;
			usize col = K * (step % GMEM_PRELOAD) + 32*k;
			u32 addr = sPreload._ptr + row * SPreload::ROW_BYTES
				+ (col ^ ((row & 7) << 4));

			// Each interleaved pair holds two adjacent tokens. Reuse its
			// multipliers for all four features owned by this lane.
			f32 scale[4][2];
			if constexpr (SCALE_ROWS) {
				usize token = M*(step % GMEM_PRELOAD) + 32*m + 2*(lane % 4);
				X17_UNROLL for (usize i = 0; i < 4; ++i) {
					load_shared_2x32b(sScales + (token + 8*i)*sizeof(f32), scale[i][0], scale[i][1]);
				}
			}

			// ldmatrix.trans moves pairs of adjacent bytes together.
			// Keep even/odd features in separate 8-row subtiles until the store.
			X17_UNROLL for (usize j = 0; j < 2; ++j) {
				u32 words[4];
				sm80::ldmatrix_t_8x8xu16_x4(
					addr ^ (16*j), words[0], words[1], words[2], words[3]
				);
				X17_UNROLL for (usize i = 0; i < 4; ++i) {
					auto &tile = frag.v16x32[j].h16x16[i/2];
					X17_UNROLL for (usize p = 0; p < 2; ++p) {
						auto &dst = tile.sub[p][i%2];
						if constexpr (std::is_same_v<T, b8::E4m3>) {
							// Select the same feature from both tokens.
							u32 pair = __byte_perm(words[i], 0, p ? 0x3414 : 0x2404);
							dst.val = unpack_e4m3_bf16(pair);
							if constexpr (SCALE_ROWS) {
								f32 lo = __uint_as_float(dst.val << 16);
								f32 hi = __uint_as_float(dst.val & 0xffff0000u);
								dst.set(bf16(lo * scale[i][0]), bf16(hi * scale[i][1]));
							}
						} else {
							dst.set(bf16(f32(i8(words[i] >> (8*p)))), bf16(f32(i8(words[i] >> (8*p + 16)))));
						}
					}
				}
			}
		}
	};

	template<usize GN, usize M, usize K, usize GMEM_PRELOAD = 2, KOrder ORDER = KOrder::Interleaved>
	using E4m3MatrixLoader = ByteMatrixLoader<b8::E4m3, GN, M, K, GMEM_PRELOAD, ORDER>;

	template<usize GN, usize M, usize K>
	using GradientMatrixLoader = ByteMatrixLoader<b8::E4m3, GN, M, K, 2, KOrder::Interleaved, bf16, true>;

	template<usize GN, usize M, usize K, usize GMEM_PRELOAD = 2, KOrder ORDER = KOrder::Interleaved>
	using I8MatrixLoader = ByteMatrixLoader<i8, GN, M, K, GMEM_PRELOAD, ORDER>;

	template<usize GN, usize M, usize K>
	using E4m3F16MatrixLoader = ByteMatrixLoader<b8::E4m3, GN, M, K, 2, KOrder::Interleaved, f16>;

	template<usize GN, usize M, usize K>
	using I8F16MatrixLoader = ByteMatrixLoader<i8, GN, M, K, 2, KOrder::Interleaved, f16>;

	template<typename Loader>
	struct MatrixTransLoader {
		using Elem = typename Loader::Elem;

		static constexpr usize M = Loader::K;
		static constexpr usize K = Loader::M;
		static constexpr usize GMEM_PRELOAD = Loader::GMEM_PRELOAD;
		static constexpr usize SMEM_BYTES = Loader::SMEM_BYTES;

		Loader loader;

		X17_DEVICE usize m_rows() const { return loader.n_cols(); }
		X17_DEVICE usize n_cols() const { return loader.m_rows(); }

		template<typename... Args>
		X17_DEVICE MatrixTransLoader(Args... args):
			loader(args...)
		{}

		template<const u32 CAP>
		X17_DEVICE void alloc_smem(SMemAllocator<CAP> &smem_alloc) {
			loader.alloc_smem(smem_alloc);
		}

		template<const usize THREADS_PER_BLOCK>
		X17_DEVICE void async_load(usize step, usize m, usize k) {
			loader.template async_load<THREADS_PER_BLOCK>(step, k, m);
		}

		X17_DEVICE void load_fragment(usize step, usize m, usize k, Fragment_32x32<Elem> &frag) {
			loader.load_fragment_trans(step, k, m, frag);
		}

		X17_DEVICE void load_fragment_trans(usize step, usize m, usize k, Fragment_32x32<Elem> &frag) {
			loader.load_fragment(step, k, m, frag);
		}
	};

	template<
		typename T,
		const usize _GN,
		const usize _M_PER_BLOCK = 0,
		const usize _N_PER_BLOCK = 0
	>
	requires(sizeof(T) == 2)
	struct MatrixWriter {
		static constexpr usize GN = _GN;
		static constexpr usize M_PER_BLOCK = _M_PER_BLOCK;
		static constexpr usize N_PER_BLOCK = _N_PER_BLOCK;
		static constexpr usize SMEM_BYTES = 0;

		T *gC;
		usize c_stride;

		X17_DEVICE MatrixWriter(T *gC):
			gC(gC),
			c_stride(GN)
		{}

		template<const u32 CAP>
		X17_DEVICE void alloc_smem(SMemAllocator<CAP> &smem_alloc) {}

		template<const usize THREADS_PER_BLOCK>
		X17_DEVICE void async_load(usize row, usize col) {}

		template<const usize M_TILES, const usize N_TILES>
		X17_DEVICE void write(
			usize row, usize col,
			Fragment_32x32<T> (&acc)[M_TILES][N_TILES]
		) {
			GMatrix<T, 32*M_TILES, 32*N_TILES> C(gC, c_stride);
			X17_UNROLL for (usize mi = 0; mi < M_TILES; ++mi) {
				store(acc[mi], C, row + 32*mi, col);
			}
		}
	};

	template<
		usize GN,
		usize M_PER_BLOCK, usize N_PER_BLOCK,
		f64 SCALE = 1.0
	>
	struct Bf16MatrixWriter: MatrixWriter<bf16, GN, M_PER_BLOCK, N_PER_BLOCK> {
		using Base = MatrixWriter<bf16, GN, M_PER_BLOCK, N_PER_BLOCK>;

		X17_DEVICE Bf16MatrixWriter(bf16 *gC):
			Base(gC)
		{}

		template<const usize M_TILES, const usize N_TILES>
		X17_DEVICE void write(
			usize row, usize col,
			b32::Fragment_32x32<i32> (&acc)[M_TILES][N_TILES]
		) {
			b32::Fragment_32x32<f32> values[M_TILES][N_TILES];
			X17_UNROLL for (usize mi = 0; mi < M_TILES; ++mi) {
				X17_UNROLL for (usize ni = 0; ni < N_TILES; ++ni) {
					b32::cast<1.0>(acc[mi][ni], values[mi][ni]);
				}
			}
			write(row, col, values);
		}

		template<const usize M_TILES, const usize N_TILES>
		X17_DEVICE void write(
			usize row, usize col,
			b32::Fragment_32x32<f32> (&acc)[M_TILES][N_TILES]
		) {
			Fragment_32x32<bf16> t[M_TILES][N_TILES];

			X17_UNROLL for (usize mi = 0; mi < M_TILES; ++mi) {
				X17_UNROLL for (usize ni = 0; ni < N_TILES; ++ni) {
					if constexpr (SCALE != 1.0) {
						scale_(acc[mi][ni], f32(SCALE));
					}
					cast(acc[mi][ni], t[mi][ni]);
				}
			}

			Base::write(row, col, t);
		}
	};

	template<usize GN, usize M_PER_BLOCK, usize N_PER_BLOCK, f64 SCALE>
	struct GeGluBackwardWriter: MatrixWriter<bf16, GN, M_PER_BLOCK, N_PER_BLOCK> {
		using Base = MatrixWriter<bf16, GN, M_PER_BLOCK, N_PER_BLOCK>;
		const bf16 *backvec;

		X17_DEVICE GeGluBackwardWriter(bf16 *out, const bf16 *backvec):
			Base(out), backvec(backvec) {}

		template<usize M_TILES, usize N_TILES>
		X17_DEVICE void write(
			usize row, usize col,
			b32::Fragment_32x32<f32> (&acc)[M_TILES][N_TILES]
		) {
			// Each lane owns four dF values. Load all eight factors before
			// replacing those same bytes with the interleaved dZ pairs.
			struct alignas(16) Packed8 { bf16 values[8]; };
			usize r = row + (threadIdx.x % WARP_SIZE) / 4;
			usize c = col + 4 * (threadIdx.x % 4);
			X17_UNROLL for (usize i = 0; i < 4*M_TILES; ++i) {
				X17_UNROLL for (usize j = 0; j < 2*N_TILES; ++j) {
					auto &tile = acc[i/4][j/2].v16x32[(i/2)%2].h16x16[j%2].v8x16[i%2];
					auto &even = tile.h8x8[0];
					auto &odd = tile.h8x8[1];
					f32 df[4] = {even.get0(), odd.get0(), even.get1(), odd.get1()};
					usize offset = (r + 8*i) * GN + 2 * (c + 16*j);
					Packed8 factors = *reinterpret_cast<const Packed8 *>(backvec + offset);
					Packed8 grads;
					X17_UNROLL for (usize f = 0; f < 4; ++f) {
						f32 d = df[f] * f32(SCALE);
						X17_UNROLL for (usize p = 0; p < 2; ++p) {
							grads.values[2*f+p] = __float2bfloat16_rn(d * f32(factors.values[2*f+p]));
						}
					}
					*reinterpret_cast<Packed8 *>(this->gC + offset) = grads;
				}
			}
		}
	};
/*
	template<const usize GN, const usize D_IN, const usize FAN_IN = D_IN>
	struct MatrixGeGluWriter {
		bf16 *gC;
		bf16 *gGrad;
		usize c_stride;
		usize g_stride;

		static constexpr f64 SPARSE_SCALE_2 = f64(D_IN) / f64(FAN_IN);
		static constexpr f64 OUT_SCALE_2 = 1.0 / f64(GN);

		X17_DEVICE MatrixGeGluWriter(bf16 *gC, bf16 *gGrad):
			gC(gC),
			gGrad(gGrad),
			c_stride(GN),
			g_stride(2*GN)
		{}

		template<const usize M_TILES, const usize N_TILES>
		X17_DEVICE void write(
			usize row, usize col,
			Fragment_16x16<f32> (&acc)[M_TILES][N_TILES]
		) {
			GMatrix<bf16, 16*M_TILES, 8*N_TILES> C(gC, c_stride);
			static_assert(N_TILES % 2 == 0);
			Fragment_16x16<bf16> out[M_TILES][N_TILES / 2];

			if (gGrad != nullptr) {
				GMatrix<bf16, 16 * M_TILES, 32> G(gGrad, g_stride);
				X17_UNROLL for (usize mi = 0; mi < M_TILES; ++mi) {
					X17_UNROLL for (usize ni = 0; ni < N_TILES/2; ++ni) {
						geglu_and_backvec_<SPARSE_SCALE_2, OUT_SCALE_2>(
							acc[mi][2*ni+0],
							acc[mi][2*ni+1],
							out[mi][ni]
						);
					}
					store(acc[mi], G, row + 16*mi, col);
					store(out[mi], C, row + 16*mi, col/2);
				}
			} else {
				X17_UNROLL for (usize mi = 0; mi < M_TILES; ++mi) {
					X17_UNROLL for (usize ni = 0; ni < N_TILES/2; ++ni) {
						geglu_and_backvec_<SPARSE_SCALE_2, OUT_SCALE_2>(
							acc[mi][2*ni+0],
							acc[mi][2*ni+1],
							out[mi][ni]
						);
					}
					store(out[mi], C, row + 16*mi, col/2);
				}
			}
		}
	};

	template<
		const usize _GN,
		const usize _M,
		const usize _N,
		const usize _GMEM_PRELOAD = 2
	>
	struct GeGluBackwardLoader {
		static constexpr usize GN = _GN;
		static constexpr usize M = _M;
		static constexpr usize N = _N;
		static constexpr usize DF_GN = GN / 2;
		static constexpr usize DF_TILE_N = N / 2;
		static constexpr usize GMEM_PRELOAD = _GMEM_PRELOAD;

		static_assert(GN % N == 0);
		static_assert(DF_GN % DF_TILE_N == 0);
		static_assert(M % 16 == 0);
		static_assert(N % 32 == 0);

		static constexpr usize BACKVEC_SMEM_BYTES = N * M * GMEM_PRELOAD * sizeof(bf16);
		static constexpr usize DF_SMEM_BYTES = M * DF_TILE_N * GMEM_PRELOAD * sizeof(bf16);
		static constexpr usize SMEM_BYTES = BACKVEC_SMEM_BYTES + DF_SMEM_BYTES;

		using GBackvec = GMatrixDynSize<bf16, GN>;
		using GDf = GMatrixDynSize<bf16, DF_GN>;
		using SBackvec = SMatrix<bf16, M * GMEM_PRELOAD, N>;
		using SDf = SMatrix<bf16, M, DF_TILE_N * GMEM_PRELOAD>;

		GBackvec gBackvec;
		GDf gDf;
		SBackvec sBackvec;
		SDf sDf;

		X17_DEVICE usize m_rows() const { return gBackvec.m_rows(); }
		X17_DEVICE usize n_cols() const { return gBackvec.n_cols(); }

		X17_DEVICE GeGluBackwardLoader(bf16 *d_f, bf16 *backvec, usize m_rows):
			gBackvec(backvec, m_rows),
			gDf(d_f, m_rows),
			sBackvec(),
			sDf()
		{}

		template<const u32 CAP>
		X17_DEVICE void alloc_smem(SMemAllocator<CAP> &smem_alloc) {
			sBackvec._ptr = smem_alloc.alloc(BACKVEC_SMEM_BYTES);
			sDf._ptr = smem_alloc.alloc(DF_SMEM_BYTES);
		}

		template<const usize THREADS_PER_BLOCK>
		X17_DEVICE void cp_async(usize step, usize m, usize n) {
			cp_async_gmem_to_smem<THREADS_PER_BLOCK, M, N>(
				threadIdx.x,
				gBackvec.template tile_m<M>(m).template slice_n<N>(n * N),
				sBackvec.template tile_m<M>(step % GMEM_PRELOAD),
				0, 0, 0, 0
			);
			cp_async_gmem_to_smem<THREADS_PER_BLOCK, M, DF_TILE_N>(
				threadIdx.x,
				gDf.template tile_m<M>(m).template slice_n<DF_TILE_N>(n * DF_TILE_N),
				sDf,
				0, 0, 0, (step % GMEM_PRELOAD) * DF_TILE_N
			);
		}

		X17_DEVICE void load_fragment(usize step, usize m, usize n, Fragment_16x16<bf16> &frag) {
			auto backvec_tile = sBackvec.template tile_m<M>(step % GMEM_PRELOAD);
			smem_tile_to_fragment(backvec_tile, m * 16, n * 16, frag);

			Fragment_16x8<bf16> d_f_tile;
			usize slot_col = (step % GMEM_PRELOAD) * DF_TILE_N;
			usize d_f_tile_col = slot_col + n * 8;
			smem_tile_to_fragment(sDf, m * 16, d_f_tile_col, d_f_tile);

			Fragment_8x8<bf16> d_f_top = d_f_tile.sub[0];
			Fragment_8x8<bf16> d_f_bot = d_f_tile.sub[1];
			geglu_backward_(d_f_top, frag.sub[0][0], frag.sub[0][1]);
			geglu_backward_(d_f_bot, frag.sub[1][0], frag.sub[1][1]);
		}

		X17_DEVICE void load_fragment_trans(usize step, usize m, usize n, Fragment_16x16<bf16> &frag) {
			b16::load_fragment(step, m, n, frag);
			frag.transpose_();
		}
	};
*/
	template<typename _ALoader, typename _BLoader, typename _Writer>
	struct Gemm {
		using ALoader = _ALoader;
		using BLoader = _BLoader;
		using Writer = _Writer;

		static constexpr usize M_PER_BLOCK = ALoader::M;
		static constexpr usize N_PER_BLOCK = BLoader::K;
		static constexpr usize K_STEP = ALoader::K;
		static_assert(BLoader::M == K_STEP);

		static constexpr usize M_WARPS = 2;
		static constexpr usize N_WARPS = 2;
		static constexpr usize WARPS_PER_BLOCK = M_WARPS * N_WARPS;
		static constexpr usize THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
		static constexpr usize M_PER_WARP = M_PER_BLOCK / M_WARPS;
		static constexpr usize N_PER_WARP = N_PER_BLOCK / N_WARPS;

		static constexpr usize M_TILES = M_PER_WARP / 32;
		static constexpr usize N_TILES = N_PER_WARP / 32;
		static constexpr usize K_TILES = K_STEP / 32;
		static_assert(Writer::M_PER_BLOCK == M_PER_BLOCK);
		static_assert(Writer::N_PER_BLOCK == N_PER_BLOCK);
		static_assert(M_TILES * M_WARPS * 32 == M_PER_BLOCK);
		static_assert(N_TILES * N_WARPS * 32 == N_PER_BLOCK);

		static constexpr usize SMEM_BYTES =
			std::max<usize>(
				ALoader::SMEM_BYTES + BLoader::SMEM_BYTES,
				Writer::SMEM_BYTES
			);
		static constexpr usize GMEM_PRELOAD = ALoader::GMEM_PRELOAD;
		static_assert(ALoader::GMEM_PRELOAD == BLoader::GMEM_PRELOAD);

		X17_HOST_DEVICE static bool has_full_output_tiles(usize output_rows, usize output_cols) {
			return output_rows % M_PER_BLOCK == 0 && output_cols % N_PER_BLOCK == 0;
		}

		X17_HOST_DEVICE static dim3 output_grid(usize output_rows, usize output_cols) {
			return dim3(output_rows / M_PER_BLOCK, output_cols / N_PER_BLOCK);
		}

		X17_DEVICE void run(
			ALoader &A,
			BLoader &B,
			Writer &C
		) {
			usize K_ITERS = std::min<usize>(A.n_cols(), B.m_rows()) / K_STEP;

			usize block_m = blockIdx.x;
			usize block_n = blockIdx.y;
			usize tid = threadIdx.x;
			usize warp_idx = tid / WARP_SIZE;
			usize warp_m = (warp_idx / N_WARPS);
			usize warp_n = (warp_idx % N_WARPS);

			SMemAllocator<SMEM_BYTES> smem_alloc;
			A.alloc_smem(smem_alloc);
			B.alloc_smem(smem_alloc);
			smem_alloc.finish();
			SMemAllocator<SMEM_BYTES> smem_alloc2;
			C.alloc_smem(smem_alloc2);
			smem_alloc2.finish();

			X17_UNROLL for (usize p = 0; p < GMEM_PRELOAD; ++p) {
				if (p < K_ITERS) {
					A.template async_load<THREADS_PER_BLOCK>(p, M_PER_BLOCK*block_m, K_STEP*p);
					B.template async_load<THREADS_PER_BLOCK>(p, K_STEP*p, N_PER_BLOCK*block_n);
				}
				async_load_commit();
			}

			Fragment_32x32<typename ALoader::Elem> rA[M_TILES][K_TILES];
			Fragment_32x32<typename BLoader::Elem> rBT[K_TILES][N_TILES];
			b32::Fragment_32x32<f32> acc[M_TILES][N_TILES];
			X17_UNROLL for (usize mi = 0; mi < M_TILES; ++mi) {
				X17_UNROLL for (usize ni = 0; ni < N_TILES; ++ni) {
					zero_(acc[mi][ni]);
				}
			}

			async_load_wait<GMEM_PRELOAD - 1>();
			sync_threads();

			X17_UNROLL for (usize ki = 0; ki < K_TILES; ++ki) {
				X17_UNROLL for (usize mi = 0; mi < M_TILES; ++mi) {
					A.load_fragment(0, warp_m * M_TILES + mi, ki, rA[mi][ki]);
				}
				X17_UNROLL for (usize ni = 0; ni < N_TILES; ++ni) {
					B.load_fragment_trans(0, ki, warp_n * N_TILES + ni, rBT[ki][ni]);
				}
			}

			usize output_row = block_m * M_PER_BLOCK + warp_m * M_PER_WARP;
			usize output_col = block_n * N_PER_BLOCK + warp_n * N_PER_WARP;
			for (usize k_step = 0; k_step < K_ITERS; ++k_step) {
				{ // Get more data from GMEM
					async_load_wait<GMEM_PRELOAD - 2>();
					sync_threads();

					usize p = k_step + GMEM_PRELOAD;
					if (p < K_ITERS) {
						A.template async_load<THREADS_PER_BLOCK>(p, M_PER_BLOCK*block_m, K_STEP*p);
						B.template async_load<THREADS_PER_BLOCK>(p, K_STEP*p, N_PER_BLOCK*block_n);
					} else if (k_step + 1 >= K_ITERS) {
						if constexpr (Writer::SMEM_BYTES > 0) {
							C.template async_load<THREADS_PER_BLOCK>(output_row, output_col);
						}
					}
					async_load_commit();
				}

				X17_UNROLL for (usize ki = 0; ki < K_TILES; ++ki) {
					X17_UNROLL for (usize mi = 0; mi < M_TILES; ++mi) {
						X17_UNROLL for (usize ni = 0; ni < N_TILES; ++ni) {
							mma_a_bt(rA[mi][ki], rBT[ki][ni], acc[mi][ni]);
						}
						A.load_fragment(k_step + 1, warp_m * M_TILES + mi, ki, rA[mi][ki]);
					}
					X17_UNROLL for (usize ni = 0; ni < N_TILES; ++ni) {
						B.load_fragment_trans(k_step + 1, ki, warp_n * N_TILES + ni, rBT[ki][ni]);
					}
				}
			}

			if constexpr (Writer::SMEM_BYTES > 0) {
				async_load_wait<0>();
				sync_threads();
			}
			C.write(output_row, output_col, acc);
		}
	};
}
