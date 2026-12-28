// Standalone single-query Full AttnRes benchmark. See run.md.
#include "block.config.hpp"
#include "cuda/attnres_fwd_i8.cuh"
#include <curand_kernel.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
	constexpr usize D = config::MODEL_DIM, N = config::seq_len;
	constexpr f64 EPS = config::L2_NORM_EPS;
	constexpr usize depths[] = {1, 4, 7, 16, 31, 32, 64};
	constexpr usize MAX_H = depths[std::size(depths)-1];
	constexpr int ROUNDS = 21;
	constexpr usize BLOCK = attnres::BLOCK;

	void check(cudaError_t result) {
		if (result != cudaSuccess) {
			fprintf(stderr, "%s\n", cudaGetErrorString(result));
			std::exit(1);
		}
	}

	template<typename T>
	T *allocate(size_t count) {
		T *p;
		check(cudaMalloc(&p, sizeof(T)*count));
		return p;
	}

	// Generate once, outside timing. One warp per history row.
	__global__ void init(b8::E4m3 *history, f32 *rrms) {
		usize tid = blockIdx.x * blockDim.x + threadIdx.x;
		usize row = tid / WARP_SIZE;
		if (row >= MAX_H*N) return;
		curandStatePhilox4_32_10_t rng;
		curand_init(42, tid, 0, &rng);
		f32 sq = 0;
		for (usize col = tid % WARP_SIZE; col < D/4; col += WARP_SIZE) {
			float4 v = curand_normal4(&rng);
			uchar4 bytes = make_uchar4(b8::f32_to_e4m3(v.x), b8::f32_to_e4m3(v.y),
				b8::f32_to_e4m3(v.z), b8::f32_to_e4m3(v.w));
			reinterpret_cast<uchar4 *>(history)[size_t(row)*D/4 + col] = bytes;
			for (u8 c : {bytes.x, bytes.y, bytes.z, bytes.w}) {
				f32 x = b8::e4m3_to_f32(c);
				sq += x*x;
			}
		}
		f32 norm = attnres::sum_token<32>(f32(sq));
		if (tid % WARP_SIZE == 0) rrms[row] = rsqrtf(norm / f32(D*math::fast::logb_e*math::fast::logb_e) + f32(EPS));
	}

	// FP64 reference with natural logits and a global score maximum.
	void verify(const std::vector<b8::E4m3> &rows, usize h, const f32 *q, const i8 *output, const f32 *saved_m) {
		constexpr double SCALE = b8::FIXED_I8_SCALE;
		auto decode = [](u8 c) {
			if ((c & 127) == 0) return 0.0;
			return std::ldexp((c & 128 ? -1.0 : 1.0) * (8 + (c & 7)), ((c >> 3) & 15) - 10);
		};
		std::vector<double> scores(h), y(D);
		for (usize l = 0; l < h; ++l) {
			double dot = 0, sq = 0;
			for (usize i = 0; i < D; ++i) {
				double v = decode(rows[l*D+i]);
				dot += v * q[i];
				sq += v*v;
			}
			scores[l] = dot / sqrt(sq/D + EPS*math::fast::logb_e*math::fast::logb_e);
		}
		double m = *std::max_element(scores.begin(), scores.end());
		for (double &s : scores) s = exp(s - m);
		double sq = 0;
		for (usize i = 0; i < D; ++i) {
			for (usize l = 0; l < h; ++l) y[i] += scores[l] * decode(rows[l*D+i]);
			sq += y[i]*y[i];
		}
		double scale = 1.0 / sqrt(sq/D + (h == 1 ? EPS*math::fast::logb_e*math::fast::logb_e : EPS));
		if (h > 1) {
			double offset = (m - log(scale)) * math::fast::logb_e;
			f32 saved;
			check(cudaMemcpy(&saved, saved_m, sizeof(saved), cudaMemcpyDeviceToHost));
			if (!(std::abs(saved - offset) < 1e-5)) {
				fprintf(stderr, "H=%u expected offset %.9g got %.9g\n", h, offset, saved);
				std::exit(1);
			}
		}
		std::vector<i8> actual(D);
		check(cudaMemcpy(actual.data(), output, D, cudaMemcpyDeviceToHost));
		for (usize i = 0; i < D; ++i) {
			double code = std::clamp(SCALE*scale*y[i], -127., 127.);
			if (std::abs(code - actual[i]) > 0.501) {
				fprintf(stderr, "H=%u col=%u expected %.7f got %d\n", h, i, code, int(actual[i]));
				std::exit(1);
			}
		}
	}

	template<usize THREADS, bool REPLAY = false>
	__global__ void trial_kernel(
		const f32 *query, const b8::E4m3 *history, f32 *rrms, f32 *saved_m,
		usize tokens, usize depth, f32 eps, i8 *output
	) {
		if constexpr (REPLAY) {
			attnres::replay<D>(query, history, rrms, saved_m, depth, output);
		} else if constexpr (THREADS == BLOCK) {
			attnres::forward<D>(query, history, rrms, saved_m, depth, eps, output);
		} else {
			attnres::forward_impl<D, THREADS>(query, history, rrms, saved_m, tokens, depth, eps, output);
		}
	}

	struct Trial {
		const char *name;
		usize threads;
		const void *kernel;
		i8 *output;
		f32 *rrms;
		f32 *saved_m;
		f32 times[ROUNDS];
	};
}

int main() {
	cudaDeviceProp prop;
	check(cudaGetDeviceProperties(&prop, 0));
	printf("%s, N=%u D=%u, median of %d rounds\n", prop.name, N, D, ROUNDS);
	Trial trials[] = {
		{"A", BLOCK, (const void *)trial_kernel<BLOCK>},
		{"D", 32, (const void *)trial_kernel<32>},
		{"Replay", BLOCK, (const void *)trial_kernel<BLOCK,true>},
	};
	auto &[block, warp, replay] = trials;
	for (auto &t : trials) {
		t.rrms = &t == &replay ? block.rrms : allocate<f32>(MAX_H*N);
		t.saved_m = &t == &replay ? block.saved_m : allocate<f32>((MAX_H-1)*N);
		t.output = allocate<i8>(N*D);
		cudaFuncAttributes attr;
		check(cudaFuncGetAttributes(&attr, t.kernel));
		int blocks;
		check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, t.kernel, BLOCK, 0));
		printf("%s %3u threads/token, FP32 query, %d regs, %zu local bytes, %d active warps/SM max\n",
			t.name, t.threads, attr.numRegs, attr.localSizeBytes, blocks*4);
	}
	auto history = allocate<b8::E4m3>(size_t(MAX_H)*N*D);
	init<<<(MAX_H*N+3)/4, BLOCK>>>(history, block.rrms);
	check(cudaGetLastError());
	// Replay must see A's embedding multiplier even if D runs between the two.
	check(cudaMemcpy(warp.rrms, block.rrms, MAX_H*N*sizeof(f32), cudaMemcpyDeviceToDevice));

	std::mt19937 gen(123);
	std::normal_distribution<f32> dist(0, 1/sqrtf(D));
	std::vector<f32> q(D);
	auto dq = allocate<f32>(D);
	auto run = [&](Trial &t, usize h) {
		usize tokens = N;
		f32 eps = EPS;
		auto query = h == 1 ? nullptr : dq;
		auto offsets = h == 1 ? nullptr : t.saved_m;
		void *args[] = {&query, &history, &t.rrms, &offsets, &tokens, &h, &eps, &t.output};
		check(cudaLaunchKernel(t.kernel, (N*t.threads+BLOCK-1)/BLOCK, BLOCK, args));
	};

	// Check the uniform initialization and a nonzero query before timing.
	for (bool zero : {true, false}) {
		for (auto &v : q) v = zero ? 0.0f : dist(gen);
		check(cudaMemcpy(dq, q.data(), D*sizeof(f32), cudaMemcpyHostToDevice));
		for (usize h : depths) {
			if (zero && h != 7) continue;
			// Each trial must produce the newest RRMS without a valid cache entry.
			std::vector<f32> expected(N), actual(N);
			check(cudaMemcpy(expected.data(), block.rrms + (h-1)*N, N*sizeof(f32), cudaMemcpyDeviceToHost));
			for (auto &t : trials) {
				auto last = t.rrms + (h-1)*N;
				if (&t != &replay) {
					check(cudaMemset(last, 0xff, N*sizeof(f32)));
					if (h > 1) check(cudaMemset(t.saved_m + (h-2)*N, 0xff, N*sizeof(f32)));
				}
				run(t,h);
				check(cudaMemcpy(actual.data(), last, N*sizeof(f32), cudaMemcpyDeviceToHost));
				for (usize i = 0; i < N; ++i) {
					if (!(std::abs(actual[i] - expected[i]) <= 1e-6f * expected[i])) {
						fprintf(stderr, "%s H=%u token=%u RRMS expected %g got %g\n",
							t.name, h, i, expected[i], actual[i]);
						return 1;
					}
				}
			}
			for (usize token : {0u, 1u, 2u, 3u, N/2, N-1}) {
				if (token >= N) continue;
				std::vector<b8::E4m3> rows(size_t(h)*D);
				check(cudaMemcpy2D(rows.data(), D, history + token*D, N*D, D, h, cudaMemcpyDeviceToHost));
				for (auto &t : trials) {
					auto offset = h == 1 ? nullptr : t.saved_m + (h-2)*N + token;
					verify(rows, h, q.data(), t.output + token*D, offset);
				}
			}
		}
	}
	printf("FP64 sample checks passed. Times in ms.\n");
	cudaEvent_t start,stop;
	check(cudaEventCreate(&start));
	check(cudaEventCreate(&stop));
	printf(" H        A        D   Replay    mismatches A/D  A/Replay\n");
	std::vector<i8> a(N*D), d(N*D), r(N*D);
	for (usize h : depths) {
		for (int i = 0; i < 3; ++i) for (auto &t : trials) run(t,h);
		int order[] = {0,1,2};
		for (int i = 0; i < ROUNDS; ++i) {
			std::shuffle(std::begin(order), std::end(order), gen);
			for (int j : order) {
				auto &t = trials[j];
				check(cudaEventRecord(start));
				run(t,h);
				check(cudaEventRecord(stop));
				check(cudaEventSynchronize(stop));
				check(cudaEventElapsedTime(&t.times[i],start,stop));
			}
		}
		printf("%2u", h);
		for (auto &t : trials) {
			std::sort(std::begin(t.times),std::end(t.times));
			printf(" %8.4f", t.times[ROUNDS/2]);
		}
		check(cudaMemcpy(a.data(), block.output, N*D, cudaMemcpyDeviceToHost));
		check(cudaMemcpy(d.data(), warp.output, N*D, cudaMemcpyDeviceToHost));
		check(cudaMemcpy(r.data(), replay.output, N*D, cudaMemcpyDeviceToHost));
		usize ad = 0, ar = 0;
		for (usize i = 0; i < N*D; ++i) {
			// Different reduction orders can cross a rounding midpoint.
			if (std::abs(a[i]-d[i]) > 1 || std::abs(a[i]-r[i]) > 1) {
				fprintf(stderr, "H=%u output %u differs by more than one code\n", h, i);
				return 1;
			}
			ar += a[i] != r[i];
			ad += a[i] != d[i];
		}
		if (h == 1 && ar != 0) {
			fprintf(stderr, "Depth-one replay changed %u codes\n", ar);
			return 1;
		}
		printf("  %14u  %8u\n", ad, ar);
		fflush(stdout);
	}
	check(cudaEventDestroy(start));
	check(cudaEventDestroy(stop));
	for (auto &t : trials) {
		check(cudaFree(t.output));
		if (&t != &replay) {
			check(cudaFree(t.saved_m));
			check(cudaFree(t.rrms));
		}
	}
	check(cudaFree(history));
	check(cudaFree(dq));
}
