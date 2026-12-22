#include "block.config.hpp"
#include "utils2.cuh"
#include "cuda/utils_b8.cuh"
#include "cuda/gemm_b8.cuh"

#include <algorithm>
#include <filesystem>

using namespace config;

namespace Ffn_f_fwd {
	static constexpr usize F_PROJ_OUTPUTS = 2 * F_WIDTH;

	using InputLoader =
		b8::MatrixLoader<
			b8::FixedI8,
			MODEL_DIM,
			64, 128
		>;

	using WeightLoader =
		b8::MatrixTransLoader<
			b8::MatrixLoader<
				b8::FixedI8,
				MODEL_DIM,
				128, 128
			>
		>;

	using Writer = b8::GeGluMatrixWriter<
		b8::E4m3Store,
		InputLoader::M,
		WeightLoader::K,
		math::constexpr_inv_sqrt(f64(MODEL_DIM)) / (b8::FIXED_I8_SCALE * b8::FIXED_I8_SCALE),
		1.0
	>;

	static_assert(InputLoader::GMEM_PRELOAD == 2);
	static_assert(WeightLoader::GMEM_PRELOAD == 2);
	static_assert(InputLoader::GMEM_PRELOAD == WeightLoader::GMEM_PRELOAD);

	using Kernel = b8::Gemm<InputLoader, WeightLoader, Writer>;

	X17_KERNEL(Kernel::THREADS_PER_BLOCK)
	void kernel(
		b8::FixedI8 *w,
		b8::FixedI8 *inp, usize n_inputs,
		b8::E4m3 *out, b8::E4m3 *backvec
	) {
		auto a = InputLoader(inp, n_inputs);
		auto b = WeightLoader(w, F_PROJ_OUTPUTS);
		auto o = Writer(out, backvec, F_WIDTH);
		Kernel().run(a, b, o);
	}
}

using namespace Ffn_f_fwd;

int main(int argc, char *argv[]) {
	HarnessCliOptions cli;
	if (!parse_harness_cli_args(argc, argv, false, cli)) {
		return 1;
	}

	if (!Kernel::has_full_output_tiles(seq_len, F_PROJ_OUTPUTS)) {
		printf(
			"Expected pregate output shape [%u, %u] to align with block shape [%u, %u]\n",
			seq_len,
			F_PROJ_OUTPUTS,
			Kernel::M_PER_BLOCK,
			Kernel::N_PER_BLOCK
		);
		return 1;
	}

	std::vector<b8::FixedI8> h_weights = load_i8_tensor(
		torch_tensor_path("ffn_f_weights_i8.bin"),
		F_PROJ_OUTPUTS,
		MODEL_DIM
	);
	std::vector<b8::FixedI8> h_inputs = load_i8_tensor(
		tensor_path(cli.input_dir, "x_i8.bin"),
		seq_len,
		MODEL_DIM
	);
	if (h_weights.empty() || h_inputs.empty()) {
		return 1;
	}

	std::vector<b8::E4m3> h_out(seq_len * F_WIDTH);

	b8::FixedI8 *d_weights = nullptr;
	b8::FixedI8 *d_inputs = nullptr;
	b8::E4m3 *d_out = nullptr;
	b8::E4m3 *d_backvec = nullptr;

	cudaMalloc(&d_weights, h_weights.size() * sizeof(b8::FixedI8));
	cudaMalloc(&d_inputs, h_inputs.size() * sizeof(b8::FixedI8));
	cudaMalloc(&d_backvec, seq_len * F_PROJ_OUTPUTS * sizeof(b8::E4m3));
	cudaMalloc(&d_out, h_out.size() * sizeof(b8::E4m3));

	cudaMemcpy(d_weights, h_weights.data(), h_weights.size() * sizeof(b8::FixedI8), cudaMemcpyHostToDevice);
	cudaMemcpy(d_inputs, h_inputs.data(), h_inputs.size() * sizeof(b8::FixedI8), cudaMemcpyHostToDevice);

	cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Kernel::SMEM_BYTES);
	cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);

	dim3 grid = Kernel::output_grid(seq_len, F_PROJ_OUTPUTS);

	int warmup = 50;
	for (int i = 0; i < warmup; ++i) {
		kernel<<<grid, Kernel::THREADS_PER_BLOCK, Kernel::SMEM_BYTES>>>(
			d_weights,
			d_inputs,
			seq_len,
			d_out, d_backvec
		);
	}

	cudaDeviceSynchronize();
	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess) {
		printf("CUDA error: %s\n", cudaGetErrorString(err));
		return 1;
	}

	int num_runs = 100;
	std::vector<cudaEvent_t> starts(num_runs), ends(num_runs);
	for (int i = 0; i < num_runs; ++i) {
		cudaEventCreate(&starts[i]);
		cudaEventCreate(&ends[i]);
	}
	for (int i = 0; i < num_runs; ++i) {
		cudaEventRecord(starts[i]);
		kernel<<<grid, Kernel::THREADS_PER_BLOCK, Kernel::SMEM_BYTES>>>(
			d_weights,
			d_inputs,
			seq_len,
			d_out, d_backvec
		);
		cudaEventRecord(ends[i]);
	}
	cudaDeviceSynchronize();

	err = cudaGetLastError();
	if (err != cudaSuccess) {
		printf("CUDA error: %s\n", cudaGetErrorString(err));
		return 1;
	}

	std::vector<float> times_ms(num_runs);
	for (int i = 0; i < num_runs; ++i) {
		cudaEventElapsedTime(&times_ms[i], starts[i], ends[i]);
		cudaEventDestroy(starts[i]);
		cudaEventDestroy(ends[i]);
	}
	std::sort(times_ms.begin(), times_ms.end());

	float median_ms = times_ms[num_runs / 2];
	float min_ms = times_ms[0];
	double tflops = 2.0 * F_PROJ_OUTPUTS * MODEL_DIM * seq_len / (median_ms * 1e-3) / 1e12;
	printf("Kernel time over %d runs: median %.3f ms  min %.3f ms\n", num_runs, median_ms, min_ms);
	printf("TFLOPS: %.2f\n", tflops);

	cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(b8::E4m3), cudaMemcpyDeviceToHost);
	std::filesystem::create_directories("tmp/block_cuda");
	store_f8_tensor("tmp/block_cuda/ffn_f_f8.bin", h_out, seq_len, F_WIDTH);
	std::vector<b8::E4m3> h_backvec(seq_len * F_PROJ_OUTPUTS);
	cudaMemcpy(h_backvec.data(), d_backvec, h_backvec.size() * sizeof(b8::E4m3), cudaMemcpyDeviceToHost);
	store_f8_tensor("tmp/block_cuda/ffn_f_backvec_f8.bin", h_backvec, seq_len, F_PROJ_OUTPUTS);

	printf("Used SMEM per kernel: %u\n", Kernel::SMEM_BYTES);

	cudaFree(d_weights);
	cudaFree(d_inputs);
	cudaFree(d_out);
	cudaFree(d_backvec);
	return 0;
}
