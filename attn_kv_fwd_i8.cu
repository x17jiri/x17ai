#include "block.config.hpp"
#include "utils2.cuh"
#include "cuda/utils_b8.cuh"
#include "cuda/gemm_b8.cuh"

#include <algorithm>
#include <filesystem>

using namespace config;

namespace Attn_kv_fwd {
	static constexpr usize KV_PROJ_OUTPUTS = KV_WIDTH;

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

	using Writer = b8::L2NormMatrixWriter<
		b8::I8Store,
		HEAD_DIM,
		HEAD_DIM,
		L2_NORM_EPS, K_I8_SCALE * math::constexpr_sqrt(f64(HEAD_DIM)),
		math::constexpr_inv_sqrt(f64(config::MODEL_DIM)) / b8::FIXED_I8_SCALE,
		ATTN_OUT_I8_SCALE * math::constexpr_sqrt(f64(HEAD_DIM)),
		InputLoader::M,
		WeightLoader::K,
		N_LEARNED_HEADS
	>;

	using Kernel = b8::Gemm<InputLoader, WeightLoader, Writer>;

	X17_KERNEL(Kernel::THREADS_PER_BLOCK)
	void kernel(
		b8::FixedI8 *w,
		b8::FixedI8 *inp, usize n_inputs,
		b8::FixedI8 *out,
		f32 *rrms
	) {
		auto a = InputLoader(inp, n_inputs);
		auto b = WeightLoader(w, KV_PROJ_OUTPUTS);
		auto o = Writer(out, KV_PROJ_OUTPUTS, rrms);
		Kernel().run(a, b, o);
	}
}

using namespace Attn_kv_fwd;

int main(int argc, char *argv[]) {
	HarnessCliOptions cli;
	if (!parse_harness_cli_args(argc, argv, false, cli)) {
		return 1;
	}

	if (!Kernel::has_full_output_tiles(seq_len, KV_PROJ_OUTPUTS)) {
		printf(
			"Expected KV output shape [%u, %u] to align with block shape [%u, %u]\n",
			seq_len,
			KV_PROJ_OUTPUTS,
			Kernel::M_PER_BLOCK,
			Kernel::N_PER_BLOCK
		);
		return 1;
	}

	std::vector<b8::FixedI8> h_weights = load_i8_tensor(
		torch_tensor_path("attn_kv_weights_i8.bin"),
		KV_PROJ_OUTPUTS,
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

	std::vector<b8::FixedI8> h_out(seq_len * KV_PROJ_OUTPUTS);
	std::vector<f32> h_rrms(seq_len * N_HEADS);

	b8::FixedI8 *d_weights = nullptr;
	b8::FixedI8 *d_inputs = nullptr;
	b8::FixedI8 *d_out = nullptr;
	f32 *d_rrms = nullptr;

	cudaMalloc(&d_weights, h_weights.size() * sizeof(b8::FixedI8));
	cudaMalloc(&d_inputs, h_inputs.size() * sizeof(b8::FixedI8));
	cudaMalloc(&d_out, h_out.size() * sizeof(b8::FixedI8));
	cudaMalloc(&d_rrms, h_rrms.size() * sizeof(f32));

	cudaMemcpy(d_weights, h_weights.data(), h_weights.size() * sizeof(b8::FixedI8), cudaMemcpyHostToDevice);
	cudaMemcpy(d_inputs, h_inputs.data(), h_inputs.size() * sizeof(b8::FixedI8), cudaMemcpyHostToDevice);

	cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Kernel::SMEM_BYTES);
	cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);

	dim3 grid = Kernel::output_grid(seq_len, KV_PROJ_OUTPUTS);

	int warmup = 50;
	for (int i = 0; i < warmup; ++i) {
		kernel<<<grid, Kernel::THREADS_PER_BLOCK, Kernel::SMEM_BYTES>>>(
			d_weights,
			d_inputs,
			seq_len,
			d_out,
			d_rrms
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
			d_out,
			d_rrms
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
	double tflops = 2.0 * KV_PROJ_OUTPUTS * MODEL_DIM * seq_len / (median_ms * 1e-3) / 1e12;
	printf("Kernel time over %d runs: median %.3f ms  min %.3f ms\n", num_runs, median_ms, min_ms);
	printf("TFLOPS: %.2f\n", tflops);

	cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(b8::FixedI8), cudaMemcpyDeviceToHost);
	cudaMemcpy(h_rrms.data(), d_rrms, h_rrms.size() * sizeof(f32), cudaMemcpyDeviceToHost);
	std::filesystem::create_directories("tmp/block_cuda");
	store_i8_tensor("tmp/block_cuda/kv_i8.bin", h_out, seq_len, KV_PROJ_OUTPUTS);
	store_f32_tensor("tmp/block_cuda/kv_rrms_f32.bin", h_rrms, seq_len, N_HEADS);

	printf("Used SMEM per kernel: %u\n", Kernel::SMEM_BYTES);

	cudaFree(d_weights);
	cudaFree(d_inputs);
	cudaFree(d_out);
	cudaFree(d_rrms);
	return 0;
}
