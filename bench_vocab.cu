// Standalone PyTorch benchmark bridge. Launch on the caller's CUDA stream.
#include "cuda/vocab_fwd_dx.cuh"
#include "cuda/vocab_dw.cuh"

extern "C" int vocab_size() { return vocab::V; }

template<typename Kernel>
int configure(Kernel kernel, int *regs, int *blocks) {
	using namespace vocab;
	cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
	if (e != cudaSuccess) return e;
	cudaFuncAttributes a;
	e = cudaFuncGetAttributes(&a, kernel);
	if (e != cudaSuccess) return e;
	*regs = a.numRegs;
	return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks, kernel, THREADS, SMEM_BYTES);
}

extern "C" int setup(int *regs, int *blocks) {
	return configure(vocab::forward_dx, regs, blocks);
}

extern "C" int setup_dw(int *regs, int *blocks) {
	return configure(vocab::backward_dw, regs, blocks);
}

extern "C" int run_bf16(
	cudaStream_t stream, usize tokens, const i8 *x, i8 *weights, const u16 *targets,
	f32 *lse, f32 *loss, bf16 *dx
) {
	using namespace vocab;
	if (!tokens || tokens % M) return cudaErrorInvalidValue;
	forward_dx<<<tokens/M, THREADS, SMEM_BYTES, stream>>>(x, weights, targets, lse, loss, dx);
	return cudaGetLastError();
}

extern "C" int run_dw(
	cudaStream_t stream, usize tokens, i8 *x, const i8 *weights, const u16 *targets,
	const f32 *lse, f32 *dw
) {
	using namespace vocab;
	if (!tokens || tokens % N) return cudaErrorInvalidValue;
	backward_dw<<<V/M, THREADS, SMEM_BYTES, stream>>>(tokens, x, weights, targets, lse, dw);
	return cudaGetLastError();
}

extern "C" int setup_lion(int *regs, int *blocks) {
	return configure(vocab::backward_lion, regs, blocks);
}

extern "C" int run_lion(
	cudaStream_t stream, usize tokens, i8 *x, i8 *weights, const u16 *targets,
	const f32 *lse, i16 *remainder, bf16 *momentum, f32 lr, f32 beta1, f32 beta2, f32 decay
) {
	using namespace vocab;
	if (!tokens || tokens % N || !(lr >= 0 && beta1 >= 0 && beta1 < 1 &&
		beta2 >= 0 && beta2 < 1 && decay >= 0)) return cudaErrorInvalidValue;
	backward_lion<<<V/M, THREADS, SMEM_BYTES, stream>>>(
		tokens, x, weights, targets, lse, remainder, momentum, Lion{lr, beta1, beta2, decay}
	);
	return cudaGetLastError();
}
