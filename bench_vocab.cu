// Standalone PyTorch benchmark bridge. Launch on the caller's CUDA stream.
#include "cuda/vocab_fwd_dx.cuh"

extern "C" int setup(int *regs, int *blocks) {
	using namespace vocab;
	cudaError_t e = cudaFuncSetAttribute(forward_dx, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
	if (e != cudaSuccess) return e;
	cudaFuncAttributes a;
	e = cudaFuncGetAttributes(&a, forward_dx);
	if (e != cudaSuccess) return e;
	*regs = a.numRegs;
	return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks, forward_dx, THREADS, SMEM_BYTES);
}

extern "C" int run(
	cudaStream_t stream, usize tokens, const i8 *x, i8 *weights, const u16 *targets,
	f32 *lse, f32 *loss, f32 *dx
) {
	using namespace vocab;
	if (!tokens || tokens % M) return cudaErrorInvalidValue;
	forward_dx<<<tokens/M, THREADS, SMEM_BYTES, stream>>>(x, weights, targets, lse, loss, dx);
	return cudaGetLastError();
}
