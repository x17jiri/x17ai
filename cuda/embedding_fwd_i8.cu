// Invalid IDs must fail even in release builds.
#undef NDEBUG
#include <cassert>
#include "utils_core.cuh"

// One block per token and 2048-byte stripe. Keep the INT8 codes unchanged.
extern "C" X17_KERNEL(128) void kernel(
	const u16 *ids, const uint4 *weights, uint4 *output, u32 vocab_size
) {
	const usize id = ids[blockIdx.x];
	// Report once per invalid token. No stripe may read the offending row.
	if (id >= vocab_size) {
		if (blockIdx.y == 0 && threadIdx.x == 0) {
			assert(id < vocab_size);
		}
		return;
	}
	const usize col = blockIdx.y * blockDim.x + threadIdx.x;
	const size_t stride = gridDim.y * blockDim.x;
	output[blockIdx.x * stride + col] = weights[id * stride + col];
}
