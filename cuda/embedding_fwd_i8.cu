// Invalid IDs must fail even in release builds.
#undef NDEBUG
#include <cassert>
#include "utils.cuh"

// One block per token and 2048-byte stripe. A null ID array selects precomputed rows.
extern "C" X17_KERNEL(128) void kernel(
	const u16 *ids, const uint4 *weights, uint4 *output, u32 vocab_size
) {
	const usize id = ids ? ids[blockIdx.x] : blockIdx.x;
	// Report once per invalid token. No stripe may read the offending row.
	if (id >= vocab_size) {
		if (blockIdx.y == 0 && threadIdx.x == 0) {
			assert(id < vocab_size);
		}
		return;
	}
	const usize col = blockIdx.y * blockDim.x + threadIdx.x;
	const size_t stride = gridDim.y * blockDim.x;
	union Stripe {
		uint4 packed;
		i8 codes[16];
		b8::E4m3 fp8[16];
	};
	Stripe src, dst;
	src.packed = weights[id * stride + col];
	X17_UNROLL for (usize i = 0; i < 16; ++i) {
		dst.fp8[i] = b8::f32_to_e4m3(f32(src.codes[i]) / b8::FIXED_I8_SCALE);
	}
	output[blockIdx.x * stride + col] = dst.packed;
}
