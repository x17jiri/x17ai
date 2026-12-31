// Invalid IDs must fail even in release builds.
#undef NDEBUG
#include <cassert>
#include "lion.cuh"

X17_DEVICE bool valid_id(usize id, usize vocab_size) {
	// Report once per invalid token. No stripe may read the offending row.
	if (id >= vocab_size) {
		if (blockIdx.y == 0 && threadIdx.x == 0) {
			assert(id < vocab_size);
		}
		return false;
	}
	return true;
}

// One block per token and 2048-byte stripe of E4M3 codes.
extern "C" X17_KERNEL(128) void kernel(
	const u16 *ids, const uint4 *weights, uint4 *output, u32 vocab_size
) {
	const usize id = ids[blockIdx.x];
	if (!valid_id(id, vocab_size)) return;
	const usize col = blockIdx.y * blockDim.x + threadIdx.x;
	const size_t stride = gridDim.y * blockDim.x;
	output[blockIdx.x * stride + col] = weights[id * stride + col];
}

// The first occurrence owns the row. Every warp scans the same small ID
// vector and sums its channels in token order. No gradient table, atomic
// adds or host-side grouping on graph replay.
extern "C" X17_KERNEL(128) void backward_lion(
	const u16 *ids, usize vocab_size, const Lion::Four<bf16> *dy,
	Lion::Four<f32> *master, Lion::Four<bf16> *momentum, Lion::Four<b8::E4m3> *weights,
	Lion lion
) {
	constexpr usize N = 4;
	const usize id = ids[blockIdx.x];
	if (!valid_id(id, vocab_size)) return;
	const usize tokens = gridDim.x;
	const usize lane = threadIdx.x % WARP_SIZE;
	const usize col = blockIdx.y * N * blockDim.x + threadIdx.x;
	const size_t stride = gridDim.y * N * blockDim.x;
	f32 grad[N][4] = {};
	for (usize base = 0; base < tokens; base += WARP_SIZE) {
		const usize t = base + lane;
		const usize token = t < tokens ? ids[t] : ~0u;
		u32 mask = __ballot_sync(0xffffffffu, token == id);
		while (mask) {
			const usize pos = base + __ffs(mask) - 1;
			if (pos < blockIdx.x) return;
			mask &= mask - 1;
			X17_UNROLL for (usize j = 0; j < N; ++j) {
				const auto g = dy[pos * stride + col + j * blockDim.x];
				X17_UNROLL for (usize k = 0; k < 4; ++k) grad[j][k] += f32(g.v[k]);
			}
		}
	}
	// Sparse Lion skips momentum and weight decay for absent rows. A present
	// row with a zero summed gradient still gets exactly one optimizer step.
	X17_UNROLL for (usize j = 0; j < N; ++j) {
		const size_t index = id * stride + col + j * blockDim.x;
		auto w = master[index];
		auto m = momentum[index];
		Lion::Four<b8::E4m3> codes;
		X17_UNROLL for (usize k = 0; k < 4; ++k) {
			w.v[k] = lion.update(w.v[k], m.v[k], grad[j][k]);
			codes.v[k] = b8::f32_to_e4m3(w.v[k]);
		}
		master[index] = w;
		momentum[index] = m;
		weights[index] = codes;
	}
}
