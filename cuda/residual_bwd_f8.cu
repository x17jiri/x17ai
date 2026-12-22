#include "utils.cuh"

namespace {
	template<usize N>
	union PackedE4m3 {
		f32 words[N / 4];
		b8::E4m3 values[N];

		X17_DEVICE f32 get(usize i) const {
			return __bfloat162float(b8::e4m3_to_bf16(values[i]));
		}
	};
}

// One thread handles four contiguous dY elements and their [c, b] pairs.
// The launcher checks for whole blocks. All tensors use the forward E4M3 format.
extern "C" __global__ void kernel(
	const b8::E4m3 *dy, const b8::E4m3 *backvec,
	b8::E4m3 *dx_skip, b8::E4m3 *dp
) {
	const usize i = blockIdx.x * blockDim.x + threadIdx.x;
	PackedE4m3<4> grad, skip;
	PackedE4m3<8> factors, pairs;
	load_gmem_Nx32b(reinterpret_cast<const f32 *>(dy) + i, grad.words);
	load_gmem_Nx32b(reinterpret_cast<const f32 *>(backvec) + 2*i, factors.words);

	X17_UNROLL for (usize j = 0; j < 4; ++j) {
		f32 d = grad.get(j);
		f32 c = factors.get(2*j);
		f32 b = factors.get(2*j + 1);
		// a = sigmoid_4(-g) = 4^(-softplus_4(g)).
		f32 a = math::fast::expb(-f32(math::fast::logb_4) * b);
		skip.values[j] = b8::f32_to_e4m3(d * a);
		pairs.values[2*j] = b8::f32_to_e4m3(d * c);
		pairs.values[2*j + 1] = b8::f32_to_e4m3(d * b);
	}

	store_gmem_Nx32b(reinterpret_cast<f32 *>(dx_skip) + i, skip.words);
	store_gmem_Nx32b(reinterpret_cast<f32 *>(dp) + 2*i, pairs.words);
}
