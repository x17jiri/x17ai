#pragma once

#include "utils.cuh"

struct Lion {
	f32 lr, beta1, beta2, decay;

	// FP32 masters for embeddings, sinks, head temperatures and AttnRes queries.
	X17_DEVICE f32 update(f32 weight, bf16 &momentum, f32 grad) const {
		const f32 prev = f32(momentum);
		const f32 u = beta1 * prev + (1.0f - beta1) * grad;
		momentum = bf16(beta2 * prev + (1.0f - beta2) * grad);
		return weight - lr * (f32(u > 0) - f32(u < 0) + decay * weight);
	}

	template<typename T>
	struct alignas(4 * sizeof(T)) Four {
		T v[4];
	};

	// Each thread owns four master weights split between INT8 codes and
	// signed fractions of one code step.
	X17_DEVICE void update4(
		i8 *weights, i16 *remainder, bf16 *momentum, usize index,
		u32 old_codes, const f32 (&grad)[4]
	) const {
		constexpr i32 unit = 1 << 16;
		constexpr i32 ticks = unit * b8::FIXED_I8_SCALE;
		constexpr i32 limit = 127 * unit;
		auto &rem = *reinterpret_cast<Four<i16> *>(remainder + index);
		auto &mom = *reinterpret_cast<Four<bf16> *>(momentum + index);
		Four<i16> r = rem;
		Four<bf16> m = mom;
		union { u32 word; i8 bytes[4]; } codes;
		codes.word = old_codes;
		X17_UNROLL for (usize j = 0; j < 4; ++j) {
			const f32 prev = __bfloat162float(m.v[j]);
			const f32 u = beta1 * prev + (1.0f - beta1) * grad[j];
			const f32 sign = f32(u > 0) - f32(u < 0);
			m.v[j] = __float2bfloat16_rn(beta2 * prev + (1.0f - beta2) * grad[j]);

			// Round the update once in master units. Include decoupled weight
			// decay before rounding so small steps accumulate in the remainder.
			const i32 master = i32(codes.bytes[j]) * unit + r.v[j];
			const f32 delta = lr * (sign * ticks + decay * f32(master));
			const i32 step = __float2int_rn(fminf(2*limit, fmaxf(-2*limit, delta)));
			const i32 next = min(limit, max(-limit, master - step));
			// A half step rounds toward the higher code, leaving -32768.
			const i32 code = (next + unit/2) >> 16;
			codes.bytes[j] = i8(code);
			r.v[j] = i16(next - code * unit);
		}
		rem = r;
		mom = m;
		*reinterpret_cast<u32 *>(weights + index) = codes.word;
	}
};
