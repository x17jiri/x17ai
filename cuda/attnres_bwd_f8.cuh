#pragma once

#include "attnres_fwd_i8.cuh"

namespace attnres {
	// Same channel ownership as forward variant A. One CTA owns all reads and
	// writes for a token, including the change of scale when history becomes a gradient.
	template<usize D>
	struct Channels {
		static_assert(D % (BLOCK * 16) == 0);
		static constexpr usize N = D / BLOCK;
		f32 v[N];

		X17_DEVICE void load_query(const f32 *p) {
			X17_UNROLL for (usize i = 0; i < N; i += 4) {
				load_gmem_4x32b(p + 16*threadIdx.x + (i/16)*BLOCK*16 + i%16,
					v[i], v[i+1], v[i+2], v[i+3]);
			}
		}

		X17_DEVICE void load(const b8::E4m3 *p) {
			X17_UNROLL for (usize j = 0; j < N/16; ++j) {
				Codes codes;
				codes.packed = reinterpret_cast<const int4 *>(p)[threadIdx.x + j*BLOCK];
				X17_UNROLL for (usize i = 0; i < 16; ++i) {
					v[16*j+i] = b8::e4m3_to_f32(codes.fp8[i]);
				}
			}
		}

		struct alignas(16) Eight { bf16 x[8]; };

		X17_DEVICE void load(const bf16 *p) {
			X17_UNROLL for (usize i = 0; i < N; i += 8) {
				const usize offset = 16*threadIdx.x + (i/16)*BLOCK*16 + i%16;
				const Eight pack = *reinterpret_cast<const Eight *>(p + offset);
				X17_UNROLL for (usize j = 0; j < 8; ++j) v[i+j] = f32(pack.x[j]);
			}
		}

		X17_DEVICE void store_bf16(bf16 *p) const {
			X17_UNROLL for (usize i = 0; i < N; i += 8) {
				Eight pack;
				X17_UNROLL for (usize j = 0; j < 8; ++j) pack.x[j] = __float2bfloat16_rn(v[i+j]);
				const usize offset = 16*threadIdx.x + (i/16)*BLOCK*16 + i%16;
				*reinterpret_cast<Eight *>(p + offset) = pack;
			}
		}

		X17_DEVICE void store_gradient(b8::E4m3 *p, f32 *scale, const Channels &x) const {
			auto factors = b8::gradient_scale<D>(dot(*this));
			if (threadIdx.x == 0) *scale = factors.decode;
			// Rounding G to E4M3 can undo the RMSNorm projection.
			// Correct the rounding error along X twice. Each trial pack changes
			// which channels round up, so the second pass measures the remainder.
			Channels target;
			X17_UNROLL for (usize i = 0; i < N; ++i) target.v[i] = v[i] * factors.encode;
			Channels normalized = target;
			X17_UNROLL for (usize pass = 0; pass < 2; ++pass) {
				Channels error;
				X17_UNROLL for (usize i = 0; i < N; ++i) {
					auto code = b8::f32_to_e4m3(normalized.v[i]);
					error.v[i] = b8::e4m3_to_f32(code) - target.v[i];
				}
				normalized.add(-error.dot(x) * f32(RMS_FACTOR<D>), x);
			}
			X17_UNROLL for (usize j = 0; j < N/16; ++j) {
				Codes codes;
				X17_UNROLL for (usize i = 0; i < 16; ++i) {
					codes.fp8[i] = b8::f32_to_e4m3(normalized.v[16*j+i]);
				}
				reinterpret_cast<int4 *>(p)[threadIdx.x + j*BLOCK] = codes.packed;
			}
		}

		X17_DEVICE f32 dot(const Channels &other) const {
			f32 s[4] = {};
			X17_UNROLL for (usize i = 0; i < N; ++i) s[i%4] += v[i]*other.v[i];
			return sum_token<BLOCK>((s[0]+s[1]) + (s[2]+s[3]));
		}

		X17_DEVICE void add(f32 scale, const Channels &other) {
			X17_UNROLL for (usize i = 0; i < N; ++i) v[i] += scale*other.v[i];
		}
	};

	// Process receiver/source i in descending order. history[0..i] still
	// contains E4M3 values, history[i+1..count) contains projected gradients.
	template<usize D>
	X17_DEVICE void backward(
		const f32 *queries, b8::E4m3 *history, f32 *rrms, const f32 *saved_m,
		usize tokens, usize count, usize i, bf16 *grad, f32 *partials
	) {
		using Row = Channels<D>;
		Row dq = {};
		// Receiver zero has no query. Receiver i > 0 uses query row i - 1.
		Row q;
		if (i != 0) q.load_query(queries + size_t(i-1)*D);
		for (usize t = blockIdx.x; t < tokens; t += gridDim.x) {
			const size_t slot = size_t(i)*tokens + t;
			const f32 r = rrms[slot];
			const f32 key_scale = r * f32(OUTPUT_FACTOR<D>);
			// Only receivers with a query have a folded offset.
			const f32 m = i == 0 ? 0.0f : saved_m[slot - tokens];
			Row x = {};
			Row y;
			if (i == 0) {
				y.load(history + slot*D);
				x.add(key_scale, y);
			} else {
				for (usize h = 0; h <= i; ++h) {
					size_t row = size_t(h)*tokens + t;
					y.load(history + row*D);
					f32 w = math::fast::expb(q.dot(y)*rrms[row] - m);
					x.add(w, y);
				}
			}
			Row g;
			g.load(grad + size_t(t)*D);
			g.add(-g.dot(x) * f32(RMS_FACTOR<D>), x);

			// Sum the contributions of all visible normalized keys to dQ.
			if (i != 0) {
				for (usize h = 0; h <= i; ++h) {
					size_t row = size_t(h)*tokens + t;
					y.load(history + row*D);
					f32 inv_rms = rrms[row];
					f32 w = math::fast::expb(q.dot(y)*inv_rms - m);
					f32 ds = w * g.dot(y);
					dq.add(ds * inv_rms * f32(OUTPUT_FACTOR<D>), y);
				}
			}

			// The last row loaded above is Y_i. The embedding gets a direct
			// RMSNorm gradient plus the key and value gradients of later receivers.
			Row dy = {}, dk = {};
			if (i == 0) dy.add(key_scale, g);
			for (usize j = i == 0 ? 1 : i; j < count; ++j) {
				size_t row = size_t(j)*tokens + t;
				Row receiver_q, receiver_g;
				f32 receiver_scale = 1.0f;
				if (j == i) {
					receiver_q = q;
					receiver_g = g;
				} else {
					receiver_q.load_query(queries + size_t(j-1)*D);
					receiver_g.load(history + row*D);
					receiver_scale = rrms[row];
				}
				f32 w = receiver_scale * math::fast::expb(receiver_q.dot(y)*r - saved_m[row - tokens]);
				dy.add(w, receiver_g);
				dk.add(w * receiver_g.dot(y), receiver_q);
			}
			// Differentiate the source key RMSNorm once, after summing dK.
			dk.add(-dk.dot(y) * (key_scale * key_scale * f32(RMS_FACTOR<D>)), y);
			dy.add(key_scale, dk);
			// Keep G compact for earlier receivers. Each CTA owns complete
			// token rows, so BF16 dY can replace its input dX in place.
			g.store_gradient(history + slot*D, rrms + slot, x);
			dy.store_bf16(grad + size_t(t)*D);
		}
		if (i == 0) return;
		X17_UNROLL for (usize k = 0; k < Row::N; ++k) {
			partials[size_t(blockIdx.x)*D + 16*threadIdx.x + (k/16)*16*BLOCK + k%16] = dq.v[k];
		}
	}

	// Each warp reduces one feature in a fixed order, without atomics.
	template<usize D>
	X17_DEVICE void reduce_query(const f32 *partials, usize rows, f32 *dq) {
		usize col = blockIdx.x * (BLOCK / WARP_SIZE) + threadIdx.x / WARP_SIZE;
		usize lane = threadIdx.x % WARP_SIZE;
		f32 sum = 0;
		for (usize row = lane; row < rows; row += WARP_SIZE) sum += partials[row*D + col];
		sum = sum_token<WARP_SIZE>(sum);
		if (lane == 0) dq[col] = sum;
	}
}
