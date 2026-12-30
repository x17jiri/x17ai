#include "../../../cuda/attnres_fwd_i8.cuh"

extern "C" X17_KERNEL(attnres::BLOCK)
void kernel(
	const f32 *query, const b8::E4m3 *history, f32 *rrms, f32 *saved_m,
	usize depth, i8 *output, f32 eps
) {
	attnres::forward<{{model_dim}}>(query, history, rrms, saved_m, depth, eps, output);
}

extern "C" X17_KERNEL(attnres::BLOCK)
void replay(
	const f32 *query, const b8::E4m3 *history, const f32 *rrms, const f32 *saved_m,
	usize depth, i8 *output
) {
	attnres::replay<{{model_dim}}>(query, history, rrms, saved_m, depth, output);
}

#include "../../../cuda/attnres_bwd_f8.cuh"
#include "../../../cuda/lion.cuh"

extern "C" X17_KERNEL(attnres::BLOCK)
void backward(
	const f32 *queries, b8::E4m3 *history, f32 *rrms, const f32 *saved_m,
	usize tokens, usize count, usize i, bf16 *grad, f32 *partials
) {
	attnres::backward<{{model_dim}}>(queries, history, rrms, saved_m, tokens, count, i, grad, partials);
}

extern "C" X17_KERNEL(attnres::BLOCK)
void reduce_query(const f32 *partials, usize rows, f32 *dq) {
	attnres::reduce_query<{{model_dim}}>(partials, rows, dq);
}

// Earlier sources still read every later query for dK. Update once after the sweep.
extern "C" X17_KERNEL(attnres::BLOCK)
void update_queries(f32 *queries, const f32 *dq, bf16 *momentum, Lion lion) {
	static_assert({{model_dim}} % attnres::BLOCK == 0);
	const size_t i = size_t(blockIdx.x) * attnres::BLOCK + threadIdx.x;
	queries[i] = lion.update(queries[i], momentum[i], dq[i]);
}
