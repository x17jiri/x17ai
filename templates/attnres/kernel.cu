#include "../../../cuda/attnres_fwd_i8.cuh"

extern "C" X17_KERNEL(attnres::BLOCK)
void kernel(
	const f32 *query, const i8 *history, f32 *rrms, f32 *saved_m,
	usize depth, i8 *output, f32 eps
) {
	attnres::forward<{{model_dim}}>(query, history, rrms, saved_m, depth, eps, output);
}

extern "C" X17_KERNEL(attnres::BLOCK)
void replay(
	const f32 *query, const i8 *history, const f32 *rrms, const f32 *saved_m,
	usize depth, i8 *output
) {
	attnres::replay<{{model_dim}}>(query, history, rrms, saved_m, depth, output);
}
