// Fixed launch dimensions used by src/device/cuda/vocab.rs.
#include "vocab_fwd_dx.cuh"
#include "vocab_dw.cuh"

static_assert(vocab::D == 2048 && vocab::V == 16384);
static_assert(vocab::M == 8 && vocab::N == 16);
static_assert(vocab::THREADS == 128 && vocab::SMEM_BYTES == 66 * 1024);
static_assert(sizeof(Lion) == 4 * sizeof(f32));
