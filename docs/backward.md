# Backward kernel status

## Ungated projections

The [Rust runner](../src/main.rs) computes both FFN weight gradients and
the gradient of the FFN preactivations. Neither branch produces a complete
input gradient yet. Attention backward is pending.

The runner tests the branches independently with the same input `X`.
A seeded FP8 tensor `ffn_d_y_f8.safetensors` supplies the incoming
`dY [T, D]` in place of the future AttnRes gradient.

### Implemented and checked

`T` is the token count, `D = MODEL_DIM` and `H = F_WIDTH`. FP8 means
E4M3. The projection weights and `X` use INT8 at ×8. Weight gradients
are with respect to the decoded weights.

| Kernel | Incoming gradient | Data from forward | Stored outputs |
|---|---|---|---|
| [`ffn_d_y_weights`](../cuda/gemm_b32.cuh) | `dY` FP8 | GeGLU output `F` FP8 | `dW_y` FP32 `[D, H]` |
| [`ffn_d_f`](../cuda/geglu_bwd_f8.cuh) | `dY` FP8 | `W_y` INT8 and `ffn_f_backvec` FP8 | `ffn_d_f_pregate` FP8 `[T, 2H]` |
| [`ffn_d_f_weights`](../cuda/gemm_b32.cuh) | `ffn_d_f_pregate` FP8 | `X` INT8 | `dW_f` FP32 `[2H, D]` |

```text
dY ──┬── ffn_d_y_weights ── dW_y
     └── ffn_d_f ── dZ
                    ├── ffn_d_f_weights ── dW_f
                    └── input gradient ── dX (pending)
```

`dZ` denotes `ffn_d_f_pregate`. The [GEMM template](../templates/basic_gemm/common.cuh)
uses BF16 operands and FP32 accumulation for all three backward GEMMs.
`GeGluBackwardWriter` keeps `dF` in registers and multiplies each value by
the two cached factors `[u × GELU′(g), GELU(g)]` to produce `dZ`. The runner
keeps the cache and `dZ` in separate buffers for verification.
Both weight gradients use `b32::ScaledMatrixWriter` to undo the even/odd
split on both axes and apply the projection scale. See the
[backward equations](design.md#ffn-output-weight-gradient) for details.

## Remaining work for Full AttnRes

Accumulate all contributions to a layer's `dY` before running its
output projection backward. Recompute the branch input and activations
from the [saved history and statistics](design.md#training-with-history-and-cached-statistics).

| Stage | Status and dependencies |
|---|---|
| FFN input gradient | **On hold** pending the output precision decision. Compute `dZ @ (W_f_i8 / 8) / sqrt(D)` and pass the result to input RMSNorm backward. |
| Attention output projection | **Pending.** Use attention `dY` with the recomputed INT8 attention output `A` for `dW_y`, and with INT8 `W_y` for `dA`. The existing FP8 × INT8 weight GEMM supports the first operation. |
| Learned attention heads | **Pending.** Propagate `dA` to Q, K and V. Account for sinks, per-head temperature, SSMax, the strict causal mask and the 1.5 output scale. Decide how to differentiate the quantized probabilities. |
| Fixed positional heads | **Pending.** Route each gradient to the V at the copied position or accumulate it into sink V when history is missing. These heads bypass Q, K, softmax and the 1.5 scale. |
| Q and KV projections | **Pending.** Backpropagate through per-head K RMSNorm, preserve the V-only suffix of the packed KV rows, compute both weight gradients and sum the two input contributions. |
| Input RMSNorm and Full AttnRes | **Pending.** Differentiate the normalized mixture, accumulate key and value contributions into every earlier source, and reduce the query gradient over tokens. Process the FFN and its AttnRes before the preceding attention layer. |

The [runner](../src/main.rs) already saves Q and packed KV (Q/V ×8,
K ×16), plus two FP32 tensors for the learned
heads. `attn_l[head, token]` stores the online softmax log-sum and
`k_rrms[token, head]` stores the multiplier from the raw projection
accumulator to the normalized K code.

The older root-level `ffn_d_*.cu`, `attn_d_q.cuh` and `attn_d_kv.cuh`
are separate experiments outside this runner. Optimizer updates and
AttnRes backward are also pending. If a future optimizer updates weights
in the weight GEMM, compute the activation gradient with the old weights
before overwriting them.

## Verification

From the repository root, run `python new_block.py --create-inputs` to
generate fresh inputs and references when needed. Run `cargo run` to
regenerate the kernels and write outputs to `tmp/block_rust/`, then
`./check.sh` to compare them with the references.

- The [projection check](../verify_output_projections.py) compares both INT8
  outputs with PyTorch using the actual projection inputs from CUDA.
- The [GeGLU check](../verify_ffn_df.py) tests the factors and their application
  separately, then measures the combined error from both FP8 roundings.
- [Output weights](../verify_ffn_dw_y.py) and [input weights](../verify_ffn_dw_f.py)
  compare the full FP32 matrices with local PyTorch autograd using the
  same quantized operands as CUDA.
