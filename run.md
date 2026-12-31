# Prepare training data

Run `python3 prepare_data.py` with Python 3.11+, NumPy, PyArrow, requests
and Hugging Face tokenizers. The script downloads about 330 MB and writes
the finished dataset to a new `data/` directory. Use `--output` to choose
a different destination or `--source-dir` to keep the downloads for reuse.
It checks the input files against fixed SHA-256 digests.

The source is Hugging Face's [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
`sample-10BT`, first 110 row groups of the first Parquet shard. See the
dataset card for ODC-By 1.0 attribution and Common Crawl terms.
The [16,384-entry dictionary](tokenizer.json) was trained on the training
split. Preparation uses this exact dictionary and saves a copy alongside
the token streams.

| File | Documents | Tokens | Bytes |
|---|---:|---:|---:|
| `data/train/0000.bin` | 91,775 | 106,695,052 | 213,390,104 |
| `data/validation/0000.bin` | 939 | 1,066,474 | 2,132,948 |

Each file is a headerless stream of little-endian `u16` IDs. Every document
ends with ID 0 (`<|endoftext|>`), included in the counts. The script filters
duplicate URLs and text after whitespace normalization, then selects the
same documents used in the original split. It checks that all documents
round-trip. `data/manifest.json` records sources, counts and checksums.

For next-token training read 16,385 consecutive IDs within one split.
Use the first 16,384 as inputs and the last 16,384 as targets, then
advance by 16,384 IDs. The stack launcher processes the first such sequence.

## Tokenizer

The model and the binary streams must use the same token IDs. Keep 32K
data and models in separate directories when switching to this dictionary.
Generate new data and initialize new token tables before running the stack.

Each digit and each character in `()[]{}` occupies its own token, even
next to whitespace or punctuation. ID 0 ends a document. IDs 1–256
represent bytes. The remaining model IDs represent learned merges.

The tokenizer hides a learned piece if at least
99.9% of its occurrences during BPE construction become part of a larger
token. BPE can still use the piece to construct larger tokens. When the
piece survives on its own, the encoder recursively emits its parts.
The next learned merges fill the freed slots until the model has 16,384 IDs.

In `data/vocabulary.csv`, the left and right IDs refer to the `bpe_id` column.
Only pieces with a `model_id` have an embedding. The `created` and
`absorbed` counts describe the training merge process, while `train_count`
and `validation_count` count IDs in the output files. The saved tokenizer
includes the internal BPE and the hidden IDs. Load both together with

```python
from train_tokenizer import PrunedBPE

tokenizer = PrunedBPE.load("tokenizer.json")
ids = tokenizer.encode("f(g(x))")
assert tokenizer.decode(ids) == "f(g(x))"
```

To retrain the tokenizer, run
`python train_tokenizer.py --absorb-percent 99.9 --output tmp/experiment`.
This fits a new dictionary on `data/train/` and encodes both splits into
a fresh directory. It leaves the active dictionary and data untouched.

# Initialize the transformer stack

Run `python init_model.py` from the repository root to create `model/`.
The default 48-byte seed lives in [model.init.json](model.init.json) as
Base64. The initializer copies it to `model/config.json`. To reproduce
the same weights in a fresh directory, run
`python init_model.py --output tmp/reproduction`. Existing directories
are left untouched. Generated weights are excluded from Git.

The script uses `rustc` to compile the [CPU sampler](src/model_rng.rs)
in a temporary directory. Each FP32 draw uses one full block from the
[Rust RNG](src/rng.rs), with the sum of 16 Box–Muller samples divided by
four. A tensor's stream number is XORed into the last eight seed bytes
in little-endian order. Layer tensors start at stream 0, the embedding
at 1, the vocabulary projection at 2 and attention gates at 3. Each group
advances by four per tensor. Keep the order in `pair_samples` stable so
the seed also reproduces missing optimizer state.

Pass `--seed` with a different 48-byte Base64 string to override the file.
For example, generate a fresh seed with
`python -c 'import base64, secrets; print(base64.b64encode(secrets.token_bytes(48)).decode())'`.
Integer seeds select the legacy PyTorch initializer and its rounding rules.
Use `python init_model.py --seed 42 --output tmp/model_42` to recreate the
weights used for the original overfitting measurements.

Attention and FFN count as separate AttnRes layers. Each directory holds
one pair, so the default 56-layer stack uses `layer_0` through `layer_27`.
Use `--layers` to choose another positive even layer count. The launcher
reads the depth from the model and accepts existing 64-layer stacks.
`model/config.json` records the dimensions, counts, scales and seed.
Each file contains one tensor named after the file stem. The default
layout follows the dimensions in `block.config.json`.

The stack reads `ATTENTION_WINDOWS` from `model/config.json`. Its default
is `[128, 256, 512, 1024, 2048, 4096, 8192, 0]`, including for older models
without this field. The [cycle](docs/design.md#sliding-windows) starts at
`layer_0/attn` and repeats at `layer_8/attn`. Use a nonempty list of multiples
of 16. Zero means all previous tokens, so `[0]` restores full causal attention
throughout the stack. Changes take effect on the next launch with the same
weights. The standalone benchmark still uses `WINDOW_SIZE = 0`.

`model/embedding.safetensors` holds the independent input embedding table
of shape `[VOCAB_SIZE, MODEL_DIM]` (16,384 × 2,048, 32 MiB in FP8 E4M3).
The input embedding and output projection have independent standard normal
initializations.
Under `model/vocab/`, the files `weights.safetensors` (INT8 ×8),
`remainder.safetensors` (INT16) and `momentum.safetensors` (zero BF16)
each have shape `[16384, 2048]`. The last two are loaded for Lion only.

The embedding optimizer uses `model/embedding/lion/master.safetensors`
(FP32) and `momentum.safetensors` (BF16). New models include both files.
For an existing E4M3 table, run `python init_model.py --add-embedding-lion`.
This preserves existing state and recovers the original FP32 values if
the seed reproduces the table. Otherwise it decodes the current E4M3
weights into the master. New momentum starts at zero.

Run `python init_model.py --convert-embedding` once for a model with an
INT8 ×8 input table. It converts `embedding.safetensors` in place using
the old lookup kernel's rounding rule, preserving the bytes in history.
Fresh models round the original floating-point samples directly to E4M3.

`model/attnres/attnres_q.safetensors` holds all queries in one zero-initialized
FP32 tensor of shape `[56, 2048]`. The first attention layer just normalizes
the embedding. For `layer_N`, row `2*N - 1` feeds attention when `N > 0`
and row `2*N` feeds the FFN. Row 55 feeds the vocabulary projection.
Lion keeps a matching BF16 table in `model/attnres/lion/q_momentum.safetensors`.
Run `python init_model.py --add-attnres-lion` once for an existing model
with a vocabulary head and compact queries. It preserves existing momentum.
Run `python init_model.py --compact-queries` to drop the unused first
row of a legacy query table. This preserves the order of the remaining rows.
To extend an older stack with an embedding table, run
`python3 init_model.py --add-vocab`. This also handles legacy query tables,
appends one zero query and creates `model/vocab/`. A stack without that
directory still runs through the last FFN.

Run `python init_model.py --add-gates` on an existing stack to add missing
`attn/gate.safetensors` files. It preserves existing weights. New stacks
include these weights automatically.

| File under `layer_N/` | Shape | Storage |
|---|---|---|
| `attn/q.safetensors` | [1920, 2048] | INT8 ×8 |
| `attn/gate.safetensors` | [64, 2048] | INT8 ×8 |
| `attn/kv.safetensors` | [3968, 2048] | INT8 ×8 |
| `attn/y.safetensors` | [2048, 2048] | INT8 ×8 |
| `attn/sinks_k.safetensors` | [60, 32] | INT8 ×16, normalized per head |
| `attn/sinks_v.safetensors` | [64, 32] | INT8 ×8 learned, ×16 positional, normalized per head |
| `attn/temperature.safetensors` | [64, 1] | FP32, 1.0 for learned heads and 0.0 for positional heads |
| `ffn/f.safetensors` | [4096, 2048] | INT8 ×8 |
| `ffn/y.safetensors` | [2048, 2048] | INT8 ×8 |

Attention assumes both sink tables were normalized before quantization.
Positional V and its fallback sinks use `ATTN_OUT_I8_SCALE` (16) because
attention applies the current token's gate directly to their codes. For older models with ×8
positional sinks, regenerate those rows from the normalized floating-point
values and record the new scale in `model/config.json`. Regenerate the
standalone fixtures with `python new_block.py --create-inputs` as well.
KV uses 60 learned K/V pairs followed by four V-only heads. FFN input
weights interleave gate and linear rows. The stack weights are independent
of the single-pair fixtures used by `cargo run` below.

# Run the stack

Run `cargo run -- --model model data/train/0000.bin` to process the first
16,385 token IDs in a corpus file. The launcher checks all IDs against
`VOCAB_SIZE`. The graph uploads 32 KiB each of input IDs and shifted
target IDs and copies the selected E4M3 embedding rows into history
slot 0. If an invalid ID reaches the GPU
during replay, a device assertion fails the launch at synchronization.
Restart the process after a device assertion. Use
`cargo test --bin x17ai benchmark_embedding -- --ignored --nocapture`
to time the lookup alone and verify every output row against the table.

The [vocabulary head](src/vocab.rs) consumes the final AttnRes mixture of
all 57 history entries. The graph keeps FP32 log-sum-exp and BF16 dX
on the GPU and downloads 64 KiB of FP32 cross-entropy values.
The launcher prints their mean in nats and writes
`tmp/block_rust/vocab_loss_f32.safetensors`.

Append `--lion` to update the active input embeddings, vocabulary matrix, all AttnRes queries,
both projections of every FFN, and the Q, gate, KV and output projections,
sinks and learned temperatures of every attention layer. Each launch applies
one step per sequence with base learning rate 0.0001, β₁ 0.9, β₂ 0.99 and
decay 0.1. Temperatures use one tenth of the base learning rate (0.00001).
Loss is measured before the update.
The updated weights and optimizer state live in GPU memory and
are discarded when the process exits.

Use `--overfit STEPS VALIDATION.bin [TOKENS]` to repeat one training sequence
with those same Lion settings. For example, run

```sh
cargo run -- --model model data/train/0000.bin --overfit 64 data/validation/0000.bin
```

The default is 16,384 predictions. For a shorter test, append a positive
multiple of 64 up to 16,384. Each split uses its first `TOKENS + 1` IDs.
The [experiment](docs/overfit/README.md) records training metrics after each
update and evaluates the other sequence at initialization, every 16 updates
and at the end. Validation uses a separate graph without any optimizer steps.
The CSV in `tmp/block_rust/overfit_<tokens>_<steps>.csv` reports mean loss in
nats and the fraction of targets with the highest logit, including ties.
The final training measurement also uses the evaluation graph.

New models include optimizer state for all pairs. In each pair,
`layer_N/ffn/lion/` holds `f_remainder.safetensors`,
`f_momentum.safetensors` and the corresponding `y_*` files.
`layer_N/attn/lion/` holds the same pairs for `q`, `gate`, `kv` and `y`.
It also holds `sinks_master.safetensors` in FP32 and
`sinks_momentum.safetensors` in BF16, with learned K rows followed by all V rows.
The FP32 temperatures serve as their own masters. Each layer stores
`temperature_momentum.safetensors` in the same `attn/lion/` directory
as a BF16 tensor of shape `[64, 1]`.

For the vocabulary and all six projections per pair, the Rust-seeded
initializer draws each master weight once. It rounds the weight
to a multiple of 2⁻¹⁹ and splits it using the same half-step rule as
[Lion](cuda/lion.cuh). The INT8 code and INT16 remainder reconstruct
`(65536 * code + remainder) / 524288`. An exact half step uses the higher
code and remainder −32768. All BF16 momentum buffers start at zero.

For older models, run `python init_model.py --add-attn-lion` to add missing
state even if the output projection already has its two files. Use
`python init_model.py --add-ffn-lion` for missing FFN state.
Use `--output PATH` for a non-default model directory. Each command keeps
the current INT8 files and recovers the signed remainder if the weights
match the original seed. For a changed matrix it initializes the master
from the current codes with zero remainder. Sink masters use the original
unnormalized vectors for matching rows and decoded codes for changed rows.
New momentum starts at zero. Existing complete optimizer pairs are preserved.

The default 56-layer stack with 16,384 tokens uses about 6,782 MiB of
[resident tensors](docs/backward.md#resident-training-buffers) with Lion.
Run GPU tests one at a time.

The graph runs [AttnRes backward](docs/backward.md#full-attnres-backward)
through all 56 queries. In each pair it reruns the original AttnRes forward
kernel to recover the FFN input exactly, then replays the input projection
and GeGLU. It runs the four FFN backward GEMMs with Lion fused into the two weight
gradients. The graph reuses one 64 MiB BF16 buffer for vocabulary dX,
FFN dY, FFN dX, attention dY and the Q + gate + KV input gradient. The E4M3 FFN activation shares the
attention dA buffer. GeGLU replay saves BF16 factors in a 128 MiB buffer. Backward
overwrites them with BF16 dZ, and the graph later uses the same allocation
for 124 MiB of dKV.
The [attention backward graph](docs/graphs/attn_backward.png) computes BF16
dA using the old weights. In parallel, once the vocabulary update releases
X, AttnRes repeats its forward summation to recover the exact INT8 attention
input. The graph recomputes Q, gate logits and KV from X even for the last
layer. Attention replay waits for these three projections and dA.
Replay regenerates the gated INT8 output A, replaces dA with BF16 G
in place and writes BF16 dz into the 64-column suffix of dQG. In parallel with
the output weight update, the graph computes the current attention layer's
BF16 query gradient (60 MiB), BF16 packed KV gradient (124 MiB) and
FP32 per-head temperature gradients. The dQ kernel also sums learned sink
gradients per block. A reduction kernel finishes those sums, handles the
positional V sinks and updates the normalized copies from FP32 masters.
The temperature reduction waits for both dQ and dKV and updates only the
60 learned heads. The four positional slots remain zero.
Once the output update has read A and dY and the sink reduction has finished,
Q and gate jointly write BF16 dX into the dY buffer and the KV
projection adds to it in place. Each weight update uses X and starts
after its dX product has read the old weights.
After both input weight updates finish, the preceding pair reuses the same
scratch. The last two weight updates in pair 0 precede depth-one AttnRes
backward, which writes the embedding gradient into the shared BF16 buffer.
The [AttnRes query update](docs/backward.md#attnres-query-update) and
[sparse embedding update](docs/backward.md#sparse-embedding-update) can then
run concurrently. Each input ID receives one update using the FP32 sum
of its gradients. Unused rows retain their weights and momentum without
decay. After timing the graph, `--lion` reports the updated temperature
range and the gradient range from that step for the final attention
layer's learned heads. A reuses the FFN replay input buffer.
The shared dA and G buffer takes 64 MiB. At the default dimensions
the 3.75 MiB of learned sink partials reuse the 4 MiB AttnRes
query reduction buffer. Per pair the FFN optimizer takes 48 MiB and the attention projection
optimizer takes 62.5 MiB plus about 23 KiB for the sinks. The projection
GEMMs update weights without storing FP32 gradient matrices.

Run `cargo run -- --model model` to upload `tmp/block_torch/x_f8.safetensors`
directly into history slot 0. Generate this random fixture with
`python new_block.py --create-inputs`. The separate `x_i8` fixtures
feed the isolated projection tests that start after AttnRes.
To supply a different embedding matrix, use
`cargo run -- --model model path/to/input.safetensors`. The input file
must contain one E4M3 matrix of shape `[tokens, MODEL_DIM]`, with a
positive multiple of 64 tokens forming one sequence. Without next-token
targets the graph ends at the last FFN.

[AttnLayer and FfnLayer](src/layers.rs) load the two subdirectories in
each pair. The [stack launcher](src/stack.rs) loads the query matrix once
and builds one CUDA graph. The default stack has 252 forward layer kernels
and one final FFN download. The corpus path
adds an embedding lookup, final AttnRes, vocabulary forward + dX, a loss
download and optionally one vocabulary Lion kernel. With Lion, each pair
adds two AttnRes backward steps (two kernels each), seven replay kernels, four FFN backward GEMMs,
six attention projection backward GEMMs, dQ, dKV and separate temperature and sink reductions.
Each AttnRes node waits for the newest history slot. Q, gate and KV can
run concurrently once their input is ready. Attention waits for all three
projections before overwriting the shared buffer.
The attention and FFN output projections write
directly to slots `2*N + 1` and `2*N + 2` for pair `N`.

The forward pass reuses scratch buffers and retains history, AttnRes
score multipliers and offsets, KV normalization multipliers and folded
attention offsets on the GPU.
The normal graph skips the 896 MiB pinned attention cache and all transfers
of the pre-projection head values. GeGLU skips the backward factors during
the initial pass. The timer measures one
synchronized graph launch including all transfers. Kernel compilation, graph setup,
weight loading and file I/O are outside the timer. The last FFN output goes to
`tmp/block_rust/stack_y_f8.safetensors` as E4M3.

With the initial zero queries, run
`cargo test --bin x17ai stack_forward -- --ignored` to replay the same graph
with changed and restored inputs. It also checks history, the first token's
AttnRes offsets at every depth and the last FFN projection with and without
saved GeGLU factors. This test enables attention downloads, projects each
downloaded output again and checks it against the corresponding history slot.

Run `cargo test --bin x17ai benchmark_attention_downloads -- --ignored --nocapture`
to compare synchronized graph times with and without the attention downloads
on the full input. After two warm-up pairs the benchmark times ten pairs,
alternating execution order, and checks that final output bytes match.

Plain `cargo run` still runs the single-pair benchmark below.

## Vocabulary forward and gradients

From the repository root, generate the input fixture with the 2,048-wide
model and training data, then build and run the standalone CUDA benchmark.

```bash
cargo test --bin x17ai vocab_fixture -- --ignored
/usr/local/cuda-12.6/bin/nvcc -arch=sm_86 -std=c++20 -O3 --use_fast_math \
    -Xptxas=-v -shared -Xcompiler -fPIC bench_vocab.cu -o tmp/vocab.so
python3 bench_vocab.py
```

The fixture runs the graph twice on the same tokens, checks that the
in-memory Lion step changes the next loss and verifies both FFN updates
and all four attention projection updates against standalone gradients. It checks
the replayed attention input against the original and compares the regenerated A,
both replay gradients, dQ, dKV, dTemperature, sink gradients and full dX against
direct CUDA launches. It also checks the sink Lion updates and INT8 codes.
It exports the initial loss and the
corresponding first-launch AttnRes input to the vocabulary projection
(`tmp/block_rust/vocab_x_i8.safetensors`). The benchmark loads the same
model weights and compares every loss against the Rust graph. The model
files stay unchanged.

The [CUDA kernel](cuda/vocab_fwd_dx.cuh) launches 2,048 blocks for 16,384
tokens. Each 128-thread block handles eight tokens and scans all 16,384
vocabulary rows in 1,024 iterations. Four warps each keep 512 input and
output channels. The block uses 66 KiB of dynamic shared memory. Two
32 KiB buffers at byte offsets 0 and 32,768 let the block load the next
16 weight rows while computing the current tile. The remaining 2 KiB
hold partial scores for the four warps.

As in attention, the softmax denominator uses unrounded FP32 exponentials.
For the weighted sum the kernel rounds `255 * exp(score - running_max)`
to U8 and reads the weight tile transposed. It skips the maximum reduction
and accumulator rescaling when no lane sees a higher score. After the last
tile, it reads the target row again to compute the target logit and subtract
its contribution from dX. The kernel writes FP32 base-2 L and loss in nats.
The epilogue applies the softmax denominator and projection scale before
writing BF16 dX. Only [gradient history](docs/backward.md#gradient-storage)
uses per-token RMS scaling.

The [weight gradient kernel](cuda/vocab_dw.cuh) uses the same double buffering
with X and W exchanged. Its 2,048 blocks each handle eight vocabulary rows
and scan tokens in groups of 16. The token count must be a multiple of 16.
The kernel reads saved L, subtracts the target from each reconstructed
probability and [quantizes the result to signed INT8](docs/backward.md#vocabulary-weight-gradient)
for the second MMA. The reference path writes FP32 dW. The
[fused Lion path](docs/backward.md#fused-lion-update) updates INT8 weights,
INT16 remainders and BF16 momentum in place without storing dW.

The benchmark checks BF16 dX and summed-loss dW against FP32 PyTorch
autograd and separate simulations of the kernel rounding. It also checks
zero gradients, saturated probabilities, repeated targets and vocabulary
rows absent from the targets. It compares three consecutive Lion steps
against PyTorch using the reference dW and temporary weights. It reports
separate median times for forward + dX, dW and dW + Lion over 20 CUDA event
timings after two warm-ups. Each fused timing excludes the forward pass
needed to refresh L after the previous update.

## Explicit CUDA graphs

The [graph builder](src/device/cuda/graph.rs) accepts GEMM and attention
arguments as in direct launches. For AttnRes forward, pass `(args, eps)`.
Allocate the host transfer tensors on `PinnedCPUDevice::new(device.clone())`.
Each copy uses two tensors of matching shape and dtype.

```rust
use x17ai::device::cuda::graph::CudaGraph;

let mut graph = CudaGraph::new(&device)?;
let input = graph.add_upload(&host_x, &x, &[])?;
let q = graph.add_kernel(&q_kernel, q_args, &[input])?;
let kv = graph.add_kernel(&kv_kernel, kv_args, &[input])?;
let attention = graph.add_kernel(&attn_kernel, attn_args, &[q, kv])?;
graph.add_download(&out, &host_out, &[attention])?;
let exec = graph.instantiate()?;
exec.launch()?;
```

Independent nodes may overlap. Add dependencies for scratch buffer reuse
as well as for inputs. Each launch waits once at the end. Refill the same
host tensors with `copy_from_cpu` before the next launch.

# Full AttnRes forward

The [Rust launcher](src/device/cuda/attnres.rs) uses variant A with an
FP32 query and one 128-thread block per token. Run its GPU test with
`cargo test --lib attnres_history_prefix -- --ignored`. It checks sequential
depths from empty caches, reverse-order replay, a zero mixture, and bounds.
Pass `AttnResArgs` with distinct FP32 `rrms[capacity, tokens]` and
`saved_m[queries, tokens]` tensors. Each `launch(args, eps)` fills row
`depth - 1` of `rrms`. At depth one, forward and replay normalize the
embedding with `rrms[0] / log2(e)` and skip the query and `saved_m`.
Later depths read row `depth - 2` of the query matrix or accept a single
query vector. Forward saves the folded offset in `saved_m[depth - 2]`.
For standalone comparisons, `replay(args)` reconstructs the normalized
input from cached statistics. The stack uses the original forward kernel
for both FFN and attention to preserve INT8 rounding.

## Benchmark

Run the standalone [benchmark](bench_attnres.cu) from the repository root.
The default 64-entry history takes 2 GiB of GPU memory. The benchmark
generates its own inputs and leaves the Rust runner's tensors untouched.

```sh
mkdir -p tmp
python block_cpp_config.py
/usr/local/cuda-12.6/bin/nvcc -arch=sm_86 -std=c++20 -O3 --use_fast_math \
  --expt-relaxed-constexpr -DX17_PRECISE_MATH=0 -Xptxas=-v -lineinfo \
  bench_attnres.cu -o tmp/bench_attnres
tmp/bench_attnres
```

Both forward variants use 128 threads per block. A assigns a block to
each token and D assigns a warp. They share an FP32 query and E4M3 history.
The timed query has Gaussian entries with standard deviation
`1 / sqrt(MODEL_DIM)`. History entries are independent standard normal
samples quantized to E4M3.

The reported time is the median of 21 shuffled CUDA event timings after
three warmups. Forward includes the depth scan, final RMSNorm and INT8
store. It computes the newest history score multiplier and stores it in
`rrms` with the base-2 conversion folded in. Older rows are precomputed.
The [kernel](cuda/attnres_fwd_i8.cuh) also saves a folded offset at depths
two and above. Replay uses A's cached RRMS and any saved offset.

Before timing, the benchmark fills the newest RRMS row with NaNs and
checks each forward variant's writes for every token against the initialization
kernel. It checks sampled offsets and outputs against FP64, including a zero
query at depth 7. A/D and A/Replay mismatch counts cover all tokens and
allow one code of rounding difference. At depth one, A and Replay must
match exactly.

# Attn i8

Regenerate old fixtures with `python new_block.py --create-inputs` for gated attention.
The saved statistics now include `kv_rrms_f32` of shape `[16384, 64]`
and `attn_m_f32` of shape `[60, 16384]`. Each learned head saves the
base-2 maximum minus log2 of its output RMS multiplier.
The test uses random temperatures for learned heads and zeros for positional heads.
Both output matrices have MODEL_DIM rows. The standalone FFN and attention
backward checks share `d_y_bf16.safetensors`. Regenerate the gradient with
`python -c 'from new_block import create_ffn_gradient; create_ffn_gradient()'`.
After `cargo run`, `python verify_attn_replay.py` compares `attn_replay_i8`
byte for byte with `attn_out_i8` and checks `attn_g_bf16` and
the gate suffix of `attn_d_qg_bf16` against PyTorch. The check uses `attn_norm_f32.bin`
from a full `new_block.py` run and is part of `check.sh`.
The [dQ check](verify_attn_dq.py) uses the Q prefix of `attn_d_qg_bf16`,
`attn_d_sinks_f32` and `attn_d_temperature_f32`. The default check samples queries from every
learned head. Run `python verify_attn_dq.py --full` to differentiate every
receiver and compare the full temperature gradient using CUDA when available.
It reports sign changes across learned heads and repeats the comparison
starting from the stored BF16 G to isolate the effect of replay rounding.
The [KV check](verify_attn_dkv.py) reads `attn_d_kv_bf16` and checks
sampled learned sources plus all positional lags. Run
`python verify_attn_dkv.py --full` for autograd over all tokens using
the running-max U8 forward and projection RMSNorm.
The [Q, gate and KV projection check](verify_attn_qkv_bwd.py) compares all three FP32
weight gradients and the BF16 input gradient before and after the KV addition
with local PyTorch autograd using the stored dQG and dKV.
If the attention inputs and configuration are
unchanged, `python new_block.py --create-inputs --skip-attn` can reuse
the saved attention activation and recompute its output projection.

The default test uses 60 learned heads and 4 positional heads. After changing
`N_POSITIONAL_HEADS`, regenerate the weights and attention references together.
Rust infers the split from the weights. The standalone programs get it from
`block.config.hpp`, generated by `nvcc.sh`.

```sh
python new_block.py --create-inputs
cargo run
./check.sh
```

`expected.txt` covers the default configuration. For other head counts,
`python verify_positional_heads.py` checks per-head normalization, the packed V
suffix, BF16 logits, gated lagged values and sink fallback independently of
the default numerical report. Run `python verify_attn_gates.py` to measure
BF16 logit error and INT8 rounding loss on the same normalized values.

## Attn - QKV Fwd

The standalone Q benchmark runs the Q and gate kernels sequentially and reports their combined time.

./nvcc.sh attn_q_fwd_i8.cu && tmp/attn_q_fwd_i8
python verify_i8_tensor.py tmp/block_torch/q_i8.bin tmp/block_cuda/q_i8.bin --shape 16384 60 32
cmp tmp/block_torch/attn_gate_bf16.bin tmp/block_cuda/attn_gate_bf16.bin

python tensor_stats.py tmp/block_torch/q_i8.bin

./nvcc.sh attn_kv_fwd_i8.cu && tmp/attn_kv_fwd_i8
python verify_i8_tensor.py tmp/block_torch/kv_i8.bin tmp/block_cuda/kv_i8.bin --shape 16384 3968

python tensor_stats.py tmp/block_torch/kv_i8.bin
python tensor_stats.py tmp/block_torch/k_i8.bin
python tensor_stats.py tmp/block_torch/v_i8.bin

## Attn - A Fwd

./nvcc.sh attn_fwd_i8.cu && tmp/attn_fwd_i8
python verify_i8_tensor.py tmp/block_torch/attn_out_i8.bin tmp/block_cuda/attn_out_i8.bin --shape 16384 64 1 32

python tensor_stats.py tmp/block_torch/attn_out_i8.bin tmp/block_torch/attn_out.bin.var

## Attn - Y Fwd

./nvcc.sh attn_y_fwd_i8.cu && tmp/attn_y_fwd_i8
python verify_tensor.py tmp/block_torch/attn_y_f8.bin tmp/block_cuda/attn_y_f8.bin

python tensor_stats.py tmp/block_torch/attn_y_f8.bin

### Older attention projection experiment

./nvcc.sh attn_y_fwd_fp8.cu && tmp/attn_y_fwd_fp8
python verify_tensor.py tmp/block_torch/o_attn.bin tmp/block_cuda/o_attn.bin
python tensor_stats.py tmp/block_torch/o_attn.bin tmp/block_torch/o_attn.bin.var

# FFN i8

## FFN - F Fwd

./nvcc.sh ffn_f_fwd_f8.cu && tmp/ffn_f_fwd_f8
python verify_tensor.py tmp/block_torch/ffn_f_f8.bin tmp/block_cuda/ffn_f_f8.bin
python tensor_stats.py tmp/block_torch/ffn_f.bin tmp/block_torch/ffn_f.bin.var

## FFN - Y Fwd

./nvcc.sh ffn_y_fwd_f8.cu && tmp/ffn_y_fwd_f8
python verify_tensor.py tmp/block_torch/ffn_y_f8.bin tmp/block_cuda/ffn_y_f8.bin

python tensor_stats.py tmp/block_torch/ffn_y_f8.bin








# Attn

## Attn - QKVG Fwd

./nvcc.sh qkvg_fwd.cu && tmp/qkvg_fwd
python verify_tensor.py tmp/block_torch/qkvg.bin tmp/block_cuda/qkvg.bin --shape 16384 4 1024
python verify_tensor.py tmp/block_torch/q.bin tmp/block_cuda/q.bin --shape 16384 1024
python verify_tensor.py tmp/block_torch/k.bin tmp/block_cuda/k.bin --shape 16384 1024
python verify_tensor.py tmp/block_torch/v.bin tmp/block_cuda/v.bin --shape 16384 1024
python verify_tensor.py tmp/block_torch/g.bin tmp/block_cuda/g.bin --shape 16384 1024

python tensor_stats.py tmp/block_torch/q.bin tmp/block_torch/q.bin.var
python tensor_stats.py tmp/block_torch/k.bin tmp/block_torch/k.bin.var
python tensor_stats.py tmp/block_torch/v.bin tmp/block_torch/v.bin.var
python tensor_stats.py tmp/block_torch/g.bin

./nvcc.sh attn_kv_fwd_i8.cu && tmp/attn_kv_fwd_i8
python verify_i8_tensor.py tmp/block_torch/kv_i8.bin tmp/block_cuda/kv_i8.bin --shape 16384 3968
python tensor_stats.py tmp/block_torch/kv_i8.bin
python tensor_stats.py tmp/block_torch/k_i8.bin
python tensor_stats.py tmp/block_torch/v_i8.bin

./nvcc.sh attn_q_fwd_i8.cu && tmp/attn_q_fwd_i8
python verify_i8_tensor.py tmp/block_torch/q_i8.bin tmp/block_cuda/q_i8.bin --shape 16384 60 32
python tensor_stats.py tmp/block_torch/q_i8.bin

## Attn - A Fwd

./nvcc.sh attn_fwd_i8.cu && tmp/attn_fwd_i8
python verify_i8_tensor.py tmp/block_torch/attn_out_i8.bin tmp/block_cuda/attn_out_i8.bin --shape 16384 64 1 32

python tensor_stats.py tmp/block_torch/attn_out_i8.bin tmp/block_torch/attn_out.bin.var

./nvcc.sh attn_fwd.cu && tmp/attn_fwd
python verify_tensor.py tmp/block_torch/attn_out.bin tmp/block_cuda/attn_out.bin --shape 16384 32 32

python tensor_stats.py tmp/block_torch/attn_out.bin tmp/block_torch/attn_out.bin.var
python tensor_stats.py tmp/block_torch/attn_out_pregate.bin tmp/block_torch/attn_out_pregate.bin.var
python tensor_stats.py tmp/block_torch/attn_out.bin tmp/block_torch/attn_out.bin.var --overlay tmp/block_torch/f.bin --overlay-var tmp/block_torch/f.bin.var

### Attn Forward - use maxes from torch to eliminate online softmax errors
./nvcc.sh attn_fwd.cu && tmp/attn_fwd --use-torch-maxes

## Attn - Y Fwd

./nvcc.sh attn_y.cu && tmp/attn_y
python verify_tensor.py tmp/block_torch/o_attn.bin tmp/block_cuda/o_attn.bin
python tensor_stats.py tmp/block_torch/o_attn.bin tmp/block_torch/o_attn.bin.var

# FFN

## FFN F Forward

./nvcc.sh ffn_f_fwd.cu && tmp/ffn_f_fwd
python verify_tensor.py tmp/block_torch/ffn_f.bin tmp/block_cuda/ffn_f.bin
python tensor_stats.py tmp/block_torch/ffn_f.bin tmp/block_torch/ffn_f.bin.var

./nvcc.sh ffn_f_fwd_i8.cu && tmp/ffn_f_fwd_i8
python verify_i8_tensor.py tmp/block_torch/ffn_f_i8.bin tmp/block_cuda/ffn_f_i8.bin
python tensor_stats.py tmp/block_torch/ffn_f_i8.bin

## FFN Y Forward

./nvcc.sh ffn_y_fwd.cu && tmp/ffn_y_fwd
python verify_tensor.py tmp/block_torch/ffn_y.bin tmp/block_cuda/ffn_y.bin
python tensor_stats.py tmp/block_torch/ffn_y.bin tmp/block_torch/ffn_y.bin.var

## FFN O Backward

./nvcc.sh ffn_d_f.cu && tmp/ffn_d_f
python verify_tensor.py tmp/block_torch/ffn_d_f.bin tmp/block_cuda/ffn_d_f.bin

./nvcc.sh ffn_d_y_weights.cu && tmp/ffn_d_y_weights
python verify_tensor.py tmp/block_torch/ffn_d_y_weights.bin tmp/block_cuda/ffn_d_y_weights.bin --shape 1024 2048

./nvcc.sh ffn_d_f_weights.cu && tmp/ffn_d_f_weights
python verify_tensor.py tmp/block_torch/ffn_d_f_weights.bin tmp/block_cuda/ffn_d_f_weights.bin --shape 4096 512

## FFN Input Backward

- `ffn_d_x.cu` consumes `ffn_d_f.bin` and `ffn_f_backvec.bin`.
- It fuses `ffn_d_f` with the cached GeGLU backvec on the GPU during the GEMM preload path; there is no host-side `ffn_d_t` materialization.
- `block.py` now emits `ffn_f_backvec.bin` alongside the other FFN reference tensors, so the default run uses `tmp/block_torch` directly.

./nvcc.sh ffn_d_x.cu && tmp/ffn_d_x
python verify_tensor.py tmp/block_torch/ffn_d_x.bin tmp/block_cuda/ffn_d_x.bin --shape 16384 1024

- For a chained CUDA-only intermediate path, generate CUDA `ffn_f_backvec.bin` and `ffn_d_f.bin` first:

./nvcc.sh ffn_f_fwd.cu && tmp/ffn_f_fwd
./nvcc.sh ffn_d_f.cu && tmp/ffn_d_f
tmp/ffn_d_x --cuda-inputs

# Chained run using CUDA outputs as inputs for later kernels.

- Model parameters and block-entry tensors still load from tmp/block_torch.

./nvcc.sh qkvg_fwd.cu && tmp/qkvg_fwd
./nvcc.sh attn_fwd.cu && tmp/attn_fwd --cuda-inputs
./nvcc.sh attn_y.cu && tmp/attn_y --cuda-inputs
python verify_tensor.py tmp/block_torch/o_attn.bin tmp/block_cuda/o_attn.bin

./nvcc.sh ffn_f_fwd.cu && tmp/ffn_f_fwd
./nvcc.sh ffn_y_fwd.cu && tmp/ffn_y_fwd --cuda-inputs
python verify_tensor.py tmp/block_torch/ffn_y.bin tmp/block_cuda/ffn_y.bin

- It is still possible to use maxes from torch to get closer match

./nvcc.sh attn_fwd.cu && tmp/attn_fwd --cuda-inputs --use-torch-maxes

# Check CPU Temperature

paste <(cat /sys/class/thermal/thermal_zone*/type) <(cat /sys/class/thermal/thermal_zone*/temp) | column -s $'\t' -t | sed 's/\(.\)..$/.\1°C/'
