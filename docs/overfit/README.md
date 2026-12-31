# One-sequence overfitting test

Each run starts from the same seed-42 initialization of the 56-layer
model (28 attention/FFN pairs, width 2,048, 16,384 vocabulary entries).
The training graph repeatedly sees the first sequence of FineWeb-Edu's
training split. A separate evaluation graph reads the same live weights and
never updates them. It scores the first sequence of the validation split
every 16 updates and at the end. Each sequence of length N uses the first
N + 1 token IDs for N next-token predictions.

![Training and validation curves](curves.png)

## Full sequence

Training loss fell on every update. Validation loss also declined at every
measurement, with a final gap of 0.732 nats. The model learned from this
sequence but was still far from memorizing it after 64 updates.

| Updates | Training loss | Validation loss | Training accuracy | Validation accuracy |
|---:|---:|---:|---:|---:|
| 0  | 10.2100 | 10.2140 | 0.01% | 0.01% |
| 16 | 9.9374 | 10.1108 | 0.10% | 0.03% |
| 32 | 9.5559 | 9.9328 | 2.14% | 0.98% |
| 48 | 9.1661 | 9.7100 | 5.05% | 1.64% |
| 64 | 8.6448 | 9.3768 | 7.52% | 4.45% |

The [16,384-token run](overfit_16384_64.csv) averaged 7.74 seconds per
training graph launch on the RTX 3060 Ti, about 2,116 tokens/s.

## 128-token prefix

The [short run](overfit_128_1024.csv) reached 127/128 correct at update 16
and 128/128 at update 18. It stayed perfect through update 514. After that
it missed one prediction on 23 updates and finished at 128/128. Validation
loss reached its lowest recorded value at update 432 and ended above its
initial value. All 1,680 learned head temperatures were finite at the end,
between 0.988873 and 1.007702. The unused entries stayed at zero.
The short-run loss plot uses a logarithmic vertical scale.

| Updates | Training loss | Validation loss | Training hits | Validation hits |
|---:|---:|---:|---:|---:|
| 0 | 10.114252 | 10.2310 | 0 | 0 |
| 16 | 3.174885 | 10.2761 | 127 | 0 |
| 64 | 0.044970 | 9.9644 | 128 | 0 |
| 256 | 0.008017 | 9.6590 | 128 | 0 |
| 512 | 0.000248 | 9.9145 | 128 | 3 |
| 1,024 | 0.000873 | 10.8051 | 128 | 3 |

The 128 inputs contain 81 distinct IDs. A predictor that sees only the
current ID and always chooses its most frequent successor can get at most
86/128 correct. Even fitting the exact successor frequencies for each ID
would give a mean loss of 0.5750 nats. The lower training loss shows that
the model can use context to disambiguate repeated tokens.

Each validation result covers just one fixed sequence. This test checks
whether the training pipeline can memorize data. It cannot establish how
well the model generalizes or isolate the effect of learning temperatures.

## Reproduce

Follow the [data setup](../../run.md) and generate the original PyTorch
weights with `python init_model.py --seed 42 --output tmp/model_42`.
These measurements predate the [sliding window schedule](../design.md#sliding-windows).
Set `"ATTENTION_WINDOWS": [0]` in `tmp/model_42/config.json` and run from
the project root.

```sh
cargo run -- --model tmp/model_42 data/train/0000.bin --overfit 64 data/validation/0000.bin
cargo run -- --model tmp/model_42 data/train/0000.bin --overfit 1024 data/validation/0000.bin 128
```

Both use full causal attention and the same Lion settings. The base learning
rate is 0.0001, with 0.00001 for the 60 learned temperatures per attention
layer, β₁ = 0.9, β₂ = 0.99 and decay 0.1. Updates stay in GPU memory.

The CSV files record mean next-token cross-entropy in nats. A prediction
counts as correct if the target logit equals the maximum, including ties.
Row N describes the weights after N updates. For training rows except the
last, the same graph then performs update N + 1. The final training point
uses the evaluation graph. Times cover synchronized graph launches and
exclude the subsequent hit count transfer.

## Sliding window comparison

The [follow-up run](windows_16384_16.csv) used the default eight-layer window
cycle. Both runs started from seed 42 on the same 16,384-token sequences.
The times below average the first 16 training launches in each run, excluding
validation. Losses are measured after the 16th update.

| Attention | Seconds per update | Tokens/s | Training loss | Validation loss |
|---|---:|---:|---:|---:|
| Full causal | 7.301 | 2,244 | 9.9374 | 10.1108 |
| Repeating windows | 4.755 | 3,446 | 9.9319 | 10.0882 |

This is a 35% reduction in training time per update. The short comparison
on one validation sequence is insufficient to judge model quality.
To repeat the follow-up, remove the `ATTENTION_WINDOWS` override from
`tmp/model_42/config.json` to restore the default schedule and run

```sh
cargo run -- --model tmp/model_42 data/train/0000.bin --overfit 16 data/validation/0000.bin
```
