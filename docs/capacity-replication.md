# Capacity experiment methods

I compare four models with eight transformer blocks, dimension 512, sixteen
experts per layer and four active experts per token:

| Model | Expert widths | Routing |
| --- | --- | --- |
| Normal | 16 × 512 | Learned top-4 |
| Uniform control | 16 × 640 | Learned top-4 |
| Mixed sizes | 12 × 512 + 4 × 1024 | Learned top-4 |
| Shared large | Same mixed bank | One large always on + learned top-3 |

Mixed and uniform each have 101,180,032 parameters. Shared-large starts with the
same expert bank as mixed, but adds one large expert's output with weight 1.
The remaining outputs use their router weights.

## Training

Each model trains for 1,000 AdamW updates using seeds 42, 43 and 44. Common
backbone weights and equal-shaped tensors match within a seed. Seeds change
initialization and data order. The cached corpus contains 10M tokens across
Wikipedia, StarCoderData Python, OpenWebMath, TinyStories and FineWeb-Edu.
Each run processes 32,762,240 target tokens. The learning-rate schedule spans
50M token presentations, so these measurements precede the end of that schedule.

| Seed | Large expert IDs | Always-on ID |
| --- | --- | --- |
| 42 | 12, 13, 14, 15 | 12 |
| 43 | 1, 4, 11, 12 | 4 |
| 44 | 8, 11, 13, 14 | 8 |

I record training routing every update and full-validation routing every 100
updates. Fixed probes use a separate sampling seed so the same documents are
compared across models. Checkpoints save model, optimizer, RNG and data-cursor
state for continuation.

## Evaluation

Validation uses 16,384 target tokens per dataset. The reported aggregate is
[cross-entropy](validation-metrics.md), with sample SD across three seeds.
Output probes use 32 held-out documents per dataset and 128 targets per document.

Latency uses all twelve checkpoints on one A100-80GB session, BF16 autocast with
FP32 routers, observers disabled, two warmups and twelve randomized rounds.
Workloads are 4×128 and 8×512 prefill. Tables report the median of fifteen
seed/dataset case medians per model. Decode latency is a separate measurement.

The [contribution diagnostics](token-difficulty-diagnostics.md) test how much
large-expert outputs matter after training.
