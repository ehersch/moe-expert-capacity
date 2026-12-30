# Paired 10M-token schedule training

This is fresh training, not another inference intervention. Three variants keep
the same 84,386,432 unique parameters, 8 physical blocks, and 16 experts/top-4:

| Variant | Whole-core pass schedule | Attention calls per physical block | MoE calls per physical block |
| --- | --- | ---: | ---: |
| `am_am` | AM AM | 2 | 2 |
| `am_a_a_am` | AM A A AM | 4 | 2 |
| `aam_aam` | A AM A AM (flattened AAM AAM) | 4 | 2 |

Each pass traverses all eight physical blocks in order. These are not per-layer
AAM repetitions inside a single block. The two longer schedules end in MoE and
have equal attention/expert call counts, differing in where the expert updates
occur. All models reuse the same physical weights across passes and apply token
and position embeddings only once.

## Controls and collection

`configs/schedule_screening.json` is the machine-readable recipe. Use the original
cached five-domain 10M-token corpus (2M per domain), exact tokenizer and reserved
validation documents. No source download or tokenizer refit occurs in the study.
A CPU preparation function verifies cache sizes, tokenizer identity and input
hashes, then writes **one common initial state**. Each fresh run loads that state
and verifies its canonical model hash before training. Seed 42, block permutation,
batches, accumulation, optimizer settings and LR schedule match across variants.
The actual block-index order and its hash are recorded, rather than assumed.

Each variant targets 10M tokens in approximately 306 optimizer updates. Batch size
8, context 512, accumulation 8, native AdamW and BF16 CUDA autocast match the
baseline recipe. Router logits and auxiliary losses use FP32. Auxiliary losses
average only over executed MoE calls; attention-only passes contribute neither
fake zeros to that denominator nor artificial routing observations.

Collectors keep nulls for unexecuted MoE depths and observed zeros for unused
experts on executed depths. Collect initial/per-100-update/final validation,
per-domain BPB and loss, router entropy, top-k probability mass, routing frequencies,
previous-*executed*-MoE overlap, fixed document probes and expert gradients and
activations. Full expert-removal sweeps are disabled during training to conserve
the agreed budget. Routing snapshots retain step numbers. Training-update time
and periodic diagnostic/checkpoint overhead are recorded separately.

Checkpoints include model, optimizer, config (including schedule), dataset identity,
RNG and progress. Save after update 1, every 50 updates and at a cooperative stop;
`best.pt` uses validation BPB, `last.pt` is the final attempted state. The exact
stored schedule is required for resume, checked before metadata is overwritten.

After the third run, compare **all last checkpoints on the same A100** within
that run's remaining allowance. Score the same 32 reserved documents per domain,
excluding the original discovery documents; record per-document losses, token and
byte counts, token/router arrays and paired document bootstrap intervals against
`am_am`. Use FP32 with TF32 disabled. Benchmark all schedules on matched per-domain
batches, with telemetry disabled, CUDA synchronization and complete randomized
paired timing rounds. The comparison manifest records actual training tokens and
completion status. If any run stops short, do not call it an equal-token result.

The primary screening question is whether either four-attention/two-MoE schedule
improves the measured quality/latency trade-off over two full passes. This is one
seed at 10M tokens, with one shared optimizer recipe: an initial screen, not a
final architecture or optimal-hyperparameter claim. Repeated validation documents
are not an untouched test benchmark.

## Sequential bounded launch

Profile/workspace: **herschethan**. Volume: `looped-moe-training`.

```sh
uv run --extra cloud modal run --profile herschethan --detach cloud/train_schedules.py::launch
```

A short three-update smoke precedes each fresh run in the same GPU invocation.
Smoke weights are discarded; the main run reloads the common initialization and
resets RNG/data order. Smoke does not save large optimizer checkpoints. The CPU
preparation limit is two minutes. Each GPU invocation has a **30-minute hard
limit**, a training-process soft limit of 1,450 seconds, and no automatic restart
or continuation. Remaining time is reserved for checkpoints and the final
comparison. The coordinator launches exactly three GPU invocations sequentially,
not three concurrent GPUs. A smoke failure aborts the study.

At the checked resource rate (~$3.14/hour for one A100 80GB, four CPU cores and
32 GiB RAM), all three GPU calls reaching the hard limit would cost about $4.70
before startup/storage/credits/other activity. This is a runtime bound, not an
account billing cap. Stop reasons and actual token counts take precedence over
the nominal recipe. No automatic 50M-token extension is included.

Outputs: `/artifacts/studies/<study-id>/` on the Volume, including `recipe.json`,
`identity.json`, `base.json`, `initial.pt`, per-variant directories and result JSON,
`study_progress.json`, plus `comparison/` if the final evaluation finishes. W&B is
disabled for these bounded runs; raw JSONL and Modal logs provide the measurements
without introducing a new credential dependency.


## Completed first screen

[Results and plots](../results/screening/schedule-screening-20261217-070056/README.md)
confirm all three runs finished 10M tokens and 306 updates, with matching
initialization and data-order hashes. Final cache validation BPB was 2.27316 for
`AM AM`, 2.35177 for `AM A A AM`, and 2.50579 for `AAM AAM`. The short baseline
also had the lowest same-GPU FP32 held-out loss and forward latency. This is one
seed at a small token budget, not a universal claim against additional attention.
