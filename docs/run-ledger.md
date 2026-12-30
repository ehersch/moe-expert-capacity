# Recent experiment ledger

This ledger separates completed measurements from the active continuation. Model
weights, AdamW states and token caches remain on Modal; they are not Git artifacts.
The source-study paths and resume manifests identify persistent checkpoints.

| Stage | Scope | Status in this commit | Retained evidence |
| --- | --- | --- | --- |
| Depth/width pilot, 2026-12-22 | Shared depth, independent depth, double width; one seed, 10M tokens each | Completed | [Results, paired evaluations and plots](../results/screening/depth-width-20261222-230639/README.md) |
| Depth/width short replication, 2026-12-23 | Four architectures, seeds 42/43/44, 10M tokens each | Completed, no long phase | [Per-seed summaries and budget ledger](../results/screening/depth-width-replication-20261223-041800/README.md) |
| Inference profiling, 2026-12-23 | Four models, FP32/BF16, four batch sizes, two sequence lengths | Completed | [64 timing cases, eight component profiles, plots](../results/profiling/moe-profile-20261223-200614/README.md) |
| Capacity pilot, 2026-12-29 | Five configurations, seed 42, 200 steps each | Completed | [Routing, validation, probes, gates, outputs and resume manifests](../results/capacity/expert-capacity-200-20261229-154429/README.md) |
| Capacity latency, 2026-12-29 | Five models × three checkpoints × five datasets × two workloads | Completed, inference only | [150 timing cases with 12 randomized rounds each](../results/capacity/expert-capacity-200-20261229-154429/latency.json) |
| Capacity continuation, 2026-12-29 | Resume five step-200 checkpoints to step 1000 | Interrupted: normal 1000, wide 800, remaining three 200 | [Launch, plan, status and checkpoint locations](../results/capacity/expert-capacity-200-20261229-154429/continuations/to_1000/README.md) |

## Capacity study protocol and interpretation

All capacity variants share eight physical blocks traversed once, sixteen experts,
four expert executions per token, initialization of the common backbone and equal
training block order. Expert widths are 512 (normal), 1024 (wide), 12×512 + 4×1024
(mixed/shared), or 640 (uniform capacity, matched stored parameters to mixed).
The shared variant always applies expert 12 with coefficient one and learns three
other routing choices; this changes contribution weighting and active compute.

The initial five runs each processed exactly 6,552,064 tokens and saved optimizer,
RNG and data-cursor states. Checkpoint SHA256 hashes are retained in their resume
manifests. The schedule was defined from step zero for 50M token presentations
using five independently shuffled passes over the existing 10M-token corpus. It
does not imply 50M unique training tokens or a Chinchilla-optimal MoE budget.

Early validation BPB ranges from 2.1772 (always-on large) to 2.2250 (normal).
Always-on has approximately 5% greater measured prefill latency at batch 4/128.
Larger freely routed experts are preferentially selected on TinyStories; the
pattern is dataset-dependent and some preferences already exist at initialization.
One seed and two fixed probe documents per domain do not establish statistical
significance, causal specialization or an emergent always-on expert.

Capacity latency is native BF16-autocast full-sequence prefill on one A100, not
KV-cache decoding. Timing error bars represent interquartile timing variation;
they are not training-seed confidence intervals. Older FP32 depth/width timing
numbers use a different protocol and must not be mixed into the same comparison.

## Budgets and continuation

The initial capacity stage conservatively accounted $2.4312; the separate latency
measurement took 166.7 seconds (approximately $0.15 resource cost plus startup).
The 200-to-1000 continuation has a separate $14 scheduling allowance, within the
user's overall $50 target and $80 maximum. Runtime admission is not an account
billing cap. Active-call charges are not reflected in the progress ledger until
that call returns. Prior depth/width replication was a separate approved stage.

The first continuation launch failed at an archived import guard before training
resumed. The corrected launcher handles preloaded modules and symlinked archive
paths, rechecks the original checkpoints/cache, and carries the small failed-attempt
charge into the same allowance. There are no scheduled new seeds or training beyond
step 1000. Running training is unaffected by committing or pushing this repository.

## Reproduction and artifact policy

The capacity gallery is regenerated without GPU work:

```sh
python -m looped_moe.experiments.plot_capacity results/capacity/expert-capacity-200-20261229-154429
```

Git retains raw per-step JSONL, probe measurements, validation metrics, timing
samples, experiment configs, resume manifests, plots, SVGs and compact CSVs.
The expanded `plots/expert_timeseries.csv` duplicates the JSONL and is generated
locally; the portable ZIP is also a local export. Both are excluded to avoid
committing duplicate 65MB artifacts. Checkpoints (`*.pt`), token caches and raw
profiling traces remain outside the repository. See each report for Modal paths.

## Unexpected continuation interruption and recovery

The original continuation stopped with an explicit cancellation after wide saved
step 800; the user confirmed they did not cancel it. The trigger remains unknown.
Normal had already completed step 1000. [Recovery](expert-capacity-recovery.md)
skips that completed run and resumes wide at 800 and the other three at 200, with
checkpoint-consistent log trimming and full-call admission within the same $14
allowance. The original `running` JSON is stale; consult the recovery run for live
status. Launching recovery does not establish completion of the five-model study.

## Completed 1000-step analysis

The recovery completed all five models at 1000 updates and 32,762,240 token
presentations each; final training-order hashes match. The conservative study
ledger is $11.6476. [Full write-up](../results/capacity/expert-capacity-1000-20261229/README.md)
and [gallery](../results/capacity/expert-capacity-1000-20261229/plots/index.html)
retain the earlier 200-step report as a separate snapshot. The new paired
step-200/1000 inference-only benchmark completed 100 cases in 81.0 seconds on an
A100 80GB PCIe. Its absolute timing must not be compared to the older SXM-host
measurements as a training-induced speedup.

Full-validation routing (16,384 targets/domain) shows a persisting but weakened
TinyStories large-expert preference. The apparent math preference on two fixed
probe documents does not strongly persist in the full cache. Output amplitudes
remain larger in the heterogeneous experts, but concentration falls after the
initial pilot and does not establish causal usefulness or emergent always-on
routing. Mixed/uniform-capacity validation quality is essentially tied in this
single seed. No extra training or seeds were launched for this analysis.

## Authorized two-seed replication

The current seed-42 analysis was pushed as `0b6b1f1` before preparing the fresh
[seed-43/44 replication](capacity-replication.md). Eight new 1000-step core-model
runs are authorized within a $24 additional scheduling allowance. Larger expert
IDs are counterbalanced and fixed output probes have an independent sampling seed.
The protocol records checkpoint persistence and the bounded final three-seed
diagnostic comparison; this authorization note does not claim completion.

Launched detached as `capacity-replication-20261230-002952` from source commit
`e974807cf989ec45c8b8e6d2300c4f2351b9ead4` after pushing that commit.
[Modal application](https://modal.com/apps/herschethan/main/ap-JmXaUpcPmvOfRg9kh6tN0b)
and [launch record](../results/capacity/capacity-replication-20261230-002952/launch.json)
identify the live group. This records launch, not completed training; authoritative
progress is saved in the group's remote `progress.json` and each run's
`live_progress.json` on the `looped-moe-training` volume.
