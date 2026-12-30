# Authorized capacity replication: seeds 43 and 44

Scope: eight fresh runs, four configurations at seeds 43 and 44, each stopped at
optimizer step 1000. Existing seed 42 is reused for the three-seed comparison;
its checkpoints/results are not overwritten. The completed analysis was committed
and pushed first as `0b6b1f1`.

| Seed | Large expert IDs in mixed/shared | Always-on expert ID |
| --- | --- | --- |
| 42 (completed) | 12, 13, 14, 15 | 12 |
| 43 (new) | 1, 4, 11, 12 | 4 |
| 44 (new) | 8, 11, 13, 14 | 8 |

Configurations: normal (16×512 expert widths), mixed (12×512 + 4×1024), uniform
capacity (16×640, same stored parameters as mixed), and always-on large (same
mixed bank, one large expert always applied plus three learned choices). The
151.6M double-width model is not repeated in this stage.

## Matching and initialization

Each seed is initialized freshly. Common attention/embedding/readout weights and
all equal-shaped tensors match within a seed; shared and mixed have exactly the
same initial bank. Seeds change initialization and training shuffle. Expert-size
assignment uses an independent `random.Random(seed)` so it does not consume the
PyTorch initialization RNG. The groups are counterbalanced by seed, not assumed
fixed at IDs 12–15. `capacity_replication.expert_groups` reads configuration widths
and shared IDs; the uniform control records the paired mixed-bank ID subset.
Use these metadata-driven groups for new replication analysis rather than the
older seed-42-specific plotters.

The tokenizer, cached 10M-token corpus, reserved validation sets and original
50M-presentation learning-rate schedule remain fixed. Five independently shuffled
passes define the schedule, and the run pauses at 1000 updates (32,762,240 token
presentations), without implying that many unique tokens or convergence.

Probe sampling has its own seed 42, independent of the training seed, so small
fixed-probe documents match the completed seed-42 run. Two-document/domain probes,
full validation routing and validation cross-entropy are collected every 100 updates;
training routing and accumulated gradients are retained every optimizer update.

## Persistence and budget

Each run saves atomic model/AdamW/RNG/data-cursor checkpoints every 100 updates,
including immutable `step_00001000.pt` at completion, plus a checkpoint SHA256 and
resume manifest. A checkpoint callback commits the Volume and `live_progress.json`
at step 1 and every checkpoint interval, providing persisted progress even if a
worker is interrupted. Offline tests require the callback to leave model and
optimizer states unchanged. Existing seed-42 files remain separate.

One A100-80GB is used at a time, with four CPU cores/32 GiB host RAM, 2700-second
hard GPU calls and 2400-second cooperative training limits. Eight full hard-call
reservations plus startup and $1 overhead cost $21.976 at the conservative
$0.00095/s admission rate. A final 600-second diagnostic call plus its startup
margin raises this to $22.603, inside the authorized $24 allowance. Expected
resource cost is around $15–$20 based on prior throughput. Runtime admission is
not an account billing cap; a partial run is retained and reported, not counted
as a completed comparison. There are no automatic retries, extra seeds or training
beyond step 1000.

## Final comparison

If all eight runs complete and budget admits the bounded diagnostic call, the
launcher evaluates all twelve core checkpoints (three seeds × four configurations)
on the same 32 held-out documents per dataset, retaining selection counts, actual
gates, raw/gated RMS, domain cross-entropy and paired per-document NLL/byte counts. This is
inference only, not an intervention or another training phase. The small probes
remain available for dense trajectories.

Native latency is measured on one GPU with observers disabled, BF16 autocast/FP32
routers, two warmups and twelve randomized rounds, at 4×128 and 8×512 prefill on
identical domain inputs. Raw timing samples and input/checkpoint identities are
saved. This is not autoregressive decode latency. Group summaries report per-seed
points, sample SD and paired differences against uniform capacity; no token-level
pseudo-replication or general scaling-law significance is asserted.

## Launch and records

```sh
python -m modal run --profile herschethan --detach cloud/replicate_capacity.py::launch --source-commit <git-sha>
```

Remote root: `studies/capacity-replication-<UTC timestamp>/` on Modal volume
`looped-moe-training`. The root stores recipe, source commit/code/cache identities,
progress ledger and archived implementation. Each `seed_43/` / `seed_44/` child
stores initialization hashes, configs, runs, resume manifests and seed summary.
Final probe/timing records go under `final_evaluation/`. The prelaunch documentation
is not evidence of training completion; the launch/status snapshot identifies the
actual group once started.

## Explicit seed-44 recovery

The initial group completed all four seed-43 runs, then cooperatively stopped
seed-44 normal at step 971 after its 2400-second runtime limit. The coordinator
correctly paused before starting the other seed-44 models. The user authorized
finishing seed 44 and the final combined evaluation.

`finish_seed44` carries the $8.39445 prior conservative accounting plus $0.20
recovery overhead into the same $24 allowance. Four full 3600-second GPU calls,
60-second startup margins, and the final 600-second evaluation reserve total
approximately $23.13 including prior spending. Recovery uses a 3300-second soft
limit and the archived trainer. The normal model resumes its SHA-verified step-971
checkpoint with unchanged config, optimizer, RNG and data cursor; the other three
models use their existing seed-44 initial weights. Completed seed-43 runs are
preserved. Original fresh-launch calls retain their 2700-second timeout.

```sh
python -m modal run --profile herschethan --detach cloud/replicate_capacity.py::finish_seed44 --group-id capacity-replication-20261230-002952 --source-commit <recovery-git-sha>
```

The coordinator saves `before_seed44_recovery.json`, replaces the partial normal
result after resuming, checks all training reaches step 1000, then runs the common
three-seed probes and native latency benchmark. Launch is not proof of completion;
consult persisted progress and final evaluation records.

Current reporting uses [token cross-entropy](validation-metrics.md); original raw logs and archived source identities are preserved.
