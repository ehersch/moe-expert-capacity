# Depth/width replication and narrow-M control

The four block-local architectures are single_narrow, shared_deep,
independent_deep and wide. All traverse eight physical blocks once, each with one
attention residual update. Narrow and shared depth store 84,386,432 parameters;
independent depth stores 151,696,128 and wide stores 151,560,832. Narrow executes
one M update, shared depth two invocations of the same M, independent depth two
separately parameterized M updates, and wide one double-width M update.

The main contrasts are wide versus single narrow (capacity/width gain), wide
versus independent depth (approximately parameter-matched width versus depth),
and shared versus independent depth (weight sharing versus added capacity).
Narrow has fewer expert matrix FLOPs than the other variants. The experiment
must report parameters, token presentations and measured time separately.

## Staged plan

1. Fresh runs of all four variants at seeds 42, 43 and 44, with 10M tokens each.
   Old seed-42 results are retained as pilot provenance, not silently substituted.
2. At budgets below $40, attempt all four variants at seed 42 with 30M training
   token presentations. At an approved $40 budget, attempt seeds 42, 43 and 44.
   Runtime admission can stop the plan before any job that does not fit.

Only a fixed 10M-token cache is available. Longer training means three shuffled
passes over that same corpus, not 30M distinct tokens. Each pass visits every
training block exactly once. It tests longer optimization on fixed data; it does
not establish scaling to more unique training data. No sources are downloaded,
no tokenizer is fitted and no held-out documents are added to training.

Within every seed/budget, variants share initial attention/embedding/readout
weights, data order and optimizer hyperparameters. The first independent bank
also matches shared depth. Wide uses seeded fresh draws for differently shaped
expert matrices. Full initialization hashes and shared-backbone hashes are saved.
Across seeds, both initialization and training shuffle change while validation
and the document comparison stay fixed.

Short runs retain the existing single-pass loader. Longer runs use explicit,
independently seeded epoch permutations; their initial data prefix is not
asserted identical to the short runs. Each budget is trained fresh with warmup
and cosine decay over its own full update count. The older 10M checkpoints are
not resumed under a changed schedule. Comparisons across budgets therefore
include both longer optimization and the different schedule; within-budget
architecture comparisons remain matched.

## Budget and execution

`configs/depth_width_replication.json` defines the recipe. Launch only with the
user-selected total compute allowance:

```sh
python -m modal run --profile herschethan --detach cloud/train_schedules.py::replicate_depth_width --budget-usd 20
```

Every GPU call runs sequentially. Short jobs have 30-minute hard limits and
1,450-second training soft limits. Long jobs have 90-minute hard limits and
4,800-second training soft limits. Three discarded smoke updates precede each
fresh run. There are no retries, restarts or automatic continuations.

The coordinator reserves $1 for preparation/coordinator/startup overhead and
conservatively accounts GPU-job elapsed wall time at $0.00095/second (including
CPU and memory). Before each call, it requires room for the entire hard timeout
plus 120 seconds of startup margin. It stops scheduling when another call cannot
fit. Actual billing may differ; this is not an account billing cap and excludes
unrelated activity. The runtime rate is deliberately higher than the previously
checked A100/4-core/32-GiB rate of about $0.00087044/second. Queuing time is charged
conservatively by this accounting even if Modal does not bill it.

Budget-limited, failed or incomplete groups are explicitly marked. A budget that
covers the expected work does not guarantee all runs complete at their worst-case
runtime. Larger budgets must not trigger automatic extension beyond the recipe.

## Measurement and interpretation

Each completed four-model child study runs the same-GPU FP32 paired-document
comparison and 12 randomized timing rounds. It scores the same 160 reserved
documents (32 per domain, 128 targets), with TF32 disabled. Validation BPB,
per-domain results, routing, expert gradients, loss curves, initialization/data
hashes and training-update/process times are preserved. Probe sample size is
reduced to two fixed documents per domain to limit diagnostic overhead.

`group_progress.json` records each child study and the budget ledger.
`seed_summary.json` reports per-seed results, means, sample standard deviations
and paired architecture differences across seeds. These describe training-seed
variation; document bootstrap intervals remain separate. One long seed gets no
training-seed uncertainty estimate. Three seeds support a preliminary replication,
not a universal architecture or novelty claim. Validation documents are reused.
The primary question is whether width's quality advantage over independent depth
persists across seeds and after additional optimization on the fixed corpus.

The renderer for each completed child study is:

```sh
python -m looped_moe.experiments.plot_screening results/screening/<child-study-id>
```

It validates actual token presentations, common data order and backbone identity,
paired document identities, raw loss arrays and complete timing rounds. Incomplete
comparisons must not be plotted as equal-token completed results.

## Approved $10 short replication

The selected scope is all four architectures at seeds 42, 43 and 44, each with
10M training tokens. Longer runs are explicitly disabled, even if budget remains:

```sh
python -m modal run --profile herschethan --detach cloud/train_schedules.py::replicate_depth_width --budget-usd 10 --short-only
```

The previous $20 launch was stopped at the user's request. This is a fresh run
with the same runtime admission guard and no automatic restart or continuation.
