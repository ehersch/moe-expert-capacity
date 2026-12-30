# Capacity study: resume step 200 to step 1000

User-authorized scope: continue the existing five seed-42 configurations to absolute
optimizer step 1000, with no new seeds and no work scheduled beyond that step.

Launch:

```sh
python -m modal run --profile herschethan --detach cloud/continue_capacity.py::launch
```

The source study remains `expert-capacity-200-20261229-154429` in Modal volume
`looped-moe-training`. Stage state is saved under
`studies/expert-capacity-200-20261229-154429/continuations/to_1000/`.

CPU preflight checks all five step-200 checkpoint SHA256 hashes, saved configuration,
training block-order logs, cached token files and archived implementation hashes.
It snapshots the original JSON/JSONL measurements into `stage_200/` before append.
Each GPU worker imports the exact archived trainer/model from the source study,
loads optimizer/data/RNG state, and passes an operational runtime override without
changing the saved training config. The original 50M-token-presentation learning-rate
schedule and five shuffled passes over the 10M-token cache remain in force.
Step 1000 is roughly 32.8M token presentations, not 32.8M unique training tokens.

Five A100-80GB calls run sequentially, each with four CPU cores and 32 GiB host RAM.
Each call has a 2700-second hard limit and 2200-second cooperative training limit.
An additional $14 stage allowance reserves preparation overhead and admits each
full hard timeout before launch at a conservative $0.00095/second rate plus startup
margin. This is runtime admission, not an account billing cap. The prior stages
are conservatively allotted $2.70, so even the entire new allowance stays below
the broader $50 target and $80 maximum. There are no automatic retries.

Existing `step_00000200.pt` files remain intact. On successful completion each
variant retains `step_00001000.pt`, `last.pt`, updated `resume.json`, and
`resume_step_00001000.json` with checkpoint SHA256. All accumulated routing updates
are verified contiguous from steps 1 through 1000. Intermediate checkpoints,
validation and fixed probes remain every 100 steps. The archived trainer emits a
repeated fixed-probe snapshot at the resume boundary (step 200); retain the raw
records and select one per step when plotting. No duplicate optimizer-step routing
rows are permitted.

The initial 200-step gallery and `latency.json` remain an immutable early-stage
comparison. They must not be relabeled as 1000-step results. New latency timings
and plots require reading the new checkpoints after this stage completes.
