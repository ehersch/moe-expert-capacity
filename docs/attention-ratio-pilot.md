# Matched attention-ratio pilot

This follow-up tests whether fewer attention invocations improve the trade-off in
this weight-shared MoE. It keeps the same stored parameter bank, two MoE passes,
seed 42, initialization, data order and 10M-token training budget per variant.

| Variant | Whole-core passes | Attention calls per block | MoE calls per block |
| --- | --- | ---: | ---: |
| Baseline | AM AM | 2 | 2 |
| Reduced attention | AM M | 1 | 2 |
| Extra attention | A AM A AM | 4 | 2 |

Each pass traverses all eight physical blocks. M skips attention and its norm and
residual branch, but executes the existing normalized routed expert update. This
is whole-core recurrence, not literal adjacent sublayer repetition within each
physical block. The full trace is saved. All variants end in an expert update.
Auxiliary losses average over executed MoE calls, including expert-only passes.
Routing overlap compares successive executed MoE passes in the same physical block.

Recipe: `configs/attention_ratio_pilot.json`. Launch:

```sh
python -m modal run --profile herschethan --detach cloud/train_schedules.py::attention_ratio_pilot
```

The existing cached five-domain corpus and tokenizer are reused. Each variant has
three discarded smoke updates followed by fresh training from the common state.
Three sequential A100-80GB invocations each have a 30-minute hard timeout and a
1,450-second training soft limit. No automatic restart or continuation is enabled.
This bounds GPU allocation to 90 minutes, excluding preparation and storage.

Compare last checkpoints on the same GPU using FP32, paired reserved documents
and randomized timing rounds. Save per-source validation BPB, training curves,
actual training-update time and timing samples. Plot quality against cumulative
measured update time; equal tokens do not imply equal compute. Report incomplete
runs as incomplete. This single-seed screen cannot establish seed robustness or
optimal schedule-specific hyperparameters. Reused validation documents are not
an untouched final test set. Do not compare final losses against the older run as
though only architecture changed; use this pilot's freshly matched baseline.

Download measurements without weights:

```sh
python scripts/fetch_screening.py <study-id>
```
