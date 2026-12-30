# Handoff: detached token-difficulty diagnostics

**Status: complete and persisted on Modal.** The exact diagnostics discussed in
the conversation were already coded, tested and launched with `--detach`. The
GPU call and CPU report both completed successfully before this handoff. The
remote final `budget.json` was downloaded again to verify completion. Repeating
the launch would duplicate the same evaluation and incur additional charges.

## Where to start when you return

- [Written results and limitations](../results/token_diagnostics/README.md)
- [Five-figure gallery](../results/token_diagnostics/plots/index.html)
- [Paired intervention CSV](../results/token_diagnostics/paired_ablation.csv)
- [Token-difficulty CSV](../results/token_diagnostics/token_difficulty.csv)
- [Detailed protocol and budget](token-difficulty-diagnostics.md)
- [Modal application](https://modal.com/apps/herschethan/main/ap-RwaH1cemYce2KzaEMxybTL)

## What ran

Run ID: `token-difficulty-20261230-204617`.

- Twelve step-1000 checkpoints: normal, uniform-capacity, mixed-size and
  shared-large models for seeds 42, 43 and 44.
- Thirty-two identical reserved documents per dataset, with 128 target tokens
  per document, across all five datasets.
- Fixed-reference difficulty quintiles from seed-42 uniform-model token loss.
- Per-token, per-layer expert IDs, selection counts, gates and raw/gated energy.
- One hundred twenty paired conditions: one layer changed at a time, zeroing
  four large experts, zeroing three separate four-small control groups, or
  half-scaling the large group.
- Whole-document paired bootstrap intervals and five automatically rendered
  figures. No optimizer steps, weight changes or new training occurred.

The model implementation is unchanged. Source hashes and checkpoint SHA256
identities were checked, and all 60 baseline model/domain losses agree with the
previous identical probes within 0.000001 nats/token. All 75 offline tests passed.

## Time, cost and stopping

GPU-call execution: **543.0 seconds**, about nine minutes. CPU report generation
followed separately. Additional scheduling allowance: **$3**. Conservative
accounting including the $1 overhead reserve: **$1.5159**, not an invoice.
Cumulative conservative capacity-study accounting is approximately **$27.29**.

The GPU function had a 30-minute hard timeout, 25-minute cooperative work limit,
two-second scale-down window and no retries. The coordinator had a two-hour
timeout. The detached call is finished; no additional work is queued by this
follow-up, and it will not restart while the user is away.

## Persistence and code

Volume: `looped-moe-training`.

Remote root:
`/artifacts/studies/capacity-replication-20261230-002952/followups/token-difficulty-20261230-204617/`.

The Volume retains `protocol.json`, `progress.json`, `summary.json`, `budget.json`,
the `source/` snapshot, compressed `baseline/` and `interventions/` arrays, CSVs
and `plots/`. Source commit used for execution:
`12454318e8a06a71a6b97d4dae434ec4860f2f3a`. No raw document text is exported.
Only compact reports and figures were downloaded and committed; raw arrays stay
on the private Volume. Existing training checkpoints and resume states remain
untouched in their original study locations.

Implementation: `cloud/capacity_token_diagnostics.py`,
`looped_moe/experiments/token_diagnostics.py`,
`looped_moe/experiments/plot_token_diagnostics.py`,
`configs/capacity_token_diagnostics.json` and `tests/test_token_diagnostics.py`.

To download the existing completed report again, without new GPU work:

```sh
MODAL_PROFILE=herschethan uv run --extra cloud python scripts/fetch_token_diagnostics.py token-difficulty-20261230-204617
```

Results were pushed to LoopedMoE at `1500ccf` and the separate code repository
at `a41de38`. The separate repository remains private; this instruction to run
diagnostics does not change its visibility. The follow-up findings have since been added to the blog at
https://ehersch.github.io/moe-expert-capacity/#large-output-ablation.

## What the results do and do not settle

Hard-token routing preference varies by seed. Half-scaling the large outputs
worsens layer-averaged loss in all three seeds and all five datasets. This
supports usefulness of those contributions in the existing trained models;
it does not show that output normalization or another gate could not learn a
better solution if trained from scratch. Four-small controls match expert count,
not removed parameters, energy or compute.

Whether much longer training or larger models produce emergent always-on experts
still needs a separate experiment. No such additional training was inferred from
the request to launch these diagnostic evaluations.
