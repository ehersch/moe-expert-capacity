# Bounded token-difficulty and contribution follow-up

User goal: useful results within two hours, at low additional cost, addressing
weaknesses of dataset-averaged routing heatmaps. This stage is inference only;
it does not continue training or change saved weights, optimizers or schedules.

One A100-80GB call evaluates twelve existing step-1000 checkpoints across seeds
42, 43 and 44. It uses the same 32 reserved documents per domain, 128 targets per
document, and document identities as the completed final evaluation.

## Questions

1. **Token difficulty:** does selection, gate mass or gated-output energy for the
   larger group increase with reference-model next-token surprisal? A fixed
   seed-42 uniform model defines five within-domain rank bins for every tested
   model. Token surprisal is not a semantic or reasoning-difficulty label.
2. **Layer structure:** retain selected IDs and contribution measurements for
   each physical layer, rather than pooling eight separate expert banks. Report
   selected-slot entropy and dataset–expert association from these same probes.
3. **Contribution usefulness:** intervene in one layer at a time in the three
   mixed models. Zero four large experts, zero each of three disjoint four-small
   groups, or halve the large-expert outputs. Across eight layers and three seeds,
   this is 120 paired conditions. Routing/gates stay native at the intervened bank;
   downstream choices can change. The four-small controls match expert count,
   not parameter count, removed energy or realized compute.

Per-target loss, selected IDs, group selection counts, gates, and raw/gated energy
are retained in compressed arrays indexed by document hash and token position.
No raw document text is exported. All conditions use identical targets. Output
interventions have paired whole-document bootstrap intervals within each training
seed. Layers, checkpoints and tokens are not treated as independent training seeds.

The 0.5 scaling condition is a post-hoc intervention. It does not establish that a
new trained gating paradigm improves quality or latency. Longer training and
larger-model hypotheses remain separate experiments.

## Budget and time

Recipe: `configs/capacity_token_diagnostics.json`. One GPU call, no automatic
retries, 1500-second cooperative work limit, 1800-second hard limit, two-second
GPU scale-down window. CPU-only report generation has a separate 300-second
timeout; the coordinator has a two-hour timeout. Startup and GPU queueing can
affect wall time, so completion within two hours is an expectation, not a guarantee.

The additional scheduling allowance is $3. At the conservative $0.00095/s rate,
the complete hard-call reservation plus a 60-second startup margin and $1
overhead reserve is **$2.767**. This keeps cumulative conservative study spending
around $28.78 including the full new allowance, below the earlier $50 target.
This is resource admission accounting rather than an account billing cap.

Modal's listed preemptible Functions rates checked 2026-12-30 are $0.000747/s
for A100-80GB, $0.0000131/core/s and $0.00000222/GiB/s for memory. Four physical
cores and 32 GiB give $0.00087044/s, about $3.13/hour, before small coordinator
and report costs. Source: https://modal.com/pricing.

## Launch and artifacts

```sh
python -m modal run --profile herschethan --detach \
  cloud/capacity_token_diagnostics.py::launch --source-commit <git-sha>
```

Remote output: `/artifacts/studies/capacity-replication-20261230-002952/followups/token-difficulty-<UTC>/`.
Every model and every intervention persists progress to the Volume. Native model
source hashes and checkpoint SHA256 identities are checked. The implementation and
recipe are archived with the results. Raw arrays remain on the existing private
Volume; report summaries, CSVs and five figures are generated automatically on CPU.
