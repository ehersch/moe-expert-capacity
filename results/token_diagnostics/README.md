# Token difficulty and contribution: completed follow-up

[Five-figure report](plots/index.html) · [Token difficulty CSV](token_difficulty.csv) ·
[Paired ablations CSV](paired_ablation.csv) · [Summary JSON](summary.json)

Completed 12 saved checkpoints and 120 paired output interventions in **543.0
seconds of GPU-call execution**. Report generation ran separately on CPU. The
additional scheduling allowance was $3; conservative accounting including a $1
overhead reserve is **$1.5159**, not an invoice. No new training was started.

## What the run tests

- A fixed seed-42 uniform checkpoint scores next-token loss on the same 32
  reserved documents per dataset, 128 targets/document. Five within-domain rank
  bins are reused for all tested models and interventions. This is reference
  surprisal, not a label of semantic or reasoning difficulty.
- Token-level records retain layer-specific selected expert IDs, selection counts,
  gate mass, raw-output energy and gated-output energy. Equal-sized models use
  the paired mixed model's four expert IDs as a control subset.
- In each mixed seed, one layer at a time has four large experts zeroed, one of
  three disjoint four-small groups zeroed, or large outputs scaled by 0.5. Gates
  and selections stay native in the intervened layer; downstream routes may change.

## Main observations

**Hard-token preference is seed-dependent.** For each of the five datasets,
large-expert selected-slot share increases from easiest to hardest quintile in
seeds 42 and 44 but decreases in seed 43. Mean increases across seeds are 2.26
percentage points for knowledge, 0.81 for programming, 1.11 for mathematics,
approximately zero for TinyStories, and 1.95 for education. These do not establish
a universal difficult-token role. The uniform paired-ID control is included in
the plots to expose preferences associated with the ID subset itself.

**The large contributions are useful to the existing checkpoints.** Mean loss
changes, averaging separate one-layer interventions across layers, seeds and
equally sized datasets:

| Intervention | All-token Δloss | Easiest-quintile Δloss | Hardest-quintile Δloss |
| --- | ---: | ---: | ---: |
| Remove four large | +0.20373 | +0.28566 | +0.05644 |
| Remove four small | +0.02636 | +0.03393 | +0.00668 |
| Half-scale large | +0.02490 | +0.03430 | +0.00384 |

Units are nats/target token; positive means worse. The small-group row averages
three disjoint controls. These controls match **number of experts**, not removed
parameters, energy or compute. This is not evidence of greater usefulness per
parameter. The mean describes eight separate one-layer interventions, not removal
from all layers simultaneously.

Half-scaling increases the layer-averaged loss for every seed/dataset pair
(15 of 15); individual layer/subset cases can differ. Disproportionate output
energy is therefore not automatically an error to correct by reducing amplitude.
Normalization or a new gating objective would need its own training comparison.

Loss damage is larger for the easiest reference tokens in this experiment.
Cross-entropy changes depend on baseline confidence and prediction correctness,
so this does not imply that large experts perform only easy computations.

## Verification and uncertainty

All 60 model/domain baseline losses match the prior identical fixed probes to
within **0.000001 nats/token** (maximum difference 0.0000004173). Checkpoint SHA256
identities and native model source hashes were verified before evaluation.

Paired document bootstrap intervals are retained for every layer/condition/domain
and easy/all/hard target subset. They describe held-out document uncertainty
within each checkpoint. Three training seeds are the replication units; tokens,
layers and conditions are not extra independent training seeds.

The report's entropy and mutual information use these 32-document probes. They
are separate from the larger full-validation-cache routing analysis in the blog.
Raw compressed arrays remain on the private Modal Volume. Only reports, summary
data, CSVs and figures were downloaded; no raw document text or model weights.

This follow-up addresses diagnostic gaps in the current runs. It does not test
whether longer training or larger models produce emergent always-on experts.

[Blog discussion](https://ehersch.github.io/moe-expert-capacity/#large-output-ablation). Rebuild its compact figure with `uv run python scripts/plot_blog_ablation.py`.
