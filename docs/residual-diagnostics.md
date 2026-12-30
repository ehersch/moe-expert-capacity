# Residual dynamics and routing diversity: fixed-checkpoint experiment

## Research question

Does attention inserted between shared MoE updates change routing through
productive contextual refinement, or through changes that do not help prediction?
The motivating observation is specific: AM A A AM had lower expert overlap than
AM AM but worse prediction. AAM AAM did not show the same diversity increase.
Do not turn that observation into a universal monotonic relationship.

“Useful representation change” is not an independently measured quantity yet.
Defining it as “a change that improves loss” would make the hypothesis circular.
This experiment therefore predefines measurable residual signals and tests their
relationships with a separate outcome: final next-token NLL on fresh documents.
Residual magnitude, cosine similarity, attention entropy and a logit lens are
candidate diagnostics, not direct measurements of information content.

## Saved models and fresh examples

Use the three completed last checkpoints from
`studies/schedule-screening-20261217-070056` on Volume `looped-moe-training` in
workspace `herschethan`. Each saw 10M tokens from matched initialization and order.
Those source training runs were **token-matched, not FLOP-matched**. Comparisons
between their native residual trajectories are descriptive, not a compute-matched
architecture comparison.

Before evaluation, verify checkpoint SHA256 hashes against the existing comparison
manifest, and verify each checkpoint's exact tokenizer identity. Select 32 new
reserved documents per domain, seed 1729, 128 targets per document. Exclude:

- All 40 original discovery-probe documents.
- All 160 documents from the previous trained-checkpoint comparison.
- Every document used in the original whole-cache validation, including partially
  consumed final documents (conservatively exclude each whole document).

Validation cache construction uses the prefix of the globally deduplicated
reserved-document list. Its recorded validation-document counts are knowledge 2,
programming 7, mathematics 10, stories 95, education 24. The sampler excludes these
prefixes before length filtering. A local eligibility check found 32 eligible new
documents for every domain. All source training excludes the full reserved hash
set; no new training data is collected or tokenized here. Exact hash separation
does not guarantee absence of near-duplicates or shared phrases.

Every condition scores the same 160 document prefixes. Record identities, exclusion
hashes and sampling metadata. The original choices of model/schedule were informed
by previous validation; do not describe this as a final untouched task benchmark.

## Eleven predeclared conditions

First measure the three native checkpoints: AM AM, AM A A AM, AAM AAM. Then use
only the fixed AM A A AM checkpoint for causal sensitivity interventions:

| Scope | Attention updates scaled | Alpha values |
| --- | --- | --- |
| Gap | Attention-only passes 2 and 3 | 0, 0.25, 0.5, 0.75, 1, 1.25 |
| Matched control | Attention on MoE-containing passes 1 and 4 | 0, 0.5, 1, 1.25 |

Both scopes affect 16 attention residual updates (8 physical blocks × 2 passes).
Alpha 1 is the same native checkpoint and is shared between the two scopes.
There are three native conditions and eight non-native interventions, 11 total.
All MoE calls, router rules, expert weights, normalization and the readout remain
unchanged. Scale the attention output before residual addition; never scale the
entire residual state. Alpha 0 removes the *effect* of those attention updates,
but still computes them.

**Within the AM A A AM model, every scaling condition executes all the same
attention and MoE calls.** The intervention therefore holds branch compute fixed
rather than giving one condition more passes. Diagnostic QK reconstruction and
all other telemetry are also performed in every condition. These are matched
inference-operation sensitivity tests, not new FLOP-matched training runs and
not latency benchmarks. Future training comparisons must explicitly count/profile
forward+backward FLOPs, and allocate tokens/updates against the same total budget.
GPU time or the count of active experts alone is not that FLOP count.

Primary outcome, fixed before scoring: final mean NLL for gap alpha 0.5 minus
native alpha 1, on the paired fresh documents. A secondary specificity check is
that gap-half-scale effect minus the matched-control-half-scale effect. Other
alpha values are exploratory dose-response measurements; do not select the most
favorable alpha and call it a prespecified successful experiment.

## Measurements at every executed residual branch

Record per-token values before and after each attention and MoE update:

- Residual RMS, feature mean, and feature variance.
- Raw branch-output RMS and actually applied update RMS.
- Applied update RMS divided by pre-update residual RMS.
- Pre/post state cosine and update/residual cosine.
- Full-router entropy, top-k mass and selected experts at actual MoE calls.
- Attention entropy, normalized by log(available causal keys), and variation across
  heads, at actual attention calls.

Normalized attention entropy is undefined at the first position, where only one
key is available; store NaN, not a fabricated zero. Reconstruct QK probabilities
with an explicit causal mask solely for diagnostics, leaving native SDPA untouched.
This instrumentation changes runtime and must not be used for latency claims.
Inapplicable branch metrics and undefined zero-vector cosines are NaN in NPZ;
JSON summaries use null. A zero applied update is a real zero, not missing data.

Also save routing overlap/unique experts across the two MoE calls, final token
losses, and the RMS ratio/cosine across the gap between whole-core MoE passes.
Each native condition also checks its first instrumented batch against an
uninstrumented forward (FP32 tolerances 1e-5 relative / 1e-6 absolute), recording
the maximum logit difference; a failed check aborts evaluation.

The final head applied at intermediate pass boundaries supplies a logit-lens
loss diagnostic. Intermediate states were not trained to use that readout, so
this is not proof of retained/lost information or a trained early-exit result.

Use paired document-level NLL differences and bootstrap uncertainty. Do not treat
128 neighboring tokens or multiple physical layers from one document as
independent experimental replicates. Aggregate across domains with equal document
counts; report domain breakdowns. Intervals for the alpha sweep are exploratory
and pointwise, not an across-seed or multiple-comparison guarantee.

## What would change our interpretation?

- Lowering gap attention scale reduces residual growth and improves final loss,
  with a different effect from the equal-sized control: evidence consistent with
  harmful intervening-update accumulation. It still does not prove norm growth
  is the sole causal mediator.
- Diversity changes without a loss benefit: additional evidence against optimizing
  diversity as an end in itself.
- Scaling attention on any pass helps similarly: a generic residual-scale or
  optimization mismatch is more plausible than a gap-specific explanation.
- Large norm changes without corresponding loss changes: RMS alone was not a
  useful diagnostic in this setting.
- No interpretable effect: report that outcome rather than declaring instability.

Do not infer “useful versus unproductive information” from cosine, entropy or RMS
alone. A follow-up trained residual-scaling study would require matched training
FLOPs, fresh budget approval and multiple seeds; this evaluator does not do it.

## Local checks and bounded cloud command

`tests/test_residual.py` checks native output parity and unchanged weights, zero-gap
updates matching two full passes with the same checkpoint, intervention scope,
causal entropy normalization, hook cleanup after errors, fresh sampling and a full
11-condition offline fixture. The complete local suite has 21 tests.

**No cloud job is started by adding this experiment.** Proposed command, only
after deciding to launch:

```sh
uv run --extra cloud modal run --profile herschethan --detach cloud/residual.py::evaluate
```

One A100 80GB invocation, 4 CPU cores, 32 GiB RAM; hard limit 900 seconds, no automatic
continuation. A two-document-per-domain instrumentation preflight has a 90-second
soft budget; the 32-document main sweep has 660 seconds. A failed/incomplete
preflight prevents the main sweep. Preflight uses a prefix of the predetermined
main sample and is only an instrumentation check; no condition selection is made
from its results.

At the checked rate of $3.1352/hour, 15 minutes of configured resources is about
**$0.78 before startup, storage, credits and other workspace activity**. This is
not an account-level billing cap. If the sweep stops, publish only conditions
that scored every document and explicitly record incomplete status.

Artifacts go to the source study's `residual/residual-<UTC timestamp>/{pilot,main}`
directories on the same Volume. Each completed condition writes JSON with trace,
per-document NLL/diagnostics and effects versus its own native model, plus raw NPZ
arrays. The manifest records weights/data/code hashes and all predeclared choices.
No optimizer is constructed and no model weights are changed.

After download, render locally without GPU compute:

```sh
uv run --extra study python -m looped_moe.experiments.plot_residual PATH_TO_MAIN_RESULTS
```

Plots cover branch residual trajectories, normalized attention entropy, the
intermediate-head diagnostic, and paired scale effects on loss/diversity/gap RMS.
Review effects and controls before proposing any further training.
