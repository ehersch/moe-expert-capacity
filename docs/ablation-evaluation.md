# Evaluation-only schedule and expert ablations

Use Modal workspace/profile **herschethan**. No training or optimizer step is
performed. This evaluates interventions on the existing three-loop full-MoE
checkpoint; it is not a comparison of separately trained architectures.

## Matched inputs and experimental units

The input checkpoint is the last saved state of
`routing-50m-20261216-044547` (39,877,120 target tokens, 1,217 updates).
The exact tokenizer, held-out document file and discovery probe hashes are copied
from the original workspace. SHA256 hashes and checkpoint config/source revisions
are included in each run manifest. Evaluation does not require training corpora,
Hugging Face tokens or W&B secrets.

Select 32 distinct reserved documents per source, seed 20261217. Exclude all 40
original discovery documents across all sources, and skip documents shorter than
129 tokens. Score the same first 128 targets of every chosen document under every
condition. Save document identities, counts, NLL sums, byte counts and per-token
arrays. The fixed-prefix length filter limits generalization to shorter examples.
These are reserved validation documents, not a newly collected untouched test set.

Candidate experts were selected on discovery probes. Controls 0, 1 and 2 were
predeclared without inspecting the new sample; they are not activation-matched
controls. This is a small exploratory study with document uncertainty, not a
confirmation of statistical significance across dozens of comparisons.

## Conditions

- Baseline: full AM on all three passes.
- Skip the middle pass's MoE (AM, A, AM).
- Skip the final pass's MoE (AM, AM, A).
- Two complete passes (AM, AM).
- Attention only on all three passes (A, A, A).
- Physical layer 7: remove experts 7, 13 and 6, plus controls 0, 1 and 2. For each,
  remove its contribution on loop 1, loop 2, loop 3, or all loops: 24 interventions.

Passes traverse the entire eight-block core. A skipped MoE omits that branch
in every physical layer on that pass. Individual expert removals preserve the
selected gate weights; there is no reassignment or renormalization. Later routing
may respond to changed hidden states. Targeted ablations measure effects on all
five sources, not only the domain that motivated expert selection.

## Measurements

FP32 is the default, with CUDA TF32 disabled. Save full-router entropy, top-k
probability mass, selections, final token losses, per-boundary token losses and
output entropy/JS divergence, and hidden-state cosine changes. Skipped MoE entries
are selections=-1 and entropy/mass=NaN in NPZ; undefined first-boundary comparisons
are NaN. Compare routing overlap across consecutive *executed* MoE invocations.
The model weights and state-dictionary keys are unchanged.

Report paired document-bootstrap 95% **pointwise** delta-loss intervals with
2,000 seeded resamples. These intervals do not adjust for multiple comparisons;
do not label individual experts significant solely because an interval excludes
zero. BPB uses summed NLL divided by summed target byte counts, not an unweighted
average of document BPB. Bootstrap sampling pairs condition and baseline by hash.

Latency is measured separately with telemetry disabled, three warmups and twelve
randomly interleaved repeats per schedule per domain, with CUDA synchronization.
All schedules use the same per-domain batches and sequence length. Only complete,
balanced timing rounds are published; raw domain timings are retained. Save raw timing samples and document IDs.
This is short-context forward latency, not end-to-end generation throughput;
expert-removal quality runs are not used for performance claims.

## Workspace and bounded launch

Activate the requested profile:

```sh
modal profile activate herschethan
```

Evaluation Volume `looped-moe-evaluation` holds inputs under
`inputs/routing-50m/{last.pt,tokenizer.json,heldout.json,discovery_protocol.json}`.
Pilot (two documents per domain, schedule interventions only):

```sh
uv run --extra cloud modal run --profile herschethan --detach cloud/evaluate.py::evaluate --pilot
```

Main run (32 documents per domain, all 29 conditions):

```sh
uv run --extra cloud modal run --profile herschethan --detach cloud/evaluate.py::evaluate
```

Both use one A100 80GB, no retries requested, a 15-minute function limit, and no
automatic continuation. The pilot has a 180-second cooperative evaluation limit;
the main sweep 660 seconds. A condition is published only if all matched documents
were scored. Check `progress.json`: a runtime stop must not be reported as a full
sweep. GPU resource costs at the previously checked rates are under $1 per
15-minute invocation, excluding startup/storage and other account activity; this
is not a billing cap.

Results are committed to `results/<run-id>/` on the evaluation Volume, including
manifest, per-condition JSON/NPZ, timing, summary and progress. Download files into
an **existing local directory**, then plot locally:

```sh
uv run --extra study python -m looped_moe.experiments.plot_ablation PATH_TO_RESULTS
```

The figures separate schedule effects, expert removals, probability sharpness,
selection reuse, and quality/latency trade-offs. No missing condition is substituted
with zeros. Large skipping effects may reflect a training/inference mismatch;
small expert effects require controls and repeat evaluation before interpretation.


## Completed run and raw-data retrieval

[The completed FP32 report](../results/ablations/confirmatory-fp32-20261217-063256/README.md)
contains all 29 conditions on 160 matched documents. A two-document-per-domain
pilot completed before the full sweep. A first pilot failed before scoring because
the container lacked git; the provenance fallback was fixed before these results.

Raw NPZ arrays are kept locally and on the evaluation Volume but excluded from
Git; per-document JSON, summaries, plots and SHA256 artifact indices are tracked.
From a fresh clone, retrieve raw arrays without launching compute:

```sh
./scripts/fetch_ablation.sh confirmatory-fp32-20261217-063256
uv run --extra study python -m looped_moe.experiments.plot_ablation results/ablations/confirmatory-fp32-20261217-063256
```
