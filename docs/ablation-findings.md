# Findings before training alternate schedules

## Main result

**Skipping MoE reduced forward latency but did not improve prediction quality.**
The simple two-pass baseline had both lower loss and lower median latency than
either three-pass MoE-skipping intervention on this checkpoint and sample.

| Execution | Schedule | Loss, nats/token ↓ | Delta from full model | Median batch latency ↓ |
| --- | --- | ---: | ---: | ---: |
| Full three passes | AM AM AM | **4.71575** | — | 71.11 ms |
| Skip middle-pass MoE | AM A AM | 4.84310 | +0.12735 | 49.13 ms |
| Skip final-pass MoE | AM AM A | 4.83362 | +0.11787 | 49.10 ms |
| Two complete passes | AM AM | **4.79988** | +0.08413 | **47.54 ms** |
| Attention only | A A A | 8.06186 | +3.34611 | 5.30 ms |

A denotes attention and M denotes the expert feed-forward update. These schedules
apply across passes through the same eight-block core; they do not mean the model
has only one physical attention layer. Omitting M skips the entire FFN residual
branch on that pass, without replacing it with a dense FFN.

Relative to three full passes, omitting the middle or final MoE pass reduced median
forward latency by about 31%. Two full passes reduced it by about 33% with a smaller
loss penalty. In this experiment, the additional attention-only pass did not earn
its computation. The attention-only control was fast but substantially worse.

## What was actually evaluated

This was **one trained checkpoint evaluated under different interventions**, not
29 separately trained architectures. There were no gradient updates, optimizer
steps, new training runs, or changes to stored model weights.

The checkpoint is an 84,386,432-parameter top-4-of-16 MoE with eight shared blocks
executed three times. It was trained with attention and MoE on every pass and
stopped at its time limit after 39,877,120 tokens (1,217 updates), short of the
requested 50M. The model was not trained to omit expert updates.

The evaluation completed all 29 conditions in FP32 with TF32 disabled:

- Five schedule conditions, including the full baseline and attention-only control.
- Twenty-four removals: six experts in physical layer 7, removed on loop 1, loop 2,
  loop 3, or all loops. Three were candidates from discovery and three were
  predeclared controls. IDs are zero based.

Every condition scored exactly the same 160 reserved documents: 32 per source,
128 targets per document, excluding the 40 discovery-probe documents. Sources
were Wikipedia, Python code, OpenWebMath, TinyStories and FineWeb-Edu. All sources
have equal token counts, so the table's mean domain loss equals overall
token-weighted loss. These are validation-document probes, not a new untouched
test benchmark or an evaluation of conversational ability.

Latency was measured separately with telemetry disabled: batches of four
128-token sequences, the same per-domain batches, three warmups, twelve complete
randomized paired rounds per domain, and CUDA synchronization on an A100 80GB.
These measurements describe this implementation's forward latency, not generation
throughput or an architecture-independent FLOP comparison.

[Detailed report and figures](../results/ablations/confirmatory-fp32-20261217-063256/README.md) ·
[Collection protocol](ablation-evaluation.md)

## Router reuse did not mean sharper probabilities

| Pass | Full-router entropy ↑ | Top-4 probability mass | Overlap with previous executed MoE pass |
| --- | ---: | ---: | ---: |
| 1 | 2.1426 nats | 64.68% | — |
| 2 | 2.2106 nats | 62.71% | 68.64% |
| 3 | 2.3020 nats | 59.46% | 81.44% |

Expert selection became more stable while the probability distribution became
**flatter on average**. Higher entropy and lower top-4 mass contradict the claim
that the measured increase in overlap demonstrated increasingly spiky routing.
The same experts can keep their top-k ranks even as probability gaps shrink.
These are averages across documents, tokens and physical layers; individual
layers may behave differently.

Reuse alone does not establish wasted computation. An expert with shared weights
can still compute different outputs from changed hidden states. These data also
do not yet establish that overlap predicts when to exit: that requires relating
per-token overlap to marginal loss improvement and comparing alternative signals.

## Expert-removal takeaways

All-loop removal at physical layer 7 produced these target-source effects:

| Candidate | Source | Delta loss | Pointwise paired-document 95% bootstrap interval |
| --- | --- | ---: | --- |
| Expert 7 | Python | +0.04827 | [+0.03902, +0.05727] |
| Expert 13 | Stories | +0.03955 | [+0.02999, +0.05007] |
| Expert 6 | Mathematics | +0.00581 | [+0.00243, +0.00959] |

- **Expert 7 has the clearest source-specific contribution.** Its Python effect
  was much larger than its effects on the other four sources and larger than
  those of the predeclared code controls in this sample.
- **Expert 13 is useful for stories, but not uniquely so.** Control expert 0 had
  a larger story effect, about +0.0615 nats/token. Routing preference did not identify
  a uniquely responsible story expert.
- **The math result is weaker.** Expert 6's effect was small, its individual-loop
  math intervals included zero, and control expert 2 had a larger all-loop math
  effect, about +0.0126 nats/token.
- **Loop contributions are not additive.** Removing an expert from all passes can
  have a larger effect than summing separate single-pass removals. Representations
  and downstream routing change, so this is not an additive attribution scheme.

The interventions preserve selected gate weights without reassignment or
renormalization. Later layers can reroute after an earlier intervention. Controls
were predeclared rather than activation-matched; lexical/contextual explanations
still need investigation. The 2,000-resample paired-document intervals are
pointwise, without multiple-comparison correction. This is exploratory evidence
from one checkpoint/seed, not a general claim of neatly separated domain experts.

## What the skipping result establishes—and what it does not

The measured quality/latency trade-off favors simple two-pass execution over
these alternate-MoE interventions. That is a useful negative result and a concrete
baseline for the proposed architecture.

It does **not** show that a model trained with alternating MoE would fail. Skipping
changes the execution pattern the checkpoint learned to expect. Training could
adapt the attention, experts, routers and normalization to that pattern. Conversely,
training success cannot be assumed merely because a schedule is cheaper.

An alternating architecture should therefore be compared against **two complete
passes**, not only against the full three-pass model or against untrained skipping.
A useful result would improve the measured quality/compute trade-off over that
short baseline, rather than simply recovering some loss from an inference mismatch.

## Next experiment: matched small training runs

Before launching anything, implement persistent training-time schedules and tests
for execution traces, gradients, skipped routing diagnostics, zero-MoE behavior,
auxiliary-loss normalization, causality and checkpoint/resume identity.

Then screen three fresh runs, initially 10M training tokens per variant:

1. Full baseline: AM AM AM.
2. Alternating: AM A AM.
3. Short baseline: AM AM.

Start from identical shared weights. Use the same tokenizer, source revisions,
training examples/order, held-out samples, optimizer settings and token budget.
Average routing auxiliary losses over **executed MoE calls**, so skipping does not
silently change their effective scale. Preserve missing routing entries on skipped
passes instead of inventing zero-valued measurements.

Report equal-token comparisons and actual training/inference time separately;
then add a matched-compute comparison. Record training time both with and without
periodic evaluation overhead. Use multiple held-out documents per source and
predeclare the primary metric rather than selecting the most favorable domain.

Ten million tokens and one seed are a screening experiment, not a final architecture
comparison. Extend promising variants toward 50M tokens and repeat with additional
seeds before making a broad claim. Keep the model size and five-source mixture
fixed during this comparison so schedule changes remain interpretable. More
ambitious four-pass or learned-gating experiments come later.

**No new training was launched for this write-up.** Set the runtime/spending
budget before starting the matched runs.


## Follow-up implementation

The [matched training screen](training-screening.md) now implements persistent
whole-core schedules and the required tests. Its revised three-variant shortlist
is `AM AM`, `AM A A AM`, and `A AM A AM`, each with 10M target tokens and common
initial weights/data order. The inference-only results above remain unchanged.
