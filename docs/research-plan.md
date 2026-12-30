# Decoupling attention and expert recurrence

## Measured starting point

The [saved findings and takeaways](ablation-findings.md) summarize the completed
29-condition checkpoint ablation. Two complete passes had better loss and lower
latency than either alternate-MoE skipping intervention. These were inference-only
changes, not separately trained architectures. The immediate training comparison
should include full three-pass, alternating three-pass, and two-pass baselines.

## Question and hypothesis

Can additional attention computation between expert invocations preserve language
modeling quality while reducing expert compute? A possible mechanism is that
context mixing changes the hidden states enough to make the next routed update
more useful. This is a hypothesis, not a conclusion from the current checkpoint.

The trainer runs attention and MoE on every pass. The [checkpoint evaluator](ablation-evaluation.md)
now supports inference-only skipping schedules, execution traces and loop-specific
expert removals, with missing routing diagnostics on skipped passes. Static training-time schedules are now implemented in the
[paired 10M-token screen](training-screening.md); learned execution gates remain future work.

## Static schedules first

Let A denote the normalized attention residual update and M the normalized MoE
residual update, including their existing dropout. All A calls reuse the same
attention parameters for a given physical layer; all M calls reuse that layer's
router and expert bank. Omitting M skips its entire residual branch; it does not
replace it with a dense FFN. Keep token embeddings outside the recurrent core.

| Variant | Per-block operation sequence | A calls | M calls |
| --- | --- | ---: | ---: |
| Full baseline | AM AM AM AM | 4 | 4 |
| Alternating, ends with A | AM A AM A | 4 | 2 |
| Alternating, ends with M | A AM A AM | 4 | 2 |
| Front-loaded experts | AM AM A A | 4 | 2 |
| Short baseline | AM AM | 2 | 2 |
| Attention only | A A A A | 4 | 0 |

`AAM AAM` has the same flattened single-block operation sequence as
`A AM A AM`; do not count these as distinct architectures merely because they
are grouped differently. In an eight-block core, repeating the entire stack and
repeating individual sublayers give different execution orders. Define the unit
of recurrence explicitly, save the full trace, and count calls per physical block.
Do not silently switch the recurrence unit between baselines.

The two alternating phases control whether the readout immediately follows A or
M. Compare top-4 experts on two M calls with top-2 experts on four M calls as a
secondary active-expert-budget control. This matches the count of expert MLP
applications, not necessarily total FLOPs or latency: router/normalization work
and hardware utilization differ. The attention-only control retains the same
stored bank for an intervention, but a separately trained attention-only model
should report both stored and actually used parameter counts.

## Measurements and controls

1. Use the saved checkpoint for inference-time schedule sensitivity first. Label
   this as an intervention on a model trained with full AM passes; a loss increase
   does not establish that training the scheduled architecture would fail.
2. Train fresh static full/alternating models with the same initial shared weights,
   tokenizer, source revisions, held-out documents, data order and token budget.
   Report equal-token and equal-measured-compute comparisons separately.
3. Measure validation loss/BPB by source, training/inference throughput, memory,
   actual attention/MoE calls, routing entropy and selected probability mass.
   Compute full-router entropy before top-k; entropy among selected experts alone
   does not describe the full distribution.
4. Track per-token expert overlap, unique experts visited, hidden-state changes,
   and output-distribution changes across successive **M invocations**. If M is
   skipped, there is no routing decision for that pass; record missing values,
   not synthetic zero entropy or artificial identical selections.
5. Divide auxiliary routing losses by the number of executed MoE updates, not
   the number of attention passes. Define the zero-M case without empty stacks
   or division by zero. Measure residual and hidden-state norms for stability.
6. Use disjoint document samples for choosing candidate experts and confirming
   expert-removal effects. Bootstrap paired effects over documents. Add multiple
   seeds after a promising pilot; do not make a novelty claim from one small run.

Contextual retrieval or multi-hop tasks can be useful secondary evaluations once
the basic language-modeling comparison is stable. Do not infer reasoning gains
from source-domain BPB alone. A learned binary gate or early-exit policy is a
later experiment after static scheduling has a clear quality/compute trade-off.

## Related work and limits on novelty

- [How to Loop Your Transformer](https://arxiv.org/abs/2610.40325) studies which
  parts of dense transformers to loop and their parameter/compute trade-offs.
- [A Controlled Study of Attention-Only Transformers](https://arxiv.org/abs/2607.18363)
  separates parameter, depth and compute comparisons when removing FFNs.
- [Improving Transformer Models by Reordering their Sublayers](https://aclanthology.org/2020.acl-main.270/)
  establishes sublayer ordering as an empirical design choice.
- [Looping Beyond Twice](https://arxiv.org/abs/2610.01153) studies stability and
  repeated expert selection in recurrent MoE computation.

These establish nearby research, not proof that this exact experiment is new.
The contribution to seek is a reproducible account of how asymmetric recurrence
changes model quality, cost and routing behavior. Recheck the full related work
before claiming priority. The supplied feedback informed this plan; its proposed
mechanism and novelty assessments remain unverified hypotheses.

## Immediate deliverables

The inference-only runner and offline tests now cover unchanged baseline behavior,
all-attention execution, skipped-router values, loop-specific expert removal and
checkpoint identity. Analyze its paired held-out results first. Persistent training-time schedule configuration and its gradient/causality/resume
tests are now implemented for the matched fresh-training experiment. No retraining is performed by the
checkpoint evaluator.


## Next diagnostic: residual dynamics

The [fixed-checkpoint residual experiment](residual-diagnostics.md) operationalizes
the routing-diversity hypothesis without equating RMS/cosine to information.
It predefines gap attention scaling, matched control scaling, fresh document
exclusions and final prediction loss as the primary outcome. This stage requires
no retraining and makes no matched-training-FLOP architecture claim.
