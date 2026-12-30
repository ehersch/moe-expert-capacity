# Per-step expert routing history

Training records `routing_history.jsonl` by default, one row per completed optimizer
update, covering every accumulation microbatch. Set
`training.routing_history_every_step` to false to disable it. This applies to runs
through `looped_moe.train.run`, including the depth/width study variants.

Rows contain optimizer step, cumulative training tokens, per-domain valid target
counts and LM loss sums, and per-domain/per-effective-depth/per-expert selection
counts, full router probability sums, and selected gate sums. Router entropy sums
are recorded by domain/depth. Counts exclude padding/ignored targets. Sums permit
exact token-weighted aggregation into larger time windows later.

`routing_history_metadata.json` describes axes and execution order. Effective depth
is loop-major even for block-local recurrence. Independent expert banks remain
separate by depth. `executed_depths` masks attention-only passes. A domain with no
valid tokens in an update has no observation: do not interpret its zero raw counts
as zero selection frequency. No individual token IDs or logits are stored.

Render plots and a tidy CSV with:

```sh
python -m looped_moe.experiments.plot_routing_history RUN_DIRECTORY
```

`routing_plots/` contains an expert-by-step heatmap and individual expert line
curves for each domain and executed depth, plus `expert_timeseries.csv`. All
selection plots use a fixed 0–1 scale, actual optimizer steps, and unsmoothed data.
Missing domain observations appear as gaps. Frequency is selections divided by
valid domain tokens, so expert frequencies sum to top-k, not one. CSV also exports
mean router probability and mean gate weight conditional on selection.

These are observations of changing training batches, before each weight update.
Periodic fixed held-out probes in `experiments/measurements.jsonl` remain necessary
for comparisons on identical text over time. Those probes also retain activation
RMS, per-domain gradients and optional expert-removal measurements. With experiment
collectors enabled, training gradient norms are already saved every update; they
represent the mixed-domain objective, not individual-domain gradients. Full
held-out probes and causal ablations are not run every step.

On checkpoint resume, history after the restored step is discarded before append,
including an incomplete trailing write. Fresh runs reset this history. Enabling
history when resuming an older run cannot recover earlier missing measurements.
Aggregation adds device work, a detached per-token loss computation and one disk
append per step; benchmark overhead before large runs. This instrumentation does
not launch training or implement heterogeneous/always-on experts by itself.
