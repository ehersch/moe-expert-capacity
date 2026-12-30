# Routing diagnostics

`collect.py` measures per-domain routing frequencies, gates, activations, LM-only
probe gradients and expert-removal effects. Training gradient norms include the
auxiliary routing losses and are measured before clipping. For looped models,
activation/routing arrays index effective depth; shared gradients and ablations
index physical layers. Existing ablations remove an expert on all passes.

[Preserved results](../../results/routing-50m-20261216-044547/README.md) include
raw probe measurements and document hashes. The run stopped at its time limit,
so no ablation measurements were collected. Missing values must not be treated
as measured zero.

[Research design](../../docs/research-plan.md) describes the proposed asymmetric
schedules and required diagnostic changes. [Next experiments](../../docs/next-experiments.md)
prioritizes analysis and interventions before additional training.

Per-update training routing is captured by default, independently of probe intervals.
See [routing history](../../docs/routing-history.md) for the raw schema, per-dataset
selection heatmaps and expert line charts, CSV export and resume behavior.
