# MoE expert capacity

I trained small mixture-of-experts models to see how expert size affects learning
and routing. Do larger experts become useful generalists? Does the router learn
to send them every token?

This repository contains the code and measurements for
[Tinkering with mixture-of-experts models](https://ehersch.github.io/moe-expert-capacity/).

## What I found

Mixed-size experts beat an equal-parameter uniform model in all three seeds,
with roughly the same measured prefill latency. Large experts attract more
traffic early in training, then move closer to balanced selection. They contribute
much larger outputs than their selection frequency suggests, and reducing those
outputs hurts predictions. They do not become always on in these runs.

| Model | Expert widths per layer | Parameters | Validation loss ± SD | 8×512 prefill ms |
| --- | --- | ---: | ---: | ---: |
| Normal | 16 × 512 | 84,386,432 | 4.6189 ± 0.0234 | 61.34 |
| Uniform control | 16 × 640 | 101,180,032 | 4.5834 ± 0.0153 | 61.61 |
| Mixed sizes | 12 × 512 + 4 × 1024 | 101,180,032 | 4.5673 ± 0.0123 | 61.49 |
| Shared large | Mixed bank; one always on | 101,180,032 | 4.5267 ± 0.0042 | 64.06 |

I trained each model for 1,000 updates across seeds 42, 43 and 44, using the same
10M-token corpus drawn from Wikipedia, StarCoderData Python, OpenWebMath,
TinyStories and FineWeb-Edu. Each run processes 32.76M target tokens, revisiting
the corpus. Loss is cross-entropy in nats/token; SD is across training seeds.

Latency measures BF16 prefill on one A100-80GB: eight sequences of 512 tokens.
Mixed and uniform are effectively tied. Shared-large has the lowest loss and
costs about 4% more latency. It also uses more active parameters and gives its
always-on expert weight 1, so its gain combines capacity and weighting changes.
These results cover one model scale and a short training budget.

[Methods](docs/capacity-replication.md) ·
[Metrics](docs/validation-metrics.md) ·
[Output ablations](results/token_diagnostics/README.md)

## Run locally

Python 3.12+:

```sh
uv sync --extra study
uv run python -m unittest discover -s tests
```

The tests use small offline fixtures and cover model behavior, diagnostics and
checkpoint continuation.

## Reproduce the figures and training

```sh
uv run python scripts/plot_results.py
```

The plotter reads the measurements in `results/`.

```sh
uv run python scripts/prepare_run.py --seed 42 --output-dir runs/seed42
uv run python -m looped_moe.train --config runs/seed42/normal-config.json --prepare-only
uv run python -m looped_moe.train --config runs/seed42/normal-config.json --max-steps 1000
```

Repeat training with `uniform_capacity-config.json`, `mixed-config.json` and
`shared_large-config.json`, then seeds 43 and 44. Dataset preparation requires
access to the source datasets. To resume a saved run, add
`--resume runs/seed42/normal/last.pt` to the training command.

![Validation by seed](results/figures/validation-by-seed.png)

## Code

- `looped_moe/`: model, router, trainer and diagnostics.
- `configs/`: model and experiment settings.
- `results/`: measurements and figures.
- `docs/`: methods, routing schema and metric definitions.
- `cloud/`: Modal launchers using my existing volumes and archived checkpoints.
- `tests/`: offline checks.

The model uses eight blocks, dimension 512, top-4 routing over 16 experts,
RMSNorm and GELU. The Python package is named `looped_moe`.
See [provenance](PROVENANCE.md) for its history.
