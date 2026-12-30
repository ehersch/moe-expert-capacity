# MoE expert capacity

Code and measurements for [Tinkering with mixture-of-experts models](https://ehersch.github.io/moe-expert-capacity/).

Do larger freely routed experts become shared generalists? This study compares
uniform experts, mixed-size experts and an explicitly shared expert at matched
stored parameter counts. It records routing by expert, dataset and optimizer step,
fixed-text output probes, validation cross-entropy, and native prefill latency.

## Results

Three training seeds (42, 43, 44), 1,000 optimizer steps each, five datasets:
Wikipedia, StarCoderData Python, OpenWebMath, TinyStories and FineWeb-Edu.
Each run presents 32,762,240 non-padding target tokens from the same 10M-token
cache. Quality is token cross-entropy in **nats/token**, lower is better.

| Model | Experts per layer | Parameters | Mean validation loss ± SD | 8×512 prefill ms |
| --- | --- | ---: | ---: | ---: |
| Normal | 16 × 512 | 84,386,432 | 4.6189 ± 0.0234 | 61.34 |
| Uniform control | 16 × 640 | 101,180,032 | 4.5834 ± 0.0153 | 61.61 |
| Mixed sizes | 12 × 512 + 4 × 1024 | 101,180,032 | 4.5673 ± 0.0123 | 61.49 |
| Shared large | Same mixed bank; one always on | 101,180,032 | 4.5267 ± 0.0042 | 64.06 |

Mixed sizes modestly improve loss in all three seeds with similar measured
latency. Large-expert routing peaks early and later becomes much closer to
balanced selection; large experts do not become always on. Shared-large has the
best loss, with more active parameters and higher latency. Its forced expert's
output also has weight 1, a difference from ordinary learned gate weighting.
These are early results at one small scale, not a causal explanation or a scaling claim.

Latency is native BF16 prefill on one A100-80GB session: `8×512` means eight
sequences of 512 input tokens, not 512 generated tokens. The table reports the
median of fifteen seed/domain case medians, with twelve randomized timed rounds
per case. The roughly 0.2% mixed/uniform difference is small; treat it as similar
speed. Stored parameters are matched, not realized active FLOPs.

## Install and test

Python 3.12+:

```sh
uv sync --extra study
uv run python -m unittest discover -s tests
```

Tests use tiny offline fixtures. They do not download training datasets, launch
Modal jobs, or spend GPU credits. The import package remains `looped_moe` to
preserve model/checkpoint compatibility.

## Rebuild the figures

```sh
uv run python scripts/plot_results.py
```

This reads the compact measurements under `results/` and regenerates all seven
published figures. No model checkpoint, training, inference, or remote volume is
needed. Data include per-seed loss curves, routing snapshots, common held-out
probe measurements and raw timing samples; no source corpus text or weights.

![Validation by seed](results/figures/validation-by-seed.png)

## Prepare a fresh matched experiment

```sh
uv run python scripts/prepare_run.py --seed 42 --output-dir runs/seed42
uv run python -m looped_moe.train --config runs/seed42/normal-config.json --prepare-only
uv run python -m looped_moe.train --config runs/seed42/normal-config.json --max-steps 1000
```

`prepare_run.py` creates all four model configs and matched initial weights on
CPU; it does not start training. The next command prepares the shared dataset
cache and tokenizer. The last command starts actual training on CUDA. Repeat it
with `uniform_capacity-config.json`, `mixed-config.json`, and
`shared_large-config.json`. Seeds 43/44 use their original counterbalanced large
expert IDs. Data preparation may require access to the underlying datasets and
an externally configured Hugging Face login. No credentials are stored here.

The cooperative runtime limit saves a resumable checkpoint if a worker is slow.
To finish the same run, preserve its config and supply the last checkpoint:

```sh
uv run python -m looped_moe.train --config runs/seed42/normal-config.json \
  --max-steps 1000 --resume runs/seed42/normal/last.pt
```

The eight-block model uses dimension 512, top-4 of 16 experts, learned absolute
positional embeddings, pre-norm RMSNorm, GELU experts, AdamW, a balance loss and
router z-loss. The planned LR schedule spans 50M token presentations; stopping at
1,000 steps is a pause in that schedule, not a claim of convergence.

## Layout and provenance

- `looped_moe/`: model, routing, trainer, data preparation and diagnostics.
- `configs/`: experiment recipes, including mixed/shared/uniform configurations.
- `cloud/`: original bounded Modal launchers. These reference the author's
  existing volumes and archives; adapt them before use in another account.
- `tests/`: offline functional and resume checks.
- `results/`: portable measurements and figure exports for this post.
- `docs/`: experiment notes inherited from the larger research project.

See [PROVENANCE.md](PROVENANCE.md) for the source extraction and
[validation metric conventions](docs/validation-metrics.md). Original model
weights, optimizer states, corpora, account secrets and unrelated project
history are not included.

## Token difficulty and contribution follow-up

The bounded inference-only follow-up pairs fixed-reference token loss with expert
choices and output magnitudes, then tests one-layer large/small group removal and
half-scaling in saved mixed checkpoints. See [the protocol](docs/token-difficulty-diagnostics.md).
It includes checkpoint identity checks, document-paired uncertainty and automatic
CPU report generation. It does not start during installation or testing; the
original Modal entrypoint requires the author's existing checkpoint Volume.

The completed follow-up evaluated 12 checkpoints and 120 paired conditions in a
543-second GPU call, with $1.52 conservative accounting including overhead
reserve. [Results and limitations](results/token_diagnostics/README.md) and
[the five-figure gallery](results/token_diagnostics/plots/index.html) are included.

[Detached-run handoff and persisted artifact locations](docs/away-handoff-20261230.md).
