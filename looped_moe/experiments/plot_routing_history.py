"""Render per-step routing heatmaps, expert curves and a tidy CSV without smoothing.

python -m looped_moe.experiments.plot_routing_history RUN_DIRECTORY
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(directory):
    directory = Path(directory)
    metadata = json.loads((directory / 'routing_history_metadata.json').read_text())
    rows = [json.loads(line) for line in (directory / 'routing_history.jsonl').read_text().splitlines()]
    if not rows:
        raise ValueError('No completed training steps in routing history')
    steps = np.array([r['step'] for r in rows])
    if np.any(np.diff(steps) <= 0):
        raise ValueError('Steps must be strictly increasing')
    counts = np.array([r['selection_count'] for r in rows], dtype=float)
    tokens = np.array([r['valid_tokens'] for r in rows], dtype=float)
    executed = np.array([r['executed_depths'] for r in rows])
    denominator = tokens[:, :, None, None]
    frequency = np.divide(counts, denominator, out=np.full_like(counts, np.nan), where=denominator > 0)
    frequency = np.where(executed[:, None, :, None], frequency, np.nan)
    output = directory / 'routing_plots'
    output.mkdir(exist_ok=True)
    # Cell edges retain actual step spacing, including gaps in old/resumed histories.
    edges = np.r_[steps[0] - .5, (steps[:-1] + steps[1:]) / 2, steps[-1] + .5]
    with (output / 'expert_timeseries.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['step', 'tokens_seen', 'domain', 'depth', 'expert', 'valid_tokens',
                         'selection_count', 'selection_frequency', 'router_probability_mean', 'selected_gate_mean'])
        for t, row in enumerate(rows):
            for d, domain in enumerate(metadata['domains']):
                for depth in range(counts.shape[2]):
                    if not executed[t, depth]:
                        continue
                    for expert in range(counts.shape[3]):
                        n = tokens[t, d]
                        count = counts[t, d, depth, expert]
                        writer.writerow([row['step'], row['tokens_seen'], domain, depth, expert, int(n), int(count),
                                         frequency[t, d, depth, expert] if n else '',
                                         row['router_probability_sum'][d][depth][expert] / n if n else '',
                                         row['selected_gate_sum'][d][depth][expert] / count if count else ''])
    for d, domain in enumerate(metadata['domains']):
        for depth in range(counts.shape[2]):
            if not executed[:, depth].any():
                continue
            values = frequency[:, d, depth]
            fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True, sharex=True)
            image = axes[0].pcolormesh(edges, np.arange(values.shape[1] + 1) - .5,
                                     values.T, vmin=0, vmax=1, shading='flat', cmap='viridis')
            fig.colorbar(image, ax=axes[0], label='Fraction of valid tokens selecting expert')
            axes[0].set_ylabel('Expert')
            for expert in range(values.shape[1]):
                axes[1].plot(steps, values[:, expert], label=str(expert), linewidth=1)
            axes[1].set(xlabel='Optimizer step', ylabel='Selection frequency', ylim=(0, 1))
            axes[1].legend(title='Expert', ncol=8, fontsize=7)
            fig.suptitle(f'{domain} — effective depth {depth} — training batches')
            fig.savefig(output / f'domain_{d:02d}_depth_{depth:03d}.png', dpi=160)
            plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    print(render(parser.parse_args().directory))


if __name__ == '__main__':
    main()
