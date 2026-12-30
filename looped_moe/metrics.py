"""Token-weighted validation cross-entropy, including historical metric logs."""
import json
import math
from pathlib import Path


def validation_loss(row, token_counts=None):
    """Mean target-token negative log-likelihood in nats; never relabel BPB."""
    if 'validation/loss' in row:
        value=float(row['validation/loss'])
        if not math.isfinite(value):raise ValueError('Nonfinite validation loss')
        return value
    domains=[key.split('/')[1] for key in row
             if key.startswith('validation/') and key.endswith('/loss') and len(key.split('/'))==3]
    if not domains:raise ValueError('No saved token cross-entropy; BPB alone cannot recover it')
    counts={domain:row.get(f'validation/{domain}/tokens',(token_counts or {}).get(domain)) for domain in domains}
    if any(count is None or count<=0 for count in counts.values()):
        raise ValueError('Validation target-token counts are required for weighted loss')
    return sum(float(row[f'validation/{d}/loss'])*counts[d] for d in domains)/sum(counts.values())


def read_metrics(path):
    """Read logs without mutation; old caches used fixed validation quotas/domain."""
    path=Path(path);rows=[json.loads(line) for line in path.read_text().splitlines()]
    config_path=path.parent/'config.json';counts=None
    if config_path.exists():
        data=json.loads(config_path.read_text()).get('data',{})
        quota=data.get('validation_tokens_per_domain')
        if quota is not None:counts={source['domain']:quota for source in data['sources']}
    for row in rows:
        if 'validation/loss' in row or 'validation/bpb' in row:
            row['validation/loss']=validation_loss(row,counts)
    return rows
