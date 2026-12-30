"""Download completed diagnostic reports only; no checkpoints or token arrays."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import modal


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id');args=parser.parse_args()
    if not re.fullmatch(r'token-difficulty-\d{8}-\d{6}',args.run_id):raise ValueError('Invalid run ID')
    group='capacity-replication-20261230-002952';remote=f'studies/{group}/followups/{args.run_id}'
    root=Path(__file__).resolve().parents[1]/'results/capacity'/group/'followups'/args.run_id
    volume=modal.Volume.from_name('looped-moe-training')
    budget=json.loads(b''.join(volume.read_file(remote+'/budget.json')))
    if not budget['complete'] or not budget['report']['complete']:raise ValueError('Diagnostic report not complete')
    paths=['budget.json','progress.json','protocol.json','summary.json','routing_information.json','token_difficulty.csv','paired_ablation.csv','plots/index.html']
    for name in ['difficulty_routing','difficulty_contribution','per_layer_routing','paired_ablation_effects','layer_ablation_atlas']:
        paths.extend(f'plots/{name}.{extension}' for extension in ['png','svg'])
    def fetch(path):
        data=b''.join(volume.read_file(remote+'/'+path));target=root/path;target.parent.mkdir(parents=True,exist_ok=True)
        if path.endswith('.json'):json.loads(data)
        target.write_bytes(data);return len(data)
    with ThreadPoolExecutor(max_workers=6) as pool:sizes=list(pool.map(fetch,paths))
    print(f'Downloaded {len(paths)} report files ({sum(sizes):,} bytes) to {root}; raw arrays remain private on the Volume.')


if __name__=='__main__':main()
