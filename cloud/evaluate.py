"""Bounded evaluation in herschethan; no training, tracking secrets or source downloads."""
import datetime
import json
from pathlib import Path
import sys

import modal

ROOT=Path(__file__).resolve().parents[1] if modal.is_local() else Path('/app')
app=modal.App('looped-moe-ablation')
volume=modal.Volume.from_name('looped-moe-evaluation',create_if_missing=False)
image=(modal.Image.debian_slim(python_version='3.12')
       .uv_pip_install('torch==2.15.0','numpy==2.5.5','datasets==5.2.0','tokenizers==0.22.2','einops==0.8.2')
       .env({'PYTHONPATH':'/app','OMP_NUM_THREADS':'4'})
       .add_local_dir(ROOT/'looped_moe','/app/looped_moe',ignore=['__pycache__']))


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=32768,timeout=900,
              volumes={'/artifacts':volume})
def evaluate(pilot:bool=False,precision:str='fp32'):
    from looped_moe.experiments.ablate import run
    volume.reload()
    run_id=('pilot-' if pilot else 'confirmatory-')+precision+'-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
    output=Path('/artifacts/results')/run_id
    print(f'Evaluation only: {run_id}, workspace herschethan expected; no optimizer updates',flush=True)
    try:
        result=run('/artifacts/inputs/routing-50m',output,precision=precision,
                   documents=2 if pilot else 32,max_seconds=180 if pilot else 660,
                   targeted=not pilot,timing_repeats=5 if pilot else 12)
        print(json.dumps(dict(output=str(output),**result)),flush=True)
        return dict(output=str(output),**result)
    finally:volume.commit()
