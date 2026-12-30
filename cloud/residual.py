"""Bounded fixed-checkpoint residual diagnostics in herschethan; no training."""
import datetime
import json
from pathlib import Path
import modal

ROOT=Path(__file__).resolve().parents[1] if modal.is_local() else Path('/app')
app=modal.App('looped-moe-residual-diagnostics')
volume=modal.Volume.from_name('looped-moe-training',create_if_missing=False)
image=(modal.Image.debian_slim(python_version='3.12')
       .uv_pip_install('torch==2.15.0','numpy==2.5.5','datasets==5.2.0','tokenizers==0.22.2','einops==0.8.2')
       .env({'PYTHONPATH':'/app','OMP_NUM_THREADS':'4'})
       .add_local_dir(ROOT/'looped_moe','/app/looped_moe',ignore=['__pycache__']))


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=32768,timeout=900,volumes={'/artifacts':volume})
def evaluate():
    from looped_moe.experiments.residual import run
    volume.reload();study=Path('/artifacts/studies/schedule-screening-20261217-070056')
    data=Path('/artifacts/datasets/five-domain-v1')
    run_id='residual-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
    output=study/'residual'/run_id
    try:
        print(f'Residual preflight: {run_id}; evaluation only, no optimizer updates',flush=True)
        pilot=run(study,data,output/'pilot',count=2,max_seconds=90)
        if not pilot['complete']:raise RuntimeError('Preflight did not complete all conditions; main sweep not started')
        result=run(study,data,output/'main',count=32,max_seconds=660)
        print(json.dumps(dict(output=str(output/'main'),**result)),flush=True)
        return dict(output=str(output/'main'),**result)
    finally:volume.commit()
