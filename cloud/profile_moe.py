"""One bounded same-GPU profiling job; no training or continuation."""
import datetime
import json
from pathlib import Path
import modal

ROOT=Path(__file__).resolve().parents[1] if modal.is_local() else Path('/app')
app=modal.App('looped-moe-inference-profiling')
volume=modal.Volume.from_name('looped-moe-training',create_if_missing=False)
image=(modal.Image.debian_slim(python_version='3.12')
       .uv_pip_install('torch==2.15.0','numpy==2.5.5','datasets==5.2.0','tokenizers==0.22.2','einops==0.8.2')
       .env({'PYTHONPATH':'/app','OMP_NUM_THREADS':'4'})
       .add_local_dir(ROOT/'looped_moe','/app/looped_moe',ignore=['__pycache__']))


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=32768,timeout=600,volumes={'/artifacts':volume})
def profile():
    from looped_moe.experiments.profile_moe import run
    volume.reload()
    study=Path('/artifacts/studies/depth-width-replication-20261223-041800-short-seed42')
    output=Path('/artifacts/profiling')/('moe-profile-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S'))
    print('Inference profiling only; 10-minute hard limit, 420-second work limit, no continuation',flush=True)
    try:
        result=run(study,'/artifacts/datasets/five-domain-v1',output,max_seconds=420)
        print(json.dumps(dict(output=str(output),**result)),flush=True)
        return dict(output=str(output),**result)
    finally:volume.commit()
