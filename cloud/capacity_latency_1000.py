"""Bounded inference-only comparison of step-200 and step-1000 capacity weights."""
from pathlib import Path
import modal

ROOT=Path(__file__).resolve().parents[1] if modal.is_local() else Path('/app')
app=modal.App('looped-moe-capacity-latency-1000')
volume=modal.Volume.from_name('looped-moe-training',create_if_missing=False)
image=(modal.Image.debian_slim(python_version='3.12')
       .uv_pip_install('torch==2.15.0','numpy==2.5.5','datasets==5.2.0','tokenizers==0.22.2','einops==0.8.2')
       .env({'PYTHONPATH':'/app','OMP_NUM_THREADS':'4'})
       .add_local_dir(ROOT/'looped_moe','/app/looped_moe',ignore=['__pycache__']))


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=32768,timeout=600,
              volumes={'/artifacts':volume},retries=0)
def measure():
    import json
    from looped_moe.experiments.capacity_latency import benchmark
    volume.reload()
    study=Path('/artifacts/studies/expert-capacity-200-20261229-154429')
    progress=json.loads((study/'continuations/recovery_to_1000_20261229_181336/progress.json').read_text())
    if not progress['complete']:raise ValueError('Step-1000 recovery is incomplete')
    print('Inference only; paired steps 200/1000, 600-second hard limit; no training',flush=True)
    try:
        result=benchmark(study,'/artifacts/datasets/five-domain-v1',max_seconds=480,
                         checkpoint_steps=(200,1000),output_filename='latency_1000.json')
        print(f'Completed {len(result["cases"])} cases in {result["elapsed_seconds"]:.1f}s',flush=True)
        return dict(complete=True,cases=len(result['cases']),elapsed_seconds=result['elapsed_seconds'])
    finally:volume.commit()
