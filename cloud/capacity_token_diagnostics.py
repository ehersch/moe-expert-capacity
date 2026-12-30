"""One bounded, inference-only token/ablation job using existing checkpoints."""
import datetime
import json
from pathlib import Path
import shutil
import time

import modal

ROOT=Path(__file__).resolve().parents[1] if modal.is_local() else Path('/app')
app=modal.App('looped-moe-token-diagnostics')
volume=modal.Volume.from_name('looped-moe-training',create_if_missing=False)
base_image=(modal.Image.debian_slim(python_version='3.12')
       .uv_pip_install('torch==2.15.0','numpy==2.5.5','datasets==5.2.0','tokenizers==0.22.2','einops==0.8.2')
       .env({'PYTHONPATH':'/app','OMP_NUM_THREADS':'4'}))
image=(base_image.add_local_dir(ROOT/'looped_moe','/app/looped_moe',ignore=['__pycache__'])
       .add_local_file(ROOT/'configs/capacity_token_diagnostics.json','/app/configs/capacity_token_diagnostics.json'))

report_image=(base_image.uv_pip_install('matplotlib==3.11.2')
    .env({'MPLCONFIGDIR':'/tmp/token-diagnostics-mpl'})
    .add_local_dir(ROOT/'looped_moe','/app/looped_moe',ignore=['__pycache__']))


@app.function(image=report_image,cpu=2,memory=4096,timeout=300,volumes={'/artifacts':volume},retries=0)
def report(group_id:str,run_id:str):
    from looped_moe.experiments.plot_token_diagnostics import render
    volume.reload();output=Path('/artifacts/studies')/group_id/'followups'/run_id
    try:return render(output)
    finally:volume.commit()


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=32768,timeout=1800,
              scaledown_window=2,volumes={'/artifacts':volume},retries=0)
def diagnose(run_id:str,source_commit:str):
    from looped_moe.experiments.ablate import atomic_json,digest
    from looped_moe.experiments.token_diagnostics import evaluate
    volume.reload();recipe=json.loads(Path('/app/configs/capacity_token_diagnostics.json').read_text())
    group=Path('/artifacts/studies')/recipe['group_id']
    if not json.loads((group/'progress.json').read_text())['complete']:raise ValueError('Replication must be complete')
    original=Path('/artifacts/studies')/json.loads((group/'recipe.json').read_text())['existing_study']
    identity=json.loads((original/'identity.json').read_text())
    for name in ['model.py','layer.py','attention.py','embeddings.py']:
        if digest(Path('/app/looped_moe')/name)!=identity['code_sha256']['looped_moe/'+name]:
            raise ValueError('Native model computation changed since the checkpoint study')
    recipe.update(source_commit=source_commit,code_sha256={str(p.relative_to('/app')):digest(p) for p in Path('/app/looped_moe').rglob('*.py')})
    output=group/'followups'/run_id
    def persist():
        source=output/'source'
        if output.exists() and not source.exists():
            shutil.copytree('/app/looped_moe',source/'looped_moe',ignore=shutil.ignore_patterns('__pycache__'))
            atomic_json(source/'recipe.json',recipe)
        volume.commit()
    print(f'RUN_ID={run_id}; inference only; GPU hard limit 1800s; additional allowance $3',flush=True)
    try:return evaluate(group,'/artifacts/datasets/five-domain-v1',output,recipe,persist)
    except BaseException as error:
        if output.exists():atomic_json(output/'interruption.json',dict(error_type=type(error).__name__,automatic_retry=False))
        raise
    finally:
        if output.exists():persist()


@app.function(image=image,cpu=.125,memory=256,timeout=7200,volumes={'/artifacts':volume},retries=0)
def launch(source_commit:str):
    from looped_moe.replication import RuntimeBudget
    from looped_moe.experiments.ablate import atomic_json
    recipe=json.loads(Path('/app/configs/capacity_token_diagnostics.json').read_text())
    budget=RuntimeBudget(recipe['additional_allowance_usd'],recipe['conservative_resource_usd_per_second'],recipe['overhead_reserve_usd'],60)
    if not budget.can_start(recipe['gpu_hard_timeout_seconds']):raise ValueError('Full diagnostic reservation exceeds allowance')
    run_id='token-difficulty-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
    print('RUN_ID='+run_id,flush=True)
    result=diagnose.remote(run_id,source_commit)
    budget.charge(result['elapsed_seconds']);volume.reload()
    result['report']=report.remote(recipe['group_id'],run_id);volume.reload()
    output=Path('/artifacts/studies')/recipe['group_id']/'followups'/run_id
    result.update(run_id=run_id,additional_allowance_usd=recipe['additional_allowance_usd'],
                  conservatively_accounted_usd=budget.accounted_usd,
                  full_reservation_usd=recipe['overhead_reserve_usd']+(recipe['gpu_hard_timeout_seconds']+60)*recipe['conservative_resource_usd_per_second'])
    atomic_json(output/'budget.json',result);volume.commit()
    print(json.dumps(result),flush=True);return result
