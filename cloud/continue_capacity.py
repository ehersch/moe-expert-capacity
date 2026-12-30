"""Resume the five capacity checkpoints from 200 to 1000, with bounded GPU work."""
import json
from pathlib import Path
import sys
import time

import modal

ROOT=Path(__file__).resolve().parents[1] if modal.is_local() else Path('/app')
app=modal.App('looped-moe-capacity-to-1000')
volume=modal.Volume.from_name('looped-moe-training',create_if_missing=False)
image=(modal.Image.debian_slim(python_version='3.12')
       .uv_pip_install('torch==2.15.0','numpy==2.5.5','datasets==5.2.0','tokenizers==0.22.2','einops==0.8.2')
       .env({'PYTHONPATH':'/app','OMP_NUM_THREADS':'4'})
       .add_local_dir(ROOT/'looped_moe','/app/looped_moe',ignore=['__pycache__']))
STUDY=Path('/artifacts/studies/expert-capacity-200-20261229-154429')
NAMES=['normal','wide','mixed','shared_large','uniform_capacity']
TARGET=1000
ALLOWANCE=14.
HARD=2700
SOFT=2200


def archived_imports():
    # Modal can preload the uploaded package while deserializing function globals.
    import importlib
    for key in list(sys.modules):
        if key == 'looped_moe' or key.startswith('looped_moe.'):
            del sys.modules[key]
    sys.path.insert(0,str(STUDY/'source'))
    importlib.invalidate_caches()
    trainer=importlib.import_module('looped_moe.train')
    expected=(STUDY/'source/looped_moe/train.py').resolve()
    if Path(trainer.__file__).resolve()!=expected:
        raise RuntimeError(f'Archived trainer was not selected: {trainer.__file__}; expected {expected}')
    return trainer.run


@app.function(image=image,cpu=4,memory=8192,timeout=240,volumes={'/artifacts':volume},retries=0)
def preflight():
    import hashlib
    import shutil
    volume.reload()
    pilot=json.loads((STUDY/'pilot_progress.json').read_text())
    if not pilot['complete'] or any(r['steps']!=200 for r in pilot['variants']):
        raise ValueError('Expected five completed 200-step pilots')
    stage=STUDY/'continuations/to_1000'
    previous=None
    if stage.exists():
        previous=json.loads((stage/'progress.json').read_text())
        if previous['status']!='failed' or previous['variants'] or list(stage.glob('*-result.json')):
            raise ValueError('Existing continuation has training results or is active; refusing duplicate launch')
    identity=json.loads((STUDY/'identity.json').read_text())
    def digest(path):
        value=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):value.update(block)
        return value.hexdigest()
    for path,expected in identity['code_sha256'].items():
        if digest(STUDY/'source'/path)!=expected:raise ValueError(f'Archived code changed: {path}')
    data=Path('/artifacts/datasets/five-domain-v1')
    for path,expected in identity['cache_sha256'].items():
        if digest(data/path)!=expected:raise ValueError(f'Cache changed: {path}')
    checkpoints={}
    for name in NAMES:
        folder=STUDY/name
        resume=json.loads((folder/'resume.json').read_text())
        checkpoint=folder/'step_00000200.pt'
        if resume['checkpoint']!=str(checkpoint) or digest(checkpoint)!=resume['checkpoint_sha256']:
            raise ValueError(f'Checkpoint differs: {name}')
        if (folder/'step_00001000.pt').exists():raise ValueError('Target checkpoint already exists')
        c=json.loads((folder/'config.json').read_text())
        if c!=json.loads((STUDY/f'{name}-config.json').read_text()):raise ValueError('Configuration differs')
        progress=next(r for r in pilot['variants'] if r['name']==name)
        if digest(folder/'data_order.jsonl')!=progress['data_order_sha256']:raise ValueError('Training order log changed')
        history=[json.loads(line) for line in (folder/'routing_history.jsonl').read_text().splitlines()]
        if [r['step'] for r in history]!=list(range(1,201)):raise ValueError('Incomplete original routing history')
        checkpoints[name]=dict(path=str(checkpoint),sha256=resume['checkpoint_sha256'],
                               initial_step=200,initial_tokens=progress['tokens_seen'])
    stage.mkdir(parents=True,exist_ok=previous is not None)
    if previous is not None:
        attempts=stage/'attempts';attempts.mkdir(exist_ok=True)
        (attempts/f'progress-{time.time_ns()}.json').write_text(json.dumps(previous,indent=2))
    # Preserve the full original measurement stage before the trainer appends records.
    for name in NAMES:
        for path in (STUDY/name).rglob('*'):
            if path.is_file() and path.suffix in ('.json','.jsonl'):
                target=stage/'stage_200'/name/path.relative_to(STUDY/name)
                target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():shutil.copyfile(path,target)
    plan=dict(study_id=STUDY.name,target_step=TARGET,initial_step=200,variants=NAMES,
              additional_stage_allowance_usd=ALLOWANCE,prior_conservative_allowance_usd=2.7,
              broader_target_usd=50,broader_maximum_usd=80,checkpoints=checkpoints,
              hard_timeout_seconds=HARD,soft_limit_seconds=SOFT,
              config_unchanged=True,archived_source=True,automatic_continuation_beyond_target=False,
              data='50M target token presentations over five shuffled passes of the same 10M-token cache',
              budget_note='Conservative full-call admission; not an account billing cap')
    plan['carry_accounted_usd']=previous['stage_conservatively_accounted_usd'] if previous else .35
    destination=stage/('retry_preflight.json' if previous else 'plan.json')
    destination.write_text(json.dumps(plan,indent=2))
    volume.commit()
    print('Verified all five checkpoint hashes, archived code, cache and data-order logs',flush=True)
    return plan


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=32768,timeout=HARD,
              volumes={'/artifacts':volume},retries=0)
def resume_variant(name:str):
    import torch
    volume.reload()
    run=archived_imports()
    from looped_moe.experiments.ablate import atomic_json,digest
    if name not in NAMES:raise ValueError('Unknown variant')
    folder=STUDY/name;checkpoint=folder/'step_00000200.pt'
    stage=STUDY/'continuations/to_1000'
    c=json.loads((folder/'config.json').read_text())
    if (stage/f'{name}-result.json').exists() or (folder/'step_00001000.pt').exists():
        raise ValueError('Continuation already attempted/completed; refusing overwrite')
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if state['step']!=200 or state['config']!=c or not state['optimizer']['state']:
        raise ValueError('Invalid continuation state')
    del state
    print(f'Resuming {name}: saved optimizer/data/RNG, steps 201–1000, original LR schedule',flush=True)
    try:
        result=run(c,'cuda',max_steps=TARGET,resume=str(checkpoint),max_runtime_seconds=SOFT)
        actual=result['steps'];saved=folder/f'step_{actual:08d}.pt'
        state=torch.load(saved,map_location='cpu',weights_only=True)
        if state['step']!=actual or state['config']!=c or not state['optimizer']['state']:
            raise ValueError('Incomplete continuation checkpoint')
        del state
        history=[json.loads(line) for line in (folder/'routing_history.jsonl').read_text().splitlines()]
        if [row['step'] for row in history]!=list(range(1,actual+1)):
            raise ValueError('Routing history has missing or duplicated optimizer steps')
        resume=dict(checkpoint=str(saved),checkpoint_sha256=digest(saved),
            next_optimizer_step=actual+1,config=str(folder/'config.json'),
            original_checkpoint=str(checkpoint),automatic_continuation=False)
        atomic_json(folder/f'resume_step_{actual:08d}.json',resume)
        atomic_json(folder/'resume.json',resume)
        result.update(resumed_from_step=200,stage_target_step=TARGET,stage_complete=actual==TARGET,
                      checkpoint=str(saved),checkpoint_sha256=resume['checkpoint_sha256'])
        atomic_json(stage/f'{name}-result.json',result)
        return result
    finally:volume.commit()


@app.function(image=image,cpu=.125,memory=256,timeout=14400,volumes={'/artifacts':volume},retries=0)
def launch():
    from looped_moe.replication import RuntimeBudget
    from looped_moe.experiments.ablate import atomic_json
    # Each full 45-minute GPU call is admitted before it starts. No retries.
    ledger=RuntimeBudget(ALLOWANCE,.00095,.35,60)
    plan=preflight.remote()
    ledger.elapsed_seconds=max(0.,(plan['carry_accounted_usd']-ledger.overhead_reserve_usd)/ledger.resource_usd_per_second)
    volume.reload();stage=STUDY/'continuations/to_1000'
    state=dict(study_id=STUDY.name,status='running',complete=False,initial_step=200,
        target_step=TARGET,additional_stage_allowance_usd=ALLOWANCE,variants=[],
        automatic_continuation_beyond_target=False)
    def persist():
        state['stage_conservatively_accounted_usd']=ledger.accounted_usd
        state['study_conservative_total_usd']=2.7+ledger.accounted_usd
        atomic_json(stage/'progress.json',state);volume.commit()
    persist()
    print(f'Continuing all five existing runs to {TARGET}; stage allowance ${ALLOWANCE:g}',flush=True)
    try:
        for name in NAMES:
            if not ledger.can_start(HARD):
                state['status']='budget_limited';break
            started=time.monotonic()
            try:result=resume_variant.remote(name)
            finally:
                ledger.charge(time.monotonic()-started);volume.reload();persist()
            state['variants'].append(dict(name=name,**result));persist()
            if result['steps']!=TARGET:
                state['status']='runtime_limited';break
        else:
            if len({r['data_order_sha256'] for r in state['variants']})!=1:
                raise ValueError('Different training block order across variants')
            state.update(status='completed',complete=True)
        persist();print(json.dumps(state),flush=True)
        return state
    except Exception as error:
        state.update(status='failed',error_type=type(error).__name__);persist()
        raise
