"""Recover only unfinished capacity runs after an unexpected Modal cancellation."""
import datetime
import importlib
import json
from pathlib import Path
import sys
import time

import modal

ROOT=Path(__file__).resolve().parents[1] if modal.is_local() else Path('/app')
app=modal.App('looped-moe-capacity-recovery')
volume=modal.Volume.from_name('looped-moe-training',create_if_missing=False)
image=(modal.Image.debian_slim(python_version='3.12')
       .uv_pip_install('torch==2.15.0','numpy==2.5.5','datasets==5.2.0','tokenizers==0.22.2','einops==0.8.2')
       .env({'PYTHONPATH':'/app','OMP_NUM_THREADS':'4'})
       .add_local_dir(ROOT/'looped_moe','/app/looped_moe',ignore=['__pycache__']))
STUDY=Path('/artifacts/studies/expert-capacity-200-20261229-154429')
NAMES=['normal','wide','mixed','shared_large','uniform_capacity']
TARGET=1000
ALLOWANCE=14.


def archived_runner():
    for key in list(sys.modules):
        if key=='looped_moe' or key.startswith('looped_moe.'):
            del sys.modules[key]
    sys.path.insert(0,str(STUDY/'source'));importlib.invalidate_caches()
    trainer=importlib.import_module('looped_moe.train')
    if Path(trainer.__file__).resolve()!=(STUDY/'source/looped_moe/train.py').resolve():
        raise RuntimeError('Expected archived trainer')
    return trainer.run


def trim_jsonl(path,step,key='step'):
    """Keep checkpoint-consistent records; raw originals are archived by preflight."""
    if not path.exists():return
    lines=path.read_text().splitlines();retained=[]
    for index,line in enumerate(lines):
        try:row=json.loads(line)
        except json.JSONDecodeError:
            if index!=len(lines)-1:raise
            break
        if row.get(key,0)<=step:retained.append(line)
    temporary=path.with_suffix('.recovery.tmp')
    temporary.write_text(''.join(line+'\n' for line in retained));temporary.replace(path)


@app.function(image=image,cpu=4,memory=8192,timeout=600,volumes={'/artifacts':volume},retries=0)
def preflight(recovery_id:str):
    import hashlib
    import shutil
    import torch
    torch.set_num_threads(4);volume.reload()
    source=json.loads((STUDY/'continuations/to_1000/progress.json').read_text())
    carry=source['stage_conservatively_accounted_usd']
    for path in (STUDY/'continuations').glob('recovery_to_1000_*/progress.json'):
        carry=max(carry,json.loads(path.read_text())['stage_conservatively_accounted_usd'])
    # Carry earlier call accounting and reserve an extra $0.20 for interruption/preflight overhead.
    carry+=.2
    identity=json.loads((STUDY/'identity.json').read_text())
    def digest(path):
        value=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):value.update(block)
        return value.hexdigest()
    for path,expected in identity['code_sha256'].items():
        if digest(STUDY/'source'/path)!=expected:raise ValueError('Archived implementation changed')
    data=Path('/artifacts/datasets/five-domain-v1')
    for path,expected in identity['cache_sha256'].items():
        if digest(data/path)!=expected:raise ValueError('Training cache changed')
    plan=[]
    for name in NAMES:
        folder=STUDY/name
        candidates=sorted(folder.glob('step_????????.pt'))
        if not candidates:raise ValueError(f'No checkpoints for {name}')
        checkpoint=candidates[-1];state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        step=state['step'];c=json.loads((folder/'config.json').read_text())
        if step!=int(checkpoint.stem.split('_')[1]) or not 200<=step<=TARGET:
            raise ValueError('Invalid checkpoint step')
        if state['config']!=c or not state['optimizer']['state'] or c!=json.loads((STUDY/f'{name}-config.json').read_text()):
            raise ValueError('Invalid saved optimizer/configuration')
        metadata=json.loads((data/f'tokens-{c["training"]["token_budget"]}'/'manifest.json').read_text())
        if state['data_identity']!=metadata:raise ValueError('Checkpoint data identity changed')
        history=[]
        for line in (folder/'routing_history.jsonl').read_text().splitlines():
            try:row=json.loads(line)
            except json.JSONDecodeError:break
            if row['step']<=step:history.append(row)
        if [r['step'] for r in history]!=list(range(1,step+1)):
            raise ValueError('Missing checkpoint-prefix routing rows')
        if history[-1]['tokens_seen']!=state['tokens_seen']:raise ValueError('Checkpoint/routing token mismatch')
        plan.append(dict(name=name,initial_step=step,initial_tokens=state['tokens_seen'],
                         checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
                         hard_seconds=1200 if TARGET-step<=200 else 2700,
                         soft_seconds=900 if TARGET-step<=200 else 2200,complete=step==TARGET))
        del state
    reserve=carry+sum((r['hard_seconds']+60)*.00095 for r in plan if not r['complete'])
    if reserve>ALLOWANCE:raise ValueError(f'Full recovery reservations ${reserve:.2f} exceed remaining stage allowance')
    stage=STUDY/'continuations'/recovery_id;stage.mkdir(parents=True,exist_ok=False)
    for row in plan:
        if row['complete']:continue
        folder=STUDY/row['name']
        for path in folder.rglob('*'):
            if path.is_file() and path.suffix in ('.json','.jsonl'):
                target=stage/'before_recovery'/row['name']/path.relative_to(folder)
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    result=dict(recovery_id=recovery_id,variants=plan,target_step=TARGET,carry_accounted_usd=carry,
                full_reservation_usd=reserve,total_stage_allowance_usd=ALLOWANCE,
                reason='User reported unexpected platform cancellation; original trigger not established',
                automatic_continuation_beyond_target=False)
    (stage/'plan.json').write_text(json.dumps(result,indent=2));volume.commit()
    print('Recovery preflight: '+json.dumps({r['name']:r['initial_step'] for r in plan}),flush=True)
    return result


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=32768,timeout=2700,
              volumes={'/artifacts':volume},retries=0)
def resume_variant(recovery_id:str,name:str):
    import torch
    volume.reload();run=archived_runner()
    from looped_moe.experiments.ablate import atomic_json,digest
    stage=STUDY/'continuations'/recovery_id
    plan=json.loads((stage/'plan.json').read_text())
    row=next(r for r in plan['variants'] if r['name']==name)
    if row['complete']:raise ValueError('Completed model must not be retrained')
    folder=STUDY/name;checkpoint=Path(row['checkpoint'])
    if digest(checkpoint)!=row['checkpoint_sha256']:raise ValueError('Recovery checkpoint changed')
    if (folder/'step_00001000.pt').exists() or (stage/f'{name}-result.json').exists():
        raise ValueError('Recovery already completed; refusing duplicate work')
    for path,key in [('data_order.jsonl','step'),('routing_history.jsonl','step'),
                     ('metrics.jsonl','optimizer_step'),('experiments/measurements.jsonl','step')]:
        trim_jsonl(folder/path,row['initial_step'],key)
    order=[json.loads(line)['step'] for line in (folder/'data_order.jsonl').read_text().splitlines()]
    if order!=list(range(1,row['initial_step']+1)):raise ValueError('Invalid data-order prefix')
    c=json.loads((folder/'config.json').read_text())
    try:
        print(f'Recovering {name} from {row["initial_step"]} to {TARGET}; original optimizer/data/RNG/LR',flush=True)
        result=run(c,'cuda',resume=str(checkpoint),max_steps=TARGET,max_runtime_seconds=row['soft_seconds'])
        step=result['steps'];saved=folder/f'step_{step:08d}.pt'
        state=torch.load(saved,map_location='cpu',weights_only=True)
        if state['step']!=step or state['config']!=c or not state['optimizer']['state']:
            raise ValueError('Incomplete recovery checkpoint')
        del state
        rows=[json.loads(line) for line in (folder/'routing_history.jsonl').read_text().splitlines()]
        if [r['step'] for r in rows]!=list(range(1,step+1)):raise ValueError('Duplicate/missing recovery routing steps')
        resume=dict(checkpoint=str(saved),checkpoint_sha256=digest(saved),next_optimizer_step=step+1,
                    config=str(folder/'config.json'),automatic_continuation=False)
        atomic_json(folder/'resume.json',resume);atomic_json(folder/f'resume_step_{step:08d}.json',resume)
        result.update(stage_complete=step==TARGET,resumed_from_step=row['initial_step'],checkpoint=str(saved))
        atomic_json(stage/f'{name}-result.json',result)
        return result
    finally:volume.commit()


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=32768,timeout=1200,
              volumes={'/artifacts':volume},retries=0)
def resume_short(recovery_id:str,name:str):
    return resume_variant.local(recovery_id,name)


@app.function(image=image,cpu=.125,memory=256,timeout=12000,volumes={'/artifacts':volume},retries=0)
def launch():
    from looped_moe.replication import RuntimeBudget
    from looped_moe.experiments.ablate import atomic_json
    recovery_id='recovery_to_1000_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')
    print('RECOVERY_ID='+recovery_id,flush=True)
    plan=preflight.remote(recovery_id);volume.reload()
    stage=STUDY/'continuations'/recovery_id
    ledger=RuntimeBudget(ALLOWANCE,.00095,.35,60)
    ledger.elapsed_seconds=max(0.,(plan['carry_accounted_usd']-.35)/.00095)
    state=dict(recovery_id=recovery_id,status='running',complete=False,target_step=TARGET,
               variants=[dict(name=r['name'],steps=TARGET,stage_complete=True,already_complete=True)
                         for r in plan['variants'] if r['complete']],
               total_stage_allowance_usd=ALLOWANCE,automatic_continuation_beyond_target=False)
    def persist():
        state['stage_conservatively_accounted_usd']=ledger.accounted_usd
        state['study_conservative_total_usd']=2.7+ledger.accounted_usd
        atomic_json(stage/'progress.json',state);volume.commit()
    persist()
    try:
        for row in plan['variants']:
            if row['complete']:continue
            if not ledger.can_start(row['hard_seconds']):
                state['status']='budget_limited';break
            started=time.monotonic()
            try:
                function=resume_short if row['hard_seconds']==1200 else resume_variant
                result=function.remote(recovery_id,row['name'])
            finally:
                ledger.charge(time.monotonic()-started);volume.reload();persist()
            state['variants'].append(dict(name=row['name'],**result));persist()
            if result['steps']!=TARGET:
                state['status']='runtime_limited';break
        else:
            hashes=[json.loads((STUDY/name/'progress.json').read_text())['data_order_sha256'] for name in NAMES]
            if len(set(hashes))!=1:raise ValueError('Different final training order')
            state.update(status='completed',complete=True)
        persist();print(json.dumps(state),flush=True);return state
    except BaseException as error:
        state.update(status='interrupted',error_type=type(error).__name__);persist();raise
