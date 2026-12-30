"""Two fresh paired seeds, four capacity variants, bounded $24 replication stage."""
import datetime
import importlib
import json
from pathlib import Path
import shutil
import sys
import time

import modal

ROOT=Path(__file__).resolve().parents[1] if modal.is_local() else Path('/app')
app=modal.App('looped-moe-capacity-replication')
volume=modal.Volume.from_name('looped-moe-training',create_if_missing=False)
image=(modal.Image.debian_slim(python_version='3.12')
       .uv_pip_install('torch==2.15.0','numpy==2.5.5','datasets==5.2.0','tokenizers==0.22.2','einops==0.8.2')
       .env({'PYTHONPATH':'/app','OMP_NUM_THREADS':'4'})
       .add_local_dir(ROOT/'looped_moe','/app/looped_moe',ignore=['__pycache__'])
       .add_local_file(ROOT/'configs/expertogenesis.json','/app/configs/expertogenesis.json')
       .add_local_file(ROOT/'configs/capacity_replication.json','/app/configs/capacity_replication.json'))
DATA=Path('/artifacts/datasets/five-domain-v1')


def archived_runner(group):
    for name in list(sys.modules):
        if name=='looped_moe' or name.startswith('looped_moe.'):del sys.modules[name]
    sys.path.insert(0,str(group/'source'));importlib.invalidate_caches()
    trainer=importlib.import_module('looped_moe.train')
    if Path(trainer.__file__).resolve()!=(group/'source/looped_moe/train.py').resolve():raise RuntimeError('Archived trainer not selected')
    return trainer.run


@app.function(image=image,cpu=4,memory=8192,timeout=180,volumes={'/artifacts':volume},retries=0)
def prepare_group(group_id:str,source_commit:str):
    from looped_moe.experiments.ablate import atomic_json,digest
    volume.reload();recipe=json.loads(Path('/app/configs/capacity_replication.json').read_text())
    original=Path('/artifacts/studies')/recipe['existing_study']
    identity=json.loads((original/'identity.json').read_text())
    metadata=json.loads((DATA/f'tokens-{recipe["cache_token_budget"]}'/'manifest.json').read_text())
    if digest(DATA/'tokenizer.json')!=metadata['identity']['tokenizer_sha256']:raise ValueError('Tokenizer/cache mismatch')
    for path,expected in identity['cache_sha256'].items():
        if digest(DATA/path)!=expected:raise ValueError('Cached training/validation data changed')
    if sum(d['tokens']['train'] for d in metadata['domains'])!=recipe['cache_token_budget']:raise ValueError('Wrong corpus size')
    group=Path('/artifacts/studies')/group_id;group.mkdir(parents=True,exist_ok=False)
    shutil.copytree('/app/looped_moe',group/'source/looped_moe',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree('/app/configs',group/'source/configs')
    probe=json.loads((original/'normal/experiments/protocol.json').read_text())
    atomic_json(group/'recipe.json',recipe)
    atomic_json(group/'identity.json',dict(source_commit=source_commit,
        code_sha256={str(p.relative_to('/app')):digest(p) for p in Path('/app/looped_moe').rglob('*.py')},
        cache_sha256=identity['cache_sha256'],probe_document_sha256=probe['document_sha256'],
        tokenizer_sha256=metadata['identity']['tokenizer_sha256'],existing_seed_study=str(original)))
    volume.commit();return recipe


@app.function(image=image,cpu=4,memory=8192,timeout=360,volumes={'/artifacts':volume},retries=0)
def prepare_seed(group_id:str,seed:int):
    import torch
    from looped_moe.capacity_replication import configuration,assignment
    from looped_moe.train import build_model
    from looped_moe.screening import backbone_state,fingerprint
    from looped_moe.experiments.ablate import atomic_json
    volume.reload();torch.set_num_threads(4)
    group=Path('/artifacts/studies')/group_id;recipe=json.loads((group/'recipe.json').read_text())
    if seed not in recipe['seeds']:raise ValueError('Seed outside approved scope')
    study=group/f'seed_{seed}';study.mkdir(exist_ok=False)
    base=json.loads(Path('/app/configs/expertogenesis.json').read_text())
    base['data']['sources']=json.loads((DATA/'source_config.json').read_text())['data']['sources']
    torch.manual_seed(seed);common=build_model(base['model']).state_dict();backbone_hash=fingerprint(backbone_state(common))
    identities={};initial_files={}
    for name in recipe['variants']:
        c=configuration(base,recipe,seed,name,DATA,study/name)
        torch.manual_seed(seed);model=build_model(c['model']);state=model.state_dict()
        for key,value in common.items():
            if key in state and state[key].shape==value.shape:state[key]=value.clone()
        model.load_state_dict(state);full_hash=fingerprint(state)
        if fingerprint(backbone_state(state))!=backbone_hash:raise ValueError('Unmatched backbone within seed')
        if full_hash not in initial_files:
            path=study/f'{name}-initial.pt';torch.save(state,path);initial_files[full_hash]=path
        initial=initial_files[full_hash]
        c['training'].update(initial_weights=str(initial),expected_initial_sha256=full_hash)
        atomic_json(study/f'{name}-config.json',c)
        identities[name]=dict(parameters=model.parameter_counts(),initial_sha256=full_hash,backbone_sha256=backbone_hash,initial_file=initial.name)
    if identities['mixed']['initial_sha256']!=identities['shared_large']['initial_sha256']:raise ValueError('Shared and mixed initial banks differ')
    atomic_json(study/'recipe.json',{**recipe,'seed':seed,'assignment':assignment(seed)})
    atomic_json(study/'identity.json',dict(seed=seed,variants=identities,assignment=assignment(seed)))
    volume.commit();print(f'Prepared seed {seed}: '+json.dumps(assignment(seed)),flush=True)
    return str(study)


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=32768,timeout=3600,volumes={'/artifacts':volume},retries=0)
def train_variant(group_id:str,seed:int,name:str,resume_checkpoint:str="",runtime_seconds:int=2400):
    import torch
    volume.reload();group=Path('/artifacts/studies')/group_id;run=archived_runner(group)
    from looped_moe.experiments.ablate import atomic_json,digest
    recipe=json.loads((group/'recipe.json').read_text())
    if seed not in recipe['seeds'] or name not in recipe['variants']:raise ValueError('Run outside approved scope')
    study=group/f'seed_{seed}';c=json.loads((study/f'{name}-config.json').read_text());output=Path(c['output_dir'])
    if resume_checkpoint:
        saved=json.loads((output/'resume.json').read_text())
        if saved['checkpoint']!=resume_checkpoint or digest(Path(resume_checkpoint))!=saved['checkpoint_sha256']:
            raise ValueError('Resume checkpoint identity mismatch')
        if (output/'step_00001000.pt').exists():raise ValueError('Already completed')
    elif output.exists():raise ValueError('Run already exists; refusing overwrite or automatic restart')
    def persisted(step,tokens):
        atomic_json(output/'live_progress.json',dict(seed=seed,variant=name,step=step,tokens_seen=tokens,
            status='training' if step<recipe['target_step'] else 'checkpoint_at_target',target_step=recipe['target_step']))
        volume.commit()
    print(f'Fresh seed {seed} {name}: stop at {recipe["target_step"]}; fixed probes seed {recipe["probe_seed"]}',flush=True)
    try:
        result=run(c,'cuda',max_steps=recipe['target_step'],resume=resume_checkpoint or None,max_runtime_seconds=runtime_seconds,checkpoint_callback=persisted)
        actual=result['steps'];checkpoint=output/f'step_{actual:08d}.pt'
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if state['step']!=actual or state['config']!=c or not state['optimizer']['state']:raise ValueError('Incomplete resume state')
        del state
        history=[json.loads(line) for line in (output/'routing_history.jsonl').read_text().splitlines()]
        if [r['step'] for r in history]!=list(range(1,actual+1)):raise ValueError('Routing history gaps/duplicates')
        expected=json.loads((group/'identity.json').read_text())['probe_document_sha256']
        if json.loads((output/'experiments/protocol.json').read_text())['document_sha256']!=expected:raise ValueError('Fixed probe documents differ from seed 42')
        resume=dict(checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),next_optimizer_step=actual+1,
                    config=str(output/'config.json'),automatic_continuation=False)
        atomic_json(output/'resume.json',resume);atomic_json(output/f'resume_step_{actual:08d}.json',resume)
        result.update(stage_complete=actual==recipe['target_step'],seed=seed,variant=name,checkpoint=str(checkpoint),checkpoint_sha256=resume['checkpoint_sha256'])
        atomic_json(study/f'{name}-result.json',result)
        atomic_json(output/'live_progress.json',dict(seed=seed,variant=name,step=actual,status='paused_at_target' if result['stage_complete'] else 'runtime_limited',tokens_seen=result['tokens_seen']))
        return result
    finally:volume.commit()


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=32768,timeout=600,volumes={'/artifacts':volume},retries=0)
def final_diagnostics(group_id:str):
    volume.reload();group=Path('/artifacts/studies')/group_id
    archived_runner(group)
    from looped_moe.experiments.capacity_replication_eval import evaluate
    try:return evaluate(group,DATA,max_seconds=480)
    finally:volume.commit()


@app.function(image=image,cpu=.125,memory=256,timeout=30000,volumes={'/artifacts':volume},retries=0)
def launch(source_commit:str):
    from looped_moe.replication import RuntimeBudget
    from looped_moe.experiments.ablate import atomic_json
    group_id='capacity-replication-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
    print('GROUP_ID='+group_id,flush=True)
    recipe=prepare_group.remote(group_id,source_commit);volume.reload();group=Path('/artifacts/studies')/group_id
    ledger=RuntimeBudget(recipe['budget_usd'],recipe['conservative_resource_usd_per_second'],recipe['overhead_reserve_usd'],recipe['startup_margin_seconds'])
    state=dict(group_id=group_id,status='running',training_complete=False,complete=False,source_commit=source_commit,
               budget_usd=recipe['budget_usd'],seeds=recipe['seeds'],target_step=recipe['target_step'],runs=[],
               automatic_continuation_beyond_target=False,automatic_retries=False)
    def persist():
        state['conservatively_accounted_usd']=ledger.accounted_usd
        state['total_study_allowance_estimate_usd']=12.+ledger.accounted_usd
        atomic_json(group/'progress.json',state);volume.commit()
    persist()
    try:
        for seed in recipe['seeds']:
            if not ledger.can_start(recipe['gpu_hard_timeout_seconds']):
                state['status']='budget_limited';persist();return state
            prepare_seed.remote(group_id,seed);volume.reload();persist()
            for name in recipe['variants']:
                if not ledger.can_start(recipe['gpu_hard_timeout_seconds']):
                    state['status']='budget_limited';persist();return state
                state['active_run']=dict(seed=seed,variant=name,started_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());persist()
                started=time.monotonic()
                try:result=train_variant.with_options(timeout=2700).remote(group_id,seed,name)
                finally:ledger.charge(time.monotonic()-started);volume.reload();persist()
                state['runs'].append(result);state.pop('active_run',None);persist()
                if not result['stage_complete']:
                    state['status']='runtime_limited';persist();return state
            from looped_moe.capacity_replication import summarize_child
            summarize_child(group/f'seed_{seed}',recipe['target_step']);volume.commit()
        from looped_moe.capacity_replication import summarize_group
        summarize_group(group);volume.commit()
        state.update(training_complete=True,status='training_completed');persist()
        if ledger.can_start(recipe['final_diagnostic_hard_timeout_seconds']):
            started=time.monotonic()
            try:state['diagnostics']=final_diagnostics.remote(group_id)
            finally:ledger.charge(time.monotonic()-started);volume.reload();persist()
            state.update(complete=True,status='completed')
        else:state['status']='training_completed_diagnostics_budget_limited'
        persist();print(json.dumps(state),flush=True);return state
    except BaseException as error:
        state.update(status='interrupted',error_type=type(error).__name__);persist();raise


@app.function(image=image,cpu=.125,memory=256,timeout=24000,volumes={'/artifacts':volume},retries=0)
def finish_seed44(group_id:str,source_commit:str):
    """Explicit recovery of the bounded seed-44 stage; carry prior spending."""
    from looped_moe.replication import RuntimeBudget
    from looped_moe.experiments.ablate import atomic_json
    volume.reload();group=Path('/artifacts/studies')/group_id
    state=json.loads((group/'progress.json').read_text())
    recipe=json.loads((group/'recipe.json').read_text())
    if state['status']!='runtime_limited':raise ValueError('Expected paused replication')
    original=next(r for r in state['runs'] if r['seed']==44 and r['variant']=='normal')
    if original['steps']!=971:raise ValueError('Unexpected recovery checkpoint')
    carry=state['conservatively_accounted_usd']+.2
    ledger=RuntimeBudget(recipe['budget_usd'],recipe['conservative_resource_usd_per_second'],carry,60)
    reserved=carry+(4*(3600+60)+600+60)*ledger.resource_usd_per_second
    if reserved>recipe['budget_usd']:raise ValueError('Full recovery plus diagnostics exceeds original allowance')
    atomic_json(group/'before_seed44_recovery.json',state)
    state.update(status='recovering_seed44',recovery_source_commit=source_commit,recovery_full_reservation_usd=reserved)
    def persist():
        state['conservatively_accounted_usd']=ledger.accounted_usd
        state['total_study_allowance_estimate_usd']=12+ledger.accounted_usd
        atomic_json(group/'progress.json',state);volume.commit()
    persist()
    try:
        for name in recipe['variants']:
            if not ledger.can_start(3600):raise RuntimeError('Insufficient remaining training allowance')
            checkpoint=original['checkpoint'] if name=='normal' else ''
            state['active_run']=dict(seed=44,variant=name,started_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());persist()
            started=time.monotonic()
            try:result=train_variant.remote(group_id,44,name,checkpoint,3300)
            finally:ledger.charge(time.monotonic()-started);volume.reload();persist()
            state['runs']=[r for r in state['runs'] if not (r['seed']==44 and r['variant']==name)]+[result]
            state.pop('active_run',None);persist()
            if not result['stage_complete']:
                state['status']='runtime_limited';persist();return state
        from looped_moe.capacity_replication import summarize_child,summarize_group
        summarize_child(group/'seed_44',recipe['target_step']);summarize_group(group);volume.commit()
        state.update(training_complete=True,status='training_completed');persist()
        if not ledger.can_start(600):raise RuntimeError('Insufficient final diagnostic allowance')
        started=time.monotonic()
        try:state['diagnostics']=final_diagnostics.remote(group_id)
        finally:ledger.charge(time.monotonic()-started);volume.reload();persist()
        state.update(complete=True,status='completed');persist()
        print(json.dumps(state),flush=True);return state
    except BaseException as error:
        state.update(status='recovery_interrupted',error_type=type(error).__name__);persist();raise
