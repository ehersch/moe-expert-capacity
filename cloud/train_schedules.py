"""Sequential, bounded 10M-token schedule training in herschethan."""
import copy
import datetime
import hashlib
import json
from pathlib import Path
import time

import modal

ROOT=Path(__file__).resolve().parents[1] if modal.is_local() else Path('/app')
app=modal.App('looped-moe-schedule-training')
volume=modal.Volume.from_name('looped-moe-training',create_if_missing=False)
image=(modal.Image.debian_slim(python_version='3.12')
       .uv_pip_install('torch==2.15.0','numpy==2.5.5','datasets==5.2.0','tokenizers==0.22.2','einops==0.8.2')
       .env({'PYTHONPATH':'/app','OMP_NUM_THREADS':'4'})
       .add_local_dir(ROOT/'looped_moe','/app/looped_moe',ignore=['__pycache__'])
       .add_local_file(ROOT/'configs/expertogenesis_looped.json','/app/configs/expertogenesis_looped.json')
       .add_local_file(ROOT/'configs/schedule_screening.json','/app/configs/schedule_screening.json')
       .add_local_file(ROOT/'configs/attention_ratio_pilot.json','/app/configs/attention_ratio_pilot.json')
       .add_local_file(ROOT/'configs/depth_width_pilot.json','/app/configs/depth_width_pilot.json')
       .add_local_file(ROOT/'configs/depth_width_replication.json','/app/configs/depth_width_replication.json'))
DATA=Path('/artifacts/datasets/five-domain-v1')


@app.function(image=image,cpu=4,memory=8192,timeout=120,volumes={'/artifacts':volume})
def prepare_study(study_id:str,recipe_name:str='schedule_screening.json',recipe_overrides:dict|None=None):
    import torch
    from looped_moe.train import build_model
    from looped_moe.screening import fingerprint
    from looped_moe.experiments.ablate import digest,atomic_json
    volume.reload();recipe=json.loads((Path('/app/configs')/recipe_name).read_text())
    recipe.update(recipe_overrides or {})
    base=json.loads(Path('/app/configs/expertogenesis_looped.json').read_text())
    corpus=DATA/f'tokens-{recipe["token_budget_per_variant"]}'
    metadata=json.loads((corpus/'manifest.json').read_text())
    if digest(DATA/'tokenizer.json')!=metadata['identity']['tokenizer_sha256']:raise ValueError('Tokenizer/cache mismatch')
    total=0;files={}
    for domain in metadata['domains']:
        total+=domain['tokens']['train']
        for split,count in domain['tokens'].items():
            path=corpus/f'{domain["domain"]}-{split}.bin'
            if path.stat().st_size!=count*2:raise ValueError('Truncated cache')
            files[str(path.relative_to(DATA))]=digest(path)
    if total!=recipe['token_budget_per_variant']:raise ValueError('Wrong cached token budget')
    for name in ['tokenizer.json','heldout.json','source_config.json','discovery_protocol.json']:
        files[name]=digest(DATA/name)
    base['data']['sources']=json.loads((DATA/'source_config.json').read_text())['data']['sources']
    base['data']['root']=str(DATA)
    study=Path('/artifacts/studies')/study_id;study.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(recipe['seed'])
    code_hashes={str(p.relative_to('/app')):digest(p) for p in Path('/app/looped_moe').rglob('*.py')}
    if recipe.get('initialization_mode')=='shared_backbone':
        from looped_moe.screening import depth_width_initializations
        variants=depth_width_initializations(base,recipe,study)
        initial_hash=next(iter(variants.values()))['backbone_sha256']
        identity=dict(variants=variants,seed=recipe['seed'],data_sha256=files,
            recurrence_unit=recipe['recurrence_unit'],code_sha256=code_hashes)
    else:
        settings={**base['model'],'num_loops':2,'execution_schedule':['AM','AM']}
        model=build_model(settings);initial_hash=fingerprint(model.state_dict())
        torch.save(model.state_dict(),study/'initial.pt')
        identity=dict(initial_model_sha256=initial_hash,seed=recipe['seed'],data_sha256=files,
            recurrence_unit=recipe['recurrence_unit'],code_sha256=code_hashes)
    atomic_json(study/'recipe.json',recipe);atomic_json(study/'base.json',base)
    atomic_json(study/'identity.json',identity)
    volume.commit();print(f'Study prepared: {study_id}; matched initialization {initial_hash}',flush=True)
    return str(study)


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=32768,timeout=1800,
              volumes={'/artifacts':volume})
def train_variant(study_id:str,index:int,hard_timeout_seconds:int=1800):
    from looped_moe.train import run
    from looped_moe.screening import configuration,compare_checkpoints
    from looped_moe.experiments.ablate import atomic_json
    invocation_started=time.monotonic();volume.reload()
    study=Path('/artifacts/studies')/study_id
    recipe=json.loads((study/'recipe.json').read_text());base=json.loads((study/'base.json').read_text())
    identity=json.loads((study/'identity.json').read_text());variant=recipe['variants'][index]
    output=study/variant['name']
    if output.exists():raise ValueError('Variant already exists; no automatic restart or overwrite')
    initial=identity['variants'][variant['name']] if 'variants' in identity else identity
    c=configuration(base,recipe,variant,DATA,output,study/initial.get('initial_file','initial.pt'),initial['initial_model_sha256'])
    smoke=copy.deepcopy(c);smoke['output_dir']=str(study/(variant['name']+'-smoke'))
    smoke['experiments']['enabled']=False
    smoke['training'].update(log_interval=1,evaluate_initial=False,save_checkpoints=False)
    print(f'Smoke training: {variant["name"]}, schedule {variant["execution_schedule"]}',flush=True)
    result=run(smoke,'cuda',max_steps=recipe['smoke_updates'],max_runtime_seconds=45)
    if result['steps']!=recipe['smoke_updates']:raise RuntimeError('Smoke did not finish')
    print(f'Fresh training: {variant["name"]}; {recipe["token_budget_per_variant"]*recipe.get("training_epochs",1):,} token presentations; {hard_timeout_seconds//60}-minute function limit; no continuation',flush=True)
    try:
        result=run(c,'cuda')
        volume.commit()
        atomic_json(study/(variant['name']+'-result.json'),result)
        print(json.dumps(result),flush=True)
        if index==len(recipe['variants'])-1:
            remaining=hard_timeout_seconds-(time.monotonic()-invocation_started)-30
            if remaining>=30:
                comparison=compare_checkpoints(study,DATA,DATA/'discovery_protocol.json',
                    count=recipe['comparison_documents_per_domain'],max_seconds=min(200,remaining))
                print('Trained checkpoint comparison: '+json.dumps(comparison),flush=True)
        return result
    finally:volume.commit()


@app.function(image=image,timeout=5700,volumes={'/artifacts':volume})
def launch():
    from looped_moe.experiments.ablate import atomic_json
    study_id='schedule-screening-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
    prepare_study.remote(study_id)
    results=[]
    for index in range(3):
        results.append(train_variant.remote(study_id,index))
    volume.reload()
    summary=dict(study_id=study_id,complete=all(r['complete'] for r in results),variants=results,
                 automatic_continuation=False)
    atomic_json(Path('/artifacts/studies')/study_id/'study_progress.json',summary);volume.commit()
    print('Study finished: '+json.dumps(summary),flush=True)
    return summary


@app.function(image=image,timeout=5700,volumes={'/artifacts':volume})
def attention_ratio_pilot():
    """Three matched 10M-token runs, including an expert-only second pass."""
    from looped_moe.experiments.ablate import atomic_json
    study_id='attention-ratio-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
    prepare_study.remote(study_id,'attention_ratio_pilot.json')
    results=[]
    for index in range(3):
        results.append(train_variant.remote(study_id,index))
    volume.reload()
    summary=dict(study_id=study_id,complete=all(r['complete'] for r in results),variants=results,
                 automatic_continuation=False)
    atomic_json(Path('/artifacts/studies')/study_id/'study_progress.json',summary);volume.commit()
    print('Study finished: '+json.dumps(summary),flush=True)
    return summary


@app.function(image=image,timeout=5700,volumes={'/artifacts':volume})
def depth_width_pilot():
    """Block-local shared/independent two-M stacks versus one double-width M."""
    from looped_moe.experiments.ablate import atomic_json
    study_id='depth-width-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
    prepare_study.remote(study_id,'depth_width_pilot.json')
    results=[]
    for index in range(3):
        results.append(train_variant.remote(study_id,index))
    volume.reload()
    summary=dict(study_id=study_id,complete=all(r['complete'] for r in results),variants=results,
                 automatic_continuation=False)
    atomic_json(Path('/artifacts/studies')/study_id/'study_progress.json',summary);volume.commit()
    print('Study finished: '+json.dumps(summary),flush=True)
    return summary


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=32768,timeout=5400,
              volumes={'/artifacts':volume})
def train_long_variant(study_id:str,index:int):
    return train_variant.local(study_id,index,hard_timeout_seconds=5400)


@app.function(image=image,cpu=.125,memory=256,timeout=86400,volumes={'/artifacts':volume})
def replicate_depth_width(budget_usd:float,short_only:bool=False):
    """Four architectures, three short seeds, then longer training within the stated budget."""
    from looped_moe.experiments.ablate import atomic_json
    from looped_moe.replication import RuntimeBudget,summarize_group,study_plan
    if not 1<budget_usd<=40:raise ValueError('Specify an approved budget above $1 and at most $40')
    recipe=json.loads(Path('/app/configs/depth_width_replication.json').read_text())
    policy=recipe['budget_policy']
    ledger=RuntimeBudget(budget_usd,policy['conservative_resource_usd_per_second'],
                         policy['overhead_reserve_usd'],policy['startup_margin_seconds'])
    group_id='depth-width-replication-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
    group=Path('/artifacts/studies')/group_id;group.mkdir(parents=True,exist_ok=False)
    # Short replication has priority. Larger approved budgets add all three long seeds.
    plan=study_plan(recipe,budget_usd,short_only)
    state=dict(group_id=group_id,complete=False,status='running',approved_budget_usd=budget_usd,short_only=short_only,
        plan=[dict(phase=p,seed=s,epochs=e) for p,s,e in plan],studies=[],
        automatic_continuation=False,budget_note='Conservative runtime admission, not an account billing cap; excludes unrelated account activity')
    atomic_json(group/'recipe.json',recipe)
    def persist():
        state['conservatively_accounted_usd']=ledger.accounted_usd
        atomic_json(group/'group_progress.json',state);volume.commit()
    persist()
    print(f'Replication group {group_id}; approved ${budget_usd:g}; sequential execution only',flush=True)
    try:
        for phase,seed,epochs in plan:
            hard=policy['short_hard_timeout_seconds'] if epochs==1 else policy['long_hard_timeout_seconds']
            if not ledger.can_start(hard):
                state.update(status='budget_limited');persist();break
            study_id=f'{group_id}-{phase}-seed{seed}'
            overrides=dict(seed=seed,training_epochs=epochs,
                training_soft_limit_seconds=1450 if epochs==1 else policy['long_training_soft_limit_seconds'])
            prepare_study.remote(study_id,'depth_width_replication.json',overrides)
            child=dict(study_id=study_id,phase=phase,seed=seed,epochs=epochs,complete=False,variants=[])
            state['studies'].append(child);persist()
            for index in range(len(recipe['variants'])):
                if not ledger.can_start(hard):
                    state.update(status='budget_limited');persist();return state
                started=time.monotonic()
                try:
                    function=train_variant if epochs==1 else train_long_variant
                    result=function.remote(study_id,index)
                finally:
                    ledger.charge(time.monotonic()-started);persist()
                child['variants'].append(result);persist()
                if not result['complete']:
                    state.update(status='training_incomplete');persist();return state
            volume.reload()
            child['complete']=True
            atomic_json(Path('/artifacts/studies')/study_id/'study_progress.json',
                dict(study_id=study_id,complete=True,variants=child['variants'],automatic_continuation=False))
            persist();summarize_group(group);volume.commit()
        else:
            state.update(complete=True,status='completed')
        persist();summarize_group(group);volume.commit()
        return state
    except Exception as error:
        state.update(status='failed',error_type=type(error).__name__);persist()
        raise
