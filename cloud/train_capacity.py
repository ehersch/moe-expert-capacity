"""Five sequential 200-step runs, $5 admission allowance, persistent resume states."""
import datetime
import hashlib
import json
from pathlib import Path
import time

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path('/app')
app = modal.App('looped-moe-expert-capacity')
volume = modal.Volume.from_name('looped-moe-training', create_if_missing=False)
image = (modal.Image.debian_slim(python_version='3.12')
         .uv_pip_install('torch==2.15.0', 'numpy==2.5.5', 'datasets==5.2.0', 'tokenizers==0.22.2', 'einops==0.8.2')
         .env({'PYTHONPATH': '/app', 'OMP_NUM_THREADS': '4'})
         .add_local_dir(ROOT/'looped_moe', '/app/looped_moe', ignore=['__pycache__'])
         .add_local_file(ROOT/'configs/expertogenesis.json', '/app/configs/expertogenesis.json')
         .add_local_file(ROOT/'configs/expert_capacity_pilot.json', '/app/configs/expert_capacity_pilot.json'))
DATA = Path('/artifacts/datasets/five-domain-v1')


@app.function(image=image, cpu=4, memory=8192, timeout=240, volumes={'/artifacts': volume})
def prepare(study_id: str):
    import torch
    from looped_moe.capacity import configuration
    from looped_moe.train import build_model
    from looped_moe.screening import backbone_state, fingerprint
    from looped_moe.experiments.ablate import atomic_json, digest
    volume.reload()
    recipe = json.loads(Path('/app/configs/expert_capacity_pilot.json').read_text())
    base = json.loads(Path('/app/configs/expertogenesis.json').read_text())
    metadata = json.loads((DATA/f'tokens-{recipe["cache_token_budget"]}'/'manifest.json').read_text())
    if digest(DATA/'tokenizer.json') != metadata['identity']['tokenizer_sha256']:
        raise ValueError('Tokenizer mismatch')
    if sum(d['tokens']['train'] for d in metadata['domains']) != recipe['cache_token_budget']:
        raise ValueError('Wrong cache size')
    hashes = {}
    for domain in metadata['domains']:
        for split, count in domain['tokens'].items():
            path = DATA/f'tokens-{recipe["cache_token_budget"]}'/f'{domain["domain"]}-{split}.bin'
            if path.stat().st_size != 2*count:
                raise ValueError('Truncated corpus')
            hashes[str(path.relative_to(DATA))] = digest(path)
    base['data']['sources'] = json.loads((DATA/'source_config.json').read_text())['data']['sources']
    study = Path('/artifacts/studies')/study_id
    study.mkdir(parents=True, exist_ok=False)
    import shutil
    shutil.copytree('/app/looped_moe', study/'source/looped_moe', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree('/app/configs', study/'source/configs')
    torch.set_num_threads(4)
    torch.manual_seed(recipe['seed'])
    common = build_model(base['model']).state_dict()
    backbone_hash = fingerprint(backbone_state(common))
    identities = {}
    for variant in recipe['variants']:
        name = variant['name']
        c = configuration(base, recipe, variant, DATA, study/name)
        torch.manual_seed(recipe['seed'])
        model = build_model(c['model'])
        state = model.state_dict()
        for key, value in common.items():
            if key in state and state[key].shape == value.shape:
                state[key] = value.clone()
        model.load_state_dict(state)
        if fingerprint(backbone_state(state)) != backbone_hash:
            raise ValueError('Unmatched backbone')
        initial = study/f'{name}-initial.pt'
        torch.save(state, initial)
        c['training'].update(initial_weights=str(initial), expected_initial_sha256=fingerprint(state))
        atomic_json(study/f'{name}-config.json', c)
        identities[name] = dict(parameters=model.parameter_counts(), initial_sha256=fingerprint(state),
                                backbone_sha256=backbone_hash)
    atomic_json(study/'recipe.json', recipe)
    atomic_json(study/'identity.json', dict(variants=identities, cache_sha256=hashes,
        code_sha256={str(p.relative_to('/app')): digest(p) for p in Path('/app/looped_moe').rglob('*.py')},
        continuation='50M token presentations over five shuffled passes of the existing 10M-token corpus; no new source download'))
    volume.commit()
    return str(study)


@app.function(image=image, gpu='A100-80GB', cpu=4, memory=32768, timeout=900,
              volumes={'/artifacts': volume}, retries=0)
def train_variant(study_id: str, name: str):
    import torch
    from looped_moe.train import run
    from looped_moe.experiments.ablate import atomic_json, digest
    volume.reload()
    study = Path('/artifacts/studies')/study_id
    c = json.loads((study/f'{name}-config.json').read_text())
    output = Path(c['output_dir'])
    if output.exists():
        raise ValueError('Existing variant; refusing overwrite or automatic continuation')
    try:
        result = run(c, 'cuda', max_steps=200)
        path = output/'step_00000200.pt'
        if result['steps'] == 200:
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            if checkpoint['step'] != 200 or not checkpoint['optimizer']['state']:
                raise ValueError('Incomplete resume state')
            if checkpoint['config'] != c:
                raise ValueError('Checkpoint configuration differs')
            del checkpoint
            resume = dict(checkpoint=str(path), checkpoint_sha256=digest(path),
                          next_optimizer_step=201, config=str(output/'config.json'),
                          command=f'python -m looped_moe.train --config {output}/config.json --resume {path} --max-steps 400',
                          automatic_continuation=False)
            atomic_json(output/'resume.json', resume)
        atomic_json(study/f'{name}-result.json', result)
        return result
    finally:
        volume.commit()


@app.function(image=image, cpu=.125, memory=256, timeout=5400, volumes={'/artifacts': volume}, retries=0)
def launch():
    from looped_moe.replication import RuntimeBudget
    from looped_moe.experiments.ablate import atomic_json
    recipe = json.loads(Path('/app/configs/expert_capacity_pilot.json').read_text())
    study_id = 'expert-capacity-200-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
    print(f'STUDY_ID={study_id}', flush=True)
    # Reserve preparation/coordinator overhead, and admit each full 15-minute GPU call.
    ledger = RuntimeBudget(5., .00095, .35, 60)
    prepare.remote(study_id)
    volume.reload()
    study = Path('/artifacts/studies')/study_id
    state = dict(study_id=study_id, status='running', complete=False, initial_budget_usd=5,
                 initial_steps=200, automatic_continuation=False, variants=[])
    def persist():
        state['conservatively_accounted_usd'] = ledger.accounted_usd
        atomic_json(study/'pilot_progress.json', state)
        volume.commit()
    persist()
    try:
        for variant in recipe['variants']:
            if not ledger.can_start(900):
                state['status'] = 'budget_limited'
                break
            started = time.monotonic()
            try:
                result = train_variant.remote(study_id, variant['name'])
            finally:
                ledger.charge(time.monotonic()-started)
                volume.reload()
                persist()
            state['variants'].append(dict(name=variant['name'], **result))
            persist()
            if result['steps'] != 200:
                state['status'] = 'runtime_limited'
                break
        else:
            state.update(status='completed', complete=True)
            order_hashes = {r['data_order_sha256'] for r in state['variants']}
            if len(order_hashes) != 1:
                raise ValueError('Different data order between variants')
        persist()
        print(json.dumps(state), flush=True)
        return state
    except Exception as error:
        state.update(status='failed', error_type=type(error).__name__)
        persist()
        raise
