"""Matched training-study configs and same-GPU checkpoint comparison."""
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from .data import byte_lengths
from .experiments.ablate import sample_documents,forward_intervention,summarize,atomic_json,digest
from .train import build_model


def fingerprint(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def backbone_state(state):
    """Parameters unaffected by expert depth/width, including attention and embeddings."""
    return {k:v for k,v in state.items() if not k.startswith('additional_ffns.')
            and not any(part in k for part in ('.experts.','.expert_router.','.layer_norm_2.','.mlp.'))}


def depth_width_initializations(base,recipe,study):
    """Match the backbone exactly; use independent draws for independent expert banks."""
    study=Path(study)
    torch.manual_seed(recipe['seed'])
    common=build_model(base['model']).state_dict()
    backbone=backbone_state(common)
    identities={}
    for variant in recipe['variants']:
        settings={**base['model'],**variant.get('model_overrides',{}),
                  'num_loops':len(variant['execution_schedule']),
                  'execution_schedule':variant['execution_schedule']}
        torch.manual_seed(recipe['seed'])
        model=build_model(settings)
        state=model.state_dict()
        # Equal-shaped FFN tensors match too; wide tensors keep their seeded draws.
        for key,value in common.items():
            if key in state and state[key].shape==value.shape:
                state[key]=value.clone()
        model.load_state_dict(state)
        if fingerprint(backbone_state(state))!=fingerprint(backbone):
            raise ValueError('Backbone initialization differs')
        path=study/(variant['name']+'-initial.pt')
        torch.save(state,path)
        identities[variant['name']]=dict(initial_model_sha256=fingerprint(state),
            backbone_sha256=fingerprint(backbone_state(state)),parameters=model.parameter_counts(),
            initial_file=path.name)
    return identities


def configuration(base,recipe,variant,data_root,output,initial_path,initial_hash):
    c=copy.deepcopy(base)
    ops=variant['execution_schedule']
    c['model'].update(variant.get('model_overrides',{}))
    c['model'].update(num_loops=len(ops),execution_schedule=ops)
    c['training'].update(token_budget=recipe['token_budget_per_variant'],
        full_token_budget=recipe['token_budget_per_variant']*recipe.get('training_epochs',1),
        epochs=recipe.get('training_epochs',1),seed=recipe['seed'],
        log_interval=10,eval_interval=recipe['evaluation_interval'],save_interval=recipe['checkpoint_interval'],
        max_runtime_seconds=recipe['training_soft_limit_seconds'],initial_weights=str(initial_path),
        expected_initial_sha256=initial_hash,evaluate_initial=True,save_routing_history=True)
    c['data']['root']=str(data_root);c['output_dir']=str(output)
    c['wandb']['enabled']=False
    c['experiments'].update(enabled=True,probe_interval=recipe['evaluation_interval'],
        probe_documents_per_domain=recipe['probe_documents_per_domain'],probe_tokens=128,ablation=False,ablation_interval=0)
    return c


@torch.inference_mode()
def compare_checkpoints(study,data_root,discovery_protocol,count=32,device='cuda',max_seconds=200):
    """Load final checkpoints together so all schedules use the same timing hardware."""
    started=time.monotonic();study=Path(study);data_root=Path(data_root)
    directory=study/'comparison';directory.mkdir(exist_ok=False)
    recipe=json.loads((study/'recipe.json').read_text());variants=recipe['variants']
    tokenizer=Tokenizer.from_file(str(data_root/'tokenizer.json'));lengths=byte_lengths(tokenizer)
    heldout=json.loads((data_root/'heldout.json').read_text())
    discovery=json.loads(Path(discovery_protocol).read_text());excluded={h for group in discovery['document_sha256'] for h in group}
    domains=[s['domain'] for s in json.loads((study/variants[0]['name']/'config.json').read_text())['data']['sources']]
    samples=sample_documents(heldout,tokenizer,excluded,domains,count,128,seed=20261217)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    models={};records={};checkpoint_details={}
    for variant in variants:
        if time.monotonic()-started>max_seconds:raise TimeoutError('Comparison time budget exhausted')
        name=variant['name'];path=study/name/'last.pt'
        state=torch.load(path,map_location='cpu',weights_only=True)
        model=build_model(state['config']['model']);model.load_state_dict(state['model']);model.to(device).eval()
        models[name]=model;rows=[];arrays={}
        for start in range(0,len(samples),4):
            if time.monotonic()-started>max_seconds:raise TimeoutError('Comparison time budget exhausted')
            batch=samples[start:start+4];x=torch.tensor([r['input_ids'] for r in batch],device=device);y=torch.tensor([r['labels'] for r in batch],device=device)
            if recipe.get('native_forward',False):
                logits=model(x);data={}
            else:
                logits,data,_=forward_intervention(model,x,dict(schedule=['M' in op for op in model.execution_schedule],
                    attention_schedule=['A' in op for op in model.execution_schedule],_labels=y),True)
            losses=F.cross_entropy(logits.float().flatten(0,1),y.flatten(),reduction='none').reshape_as(y).cpu()
            for i,row in enumerate(batch):
                rows.append(dict(domain=row['domain'],document_sha256=row['document_sha256'],tokens=128,
                    bytes=int(lengths[torch.tensor(row['labels'])].sum()),nll_sum=float(losses[i].sum())))
            data['token_loss']=losses.numpy()
            for key,value in data.items():arrays.setdefault(key,[]).append(value)
        records[name]=rows
        np.savez_compressed(directory/f'{name}.npz',**{k:np.concatenate(v) for k,v in arrays.items()})
        progress=json.loads((study/name/'progress.json').read_text())
        checkpoint_details[name]=dict(checkpoint_sha256=digest(path),tokens_seen=state['tokens_seen'],steps=state['step'],complete=progress['complete'],
            initial_model_sha256=progress['initial_model_sha256'],data_order_sha256=progress['data_order_sha256'],
            parameters=model.parameter_counts(),execution_trace=model.execution_trace())
        del state
    initial_hashes={s['initial_model_sha256'] for s in checkpoint_details.values()}
    if recipe.get('initialization_mode')=='shared_backbone':
        identity=json.loads((study/'identity.json').read_text())['variants']
        if len({v['backbone_sha256'] for v in identity.values()})!=1:
            raise ValueError('Unmatched backbone initialization')
        for name,details in checkpoint_details.items():
            if details['initial_model_sha256']!=identity[name]['initial_model_sha256']:
                raise ValueError('Unexpected per-variant initialization')
    elif len(initial_hashes)!=1:raise ValueError('Unmatched initialization')
    if all(s['complete'] for s in checkpoint_details.values()) and len({s['data_order_sha256'] for s in checkpoint_details.values()})!=1:
        raise ValueError('Completed runs have different training order')
    baseline=records[variants[0]['name']]
    for name,rows in records.items():atomic_json(directory/f'{name}.json',dict(documents=rows,summary=summarize(rows,baseline)))
    timings={};per_domain={};rounds=0
    benchmark={d:[r for r in samples if r['domain']==d][:4] for d in domains}
    xs={d:torch.tensor([r['input_ids'] for r in batch],device=device) for d,batch in benchmark.items()}
    for model in models.values():
        for _ in range(3):model(next(iter(xs.values())))
    rng=random.Random(20261217)
    for repeat in range(12):
        order=[(d,name) for d in domains for name in models];rng.shuffle(order);trial=[]
        for d,name in order:
            if time.monotonic()-started>max_seconds:break
            torch.cuda.synchronize();tick=time.perf_counter();models[name](xs[d]);torch.cuda.synchronize()
            trial.append((d,name,time.perf_counter()-tick))
        if len(trial)!=len(order):break
        for d,name,elapsed in trial:
            timings.setdefault(name,[]).append(elapsed);per_domain.setdefault(d,{}).setdefault(name,[]).append(elapsed)
        rounds+=1
    atomic_json(directory/'timing.json',dict(samples_seconds=timings,per_domain_samples_seconds=per_domain,
        median_seconds={k:float(np.median(v)) for k,v in timings.items()},balanced_rounds=rounds,
        batch_size=4,sequence_length=128,precision='fp32',tf32=False,gpu=torch.cuda.get_device_name()))
    atomic_json(directory/'manifest.json',dict(recipe=recipe,checkpoint_details=checkpoint_details,
        tokenizer_sha256=digest(data_root/'tokenizer.json'),heldout_sha256=digest(data_root/'heldout.json'),
        excluded_discovery_hashes=sorted(excluded),documents=[{k:v for k,v in r.items() if k not in ('input_ids','labels')} for r in samples],
        interpretation='Separately trained schedules, equal-token comparison only when every run is complete; single seed screening',
        all_training_complete=all(s['complete'] for s in checkpoint_details.values()),same_gpu_comparison=True))
    return dict(directory=str(directory),all_training_complete=all(s['complete'] for s in checkpoint_details.values()),timing_rounds=rounds)
