"""Paired token difficulty, routing, and output interventions on saved models."""
from contextlib import contextmanager
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from looped_moe.train import build_model
from .ablate import atomic_json,digest,sample_documents


FIELDS=['group_count','total_count','group_gate','total_gate','group_raw_energy',
        'total_raw_energy','group_gated_energy','total_gated_energy']


def difficulty_bins(loss,bins=5):
    """Within-domain reference-loss rank bins; stable tie breaking, no re-scoring."""
    loss=np.asarray(loss)
    if loss.ndim!=2 or not np.isfinite(loss).all() or bins<2 or loss.size<bins:
        raise ValueError('Expected finite document × token losses and at least two bins')
    order=np.argsort(loss.ravel(),kind='stable');ranks=np.empty(loss.size,dtype=np.int64)
    ranks[order]=np.arange(loss.size)
    return (ranks*bins//loss.size).reshape(loss.shape).astype(np.uint8)


def expert_groups(settings,paired_ids,seed):
    widths=settings.get('expert_hidden_dims') or [settings['mlp_dim']//settings['num_experts']]*settings['num_experts']
    heterogeneous=min(widths)!=max(widths)
    large=[i for i,w in enumerate(widths) if w>min(widths)] if heterogeneous else list(paired_ids)
    small=[i for i in range(len(widths)) if i not in large]
    if len(large)!=4 or len(small)!=12:raise ValueError('Expected a four-versus-twelve paired partition')
    random.Random(20261230+seed).shuffle(small)
    return dict(widths=widths,group_ids=large,group_role='large' if heterogeneous else 'paired_id_subset_control',
                small_control_groups=[small[i:i+4] for i in range(0,12,4)])


@contextmanager
def output_intervention(model,layer_index,expert_ids,scale):
    """Change one bank's selected contributions; preserve gates/IDs at that bank."""
    if not 0<=scale<=1:raise ValueError('Scale must be in [0,1]')
    layer=model.layers[layer_index];previous=getattr(layer,'experiment_observer',None)
    if previous is not None:raise ValueError('Interventions require observers to be disabled')
    selected=set(expert_ids)
    def observe(expert,positions,gates,raw,weighted):
        if expert in selected:weighted.mul_(scale)
    layer.experiment_observer=observe
    try:yield
    finally:layer.experiment_observer=previous


@torch.inference_mode()
def observe_batch(model,x,y,group_ids,amp):
    """Read-only observer; coordinates remain paired with reference target tokens."""
    layers=len(model.layers);k=model.layers[0].active_experts
    totals=torch.zeros(layers,x.numel(),len(FIELDS),device=x.device,dtype=torch.float32)
    selected=set(group_ids)
    def observer(layer):
        def collect(expert,positions,gates,raw,weighted):
            inside=expert in selected
            ones=torch.ones_like(gates,dtype=torch.float32)
            raw_power=raw.float().square().mean(-1);power=weighted.float().square().mean(-1)
            g=gates.float()
            values=torch.stack([ones*inside,ones,g*inside,g,raw_power*inside,raw_power,power*inside,power],dim=-1)
            totals[layer].index_add_(0,positions,values)
        return collect
    try:
        for i,layer in enumerate(model.layers):
            if getattr(layer,'experiment_observer',None) is not None:raise ValueError('Unexpected existing observer')
            layer.experiment_observer=observer(i)
        with amp():out=model(x,return_router=True)
        losses=F.cross_entropy(out.logits.float().flatten(0,1),y.flatten(),reduction='none').reshape_as(y)
        ids=torch.stack(out.selections,dim=2)
    finally:
        for layer in model.layers:layer.experiment_observer=None
    values=totals.permute(1,0,2).reshape(*y.shape,layers,len(FIELDS))
    if not bool((values[...,1]==k).all()):raise ValueError('Missing or duplicate selected contributions')
    expected=(ids[...,None]==torch.tensor(group_ids,device=x.device)).any(-1).sum(-1)
    if not bool((expected==values[...,0]).all()):raise ValueError('Observer/group routing mismatch')
    if not bool(torch.isfinite(values).all() and torch.isfinite(losses).all()):raise ValueError('Nonfinite measurements')
    return dict(loss=losses.cpu().numpy(),selected_ids=ids.cpu().numpy().astype(np.uint8),
                **{name:values[...,i].cpu().numpy() for i,name in enumerate(FIELDS)})


def document_bootstrap_delta(changed,baseline,mask,repeats=512,seed=20261230):
    """Paired document resampling, retaining all tokens and layers within a doc."""
    changed,baseline,mask=np.asarray(changed),np.asarray(baseline),np.asarray(mask)
    if changed.shape!=baseline.shape or changed.shape!=mask.shape:raise ValueError('Paired shapes differ')
    numerators=((changed-baseline)*mask).sum(1);denominators=mask.sum(1)
    count=denominators.sum()
    if not count:return dict(delta_loss=None,document_bootstrap_95=None,tokens=0)
    indices=np.random.default_rng(seed).integers(0,len(changed),size=(repeats,len(changed)))
    den=denominators[indices].sum(1);num=numerators[indices].sum(1)
    values=num[den>0]/den[den>0]
    return dict(delta_loss=float(numerators.sum()/count),document_bootstrap_95=np.quantile(values,[.025,.975]).tolist(),tokens=int(count))


def summarize(output,recipe):
    output=Path(output);protocol=json.loads((output/'protocol.json').read_text())
    references={};result=dict(complete=False,metric='cross_entropy_nats_per_token',difficulty_reference=recipe['reference_model'],models={},interventions=[])
    for domain in protocol['domains']:
        references[domain]=np.load(output/'baseline'/recipe['reference_model'].replace('/','_')/(domain+'.npz'))['loss']
    bins={d:difficulty_bins(loss,recipe['difficulty_bins']) for d,loss in references.items()}
    # Reference bins never change with the tested model or output intervention.
    for key,model in protocol['models'].items():
        domains={}
        for domain in protocol['domains']:
            a=np.load(output/'baseline'/key.replace('/','_')/(domain+'.npz'));levels=[]
            for level in range(recipe['difficulty_bins']):
                mask=bins[domain]==level;n=int(mask.sum());g=a['group_count'][mask];total=a['total_count'][mask]
                gate=a['group_gate'][mask];all_gate=a['total_gate'][mask];power=a['group_gated_energy'][mask];all_power=a['total_gated_energy'][mask]
                levels.append(dict(bin=level,tokens=n,reference_mean_loss=float(references[domain][mask].mean()),
                    model_mean_loss=float(a['loss'][mask].mean()),group_selected_slot_share=float(g.sum()/total.sum()),
                    per_layer_group_selected_slot_share=(g.sum(0)/total.sum(0)).tolist(),
                    group_gate_mass_share=float(gate.sum()/all_gate.sum()),group_gated_energy_share=float(power.sum()/all_power.sum())))
            domains[domain]=dict(loss=float(a['loss'].mean()),difficulty_bins=levels)
        result['models'][key]=dict(group_role=model['groups']['group_role'],domains=domains)
    for record in protocol.get('completed_interventions',[]):
        key=record['model'];case=dict(**record,domains={})
        for domain in protocol['domains']:
            baseline=np.load(output/'baseline'/key.replace('/','_')/(domain+'.npz'))['loss']
            changed=np.load(output/'interventions'/record['case_id']/(domain+'.npz'))['loss']
            case['domains'][domain]=dict(all_tokens=document_bootstrap_delta(changed,baseline,np.ones_like(baseline,dtype=bool),recipe['bootstrap_documents']),
                easiest=document_bootstrap_delta(changed,baseline,bins[domain]==0,recipe['bootstrap_documents']),
                hardest=document_bootstrap_delta(changed,baseline,bins[domain]==recipe['difficulty_bins']-1,recipe['bootstrap_documents']))
        result['interventions'].append(case)
    result['complete']=len(result['models'])==12 and len(result['interventions'])==120
    result['notes']=['Difficulty is fixed-reference next-token surprisal, not a semantic reasoning-difficulty label.',
        'Bootstrap intervals resample documents within each training seed; checkpoints, tokens and layers are not independent training seeds.',
        'Each ablation changes one layer; gate/selection decisions are unchanged at that layer, while downstream routing may change.',
        'Small controls remove four experts, matching the number of large experts, not their parameter count or removed energy.',
        'Half-scaling is an inference intervention on existing weights, not a newly trained gating architecture.',
        'Output-energy share omits cross-expert vector cross terms and is not causal importance.']
    atomic_json(output/'summary.json',result);return result


@torch.inference_mode()
def evaluate(group,data,output,recipe,persist=lambda:None):
    started=time.monotonic();group,data,output=map(Path,[group,data,output]);output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    def check():
        if time.monotonic()-started>recipe['gpu_soft_timeout_seconds']:raise TimeoutError('Diagnostic runtime allowance exhausted')
    def amp():return torch.autocast('cuda',dtype=torch.bfloat16)
    def save_progress(stage,**extra):
        atomic_json(output/'progress.json',dict(complete=False,stage=stage,elapsed_seconds=time.monotonic()-started,training_launched=False,**extra));persist()
    original=Path('/artifacts/studies')/json.loads((group/'recipe.json').read_text())['existing_study']
    studies={42:original,43:group/'seed_43',44:group/'seed_44'}
    tokenizer=Tokenizer.from_file(str(data/'tokenizer.json'));heldout=json.loads((data/'heldout.json').read_text())
    prior=json.loads((group/'final_evaluation/expanded_probes.json').read_text());domains=list(prior['document_sha256'])
    samples=sample_documents(heldout,tokenizer,set(),domains,recipe['documents_per_domain'],recipe['tokens_per_document'],recipe['probe_seed'])
    records={d:[r for r in samples if r['domain']==d] for d in domains}
    if {d:[r['document_sha256'] for r in rows] for d,rows in records.items()}!=prior['document_sha256']:raise ValueError('Common held-out probe identities changed')
    protocol=dict(domains=domains,recipe=recipe,document_sha256=prior['document_sha256'],models={},completed_interventions=[],
                  torch_version=str(torch.__version__),gpu=torch.cuda.get_device_name(),cuda_version=torch.version.cuda)
    atomic_json(output/'protocol.json',protocol);save_progress('loading')
    models={}
    # All baselines first, so fixed reference difficulty is available even on a partial run.
    order=[(42,'uniform_capacity')]+[(s,n) for s in recipe['seeds'] for n in recipe['variants'] if (s,n)!=(42,'uniform_capacity')]
    for seed,name in order:
        check();study=studies[seed];key=f'{seed}/{name}';path=study/name/f'step_{recipe["checkpoint_step"]:08d}.pt'
        expected=json.loads((study/name/'resume.json').read_text())['checkpoint_sha256']
        if digest(path)!=expected:raise ValueError('Checkpoint SHA256 changed')
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state['step']!=1000 or state['tokens_seen']!=32762240:raise ValueError('Wrong checkpoint exposure')
        settings=state['config']['model'];model=build_model(settings);model.load_state_dict(state['model']);model.cuda().eval();del state
        if model.num_loops!=1 or len(model.layers)!=8:raise ValueError('Expected single-pass eight-layer checkpoint')
        mixed=json.loads((study/'mixed/config.json').read_text())['model'];paired=[i for i,w in enumerate(mixed['expert_hidden_dims']) if w>min(mixed['expert_hidden_dims'])]
        groups=expert_groups(settings,paired,seed)
        protocol['models'][key]=dict(checkpoint=str(path),checkpoint_sha256=expected,settings=settings,groups=groups)
        target=output/'baseline'/key.replace('/','_');target.mkdir(parents=True)
        for domain,rows in records.items():
            chunks=[]
            for start in range(0,len(rows),recipe['batch_size']):
                check();batch=rows[start:start+recipe['batch_size']]
                x=torch.tensor([r['input_ids'] for r in batch],device='cuda');y=torch.tensor([r['labels'] for r in batch],device='cuda')
                chunks.append(observe_batch(model,x,y,groups['group_ids'],amp))
            arrays={field:np.concatenate([c[field] for c in chunks]) for field in chunks[0]}
            np.savez_compressed(target/(domain+'.npz'),**arrays)
        atomic_json(output/'protocol.json',protocol);save_progress('baselines',model=key,models_done=len(protocol['models']))
        print(f'Token-level baseline saved: {key}',flush=True)
        if name=='mixed':models[seed]=model
        else:del model;torch.cuda.empty_cache()
    # One bank changed at a time; three disjoint four-small-expert controls per seed.
    for seed,model in models.items():
        key=f'{seed}/mixed';groups=protocol['models'][key]['groups']
        for layer in range(8):
            for condition in recipe['interventions']:
                check();scale=.5 if condition=='large_half' else 0.
                ids=groups['small_control_groups'][int(condition[-1])] if condition.startswith('small_zero') else groups['group_ids']
                case_id=f'{seed}_layer{layer}_{condition}';target=output/'interventions'/case_id;target.mkdir(parents=True)
                with output_intervention(model,layer,ids,scale):
                    for domain,rows in records.items():
                        losses=[]
                        for start in range(0,len(rows),recipe['batch_size']):
                            check();batch=rows[start:start+recipe['batch_size']]
                            x=torch.tensor([r['input_ids'] for r in batch],device='cuda');y=torch.tensor([r['labels'] for r in batch],device='cuda')
                            with amp():logits=model(x)
                            losses.append(F.cross_entropy(logits.float().flatten(0,1),y.flatten(),reduction='none').reshape_as(y).cpu().numpy())
                        np.savez_compressed(target/(domain+'.npz'),loss=np.concatenate(losses))
                protocol['completed_interventions'].append(dict(case_id=case_id,model=key,layer=layer,condition=condition,expert_ids=ids,scale=scale))
                atomic_json(output/'protocol.json',protocol);save_progress('interventions',case=case_id,cases_done=len(protocol['completed_interventions']))
                print(f'Paired output intervention {len(protocol["completed_interventions"])}/120: {case_id}',flush=True)
    check();summary=summarize(output,recipe)
    result=dict(complete=summary['complete'],models=12,interventions=120,elapsed_seconds=time.monotonic()-started,training_launched=False)
    atomic_json(output/'progress.json',result);persist();return result
