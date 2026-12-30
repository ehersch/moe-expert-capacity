"""Evaluation-only residual measurements and matched attention-scaling interventions."""
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from looped_moe.data import byte_lengths
from looped_moe.train import build_model
from .ablate import atomic_json,digest,sample_documents,summarize


METRICS=('residual_rms_before','residual_rms_after','residual_mean_before','residual_mean_after',
         'residual_variance_before','residual_variance_after','raw_update_rms','update_rms',
         'update_residual_ratio','state_cosine','update_residual_cosine',
         'attention_entropy','attention_entropy_normalized','attention_entropy_head_std',
         'router_entropy','router_topk_mass')


def conditions():
    native=[dict(name=f'{name}_native',model=name,scope='gap',alpha=1.)
            for name in ['am_am','am_a_a_am','aam_aam']]
    # Primary contrasts come first; all choices are fixed before scoring the new sample.
    interventions=[('gap',.5),('moe_passes',.5),('gap',0.),('gap',.25),('gap',.75),('gap',1.25),
                   ('moe_passes',0.),('moe_passes',1.25)]
    return native+[dict(name=f'am_a_a_am_{scope}_alpha{alpha:g}',model='am_a_a_am',scope=scope,alpha=alpha)
                   for scope,alpha in interventions]


def rms(x):return x.float().square().mean(-1).sqrt()


def cosine(a,b):
    a=a.float();b=b.float()
    value=F.cosine_similarity(a,b,dim=-1)
    return value.masked_fill((rms(a)==0)|(rms(b)==0),float('nan'))


def attention_stats(module,x):
    """Diagnostic QK reconstruction only; leave native causal SDPA computation unchanged."""
    b,t,d=x.shape;heads=module.num_heads;width=d//heads
    q=module.Q(x).reshape(b,t,heads,width).transpose(1,2).float()
    k=module.K(x).reshape(b,t,heads,width).transpose(1,2).float()
    scores=q@k.transpose(-1,-2)/math.sqrt(width)
    scores=scores.masked_fill(torch.ones(t,t,device=x.device,dtype=torch.bool).triu(1),-float('inf'))
    p=scores.softmax(-1)
    entropy=-(p*p.clamp_min(1e-30).log()).sum(-1)
    denominator=torch.arange(1,t+1,device=x.device,dtype=torch.float32).log()
    normalized=entropy/denominator.clamp_min(1e-12)
    normalized[:,:,0]=float('nan')  # A single available key has undefined normalized entropy.
    return dict(attention_entropy=entropy.mean(1),attention_entropy_normalized=normalized.mean(1),
                attention_entropy_head_std=normalized.std(1,correction=0))


@torch.inference_mode()
def diagnose(model,x,labels,alpha=1.,scope='gap',measure_attention=True):
    if model.training:raise ValueError('Residual diagnostics require model.eval()')
    if scope not in ('gap','moe_passes') or not math.isfinite(alpha) or alpha<0:
        raise ValueError('Invalid scaling intervention')
    schedule=model.execution_schedule;executed=[i for i,op in enumerate(schedule) if op=='AM']
    if len(executed)!=2:raise ValueError('This experiment requires exactly two MoE passes')
    first,last=executed;gap_passes=[i for i in range(first+1,last) if schedule[i]=='A']
    targets=gap_passes if scope=='gap' else executed
    b,t=x.shape;layers=len(model.layers);k=model.layers[0].active_experts
    selections=torch.full((b,len(schedule),layers,t,k),-1,dtype=torch.int16)
    records=[];trace=[];before={};before_m={};attention={};router={};handles=[]
    boundary_loss=[];gap_cosine=None;gap_rms_ratio=None;first_moe_output=None
    old_observers=[getattr(layer,'routing_observer',None) for layer in model.layers]
    def record(module,index,kind,pre,raw,delta):
        loop=module.current_loop;after=pre+delta
        values=dict(residual_rms_before=rms(pre),residual_rms_after=rms(after),
                    residual_mean_before=pre.float().mean(-1),residual_mean_after=after.float().mean(-1),
                    residual_variance_before=pre.float().var(-1,correction=0),residual_variance_after=after.float().var(-1,correction=0),
                    raw_update_rms=rms(raw),update_rms=rms(delta),update_residual_ratio=rms(delta)/rms(pre).clamp_min(1e-12),
                    state_cosine=cosine(pre,after),update_residual_cosine=cosine(delta,pre))
        values.update(attention[(loop,index)] if kind=='A' and measure_attention else {})
        values.update(router[(loop,index)] if kind=='M' else {})
        blank=np.full((b,t),np.nan,dtype=np.float32)
        records.append({key:values[key].cpu().numpy() if key in values else blank for key in METRICS})
        trace.append(dict(loop=loop,layer=index,branch=kind,attention_scale=alpha if loop in targets and kind=='A' else 1.))
    try:
        for index,layer in enumerate(model.layers):
            def capture_pre(module,args,index=index):
                nonlocal gap_cosine,gap_rms_ratio
                loop=module.current_loop;before[(loop,index)]=args[0]
                if index==0 and loop==last:
                    gap_cosine=cosine(first_moe_output,args[0]).cpu().numpy()
                    gap_rms_ratio=(rms(args[0])/rms(first_moe_output).clamp_min(1e-12)).cpu().numpy()
            handles.append(layer.register_forward_pre_hook(capture_pre))
            def capture_attention(module,args,index=index,layer=layer):
                if measure_attention:attention[(layer.current_loop,index)]=attention_stats(module,args[0])
            handles.append(layer.attention.register_forward_pre_hook(capture_attention))
            def scale_and_record(module,args,output,index=index,layer=layer):
                loop=layer.current_loop
                delta=output*alpha if loop in targets else output
                record(layer,index,'A',before[(loop,index)],output,delta)
                return delta
            handles.append(layer.attn_dropout.register_forward_hook(scale_and_record))
            def capture_m_input(module,args,index=index,layer=layer):before_m[(layer.current_loop,index)]=args[0]
            handles.append(layer.layer_norm_2.register_forward_pre_hook(capture_m_input))
            def observe_router(p,ids,index=index,layer=layer):
                loop=layer.current_loop
                selections[:,loop,index]=ids.reshape(b,t,k).to('cpu',dtype=torch.int16)
                router[(loop,index)]=dict(router_entropy=(-(p*p.clamp_min(1e-30).log()).sum(-1)).reshape(b,t),
                                          router_topk_mass=p.gather(-1,ids).sum(-1).reshape(b,t))
            layer.routing_observer=observe_router
            def record_m(module,args,output,index=index,layer=layer):
                record(layer,index,'M',before_m[(layer.current_loop,index)],output,output)
            handles.append(layer.mlp_dropout.register_forward_hook(record_m))
            def end_pass(module,args,output,index=index):
                nonlocal first_moe_output
                if index!=layers-1:return
                loop=module.current_loop
                if loop==first:first_moe_output=output
                logits=model.lm_head(model.final_norm(output)).float()
                boundary_loss.append(F.cross_entropy(logits.flatten(0,1),labels.flatten(),reduction='none').reshape(b,t).cpu().numpy())
            handles.append(layer.register_forward_hook(end_pass))
        logits=model(x)
        losses=F.cross_entropy(logits.float().flatten(0,1),labels.flatten(),reduction='none').reshape(b,t).cpu().numpy()
    finally:
        for handle in handles:handle.remove()
        for layer,observer in zip(model.layers,old_observers):layer.routing_observer=observer
    arrays={key:np.stack([r[key] for r in records],axis=1) for key in METRICS}
    arrays.update(token_loss=losses,selections=selections.numpy(),boundary_logit_lens_loss=np.stack(boundary_loss,axis=1),
                  gap_cosine=gap_cosine,gap_rms_ratio=gap_rms_ratio)
    return logits,arrays,trace


def fresh_sample(data_root,study_root,count=32,length=128,seed=1729):
    data_root=Path(data_root);study_root=Path(study_root)
    heldout=json.loads((data_root/'heldout.json').read_text())
    prior=json.loads((study_root/'comparison/manifest.json').read_text())
    metadata=json.loads((data_root/'tokens-10000000/manifest.json').read_text())
    excluded=set(prior['excluded_discovery_hashes'])|{r['document_sha256'] for r in prior['documents']}
    # All reserved hashes are globally unique; cache construction consumes the prefix
    # of each domain's held-out list, including the truncated final validation document.
    for d in metadata['domains']:excluded.update(h for h,_ in heldout[d['domain']][:d['documents']['validation']])
    tokenizer=Tokenizer.from_file(str(data_root/'tokenizer.json'))
    if digest(data_root/'tokenizer.json')!=metadata['identity']['tokenizer_sha256']:raise ValueError('Wrong tokenizer')
    domains=[d['domain'] for d in metadata['domains']]
    return sample_documents(heldout,tokenizer,excluded,domains,count,length,seed),tokenizer,excluded


def finite_mean(value):
    value=np.asarray(value)
    return float(value[np.isfinite(value)].mean()) if np.isfinite(value).any() else None


@torch.inference_mode()
def run(study_root,data_root,output,count=32,device='cuda',max_seconds=660):
    if count<1 or max_seconds<=0:raise ValueError('Positive document count and runtime required')
    started=time.monotonic();study_root=Path(study_root);data_root=Path(data_root);output=Path(output)
    output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4)
    if device.startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    study_progress=json.loads((study_root/'study_progress.json').read_text())
    if not study_progress['complete']:raise ValueError('Source training did not complete')
    context=json.loads((study_root/'base.json').read_text())['model']['context_len']
    samples,tokenizer,excluded=fresh_sample(data_root,study_root,count,length=min(128,context))
    old_manifest=json.loads((study_root/'comparison/manifest.json').read_text())
    checkpoint_details={};models={}
    for name in ['am_am','am_a_a_am','aam_aam']:
        path=study_root/name/'last.pt';checkpoint_hash=digest(path)
        if checkpoint_hash!=old_manifest['checkpoint_details'][name]['checkpoint_sha256']:raise ValueError('Unexpected source checkpoint')
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state['data_identity']['identity']['tokenizer_sha256']!=digest(data_root/'tokenizer.json'):raise ValueError('Checkpoint/tokenizer mismatch')
        model=build_model(state['config']['model']);model.load_state_dict(state['model']);model.to(device).eval().requires_grad_(False)
        models[name]=model
        checkpoint_details[name]=dict(sha256=checkpoint_hash,tokens_seen=state['tokens_seen'],config=state['config']['model'])
        del state
    recipe=conditions();domains=list(dict.fromkeys(r['domain'] for r in samples));lengths=byte_lengths(tokenizer)
    manifest=dict(schema_version=1,source_study=study_root.name,checkpoint_details=checkpoint_details,
        tokenizer_sha256=digest(data_root/'tokenizer.json'),heldout_sha256=digest(data_root/'heldout.json'),seed=1729,
        excluded_document_sha256=sorted(excluded),documents=[{k:v for k,v in r.items() if k not in ('input_ids','labels')} for r in samples],
        conditions=recipe,precision='fp32',tf32=False,device=device,gpu=torch.cuda.get_device_name() if device.startswith('cuda') else None,
        torch_version=str(torch.__version__),primary_contrast='am_a_a_am_gap_alpha0.5 minus am_a_a_am_native on final NLL',
        secondary_control='gap alpha0.5 delta minus moe_passes alpha0.5 delta; exploratory specificity check',
        interpretation='Fixed-weight evaluation. Within-model scaling conditions compute all attention/MoE branches; no training-FLOP-matched architecture claim.',
        attention_entropy='Reconstruct FP32 causal QK probabilities in a separate observer, without replacing native SDPA; normalize by log(available keys), position 0 undefined.',
        caveats='Early logit-lens loss is a shared-final-head diagnostic, not a direct measurement of information content. Residual norms/cosines do not establish useful representation changes alone.',
        uncertainty='Paired document bootstrap; exploratory pointwise intervals, no multiple-comparison or across-seed guarantee.',
        metric_names=METRICS,missing='NaN in NPZ for inapplicable metrics/undefined cosine and first-position normalized attention entropy; JSON uses null.',
        code_sha256={str(p.relative_to(Path(__file__).parents[1])):digest(p) for p in Path(__file__).parents[1].rglob('*.py')})
    atomic_json(output/'manifest.json',manifest)
    completed=[];baseline={};summary={}
    for condition in recipe:
        if time.monotonic()-started>max_seconds:break
        arrays={};records=[];trace=None;interrupted=False;native_parity=None
        model=models[condition['model']]
        for start in range(0,len(samples),4):
            if time.monotonic()-started>max_seconds:interrupted=True;break
            batch=samples[start:start+4];x=torch.tensor([r['input_ids'] for r in batch],device=device);y=torch.tensor([r['labels'] for r in batch],device=device)
            expected=model(x) if condition['name'].endswith('_native') and start==0 else None
            logits,data,trace=diagnose(model,x,y,condition['alpha'],condition['scope'])
            if expected is not None:
                torch.testing.assert_close(logits,expected,rtol=1e-5,atol=1e-6)
                native_parity=float((logits-expected).abs().max())
            executed=[i for i,op in enumerate(model.execution_schedule) if op=='AM']
            first,last=(data['selections'][:,i] for i in executed)
            overlap=(last[...,None]==first[...,None,:]).any(-1).mean(axis=(1,2,3))
            gap_events=[i for i,event in enumerate(trace) if event['branch']=='A' and model.execution_schedule[event['loop']]=='A' and executed[0]<event['loop']<executed[-1]]
            for i,row in enumerate(batch):
                records.append(dict(domain=row['domain'],document_sha256=row['document_sha256'],tokens=y.size(1),
                    bytes=int(lengths[torch.tensor(row['labels'])].sum()),nll_sum=float(data['token_loss'][i].sum()),
                    expert_overlap=float(overlap[i]),unique_experts=float(2*model.layers[0].active_experts-model.layers[0].active_experts*overlap[i]),
                    gap_rms_ratio=finite_mean(data['gap_rms_ratio'][i]),gap_cosine=finite_mean(data['gap_cosine'][i]),
                    gap_update_residual_ratio=finite_mean(data['update_residual_ratio'][i,gap_events]) if gap_events else None))
            for key,value in data.items():arrays.setdefault(key,[]).append(value)
        if interrupted:break
        if condition['name'].endswith('_native'):baseline[condition['model']]=records
        np.savez_compressed(output/f'{condition["name"]}.npz',**{key:np.concatenate(values) for key,values in arrays.items()})
        effect=summarize(records,baseline[condition['model']])
        atomic_json(output/f'{condition["name"]}.json',dict(condition=condition,trace=trace,documents=records,summary=effect,native_first_batch_max_abs_logit_difference=native_parity))
        summary[condition['name']]=effect;completed.append(condition['name'])
        atomic_json(output/'progress.json',dict(complete=False,completed_conditions=completed,requested_conditions=len(recipe),elapsed_seconds=time.monotonic()-started))
        print(f'Residual condition saved: {condition["name"]} ({len(records)} matched fresh documents)',flush=True)
    atomic_json(output/'summary.json',summary)
    progress=dict(complete=len(completed)==len(recipe),completed_conditions=completed,requested_conditions=len(recipe),
                  elapsed_seconds=time.monotonic()-started,stop_reason='complete' if len(completed)==len(recipe) else 'runtime_limit')
    atomic_json(output/'progress.json',progress)
    return progress


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root',required=True);parser.add_argument('--data-root',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--device',default='cuda')
    parser.add_argument('--documents',type=int,default=32);parser.add_argument('--max-seconds',type=int,default=660)
    args=parser.parse_args()
    print(json.dumps(run(args.study_root,args.data_root,args.output,args.documents,args.device,args.max_seconds)))
