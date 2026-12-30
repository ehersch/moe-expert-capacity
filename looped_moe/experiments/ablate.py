"""Paired, evaluation-only schedule and expert interventions on reserved documents."""
import argparse
import contextlib
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from looped_moe.data import byte_lengths
from looped_moe.train import build_model


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def atomic_json(path,value):
    temporary=Path(str(path)+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def sample_documents(heldout, tokenizer, excluded, domains, count=32, length=128, seed=20261217):
    samples=[];seen=set(excluded)
    for domain in domains:
        candidates=list(heldout[domain]);random.Random(f'{seed}:{domain}').shuffle(candidates)
        accepted=[]
        for identity,text in candidates:
            if identity in seen:continue
            if hashlib.sha256(text.encode()).hexdigest()!=identity:
                raise ValueError('Held-out document hash mismatch')
            ids=tokenizer.encode(text,add_special_tokens=False).ids
            if len(ids)<length+1:continue
            accepted.append(dict(domain=domain,document_sha256=identity,input_ids=ids[:length],labels=ids[1:length+1]))
            seen.add(identity)
            if len(accepted)==count:break
        if len(accepted)!=count:raise ValueError(f'{domain}: only {len(accepted)} eligible disjoint documents')
        samples.extend(accepted)
    return samples


def variants(num_loops, num_layers, experts, targeted=True):
    if num_loops!=3:raise ValueError('This preregistered sweep requires a three-loop checkpoint')
    result=[dict(name='baseline',schedule=[True,True,True]),
            dict(name='skip_middle_moe',schedule=[True,False,True]),
            dict(name='skip_final_moe',schedule=[True,True,False]),
            dict(name='two_passes',schedule=[True,True]),
            dict(name='attention_only',schedule=[False,False,False])]
    if targeted:
        if num_layers<8 or experts<16:raise ValueError('Targeted expert IDs require the original eight-layer 16-expert model')
        for expert in [7,13,6,0,1,2]:
            for loop in [None,0,1,2]:
                result.append(dict(name=f'layer7_expert{expert}_'+('all_loops' if loop is None else f'loop{loop+1}'),
                                   schedule=[True,True,True],ablation=dict(layer=7,expert=expert,loop=loop)))
    return result


def forward_intervention(model,x,variant,telemetry=False):
    """Keep state keys/default forward intact; scope all intervention state to this call."""
    if model.recurrence_unit!='core' or model.ffn_sharing!='shared':
        raise ValueError('Legacy intervention evaluator requires core recurrence with shared FFNs; use native forward for block stacks')
    schedule=variant['schedule']
    if not schedule or len(schedule)>model.num_loops or any(type(v) is not bool for v in schedule):
        raise ValueError('Invalid execution schedule')
    attention_schedule=variant.get('attention_schedule',[True]*len(schedule))
    if len(attention_schedule)!=len(schedule) or any(type(v) is not bool for v in attention_schedule):
        raise ValueError('Invalid attention schedule')
    ablation=variant.get('ablation');trace=[];layers=len(model.layers)
    b,t=x.shape;k=model.layers[0].active_experts
    if telemetry:
        selected=torch.full((b,len(schedule),layers,t,k),-1,dtype=torch.int16)
        entropies=torch.full((b,len(schedule),layers,t),float('nan'))
        masses=torch.full_like(entropies,float('nan'))
    boundary_losses=[];boundary_entropy=[];boundary_js=[];hidden_cos=[]
    hidden=model.embedding(x);previous_hidden=None;previous_logp=None
    labels=variant.get('_labels')
    try:
        for loop,execute in enumerate(schedule):
            for index,layer in enumerate(model.layers):
                layer.current_loop=loop
                layer.ablated_expert=(ablation['expert'] if ablation and index==ablation['layer'] and
                                      ablation['loop'] in (None,loop) else None)
                if telemetry:
                    def observe(p,ids,loop=loop,index=index):
                        selected[:,loop,index]=ids.reshape(b,t,k).to('cpu',dtype=torch.int16)
                        entropies[:,loop,index]=(-(p*p.clamp_min(1e-30).log()).sum(-1)).reshape(b,t).cpu()
                        masses[:,loop,index]=p.gather(-1,ids).sum(-1).reshape(b,t).cpu()
                    layer.routing_observer=observe
                else:layer.routing_observer=None
                hidden=layer(hidden,execute_ffn=execute,execute_attention=attention_schedule[loop])
                trace.append(dict(loop=loop,layer=index,attention=attention_schedule[loop],moe=execute))
            if telemetry:
                logits=model.lm_head(model.final_norm(hidden)).float()
                logp=logits.log_softmax(-1);p=logp.exp()
                boundary_entropy.append(-(p*logp).sum(-1).cpu())
                if labels is not None:
                    boundary_losses.append(F.cross_entropy(logits.flatten(0,1),labels.flatten(),reduction='none').reshape(b,t).cpu())
                if previous_logp is None:
                    boundary_js.append(torch.full((b,t),float('nan')))
                    hidden_cos.append(torch.full((b,t),float('nan')))
                else:
                    logm=torch.logaddexp(logp,previous_logp)-math.log(2)
                    js=.5*((p*(logp-logm)).sum(-1)+(previous_logp.exp()*(previous_logp-logm)).sum(-1))
                    boundary_js.append(js.cpu())
                    hidden_cos.append(F.cosine_similarity(hidden.float(),previous_hidden.float(),dim=-1).cpu())
                previous_logp=logp;previous_hidden=hidden
        logits=model.lm_head(model.final_norm(hidden))
    finally:
        for layer in model.layers:
            layer.routing_observer=None;layer.ablated_expert=None
    telemetry_data={}
    if telemetry:
        telemetry_data=dict(selections=selected.numpy(),router_entropy=entropies.numpy(),topk_mass=masses.numpy(),
                            boundary_output_entropy=torch.stack(boundary_entropy,1).numpy(),
                            boundary_js=torch.stack(boundary_js,1).numpy(),hidden_cos=torch.stack(hidden_cos,1).numpy())
        if boundary_losses:telemetry_data['boundary_loss']=torch.stack(boundary_losses,1).numpy()
    return logits,telemetry_data,trace


def summarize(rows,baseline,bootstrap=2000,seed=20261217):
    """Paired resampling of documents, preserving denominators and matching identities."""
    lookup={(r['domain'],r['document_sha256']):r for r in baseline}
    groups={}
    for row in rows:groups.setdefault(row['domain'],[]).append(row)
    output={}
    for domain,group in groups.items():
        base=[lookup[(r['domain'],r['document_sha256'])] for r in group]
        nll=np.array([r['nll_sum'] for r in group]);bnll=np.array([r['nll_sum'] for r in base])
        tokens=np.array([r['tokens'] for r in group]);bytes_=np.array([r['bytes'] for r in group])
        indices=np.random.default_rng(seed).integers(0,len(group),(bootstrap,len(group)))
        delta=(nll-bnll)[indices].sum(-1)/tokens[indices].sum(-1)
        output[domain]=dict(documents=len(group),tokens=int(tokens.sum()),
            loss=float(nll.sum()/tokens.sum()),bpb=float(nll.sum()/bytes_.sum()/math.log(2)),
            delta_loss=float((nll-bnll).sum()/tokens.sum()),
            delta_bpb=float((nll-bnll).sum()/bytes_.sum()/math.log(2)),
            paired_document_bootstrap_delta_loss_95=np.quantile(delta,[.025,.975]).tolist())
    return output


@torch.inference_mode()
def run(inputs,output,device='cuda',precision='fp32',documents=32,batch_size=4,seed=20261217,
        max_seconds=660,targeted=True,timing_repeats=12):
    started=time.monotonic();inputs=Path(inputs);output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(seed)
    if device.startswith('cuda') and not torch.cuda.is_available():raise ValueError('CUDA unavailable')
    if precision not in ('fp32','bf16'):raise ValueError('precision must be fp32 or bf16')
    if precision=='bf16' and not device.startswith('cuda'):raise ValueError('BF16 is restricted to CUDA')
    if device.startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    state=torch.load(inputs/'last.pt',map_location='cpu',weights_only=True)
    settings=state['config'];tokenizer=Tokenizer.from_file(str(inputs/'tokenizer.json'))
    tokenizer_hash=digest(inputs/'tokenizer.json')
    if state['data_identity']['identity']['tokenizer_sha256']!=tokenizer_hash:raise ValueError('Wrong tokenizer')
    heldout=json.loads((inputs/'heldout.json').read_text())
    discovery=json.loads((inputs/'discovery_protocol.json').read_text())
    excluded={h for group in discovery['document_sha256'] for h in group}
    domains=[d['domain'] for d in state['data_identity']['domains']]
    samples=sample_documents(heldout,tokenizer,excluded,domains,documents,min(128,settings['model']['context_len']),seed)
    conditions=variants(settings['model'].get('num_loops',1),settings['model']['num_layers'],settings['model']['num_experts'],targeted)
    model=build_model(settings['model']);model.load_state_dict(state['model']);model.to(device).eval()
    del state
    lengths=byte_lengths(tokenizer)
    amp=lambda:torch.autocast('cuda',dtype=torch.bfloat16) if precision=='bf16' else contextlib.nullcontext()
    sync=lambda:torch.cuda.synchronize() if device.startswith('cuda') else None
    try:
        git_revision=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip() or 'uploaded-snapshot'
    except FileNotFoundError:
        git_revision='uploaded-snapshot'
    manifest=dict(schema_version=1,checkpoint_sha256=digest(inputs/'last.pt'),tokenizer_sha256=tokenizer_hash,
        heldout_sha256=digest(inputs/'heldout.json'),discovery_protocol_sha256=digest(inputs/'discovery_protocol.json'),
        source_model=settings['model'],domains=domains,seed=seed,documents_per_domain=documents,
        documents=[{k:v for k,v in r.items() if k not in ('input_ids','labels')} for r in samples],
        conditions=conditions,precision=precision,device=device,torch_version=str(torch.__version__),python=platform.python_version(),
        gpu=torch.cuda.get_device_name() if device.startswith('cuda') else None,cuda_version=torch.version.cuda,
        tf32=False,git_revision=git_revision,
        source_revisions=settings['data']['sources'],
        code_sha256={str(p.relative_to(Path(__file__).parents[1])):digest(p) for p in Path(__file__).parents[1].rglob('*.py')},
        sampling='Disjoint from original discovery probes; seeded fixed 128-token document prefixes; minimum length 129 tokens',
        interpretation='Inference-only interventions on a three-loop full-MoE checkpoint, not trained architecture comparisons',
        timing='Hooks disabled; same batch, three warmups, balanced per-domain batches and paired randomized condition order, CUDA synchronized wall time; telemetry overhead excluded',
        missing='Skipped MoE: selections=-1; entropy/mass=NaN in NPZ. Previous boundary undefined: NaN.',
        uncertainty='Paired document bootstrap, 2000 resamples, 95% pointwise intervals; exploratory multiple comparisons, no familywise significance claim')
    atomic_json(output/'manifest.json',manifest)
    baseline=None;collected={};timings={};completed=[]
    progress=dict(complete=False,completed_conditions=[],requested_conditions=len(conditions),stop_reason='running')
    try:
        for condition in conditions:
            if time.monotonic()-started>max_seconds:break
            records=[];arrays={};trace=None;interrupted=False
            for start in range(0,len(samples),batch_size):
                if time.monotonic()-started>max_seconds:interrupted=True;break
                batch=samples[start:start+batch_size]
                x=torch.tensor([r['input_ids'] for r in batch],device=device)
                y=torch.tensor([r['labels'] for r in batch],device=device)
                with amp():logits,data,trace=forward_intervention(model,x,{**condition,'_labels':y},True)
                losses=F.cross_entropy(logits.float().flatten(0,1),y.flatten(),reduction='none').reshape_as(y).cpu()
                for i,row in enumerate(batch):
                    records.append(dict(domain=row['domain'],document_sha256=row['document_sha256'],
                                        tokens=y.size(1),bytes=int(lengths[torch.tensor(row['labels'])].sum()),
                                        nll_sum=float(losses[i].sum())))
                data['token_loss']=losses.numpy()
                for key,value in data.items():arrays.setdefault(key,[]).append(value)
            if interrupted:break  # Never publish a condition measured on fewer documents.
            if baseline is None:baseline=records
            np.savez_compressed(output/f'{condition["name"]}.npz',**{k:np.concatenate(v) for k,v in arrays.items()})
            atomic_json(output/f'{condition["name"]}.json',dict(condition=condition,trace=trace,documents=records,
                                                              summary=summarize(records,baseline,seed=seed)))
            collected[condition['name']]=summarize(records,baseline,seed=seed);completed.append(condition['name'])
            progress.update(completed_conditions=list(completed),elapsed_seconds=time.monotonic()-started)
            atomic_json(output/'progress.json',progress)
            print(f'Condition saved: {condition["name"]} ({len(records)} matched documents)',flush=True)
        # Standalone randomized latency trials for schedule conditions only.
        schedules=[c for c in conditions if 'ablation' not in c and c['name'] in completed]
        timing_by_domain={};timing_documents={};timing_rounds=0
        if schedules and time.monotonic()-started<max_seconds:
            benchmark={domain:[r for r in samples if r['domain']==domain][:batch_size] for domain in domains}
            tensors={domain:torch.tensor([r['input_ids'] for r in batch],device=device) for domain,batch in benchmark.items()}
            timing_documents={domain:[r['document_sha256'] for r in batch] for domain,batch in benchmark.items()}
            with amp():
                for condition in schedules:
                    for _ in range(3):forward_intervention(model,next(iter(tensors.values())),condition,False)
                rng=random.Random(seed)
                for repeat in range(timing_repeats):
                    order=[(domain,condition) for domain in domains for condition in schedules];rng.shuffle(order)
                    trial=[]
                    for domain,condition in order:
                        if time.monotonic()-started>max_seconds:break
                        sync();tick=time.perf_counter();forward_intervention(model,tensors[domain],condition,False);sync()
                        trial.append((domain,condition['name'],time.perf_counter()-tick))
                    if len(trial)!=len(order):break  # Only balanced complete timing rounds are published.
                    for domain,name,elapsed in trial:
                        timings.setdefault(name,[]).append(elapsed)
                        timing_by_domain.setdefault(domain,{}).setdefault(name,[]).append(elapsed)
                    timing_rounds+=1
        atomic_json(output/'timing.json',dict(batch_size=min(batch_size,documents),sequence_length=len(samples[0]['input_ids']),
            document_sha256=timing_documents,balanced_rounds=timing_rounds,requested_rounds=timing_repeats,
            samples_seconds=timings,per_domain_samples_seconds=timing_by_domain,
            median_seconds={k:float(np.median(v)) for k,v in timings.items()}))
        atomic_json(output/'summary.json',collected)
        progress.update(complete=len(completed)==len(conditions),completed_conditions=completed,
                        elapsed_seconds=time.monotonic()-started,stop_reason='complete' if len(completed)==len(conditions) else 'runtime_limit')
        atomic_json(output/'progress.json',progress)
        return progress
    except Exception:
        progress.update(stop_reason='exception',elapsed_seconds=time.monotonic()-started)
        atomic_json(output/'progress.json',progress)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--device',default='cuda');parser.add_argument('--precision',default='fp32',choices=['fp32','bf16'])
    parser.add_argument('--documents',type=int,default=32);parser.add_argument('--max-seconds',type=int,default=660)
    parser.add_argument('--no-targeted',action='store_true')
    args=parser.parse_args()
    if args.documents<1:parser.error('--documents must be positive')
    print(json.dumps(run(args.inputs,args.output,args.device,args.precision,args.documents,max_seconds=args.max_seconds,targeted=not args.no_targeted)))

if __name__=='__main__':main()
