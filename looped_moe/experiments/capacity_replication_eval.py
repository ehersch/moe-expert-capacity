"""Common final output probes and native timing across three capacity-study seeds."""
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from looped_moe.data import DomainBlocks,EOS,PAD,byte_lengths
from looped_moe.train import build_model
from looped_moe.experiments.ablate import atomic_json,sample_documents
from looped_moe.experiments.profile_moe import timed_forward


@torch.inference_mode()
def evaluate(group,data,max_seconds=480):
    started=time.monotonic();group=Path(group);data=Path(data)
    recipe=json.loads((group/'recipe.json').read_text());output=group/'final_evaluation'
    output.mkdir(exist_ok=False);atomic_json(output/'progress.json',dict(complete=False,stage='loading'))
    torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    def check():
        if time.monotonic()-started>max_seconds:raise TimeoutError('Final evaluation work allowance exhausted')
    source=Path('/artifacts/studies')/recipe['existing_study']
    sources={42:source,**{seed:group/f'seed_{seed}' for seed in recipe['seeds']}}
    tokenizer=Tokenizer.from_file(str(data/'tokenizer.json'));lengths=byte_lengths(tokenizer).cuda()
    metadata=json.loads((data/'tokens-10000000/manifest.json').read_text())
    domains=[d['domain'] for d in metadata['domains']]
    heldout=json.loads((data/'heldout.json').read_text())
    samples=sample_documents(heldout,tokenizer,set(),domains,recipe['final_probe_documents_per_domain'],128,20261217)
    by_domain={d:[s for s in samples if s['domain']==d] for d in domains}
    dataset=DomainBlocks(data/'tokens-10000000',metadata,'validation',512,tokenizer.token_to_id(EOS),tokenizer.token_to_id(PAD))
    inputs={};hashes={}
    for index,domain in enumerate(domains):
        begin=0 if index==0 else int(dataset.ends[index-1])
        for batch,seq in [(4,128),(8,512)]:
            cpu=torch.stack([dataset[begin+i]['input_ids'][:seq] for i in range(batch)])
            hashes[f'{domain}:{batch}:{seq}']=hashlib.sha256(cpu.numpy().tobytes()).hexdigest();inputs[(domain,batch,seq)]=cpu.cuda()
    models={};probes={};checkpoints={}
    for seed,study in sources.items():
        for name in recipe['variants']:
            check();key=f'{seed}/{name}';path=study/name/'step_00001000.pt'
            state=torch.load(path,map_location='cpu',weights_only=True)
            if state['step']!=1000 or state['tokens_seen']!=32762240:raise ValueError('Expected completed checkpoint')
            model=build_model(state['config']['model']);model.load_state_dict(state['model']);model.cuda().eval()
            if model.num_loops!=1 or len(model.layers)!=8:raise ValueError('Expected eight single-pass capacity blocks')
            checkpoints[key]=dict(path=str(path),parameters=model.parameter_counts(),model_settings=state['config']['model'],
                checksum=json.loads((study/name/'resume.json').read_text())['checkpoint_sha256'])
            del state;model_domains=[]
            for domain in domains:
                check();sums=torch.zeros(8,16,4,device='cuda',dtype=torch.float64);loss_sum=byte_sum=token_count=0.
                def make_observer(layer):
                    def observe(expert,tokens,gates,raw,weighted):
                        sums[layer,expert,0]+=tokens.numel();sums[layer,expert,1]+=gates.double().sum()
                        sums[layer,expert,2]+=raw.float().square().mean(-1).double().sum()
                        sums[layer,expert,3]+=weighted.float().square().mean(-1).double().sum()
                    return observe
                for layer,module in model.routing_modules():module.experiment_observer=make_observer(layer)
                doc_rows=[]
                try:
                    records=by_domain[domain]
                    for begin in range(0,len(records),8):
                        check();batch=records[begin:begin+8]
                        x=torch.tensor([r['input_ids'] for r in batch],device='cuda');y=torch.tensor([r['labels'] for r in batch],device='cuda')
                        with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x)
                        token_losses=F.cross_entropy(logits.float().flatten(0,1),y.flatten(),reduction='none').reshape_as(y)
                        loss_sum+=float(token_losses.sum())
                        byte_counts=lengths[y].sum(-1)
                        byte_sum+=float(byte_counts.sum());token_count+=y.numel()
                        for record,nll,nbytes in zip(batch,token_losses.sum(-1).cpu().tolist(),byte_counts.cpu().tolist()):
                            doc_rows.append(dict(document_sha256=record['document_sha256'],nll_sum=nll,bytes=nbytes,target_tokens=128))
                finally:
                    for _,module in model.routing_modules():module.experiment_observer=None;module.routing_observer=None
                count=sums[:,:,0];denominator=count.clamp_min(1)
                if not bool((count.sum(-1)==token_count*4).all()):raise ValueError('Expanded probe route counts differ')
                model_domains.append(dict(domain=domain,valid_tokens=int(token_count),loss=loss_sum/token_count,bpb=loss_sum/byte_sum/math.log(2),
                    document_measurements=doc_rows,selection_count=count.cpu().tolist(),selection_probability=(count/token_count).cpu().tolist(),
                    selected_gate_mean=(sums[:,:,1]/denominator).cpu().tolist(),output_rms=(sums[:,:,2]/denominator).sqrt().cpu().tolist(),
                    gated_output_rms=(sums[:,:,3]/denominator).sqrt().cpu().tolist()))
            probes[key]=dict(seed=seed,variant=name,step=1000,domains=model_domains)
            models[key]=model
            print(f'Expanded final probes saved: {key}',flush=True)
    atomic_json(output/'expanded_probes.json',dict(models=probes,documents_per_domain=recipe['final_probe_documents_per_domain'],
        tokens_per_document=128,document_sha256={d:[r['document_sha256'] for r in by_domain[d]] for d in domains},
        protocol='Same held-out documents across all seeds/configurations; native eval under BF16 autocast; conditional raw and gated output RMS; no gradients, no causal ablations'))
    cases=[dict(seed=int(key.split('/')[0]),variant=key.split('/')[1],model=key,domain=domain,batch_size=batch,sequence_length=seq,
                precision='bf16',wall_samples_ms=[],device_samples_ms=[]) for key in models for domain,batch,seq in inputs]
    order=list(range(len(cases)));rng=random.Random(20261229);rng.shuffle(order)
    for index in order:
        check();c=cases[index]
        for _ in range(2):timed_forward(models[c['model']],inputs[(c['domain'],c['batch_size'],c['sequence_length'])],'bf16')
    for round_index in range(12):
        rng.shuffle(order)
        for index in order:
            check();c=cases[index];value=timed_forward(models[c['model']],inputs[(c['domain'],c['batch_size'],c['sequence_length'])],'bf16')
            c['wall_samples_ms'].append(value['wall_ms']);c['device_samples_ms'].append(value['device_elapsed_ms'])
        print(f'Final latency round {round_index+1}/12',flush=True)
    for c in cases:
        q=statistics.quantiles(c['wall_samples_ms'],n=4)
        c.update(median_wall_ms=statistics.median(c['wall_samples_ms']),q25_wall_ms=q[0],q75_wall_ms=q[2],median_device_ms=statistics.median(c['device_samples_ms']))
    atomic_json(output/'latency.json',dict(complete=True,cases=cases,gpu=torch.cuda.get_device_name(),torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda,input_sha256=hashes,checkpoints=checkpoints,
        protocol='Native eval, no observers/profiler, same GPU/inputs, two warmups and twelve randomized rounds; FP32 storage/BF16 autocast; synchronized wall prefill, not decoding'))
    result=dict(complete=True,models=len(models),timing_cases=len(cases),documents_per_domain=recipe['final_probe_documents_per_domain'],
                elapsed_seconds=time.monotonic()-started,training_launched=False)
    atomic_json(output/'progress.json',result);return result
