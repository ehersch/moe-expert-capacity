"""Native, same-GPU latency measurements for the five saved capacity variants."""
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

import torch
from tokenizers import Tokenizer

from looped_moe.data import DomainBlocks, EOS, PAD
from looped_moe.train import build_model
from looped_moe.experiments.ablate import atomic_json
from looped_moe.experiments.profile_moe import timed_forward


@torch.inference_mode()
def benchmark(study, data, max_seconds=480, checkpoint_steps=(0,100,200), output_filename="latency.json"):
    started=time.monotonic();study=Path(study);data=Path(data)
    if not checkpoint_steps or len(set(checkpoint_steps))!=len(checkpoint_steps) or any(type(s) is not int or s<0 for s in checkpoint_steps):
        raise ValueError('Checkpoint steps must be distinct nonnegative integers')
    if Path(output_filename).name!=output_filename or not output_filename.endswith('.json'):
        raise ValueError('Output filename must be a JSON basename')
    if (study/output_filename).exists():raise ValueError('Refusing to overwrite existing latency measurements')
    torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    recipe=json.loads((study/'recipe.json').read_text())
    if not json.loads((study/'pilot_progress.json').read_text())['complete']:
        raise ValueError('The 200-step pilot must have completed')
    tokenizer=Tokenizer.from_file(str(data/'tokenizer.json'))
    corpus=data/'tokens-10000000';metadata=json.loads((corpus/'manifest.json').read_text())
    dataset=DomainBlocks(corpus,metadata,'validation',512,tokenizer.token_to_id(EOS),tokenizer.token_to_id(PAD))
    inputs={};input_hashes={}
    for d,domain in enumerate(metadata['domains']):
        start=0 if d==0 else int(dataset.ends[d-1])
        for batch,sequence in [(4,128),(8,512)]:
            x=torch.stack([dataset[start+i]['input_ids'][:sequence] for i in range(batch)])
            input_hashes[f'{domain["domain"]}:{batch}:{sequence}']=hashlib.sha256(x.numpy().tobytes()).hexdigest()
            inputs[(domain['domain'],batch,sequence)]=x.cuda()
    models={};sources={}
    def check():
        if time.monotonic()-started>max_seconds:
            raise TimeoutError('Latency work allowance exhausted')
    for variant in recipe['variants']:
        name=variant['name'];c=json.loads((study/f'{name}-config.json').read_text())
        for step in checkpoint_steps:
            check()
            path=study/f'{name}-initial.pt' if step==0 else study/name/f'step_{step:08d}.pt'
            state=torch.load(path,map_location='cpu',weights_only=True)
            if step and state['step']!=step:raise ValueError('Unexpected checkpoint step')
            model=build_model(c['model'])
            model.load_state_dict(state if step==0 else state['model'])
            model.cuda().eval();models[(name,step)]=model
            sources[f'{name}:{step}']=dict(path=str(path),bytes=path.stat().st_size)
            del state
    cases=[dict(variant=name,step=step,domain=domain,batch_size=batch,sequence_length=sequence,
                precision='bf16',wall_samples_ms=[],device_samples_ms=[])
           for name,step in models for domain,batch,sequence in inputs]
    rng=random.Random(20261229)
    order=list(range(len(cases)));rng.shuffle(order)
    for index in order:
        check();case=cases[index]
        model=models[(case['variant'],case['step'])]
        x=inputs[(case['domain'],case['batch_size'],case['sequence_length'])]
        for _ in range(2):timed_forward(model,x,'bf16')
    for round_index in range(12):
        rng.shuffle(order)
        for index in order:
            check();case=cases[index]
            value=timed_forward(models[(case['variant'],case['step'])],
                inputs[(case['domain'],case['batch_size'],case['sequence_length'])],'bf16')
            case['wall_samples_ms'].append(value['wall_ms'])
            case['device_samples_ms'].append(value['device_elapsed_ms'])
        print(f'Latency timing round {round_index+1}/12 complete',flush=True)
    for case in cases:
        values=case['wall_samples_ms'];q=statistics.quantiles(values,n=4)
        case.update(median_wall_ms=statistics.median(values),q25_wall_ms=q[0],q75_wall_ms=q[2],
                    median_device_ms=statistics.median(case['device_samples_ms']))
    result=dict(complete=True,stage='completed',cases=cases,sources=sources,
        gpu=torch.cuda.get_device_name(),torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        protocol='Native eval forwards, no observers/profiler, same GPU and identical domain inputs across variants/checkpoints; 2 warmups, 12 randomized rounds; BF16 autocast, FP32 router; synchronized wall clock includes Python dispatch',
        latency_scope='Full sequence prefill, not autoregressive decode or time to first token from a serving system',
        checkpoint_steps=list(checkpoint_steps),domain_names=[d['domain'] for d in metadata['domains']],input_sha256=input_hashes,
        elapsed_seconds=time.monotonic()-started,automatic_training_continuation=False)
    atomic_json(study/output_filename,result)
    return result
