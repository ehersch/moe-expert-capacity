"""Scoped inference profiling of the existing expert-loop implementation."""
import contextlib
import gzip
import hashlib
import json
from pathlib import Path
import random
import statistics
import time
import types

import torch
import torch.nn.functional as F

from looped_moe.data import DomainBlocks,EOS,PAD
from looped_moe.train import build_model
from looped_moe.experiments.ablate import atomic_json,digest


PREFIX='moe_profile/'


def profiled_layer_forward(self,x,valid_mask=None,return_router=False,execute_ffn=True,execute_attention=True):
    """Inference-equivalent branch operations, with disjoint component ranges."""
    if self.training or return_router:
        raise ValueError('Profiling wrapper supports eval inference without auxiliary outputs only')
    region=torch.profiler.record_function
    if execute_attention:
        with region(PREFIX+'attention'):
            x=x+self.attn_dropout(self.attention(self.layer_norm_1(x)))
    if not execute_ffn:return x
    if self.num_experts<=1:raise ValueError('This profiler requires routed experts')
    with region(PREFIX+'ffn_norm'):
        h=self.layer_norm_2(x);flat=h.reshape(-1,h.size(-1))
    with region(PREFIX+'routing'):
        with torch.autocast(device_type=x.device.type,enabled=False):
            logits=F.linear(flat.float(),self.expert_router[0].weight,self.expert_router[0].bias)
            probabilities=self.expert_router[1](logits)
        weights,indices=torch.topk(probabilities,self.active_experts,dim=-1)
    with region(PREFIX+'output_allocation'):
        output=torch.zeros_like(flat)
    for expert_id,expert in enumerate(self.experts):
        with region(PREFIX+'expert_selection'):
            token_ids,slots=torch.where(indices==expert_id)
        if token_ids.numel()==0:continue
        with region(PREFIX+'token_gather'):
            expert_input=flat[token_ids]
        with region(PREFIX+'expert_mlp'):
            expert_output=expert(expert_input)
        with region(PREFIX+'gate_weighting'):
            weighted=(expert_output*weights[token_ids,slots].unsqueeze(-1)).to(output.dtype)
        with region(PREFIX+'scatter'):
            output.index_add_(0,token_ids,weighted)
    with region(PREFIX+'ffn_residual'):
        x=x+self.mlp_dropout(output.reshape_as(h))
    return x


@contextlib.contextmanager
def instrument(model):
    """Patch only this model instance and restore every forward even on failure."""
    patches=[]
    def replace(module,forward):
        patches.append((module,'forward' in module.__dict__,module.__dict__.get('forward')))
        module.forward=forward
    try:
        for _,layer in model.routing_modules():
            replace(layer,types.MethodType(profiled_layer_forward,layer))
        for module,name in [(model.embedding,'embedding'),(model.final_norm,'final_norm'),(model.lm_head,'readout')]:
            original=module.forward
            def wrapped(*args,_original=original,_name=name,**kwargs):
                with torch.profiler.record_function(PREFIX+_name):return _original(*args,**kwargs)
            replace(module,wrapped)
        yield
    finally:
        for module,owned,old in reversed(patches):
            if owned:module.forward=old
            else:del module.forward


def summarize_profile(profiler,forwards):
    rows=[]
    for event in profiler.key_averages():
        # CUDA user-annotation spans share names with CPU scopes. They include
        # stream idle gaps and must not be added to CPU-correlated kernel time.
        if event.key.startswith(PREFIX) and event.device_type==torch.autograd.DeviceType.CPU:
            rows.append(dict(component=event.key.removeprefix(PREFIX),calls=event.count,
                cpu_inclusive_ms_per_forward=event.cpu_time_total/1000/forwards,
                device_inclusive_ms_per_forward=getattr(event,'device_time_total',0.)/1000/forwards))
    events=profiler.events()
    device_events=[e for e in events if e.device_type==torch.autograd.DeviceType.CUDA and not e.name.startswith(PREFIX)]
    launches=sum(e.count for e in profiler.key_averages() if 'launchkernel' in e.key.lower())
    synchronization=[dict(operation=e.key,calls=e.count,cpu_total_ms=e.cpu_time_total/1000)
                     for e in profiler.key_averages() if 'synchronize' in e.key.lower()]
    operators=sorted([e for e in profiler.key_averages() if not e.key.startswith(PREFIX)],
        key=lambda e:getattr(e,'self_device_time_total',0.),reverse=True)
    return dict(forwards=forwards,components=rows,cuda_activity_available=bool(device_events),
        cuda_activity_events_per_forward=len(device_events)/forwards,
        kernel_launch_api_calls_per_forward=launches/forwards,synchronization=synchronization,
        top_device_operators=[dict(operation=e.key,calls=e.count,
            self_device_ms_per_forward=getattr(e,'self_device_time_total',0.)/1000/forwards)
            for e in operators[:20]])


def timed_forward(model,x,precision):
    torch.cuda.synchronize();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
    tick=time.perf_counter();start.record()
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):
        model(x)
    end.record();torch.cuda.synchronize()
    return dict(wall_ms=(time.perf_counter()-tick)*1000,device_elapsed_ms=start.elapsed_time(end))


@torch.inference_mode()
def run(study,data_root,output,max_seconds=420):
    from tokenizers import Tokenizer
    started=time.monotonic();study=Path(study);data_root=Path(data_root);output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    progress=dict(complete=False,stage='loading',source_study=study.name)
    atomic_json(output/'progress.json',progress)
    def budget():
        if time.monotonic()-started>max_seconds:raise TimeoutError('Profiling work budget exhausted')
    torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 GPU required')
    recipe=json.loads((study/'recipe.json').read_text());models={};checkpoints={};config=None
    for variant in recipe['variants']:
        budget();name=variant['name'];path=study/name/'last.pt'
        state=torch.load(path,map_location='cpu',weights_only=True)
        p=json.loads((study/name/'progress.json').read_text())
        if not p['complete'] or state['tokens_seen']!=10000000:raise ValueError('Expected completed 10M-token checkpoint')
        model=build_model(state['config']['model']);model.load_state_dict(state['model']);model.cuda().eval()
        models[name]=model;config=state['config']
        checkpoints[name]=dict(sha256=digest(path),parameters=model.parameter_counts(),config=state['config']['model'])
        del state
    if set(models)!={'single_narrow','shared_deep','independent_deep','wide'}:
        raise ValueError('Expected the four replication architectures')
    tokenizer=Tokenizer.from_file(str(data_root/'tokenizer.json'))
    corpus=data_root/'tokens-10000000';metadata=json.loads((corpus/'manifest.json').read_text())
    dataset=DomainBlocks(corpus,metadata,'validation',512,tokenizer.token_to_id(EOS),tokenizer.token_to_id(PAD))
    rows=[]
    for i in range(4):
        for domain in range(len(metadata['domains'])):
            start=0 if domain==0 else int(dataset.ends[domain-1])
            rows.append(dataset[start+i]['input_ids'])
    inputs=torch.stack(rows).cuda()
    cases=[dict(batch_size=b,sequence_length=s,precision=p) for p in ['fp32','bf16']
           for s in [128,512] for b in [1,4,8,16]]
    manifest=dict(source_study=study.name,seed=recipe['seed'],checkpoints=checkpoints,
        gpu=torch.cuda.get_device_name(),torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        tf32=False,mode='eval inference; no optimizer or auxiliary/router telemetry',
        batch_cases=cases,warmups=3,timing_rounds=12,profile_forwards=3,
        input_sha256=hashlib.sha256(inputs.cpu().numpy().tobytes()).hexdigest(),
        input_policy='Fixed balanced prefixes of cached validation blocks; same inputs across architectures',
        profiler_warning='Instrumented CPU and attributed device times are not ordinary latency; CPU/device times overlap and are not additive.')
    atomic_json(output/'manifest.json',manifest)
    timings=[];profiles=[];rng=random.Random(42)
    try:
        progress.update(stage='benchmarking');atomic_json(output/'progress.json',progress)
        for case in cases:
            budget();x=inputs[:case['batch_size'],:case['sequence_length']]
            for model in models.values():
                for _ in range(3):budget();timed_forward(model,x,case['precision'])
            samples={name:[] for name in models}
            for repeat in range(12):
                names=list(models);rng.shuffle(names)
                for name in names:
                    budget();samples[name].append(timed_forward(models[name],x,case['precision']))
            for name,values in samples.items():
                timings.append(dict(**case,variant=name,wall_samples_ms=[v['wall_ms'] for v in values],
                    device_samples_ms=[v['device_elapsed_ms'] for v in values],
                    median_wall_ms=statistics.median(v['wall_ms'] for v in values),
                    median_device_elapsed_ms=statistics.median(v['device_elapsed_ms'] for v in values)))
            atomic_json(output/'timings.json',dict(cases=timings,complete_cases=len(timings)))
        progress.update(stage='profiling');atomic_json(output/'progress.json',progress)
        for case in [dict(batch_size=4,sequence_length=128,precision='fp32'),
                     dict(batch_size=8,sequence_length=512,precision='bf16')]:
            x=inputs[:case['batch_size'],:case['sequence_length']]
            for name,model in models.items():
                budget()
                amp=lambda:torch.autocast('cuda',dtype=torch.bfloat16,enabled=case['precision']=='bf16')
                with amp():reference=model(x)
                instrumented=[]
                with instrument(model):
                    with amp():actual=model(x)
                    tolerance=.02 if case['precision']=='bf16' else .0001
                    torch.testing.assert_close(actual,reference,rtol=tolerance,atol=tolerance)
                    maximum_difference=float((actual.float()-reference.float()).abs().max())
                    del actual,reference
                    for _ in range(3):instrumented.append(timed_forward(model,x,case['precision']))
                    torch.cuda.synchronize()
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],record_shapes=False,profile_memory=False,with_stack=False) as prof:
                        for _ in range(3):
                            with amp():model(x)
                        torch.cuda.synchronize()
                summary=summarize_profile(prof,3)
                trace_name=f'{name}-{case["precision"]}-b{case["batch_size"]}-s{case["sequence_length"]}.trace.json'
                temporary=output/trace_name;prof.export_chrome_trace(str(temporary))
                compressed=Path(str(temporary)+'.gz')
                with temporary.open('rb') as src,gzip.open(compressed,'wb') as dest:
                    import shutil
                    shutil.copyfileobj(src,dest)
                temporary.unlink()
                profiles.append(dict(**case,variant=name,parity_max_absolute_difference=maximum_difference,
                    instrumented_median_wall_ms=statistics.median(v['wall_ms'] for v in instrumented),
                    trace_file=compressed.name,trace_sha256=digest(compressed),trace_bytes=compressed.stat().st_size,**summary))
                atomic_json(output/'profiles.json',dict(profiles=profiles))
        progress.update(complete=True,stage='completed')
        return progress
    finally:
        progress['elapsed_seconds']=time.monotonic()-started
        atomic_json(output/'progress.json',progress)
