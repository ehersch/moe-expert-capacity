"""One-pass, token-balanced MoE pretraining with native PyTorch training primitives."""
import argparse
import contextlib
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader,Sampler
from tokenizers import Tokenizer

from .data import DomainBlocks, EOS, PAD, byte_lengths, prepare, read_config
from .model import LoopedMoE
from .metrics import read_metrics
from looped_moe.tracking import experiment, log_metrics


def build_model(settings):
    options = dict(settings)
    std = options.pop('initializer_std', None)
    model = LoopedMoE(**options, seq_len=options['context_len'])
    if std is not None:
        for name, parameter in model.named_parameters():
            if parameter.ndim > 1:
                torch.nn.init.normal_(parameter, std=std)
            elif name.endswith('bias'):
                torch.nn.init.zeros_(parameter)
    return model


def schedule(step, total, settings):
    warmup=max(1,math.ceil(total*settings['warmup_fraction']))
    if step<=warmup:return settings['lr']*step/warmup
    progress=min(1.,(step-warmup)/max(1,total-warmup))
    return settings['min_lr']+.5*(settings['lr']-settings['min_lr'])*(1+math.cos(math.pi*progress))


class EpochSampler(Sampler):
    """Visit every block once per epoch, with independent deterministic shuffles."""
    def __init__(self,dataset,epochs,seed):
        self.size=len(dataset);self.epochs=epochs;self.seed=seed

    def __len__(self):
        return self.size*self.epochs

    def __iter__(self):
        for epoch in range(self.epochs):
            generator=torch.Generator().manual_seed(self.seed+epoch)
            yield from torch.randperm(self.size,generator=generator).tolist()


def run(config, device='cuda', max_steps=None, resume=None, max_runtime_seconds=None, checkpoint_callback=None):
    invocation_started=time.monotonic()
    if max_runtime_seconds is None:
        max_runtime_seconds=config['training'].get('max_runtime_seconds')
    if max_runtime_seconds is not None and max_runtime_seconds <= 0:
        raise ValueError('max_runtime_seconds must be positive')
    c=config;t=c['training'];opt=c['optimizer'];root=Path(c['data']['root'])
    epochs=t.get('epochs',1)
    if type(epochs) is not int or epochs<1:
        raise ValueError('epochs must be a positive integer')
    corpus=root/f'tokens-{t["token_budget"]}'
    metadata=json.loads((corpus/'manifest.json').read_text())
    tokenizer=Tokenizer.from_file(str(root/'tokenizer.json'))
    output=Path(c['output_dir']);output.mkdir(parents=True,exist_ok=True)
    state=None
    if resume:
        state=torch.load(resume,map_location='cpu',weights_only=True)
        if state['config']!=c or state['data_identity']!=metadata:raise ValueError('Resume config/data differs')
    (output/'config.json').write_text(json.dumps(c,indent=2))
    torch.set_num_threads(t['threads']);random.seed(t['seed']);torch.manual_seed(t['seed'])
    cuda=device.startswith('cuda')
    if cuda and not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 CUDA support required')
    amp=lambda:torch.autocast('cuda',dtype=torch.bfloat16) if cuda else contextlib.nullcontext()
    model=build_model(c['model'])
    initial_weights=t.get('initial_weights')
    if initial_weights:
        model.load_state_dict(torch.load(initial_weights,map_location='cpu',weights_only=True))
    fingerprint=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        fingerprint.update(name.encode());fingerprint.update(value.detach().contiguous().numpy().tobytes())
    initial_hash=fingerprint.hexdigest()
    if t.get('expected_initial_sha256') and initial_hash!=t['expected_initial_sha256']:
        raise ValueError('Initial model weights differ from the matched study')
    (output/'initialization.json').write_text(json.dumps({'model_sha256':initial_hash,'seed':t['seed']},indent=2))
    (output/'execution_trace.json').write_text(json.dumps(model.execution_trace(),indent=2))
    model=model.to(device)
    counts=model.parameter_counts();print(json.dumps(counts),flush=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=opt['lr'],betas=tuple(opt['betas']),
                               eps=opt['eps'],weight_decay=opt['weight_decay'])
    def loader(split,shuffle):
        dataset=DomainBlocks(corpus,metadata,split,c['model']['context_len'],tokenizer.token_to_id(EOS),tokenizer.token_to_id(PAD))
        sampler=EpochSampler(dataset,epochs,t['seed']) if shuffle and epochs>1 else None
        return DataLoader(dataset,batch_size=t['batch_size'],shuffle=shuffle and sampler is None,sampler=sampler,
                          generator=torch.Generator().manual_seed(t['seed']),num_workers=t['num_workers'],pin_memory=cuda)
    train=loader('train',True);validation=loader('validation',False)
    order_path=output/'data_order.jsonl'
    if not resume:order_path.write_text('')
    total=math.ceil(len(train)/t['accumulation_steps']);step=0;seen=0;cursor=0;best=float('inf');best_loss=float('inf')
    if resume:
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        step,seen,cursor,best=state['step'],state['tokens_seen'],state['batches_seen'],state['best_bpb']
        best_loss=state.get('best_validation_loss',float('inf'))
        if not math.isfinite(best_loss) and (output/'metrics.jsonl').exists():
            best_loss=min((r['validation/loss'] for r in read_metrics(output/'metrics.jsonl')
                           if r.get('optimizer_step',0)<=step and 'validation/loss' in r),default=float('inf'))
        torch.set_rng_state(state['rng']);
        if cuda:torch.cuda.set_rng_state_all(state['cuda_rng'])
        del state
    lengths=byte_lengths(tokenizer).to(device)
    def nullable_depths(value):
        rows=value.cpu().tolist()
        for domain in rows:
            for depth in range(len(domain)):
                if model.execution_schedule[depth//len(model.layers)]=='A':
                    domain[depth]=[None]*len(domain[depth]) if isinstance(domain[depth],list) else None
        return rows
    @torch.no_grad()
    def evaluate():
        model.eval();n=len(metadata['domains']);losses=torch.zeros(n,device=device,dtype=torch.float64)
        bytes_=torch.zeros_like(losses);tokens=torch.zeros_like(losses)
        routes=torch.zeros(n,model.effective_depth,c['model']['num_experts'],device=device)
        overlap=torch.zeros(n,max(0,model.num_loops-1),len(model.layers),device=device)
        overlap_executed=torch.zeros_like(overlap,dtype=torch.bool)
        entropy=torch.zeros(n,model.effective_depth,device=device)
        topk_mass=torch.zeros_like(entropy)
        for batch in validation:
            x=batch['input_ids'].to(device);y=batch['labels'].to(device);valid=y!=-100
            for index,module in model.routing_modules():
                def observe(p,ids,index=index,module=module):
                    depth=module.current_loop*len(model.layers)+index
                    e=(-(p*p.clamp_min(1e-30).log()).sum(-1)).reshape_as(valid)
                    mass=p.gather(-1,ids).sum(-1).reshape_as(valid)
                    for domain in batch['domain'].unique().tolist():
                        mask=(batch['domain'].to(device)==domain)[:,None]&valid
                        entropy[domain,depth]+=e[mask].sum();topk_mass[domain,depth]+=mass[mask].sum()
                module.routing_observer=observe
            try:
                with amp():out=model(x,valid_mask=valid,return_router=True)
            finally:
                for _,module in model.routing_modules():module.routing_observer=None
            loss=F.cross_entropy(out.logits.float().reshape(-1,out.logits.size(-1)),y.reshape(-1),reduction='none').reshape_as(y)
            for domain in batch['domain'].unique().tolist():
                mask=(batch['domain'].to(device)==domain)[:,None]&valid
                losses[domain]+=loss[mask].sum();tokens[domain]+=mask.sum();bytes_[domain]+=lengths[y[mask]].sum()
                for layer,selected in enumerate(out.selections):
                    if selected is None:continue
                    routes[domain,layer]+=torch.bincount(selected[mask].flatten(),minlength=routes.size(-1))
                    loop,physical=divmod(layer,len(model.layers))
                    previous_loop=next((p for p in range(loop-1,-1,-1)
                                        if 'M' in model.execution_schedule[p]),None)
                    if previous_loop is not None:
                        previous=out.selections[previous_loop*len(model.layers)+physical]
                        shared=(selected.unsqueeze(-1)==previous.unsqueeze(-2)).any(-1).sum(-1)
                        overlap[domain,loop-1,physical]+=shared[mask].sum()
                        overlap_executed[domain,loop-1,physical]=True
        metrics={'validation/loss':(losses.sum()/tokens.sum()).item(),
                 'validation/tokens':int(tokens.sum()),
                 'validation/bpb':(losses.sum()/bytes_.sum()/math.log(2)).item()}
        for i,d in enumerate(metadata['domains']):
            name=d['domain'];metrics[f'validation/{name}/bpb']=(losses[i]/bytes_[i]/math.log(2)).item()
            metrics[f'validation/{name}/loss']=(losses[i]/tokens[i]).item()
            metrics[f'validation/{name}/tokens']=int(tokens[i])
        (output/'routing.json').write_text(json.dumps({'domains':[d['domain'] for d in metadata['domains']],
                'num_loops':model.num_loops,'layers_per_loop':len(model.layers),
                'depth_order':'loop-major: depth = loop * layers_per_loop + layer',
                'execution_schedule':list(model.execution_schedule),
                'recurrence_unit':model.recurrence_unit,'ffn_sharing':model.ffn_sharing,
                'selection_probability':nullable_depths(routes/tokens[:,None,None]),
                'router_entropy':nullable_depths(entropy/tokens[:,None]),
                'topk_mass':nullable_depths(topk_mass/tokens[:,None]),
                'overlap_reference':('previous executed MoE pass in the same physical layer; independent banks compare expert indices, not identical weights'
                                     if model.ffn_sharing=='independent' else 'previous executed MoE pass in the same physical layer'),
                'previous_loop_expert_overlap':[
                    [[float(value) if bool(observed) else None for value,observed in zip(values,observations)]
                     for values,observations in zip(domain,observed_domain)]
                    for domain,observed_domain in zip((overlap/tokens[:,None,None]/c['model']['active_experts']).cpu().tolist(),overlap_executed.cpu().tolist())]},indent=2))
        if t.get('save_routing_history',False):
            (output/f'routing_step_{step:08d}.json').write_text((output/'routing.json').read_text())
        model.train();return metrics
    def save(name):
        if not t.get('save_checkpoints',True):return
        state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'config':c,'data_identity':metadata,
               'step':step,'tokens_seen':seen,'batches_seen':cursor,'best_bpb':best,'best_validation_loss':best_loss,
               'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if cuda else []}
        temporary=output/(name+'.tmp');torch.save(state,temporary);temporary.replace(output/name)
        print(f'Checkpoint saved: {output/name}',flush=True)
    collectors=None
    settings=c.get('experiments',{})
    if settings.get('enabled',False):
        from .experiments.collect import Collectors
        collectors=Collectors(model,validation.dataset,tokenizer,lengths,
                              [d['domain'] for d in metadata['domains']],output,{**settings,'seed':settings.get('probe_seed',t['seed']),'training_seed':t['seed'],'heldout_path':str(root/'heldout.json')},amp,device)
    history=None
    if t.get("routing_history_every_step",True):
        from .experiments.routing_history import RoutingHistory
        history=RoutingHistory(model,[d["domain"] for d in metadata["domains"]],output,step if resume else None)
    started=time.monotonic();initial_seen=seen
    optimizer_seconds=0.;diagnostic_seconds=0.
    with experiment(c,output) as tracking:
        log_metrics(tracking,output/'metrics.jsonl',step,seen,**{f'parameters/{k}':v for k,v in counts.items()},
                    **{'architecture/num_loops':model.num_loops,'architecture/effective_depth':model.effective_depth})
        if collectors:collectors.snapshot(step)
        if t.get('evaluate_initial',False) and not resume:
            metrics=evaluate();log_metrics(tracking,output/'metrics.jsonl',step,seen,**metrics)
        iterator=iter(train)
        for _ in range(cursor):next(iterator)
        while cursor<len(train) and (max_steps is None or step<max_steps):
            if cuda:torch.cuda.synchronize()
            update_started=time.monotonic()
            group=[]
            for _ in range(min(t['accumulation_steps'],len(train)-cursor)):group.append(next(iterator))
            denominator=sum(int((b['labels']!=-100).sum()) for b in group)
            optimizer.zero_grad(set_to_none=True);lm=balance=z=0.
            if history:history.begin(device)
            for batch in group:
                x=batch['input_ids'].to(device);y=batch['labels'].to(device);valid=y!=-100;weight=valid.sum()/denominator
                if history:history.batch(batch["domain"].to(device),valid)
                try:
                    with amp():
                        out=model(x,valid_mask=valid,return_router=True)
                finally:
                    if history:history.detach()
                with amp():
                    loss=F.cross_entropy(out.logits.reshape(-1,out.logits.size(-1)),y.reshape(-1))
                    objective=loss+t['balance_coefficient']*out.balance_loss+t['z_coefficient']*out.z_loss
                if history:
                    with torch.no_grad(),amp():
                        token_loss=F.cross_entropy(out.logits.detach().reshape(-1,out.logits.size(-1)),y.reshape(-1),reduction="none").reshape_as(y)
                    history.batch_loss(token_loss)
                if not torch.isfinite(objective):raise FloatingPointError('Nonfinite training objective')
                (objective*weight).backward()
                lm+=float(loss.detach()*weight);balance+=float(out.balance_loss.detach()*weight);z+=float(out.z_loss.detach()*weight)
            if collectors:collectors.training(step+1)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),opt['grad_clip'],error_if_nonfinite=True)
            step+=1;lr=schedule(step,total,opt)
            for group_ in optimizer.param_groups:group_['lr']=lr
            optimizer.step();cursor+=len(group);seen+=denominator
            if history:history.write(step,seen)
            with order_path.open('a') as stream:
                stream.write(json.dumps({'step':step,'block_indices':[int(i) for batch in group for i in batch['block_index'].tolist()]},separators=(',',':'))+'\n')
            if cuda:torch.cuda.synchronize()
            optimizer_seconds+=time.monotonic()-update_started
            if step%t['log_interval']==0 or step==1:
                metrics={'train/loss':lm,'train/balance_loss':balance,'train/z_loss':z,'train/lr':lr,
                         'train/grad_norm':float(norm),'train/optimizer_seconds':optimizer_seconds,'train/tokens_per_second':(seen-initial_seen)/(time.monotonic()-started)}
                log_metrics(tracking,output/'metrics.jsonl',step,seen,**metrics)
                print(f'Step {step}/{total}: tokens={seen:,}, loss={lm:.4f}, lr={lr:.3g}',flush=True)
            complete=cursor==len(train)
            timed_out=max_runtime_seconds is not None and time.monotonic()-invocation_started >= max_runtime_seconds
            final=complete or (max_steps is not None and step==max_steps) or timed_out
            ablation_due=settings.get('ablation_interval',0)>0 and step%settings['ablation_interval']==0
            diagnostics_started=time.monotonic()
            if collectors and (step%settings.get('probe_interval',100)==0 or final or ablation_due):
                collectors.snapshot(step,ablate=(complete or ablation_due or (max_steps is not None and step==max_steps)) and settings.get('ablation',True))
            if step%t['eval_interval']==0 or final:
                metrics=evaluate();log_metrics(tracking,output/'metrics.jsonl',step,seen,**metrics)
                print(json.dumps(metrics),flush=True)
                best=min(best,metrics['validation/bpb'])  # Legacy checkpoint compatibility.
                if metrics['validation/loss']<best_loss:best_loss=metrics['validation/loss'];save('best.pt')
            if step==1 or step%t['save_interval']==0 or final:
                save('last.pt');save(f'step_{step:08d}.pt')
                if checkpoint_callback is not None and t.get('save_checkpoints',True):checkpoint_callback(step,seen)
            diagnostic_seconds+=time.monotonic()-diagnostics_started
            if timed_out:break
    result={'complete':cursor==len(train),'steps':step,'tokens_seen':seen,'parameters':counts,'best_validation_loss':best_loss,'best_bpb':best,'output':str(output),'initial_model_sha256':initial_hash,
            'epochs':epochs,'target_token_presentations':sum(d['tokens']['train'] for d in metadata['domains'])*epochs,
            'optimizer_seconds':optimizer_seconds,'diagnostic_seconds':diagnostic_seconds,
            'elapsed_seconds':time.monotonic()-invocation_started,
            'data_order_sha256':hashlib.sha256(order_path.read_bytes()).hexdigest()}
    (output/'progress.json').write_text(json.dumps(result,indent=2))
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/expertogenesis.json')
    parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--device',default='cuda')
    parser.add_argument('--max-steps',type=int);parser.add_argument('--resume')
    parser.add_argument('--max-runtime-seconds',type=float)
    args=parser.parse_args();c=read_config(args.config)
    if args.prepare_only:prepare(c)
    else:print(json.dumps(run(c,args.device,args.max_steps,args.resume,args.max_runtime_seconds)),flush=True)

if __name__=='__main__':main()
