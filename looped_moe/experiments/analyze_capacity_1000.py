"""Analyze completed capacity continuations without altering the 200-step report."""
from looped_moe.metrics import read_metrics
import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from .plot_capacity import NAMES,LABELS,COLORS,DOMAIN_LABELS,ratio,rolling


def lines(path):return [json.loads(line) for line in path.read_text().splitlines()]


def deduplicate_probes(rows):
    selected={};duplicates={}
    for row in rows:
        if row['kind']!='probe':continue
        step=row['step']
        if step in selected:duplicates[step]=duplicates.get(step,0)+1
        selected[step]=row
    return [selected[s] for s in sorted(selected)],duplicates


def summarize_probes(probes):
    frequency=np.array([[d['selection_probability'] for d in p['domains']] for p in probes])
    count=np.array([[d['selection_count'] for d in p['domains']] for p in probes])
    gate=np.array([[d['selected_gate_mean'] for d in p['domains']] for p in probes])
    raw=np.array([[d['output_rms'] for d in p['domains']] for p in probes])
    weighted=np.array([[d['gated_output_rms'] for d in p['domains']] for p in probes])
    # A zero-frequency expert is a genuine zero in the all-token proxy.
    energy=frequency*weighted**2
    total=count.sum(2)
    return dict(frequency=frequency,counts=count,energy=energy,
        mean_frequency=frequency.mean(2),
        gate=ratio((count*gate).sum(2),total),
        raw_rms=np.sqrt(ratio((count*raw**2).sum(2),total)),
        gated_rms=np.sqrt(ratio((count*weighted**2).sum(2),total)),
        token_rms=np.sqrt(energy.mean(2)),raw_gate=gate,raw_output=raw,raw_weighted=weighted)


def group_probe(stats,ids):
    ids=list(ids);counts=stats['counts'][...,ids]
    total=counts.sum((2,3))
    return dict(selection=stats['frequency'][...,ids].mean((2,3)),
        gate=ratio((counts*stats['raw_gate'][...,ids]).sum((2,3)),total),
        raw_rms=np.sqrt(ratio((counts*stats['raw_output'][...,ids]**2).sum((2,3)),total)),
        gated_rms=np.sqrt(ratio((counts*stats['raw_weighted'][...,ids]**2).sum((2,3)),total)),
        energy_share=ratio(stats['energy'][...,ids].sum((2,3)),stats['energy'].sum((2,3))))


def load(root):
    models={};identities=None;hashes=set();token_totals=set()
    for name in NAMES:
        folder=root/name;history=lines(folder/'routing_history.jsonl')
        if [r['step'] for r in history]!=list(range(1,1001)):raise ValueError('Incomplete or duplicated routing history')
        count=np.array([r['selection_count'] for r in history],dtype=float)
        tokens=np.array([r['valid_tokens'] for r in history],dtype=float)
        if not np.array_equal(count.sum(-1),np.broadcast_to(tokens[:,:,None]*4,count.shape[:-1])):
            raise ValueError('Top-4 routing counts or valid-token denominators differ')
        progress=json.loads((folder/'progress.json').read_text());hashes.add(progress['data_order_sha256'])
        token_totals.add(progress['tokens_seen'])
        if progress['steps']!=1000:raise ValueError('Missing completed 1000-step stage')
        if history[-1]['tokens_seen']!=progress['tokens_seen']:raise ValueError('Token-accounting mismatch')
        protocol=json.loads((folder/'experiments/protocol.json').read_text())
        if identities is None:identities=protocol['document_sha256']
        if identities!=protocol['document_sha256']:raise ValueError('Unmatched fixed held-out document IDs')
        probes,duplicates=deduplicate_probes(lines(folder/'experiments/measurements.jsonl'))
        probe_steps=[p['step'] for p in probes]
        if probe_steps!=list(range(0,1001,100)):raise ValueError('Missing fixed-probe snapshot')
        validation={r['optimizer_step']:r for r in read_metrics(folder/'metrics.jsonl') if 'validation/loss' in r}
        if set(validation)!=set(probe_steps):raise ValueError('Missing validation snapshot')
        validation_routing=[]
        for step in probe_steps:
            record=json.loads((folder/f'routing_step_{step:08d}.json').read_text())
            if record['domains']!=protocol['domains']:raise ValueError('Validation routing domain order differs')
            validation_routing.append(record['selection_probability'])
        validation_routing=np.array(validation_routing)
        if not np.allclose(validation_routing.sum(-1),4.,atol=1e-6):raise ValueError('Invalid full-validation routing')
        models[name]=dict(history=history,counts=count,tokens=tokens,validation_routing=validation_routing,
            frequency=ratio(count,tokens[:,:,None,None]),smooth=rolling(count,tokens,25),
            probes=probes,probe_steps=probe_steps,stats=summarize_probes(probes),
            validation=validation,progress=progress,protocol=protocol,
            duplicate_probes=duplicates,config=json.loads((folder/'config.json').read_text()))
    if len(hashes)!=1 or token_totals!={32762240}:raise ValueError('Unmatched training exposure/order')
    return models


def render(directory):
    root=Path(directory);out=root/'plots';out.mkdir(exist_ok=True)
    models=load(root);domains=models[NAMES[0]]['protocol']['domains'];steps=np.arange(1,1001)
    latency=json.loads((root/'latency_1000.json').read_text());cases=latency['cases']
    if not latency['complete'] or len(cases)!=100 or any(len(c['wall_samples_ms'])!=12 for c in cases):
        raise ValueError('Expected 100 paired latency cases with twelve timing rounds each')
    def timing(name,step=1000,domain=None,batch=4,sequence=128):
        rows=[c for c in cases if c['variant']==name and c['step']==step and c['batch_size']==batch and
              c['sequence_length']==sequence and (domain is None or c['domain']==domain)]
        if len(rows)!=(5 if domain is None else 1):raise ValueError('Missing latency case')
        return np.array([r['wall_samples_ms'] for r in rows]).mean(0)
    def ms(name,step=1000,domain=None):return float(np.median(timing(name,step,domain)))
    def ce(name,step=1000,domain=None):
        return models[name]['validation'][step]['validation/loss' if domain is None else f'validation/{domain}/loss']
    def context(name,d=None):return f'cross-entropy {ce(name,domain=d):.3f} | {ms(name,domain=d):.1f} ms'
    figures=[]
    def save(fig,name,caption):
        fig.savefig(out/(name+'.png'),dpi=160,bbox_inches='tight')
        fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)
        figures.append((name,caption))
    def domain_grid(title,rows=NAMES):
        fig,axes=plt.subplots(len(rows),5,figsize=(20,2.65*len(rows)+1.1),squeeze=False,layout='constrained')
        for i,name in enumerate(rows):
            for d,domain in enumerate(domains):
                axes[i,d].set_title(f'{DOMAIN_LABELS[domain]} · {context(name,domain)}',fontsize=8)
                axes[i,d].tick_params(labelsize=7)
                if d==0:axes[i,d].set_ylabel(LABELS[NAMES.index(name)],fontsize=9)
        fig.suptitle(title+'\nPanel context: step-1000 full validation cross-entropy ↓ | same-GPU BF16 prefill latency ↓ (batch 4 × 128)',fontsize=12)
        return fig,axes
    # Quality and latency, measured contemporaneously for 200 and 1000.
    fig,axes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
    for i,name in enumerate(NAMES):
        ps=models[name]['probe_steps'][1:]
        axes[0,0].plot(ps,[ce(name,s) for s in ps],color=COLORS[i],marker='.',label=LABELS[i])
        for ax,batch,seq in [(axes[0,1],4,128),(axes[1,1],8,512)]:
            values=timing(name,batch=batch,sequence=seq);mid=np.median(values);q=np.quantile(values,[.25,.75])
            ax.errorbar(mid,ce(name),xerr=[[mid-q[0]],[q[1]-mid]],fmt='o',color=COLORS[i])
            ax.annotate(LABELS[i],(mid,ce(name)),xytext={'mixed':(5,-18),'uniform_capacity':(5,8)}.get(name,(5,6 if i%2 else -12)),textcoords='offset points',fontsize=8)
    axes[0,0].set(title='Validation from step 100 through 1000',xlabel='Optimizer step',ylabel='Full validation cross-entropy ↓');axes[0,0].legend(fontsize=8)
    for ax,batch,seq in [(axes[0,1],4,128),(axes[1,1],8,512)]:
        ax.set(title=f'Step 1000 · prefill batch {batch} × {seq}',xlabel='Median domain-averaged prefill latency (ms) ↓',ylabel='Validation cross-entropy ↓');ax.grid(alpha=.2)
    quality=np.array([[ce(n,domain=d) for d in domains] for n in NAMES])
    im=axes[1,0].imshow(quality,cmap='viridis_r',aspect='auto')
    axes[1,0].set(yticks=range(5),yticklabels=LABELS,xticks=range(5),xticklabels=[DOMAIN_LABELS[d] for d in domains],title='Step-1000 validation by dataset ↓');axes[1,0].tick_params(axis='x',rotation=20,labelsize=8)
    for i in range(5):
        for d in range(5):axes[1,0].text(d,i,f'{quality[i,d]:.3f}',ha='center',va='center',color='white',fontsize=8,bbox=dict(facecolor='black',alpha=.3,edgecolor='none',pad=1))
    fig.colorbar(im,ax=axes[1,0],shrink=.8)
    fig.suptitle('Completed 1000-step capacity study · 32,762,240 token presentations/model · one seed\nTiming bars: interquartile variation over twelve randomized rounds; full-sequence prefill, not decoding')
    save(fig,'quality_latency','Validation curves and step-1000 quality/latency. Timings are native BF16 forwards, same GPU and inputs, profiler/observers disabled. Small timing differences should not be treated as seed-level architecture evidence.')
    # Hypothesis: selection by size, training windows and identical held-out probes.
    fig,axes=domain_grid('Do freely routed larger experts attract all datasets? · 25-update trailing training window',rows=['mixed','shared_large'])
    for i,name in enumerate(['mixed','shared_large']):
        smooth=models[name]['smooth'].mean(2);stats=models[name]['stats'];psteps=models[name]['probe_steps']
        large_ids=range(12,16) if name=='mixed' else range(13,16)
        large=group_probe(stats,large_ids);small=group_probe(stats,range(12))
        models[name]['large_group']=large;models[name]['small_group']=small
        for d in range(5):
            ax=axes[i,d]
            ax.plot(steps,smooth[:,d,:12].mean(-1),color='#2274a5',label='Small: mean per expert')
            ax.plot(steps,smooth[:,d,list(large_ids)].mean(-1),color='#da821d',label='Freely routed large: mean per expert')
            ax.scatter(psteps,small['selection'][:,d],color='#2274a5',marker='D',s=20,edgecolors='black',linewidths=.3,zorder=5)
            ax.scatter(psteps,large['selection'][:,d],color='#da821d',marker='D',s=20,edgecolors='black',linewidths=.3,zorder=5)
            ax.axhline(.25 if name=='mixed' else .2,color='black',ls='--',lw=.7)
            ax.axvline(200,color='grey',ls=':',lw=.7)
            ax.set(ylim=(.1,.5),xlabel='Optimizer step')
    axes[0,0].legend(fontsize=7)
    save(fig,'size_preference','Training lines are token-weighted trailing-window mean selection per expert. Diamonds use identical held-out text at every hundred steps. Shared expert 12 is excluded from learned-large means; its frequency is fixed at one. Uniform learned baselines are 0.25 (mixed) and 0.20 (shared).')
    fig,axes=domain_grid('Full validation cache: does size preference persist beyond the tiny probes?',rows=['mixed','shared_large'])
    for i,name in enumerate(['mixed','shared_large']):
        routing=models[name]['validation_routing'];psteps=models[name]['probe_steps']
        large_ids=list(range(12,16) if name=='mixed' else range(13,16))
        small=routing[:,:,:,:12].mean((2,3));large=routing[:,:,:,large_ids].mean((2,3))
        for d in range(5):
            ax=axes[i,d]
            ax.plot(psteps,small[:,d],color='#2274a5',marker='o',ms=3,label='Small: full validation')
            ax.plot(psteps,large[:,d],color='#da821d',marker='o',ms=3,label='Learned large: full validation')
            ax.scatter(psteps,models[name]['large_group']['selection'][:,d],color='#da821d',marker='D',s=17,facecolors='none',label='Large: 2-document probe')
            ax.axhline(.25 if name=='mixed' else .2,color='black',ls='--',lw=.7)
            ax.axvline(200,color='grey',ls=':',lw=.7)
            ax.set(ylim=(.1,.5),xlabel='Optimizer step')
    axes[0,0].legend(fontsize=7)
    save(fig,'validation_size_preference','Solid curves use the entire 16,384-target-token validation cache per domain. Hollow diamonds are the two-document, 256-target-token probes for comparison. Math preference largely disappears in the full cache by step 1000; TinyStories preference persists. Shared expert 12 is excluded from the learned-large group.')
    # Output energy proxy, explicitly not a causal or additive model-loss attribution.
    fig,axes=domain_grid('Where is individual gated squared-output magnitude concentrated?',rows=['mixed','shared_large'])
    for i,name in enumerate(['mixed','shared_large']):
        stats=models[name]['stats'];psteps=models[name]['probe_steps']
        groups=[(range(12),'Small experts','#2274a5'),(range(12,16),'Large experts','#da821d')] if name=='mixed' else [([12],'Forced large expert 12','#8b4cb8'),(range(13,16),'Other large experts','#da821d'),(range(12),'Small experts','#2274a5')]
        for ids,label,color in groups:
            values=group_probe(stats,ids)['energy_share']
            for d in range(5):axes[i,d].plot(psteps,values[:,d],color=color,marker='.',label=label)
        for d in range(5):
            axes[i,d].set(ylim=(0,1),xlabel='Fixed-probe checkpoint step')
            if name=='mixed':axes[i,d].axhline(.4,color='black',ls='--',lw=.7,label='Large expert parameter share ≈40%')
            axes[i,d].axvline(200,color='grey',ls=':',lw=.7)
    axes[0,0].legend(fontsize=7);axes[1,0].legend(fontsize=7)
    save(fig,'output_concentration','Share of summed individual expert gated squared-output magnitudes: sum(selection frequency × conditional gated RMS²) within group / sum across experts and layers. Cross-expert vector terms are excluded. This is an amplitude proxy, not causal usefulness or a decomposition of residual-stream energy. Dashed 40% line is the mixed bank large-expert parameter share.')
    fig,axes=plt.subplots(3,5,figsize=(20,10),layout='constrained')
    for metric,row,title in [('gate',0,'Conditional contribution weight'),('raw_rms',1,'Conditional raw output RMS'),('gated_rms',2,'Conditional gated output RMS')]:
        for d,domain in enumerate(domains):
            ax=axes[row,d]
            for group,color in [('small_group','#2274a5'),('large_group','#da821d')]:
                ax.plot(models['mixed']['probe_steps'],models['mixed'][group][metric][:,d],marker='.',color=color,label='Small' if group=='small_group' else 'Large')
            ax.set_title(f'{DOMAIN_LABELS[domain]} · {context("mixed",domain)}',fontsize=8)
            ax.set_xlabel('Fixed-probe checkpoint step',fontsize=8)
            if d==0:ax.set_ylabel(title);ax.legend(fontsize=8)
    fig.suptitle('Mixed-size model: selection and contribution weighting are different\nPooled by actual selection counts; titles give step-1000 full validation cross-entropy / native BF16 prefill ms')
    save(fig,'gate_and_output','Mixed-bank small/large gates and activations pooled over selected tokens and layers. Larger gate weights and output amplitudes can raise contributions without an always-on selection pattern.')
    # Broad usage within one actual layer/bank, not expert-index averages over different banks.
    fig,axes=plt.subplots(2,5,figsize=(20,7.5),layout='constrained')
    broadness={}
    for col,name in enumerate(NAMES):
        stats=models[name]['stats'];broadness[name]={}
        for row,step in enumerate([200,1000]):
            index=models[name]['probe_steps'].index(step);broad=models[name]['validation_routing'][index].min(0)
            broadness[name][step]=broad
            ax=axes[row,col];im=ax.imshow(broad,origin='lower',aspect='auto',vmin=0,vmax=1,cmap='viridis')
            ax.set(title=f'{LABELS[col]}, step {step}\ncross-entropy {ce(name,step):.3f} | {ms(name,step):.1f} ms',xlabel='Expert ID',xticks=[0,4,8,12,15],yticks=[0,3,7])
            if col==0:ax.set_ylabel('Layer')
            if name in ['mixed','shared_large']:ax.axvline(11.5,color='white',lw=.7)
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.7,label='Minimum selection frequency across five full-validation datasets')
    fig.suptitle('Does any freely routed expert approach always-on usage across all five datasets?\nFull validation cache; each cell is one real layer/expert, min across domains. Shared expert 12 is one by construction.')
    save(fig,'broad_usage','A broad-usage diagnostic: minimum selection frequency over the five full validation datasets for each actual layer/expert, using all 16,384 valid targets/domain. Identically numbered experts are not averaged across layers. High frequency alone is not proof of semantic generality.')
    # Full individual trajectories and unsmoothed heatmaps.
    fig,axes=domain_grid('Individual expert selection trajectories · trailing 25 updates · mean over layers')
    for i,name in enumerate(NAMES):
        freq=models[name]['smooth'].mean(2)
        for d in range(5):
            ax=axes[i,d]
            for e in range(16):ax.plot(steps,freq[:,d,e],color=plt.cm.tab20(e/19),lw=.65,label=str(e))
            ax.axvline(200,color='grey',ls=':',lw=.6);ax.set(ylim=(0,1.02),xlabel='Optimizer step')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,title='Expert ID; IDs 12–15 are large in mixed banks',loc='outside lower center',ncol=16,fontsize=8)
    save(fig,'selection_trajectories','All individual expert curves, each averaged over eight different layer banks; use the layer atlas for actual bank-specific routing. The lines are a trailing 25-update token-weighted window.')
    fig,axes=domain_grid('Raw expert-by-update selection heatmaps · mean over eight layers')
    for i,name in enumerate(NAMES):
        freq=models[name]['frequency'].mean(2)
        for d in range(5):
            ax=axes[i,d];im=ax.imshow(freq[:,d].T,origin='lower',aspect='auto',extent=[.5,1000.5,-.5,15.5],vmin=0,vmax=1,cmap='viridis',interpolation='nearest')
            ax.set(xlabel='Optimizer step',yticks=[0,4,8,12,15]);ax.axvline(200,color='white',ls=':',lw=.7)
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.6,label='Fraction of valid tokens selecting expert')
    save(fig,'selection_heatmaps','Unsmoothed values for all 1000 updates. Raw JSONL retains full precision regardless of image display resolution. Vertical line marks step 200.')
    snapshots=[0,200,1000]
    for metric,title in [('mean_frequency','Selection frequency'),('gate','Conditional contribution weight'),('raw_rms','Conditional raw output RMS'),('gated_rms','Conditional gated output RMS'),('token_rms','Gated output RMS with unselected tokens zero')]:
        fig,axes=domain_grid(title+' · identical held-out text at steps 0, 200, 1000')
        selected={name:np.stack([models[name]['stats'][metric][models[name]['probe_steps'].index(s)] for s in snapshots]) for name in NAMES}
        cmap=plt.get_cmap('viridis' if metric=='mean_frequency' else 'magma').copy();cmap.set_bad('#ddd')
        if metric!='mean_frequency':
            values=np.concatenate([a.ravel() for a in selected.values()]);positive=values[np.isfinite(values)&(values>0)]
            norm=LogNorm(vmin=max(float(np.quantile(positive,.01)),1e-7),vmax=float(positive.max()))
        for i,name in enumerate(NAMES):
            for d,domain in enumerate(domains):
                ax=axes[i,d];values=selected[name][:,d]
                im=ax.imshow(values if metric=='mean_frequency' else np.ma.masked_invalid(np.where(values>0,values,np.nan)),aspect='auto',cmap=cmap,
                             **({'vmin':0,'vmax':1} if metric=='mean_frequency' else {'norm':norm}))
                row_labels=[f'{s}: {ce(name,s,domain):.2f} / '+(f'{ms(name,s,domain):.1f}ms' if s in [200,1000] else 'n/a') for s in snapshots]
                ax.set(yticks=range(3),yticklabels=row_labels,xticks=[0,4,8,12,15],xlabel='Expert ID')
                if d==0:ax.set_ylabel(LABELS[i]+'\nStep: cross-entropy / ms',fontsize=9)
        fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.6,label=metric+(' (log scale; grey = zero/unobserved)' if metric!='mean_frequency' else ''))
        save(fig,'probe_'+metric,'Fixed held-out snapshot comparison. Conditional metrics pool layers using selection counts; all-token RMS includes selection frequency. Row labels give matching full-validation cross-entropy and contemporaneous prefill latency where measured; initialization latency is not included in this timing job.')
    # Final routing by dataset and layer-level change after the initial pilot.
    fig,axes=domain_grid('Fixed-text routing change from step 200 to 1000, by actual layer/expert')
    limit=max(abs(m['stats']['frequency'][-1]-m['stats']['frequency'][2]).max() for m in models.values())
    for i,name in enumerate(NAMES):
        change=models[name]['stats']['frequency'][-1]-models[name]['stats']['frequency'][2]
        for d in range(5):
            im=axes[i,d].imshow(change[d],origin='lower',aspect='auto',vmin=-limit,vmax=limit,cmap='RdBu_r')
            axes[i,d].set(xticks=[0,4,8,12,15],yticks=[0,3,7],xlabel='Expert ID')
            if d==0:axes[i,d].set_ylabel(LABELS[i]+'\nLayer',fontsize=9)
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.6,label='Step 1000 − step 200 selection frequency')
    save(fig,'routing_change_after_200','Changes after the initial pilot, evaluated on the exact same text. Shared expert selection cannot change because it is forced.')
    detail=out/'layers';detail.mkdir(exist_ok=True);layer_files=[]
    for name in NAMES:
        for layer in range(8):
            fig,axes=plt.subplots(1,5,figsize=(20,3.8),layout='constrained')
            for d,domain in enumerate(domains):
                ax=axes[d];im=ax.imshow(models[name]['frequency'][:,d,layer].T,origin='lower',aspect='auto',extent=[.5,1000.5,-.5,15.5],vmin=0,vmax=1,cmap='viridis',interpolation='nearest')
                ax.set(title=f'{DOMAIN_LABELS[domain]}\n{context(name,domain)}',xlabel='Optimizer step',yticks=[0,4,8,12,15]);ax.axvline(200,color='white',ls=':',lw=.7)
                if d==0:ax.set_ylabel('Expert ID')
            fig.colorbar(im,ax=axes.tolist(),shrink=.8,label='Selection frequency');fig.suptitle(f'{LABELS[NAMES.index(name)]}, layer {layer} · all 1000 updates · step-1000 quality / prefill ms')
            filename=f'{name}_layer_{layer:02d}.png';fig.savefig(detail/filename,dpi=150);plt.close(fig);layer_files.append((name,layer,filename))
    # Machine-readable summaries and compact exports; full per-step JSONL is retained.
    summary=dict(steps=1000,tokens_per_model=32762240,seed=42,cache_unique_tokens=10000000,
        source_study='expert-capacity-200-20261229-154429',latency_protocol=latency['protocol'],gpu=latency['gpu'],
        duplicate_probe_policy='Last measurement per step retained; raw duplicates preserved after checkpoint resumes',
        output_proxy='Share of sum of individual gated squared outputs, excluding cross-expert vector terms; not a causal importance measure',
        variants={})
    for name in NAMES:
        m=models[name];s=m['stats'];params=m['progress']['parameters'];final=s['frequency'][-1]
        full_final=m['validation_routing'][-1]
        record=dict(full_validation_maximum_min_domain_selection=float(full_final.min(0).max()),
            full_validation_layer_experts_min_domain_selection_ge_0_8=int((full_final.min(0)>=.8).sum()),
            parameters=params,validation_loss=ce(name),validation_by_domain={d:ce(name,domain=d) for d in domains},
            median_prefill_4x128_ms=ms(name),median_prefill_8x512_ms=float(np.median(timing(name,batch=8,sequence=512))),
            latency_4x128_step200_ms=ms(name,200),duplicate_probe_counts=m['duplicate_probes'],
            maximum_min_domain_selection=float(final.min(0).max()),
            layer_experts_min_domain_selection_ge_0_8=int((final.min(0)>=.8).sum()))
        if name in ['mixed','shared_large']:
            groups={'small':range(12),'large':range(12,16)} if name=='mixed' else {'small':range(12),'learned_large':range(13,16),'forced':[12]}
            record['full_validation_selection']={step:{domain:{
                'small_mean_selection':float(m['validation_routing'][m['probe_steps'].index(step),d,:,:12].mean()),
                'freely_routed_large_mean_selection':float(m['validation_routing'][m['probe_steps'].index(step),d,:,list(range(12,16) if name=='mixed' else range(13,16))].mean())
                } for d,domain in enumerate(domains)} for step in [0,200,1000]}
            record['groups']={}
            for label,ids in groups.items():
                g=group_probe(s,ids);record['groups'][label]={}
                for step in [0,200,1000]:
                    index=m['probe_steps'].index(step)
                    record['groups'][label][step]={domain:{key:float(value[index,d]) for key,value in g.items()} for d,domain in enumerate(domains)}
            # Broadly used large expert must be the same expert in the same layer.
            broad=final[:,:,12:].min(0)
            if name=='shared_large':broad=final[:,:,13:].min(0)
            record['maximum_freely_routed_large_min_domain_selection']=float(broad.max())
            full_large=full_final[:,:,12:] if name=='mixed' else full_final[:,:,13:]
            record['full_validation_maximum_freely_routed_large_min_domain_selection']=float(full_large.min(0).max())
            count=m['counts'][-200:];token=m['tokens'][-200:].sum(0)
            record['last_200_training_updates']={domain:{'small_mean_selection':float(count[:,d,:,:12].sum()/(token[d]*8*12)),
                'large_mean_selection':float(count[:,d,:,12:].sum()/(token[d]*8*4))} for d,domain in enumerate(domains)}
        summary['variants'][name]=record
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    with (out/'probe_experts.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['variant','step','domain','expert','width','selection_mean_layers','conditional_gate_pooled','conditional_raw_rms_pooled','conditional_gated_rms_pooled','all_token_gated_rms'])
        for name in NAMES:
            m=models[name];s=m['stats'];cfg=m['config']['model'];widths=cfg.get('expert_hidden_dims') or [cfg['mlp_dim']//16]*16
            for t,step in enumerate(m['probe_steps']):
                for d,domain in enumerate(domains):
                    for e in range(16):writer.writerow([name,step,domain,e,widths[e],s['mean_frequency'][t,d,e],s['gate'][t,d,e],s['raw_rms'][t,d,e],s['gated_rms'][t,d,e],s['token_rms'][t,d,e]])
    with (out/'group_probes.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['variant','group','step','domain','selection_mean_per_expert','conditional_gate','conditional_raw_rms','conditional_gated_rms','individual_squared_output_share'])
        for name in ['mixed','shared_large']:
            groups={'small':range(12),'large':range(12,16)} if name=='mixed' else {'small':range(12),'learned_large':range(13,16),'forced':[12]}
            for label,ids in groups.items():
                g=group_probe(models[name]['stats'],ids)
                for t,step in enumerate(models[name]['probe_steps']):
                    for d,domain in enumerate(domains):writer.writerow([name,label,step,domain]+[g[key][t,d] for key in ['selection','gate','raw_rms','gated_rms','energy_share']])
    with (out/'quality_latency.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['variant','step','domain','validation_loss','batch_size','sequence_length','median_prefill_ms','q25_ms','q75_ms'])
        for c in cases:writer.writerow([c['variant'],c['step'],c['domain'],ce(c['variant'],c['step'],c['domain']),c['batch_size'],c['sequence_length'],c['median_wall_ms'],c['q25_wall_ms'],c['q75_wall_ms']])
    gallery=''.join(f'<section><h2>{html.escape(n.replace("_"," ").title())}</h2><p>{html.escape(c)}</p><a href="{n}.svg">SVG</a><a href="{n}.png"><img loading="lazy" src="{n}.png" alt="{html.escape(c)}"></a></section>' for n,c in figures)
    layer_links=''.join(f'<li><a href="layers/{f}">{LABELS[NAMES.index(n)]}, layer {l}</a></li>' for n,l,f in layer_files)
    rows=''.join(f'<tr><td>{LABELS[NAMES.index(n)]}</td><td>{summary["variants"][n]["parameters"]["total"]/1e6:.1f}M</td><td>{ce(n):.4f}</td><td>{ms(n):.2f}</td><td>{summary["variants"][n]["median_prefill_8x512_ms"]:.2f}</td></tr>' for n in NAMES)
    raw_links=' · '.join(f'<a href="../{n}/routing_history.jsonl">{LABELS[NAMES.index(n)]} raw history</a>' for n in NAMES)
    page=f'''<!doctype html><html><head><meta charset="utf-8"><title>Capacity study at 1000 steps</title><style>body{{font:16px system-ui;max-width:1750px;margin:32px auto;padding:0 24px;color:#182938;background:#fafbfc}}section{{margin:28px 0;padding:18px;background:white;border:1px solid #ddd;border-radius:8px}}img{{width:100%;height:auto}}table{{border-collapse:collapse}}td,th{{padding:10px;border-bottom:1px solid #ccc;text-align:left}}a{{color:#176897}}</style></head><body><h1>Do larger experts become shared generalists?</h1><p>Five models · seed 42 · 1000 optimizer updates · 32,762,240 presentations/model · same 10M-token corpus revisited · all checkpoint/order checks passed</p><p><strong>Observed:</strong> mixed-bank large experts retain a TinyStories selection preference; the math preference largely disappears on the full validation cache despite persisting in tiny fixed probes. None approaches always-on selection across all datasets. Their gate/output amplitudes are broadly greater, while their summed individual squared-output share falls from the early pilot. This does not establish semantic generality or causal importance.</p><p>Every panel includes step-1000 full-validation cross-entropy and matched native BF16 prefill latency (batch 4 × 128). Quality and full-validation routing use the entire 16,384-target-token cache per dataset; separate tiny routing/output probes use two identical reserved documents (256 targets) per dataset. Timing is not autoregressive decoding. Step-200 and step-1000 latency were remeasured together on one GPU.</p><table><tr><th>Model</th><th>Total params</th><th>Validation cross-entropy ↓</th><th>4×128 prefill ms ↓</th><th>8×512 prefill ms ↓</th></tr>{rows}</table><p><a href="../README.md">Written analysis and limitations</a> · <a href="summary.json">Numeric summary</a> · <a href="group_probes.csv">Size-group probe CSV</a> · <a href="probe_experts.csv">Expert probe CSV</a> · <a href="quality_latency.csv">Quality/latency CSV</a></p><p>{raw_links}</p>{gallery}<section><h2>Layer atlas</h2><ul>{layer_links}</ul></section></body></html>'''
    (out/'index.html').write_text(page)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory')
    summary=render(parser.parse_args().directory)
    print(json.dumps({n:{k:v for k,v in r.items() if k not in ['groups','validation_by_domain']} for n,r in summary['variants'].items()},indent=2))
