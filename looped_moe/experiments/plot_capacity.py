"""Five-variant routing atlas with validation quality and measured native latency."""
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

NAMES=['normal','wide','mixed','shared_large','uniform_capacity']
LABELS=['Normal','Double width','Mixed sizes','Always-on large','Uniform capacity']
COLORS=['#2274a5','#b54f84','#da821d','#26856a','#7054aa']
DOMAIN_LABELS={'knowledge':'Wikipedia','programming':'Python','mathematics':'Math','stories':'TinyStories','education':'FineWeb-Edu'}


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def ratio(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    return np.divide(a,b,out=np.full(np.broadcast_shapes(a.shape,b.shape),np.nan),where=b>0)


def rolling(counts,tokens,window=10):
    return np.stack([ratio(counts[max(0,t-window+1):t+1].sum(0),tokens[max(0,t-window+1):t+1].sum(0)[:,None,None])
                     for t in range(len(tokens))])


def render(directory):
    root=Path(directory);out=root/'plots';out.mkdir(exist_ok=True)
    latency=json.loads((root/'latency.json').read_text())
    if not latency['complete']:raise ValueError('Latency measurements incomplete')
    cases=latency['cases']
    if len(cases)!=150 or any(len(c['wall_samples_ms'])!=12 for c in cases):
        raise ValueError('Expected five variants, three checkpoints, five domains, two shapes, twelve rounds')
    models={};reference=None
    for name in NAMES:
        folder=root/name
        history=read_lines(folder/'routing_history.jsonl')
        if [r['step'] for r in history]!=list(range(1,201)):raise ValueError('Incomplete per-step routing')
        meta=json.loads((folder/'routing_history_metadata.json').read_text())
        domains=meta['domains'];tokens=np.array([r['valid_tokens'] for r in history],dtype=float)
        counts=np.array([r['selection_count'] for r in history],dtype=float)
        if not np.array_equal(counts.sum(-1),np.broadcast_to(tokens[:,:,None]*4,counts.shape[:-1])):
            raise ValueError('Routing counts do not sum to top-4')
        protocol=json.loads((folder/'experiments/protocol.json').read_text())
        identities=protocol['document_sha256']
        if reference is None:reference=identities
        if identities!=reference:raise ValueError('Unmatched fixed probe documents')
        measurements=read_lines(folder/'experiments/measurements.jsonl')
        probes=[r for r in measurements if r['kind']=='probe']
        if [p['step'] for p in probes]!=[0,100,200]:raise ValueError('Missing fixed probe snapshot')
        metrics=read_metrics(folder/'metrics.jsonl')
        validation={r['optimizer_step']:r for r in metrics if 'validation/loss' in r}
        if set(validation)!={0,100,200}:raise ValueError('Missing validation measurements')
        models[name]=dict(history=history,tokens=tokens,counts=counts,
            frequency=ratio(counts,tokens[:,:,None,None]),smooth=rolling(counts,tokens),
            probes=probes,validation=validation,metrics=metrics,protocol=protocol,
            config=json.loads((folder/'config.json').read_text()))
    domains=list(models[NAMES[0]]['protocol']['domains']);steps=np.arange(1,201)
    for name in NAMES:
        if models[name]['history'][-1]['tokens_seen']!=6552064:raise ValueError('Unequal training budget')
    def samples(name,step=200,batch=4,sequence=128,domain=None):
        rows=[r for r in cases if r['variant']==name and r['step']==step and r['batch_size']==batch
              and r['sequence_length']==sequence and (domain is None or r['domain']==domain)]
        expected=5 if domain is None else 1
        if len(rows)!=expected:raise ValueError('Missing latency case')
        return np.array([r['wall_samples_ms'] for r in rows]).mean(0)
    def ms(name,step=200,domain=None):return float(np.median(samples(name,step,domain=domain)))
    def ce(name,step=200,domain=None):
        key='validation/loss' if domain is None else f'validation/{domain}/loss'
        return models[name]['validation'][step][key]
    figures=[]
    def save(fig,filename,caption):
        fig.savefig(out/(filename+'.png'),dpi=160,bbox_inches='tight')
        fig.savefig(out/(filename+'.svg'),bbox_inches='tight')
        plt.close(fig);figures.append((filename,caption))
    def grid(title):
        fig,axes=plt.subplots(5,5,figsize=(20,13),layout='constrained')
        for i,(name,label) in enumerate(zip(NAMES,LABELS)):
            for d,domain in enumerate(domains):
                ax=axes[i,d]
                ax.set_title(f'{DOMAIN_LABELS.get(domain,domain)} · cross-entropy {ce(name,domain=domain):.3f} · {ms(name,domain=domain):.1f} ms',fontsize=8)
                ax.tick_params(labelsize=7)
                if d==0:ax.set_ylabel(label+'\nExpert',fontsize=9)
        fig.suptitle(title+'\nPanel titles: step-200 validation cross-entropy ↓ / BF16 prefill ms ↓ (4 × 128). Probe row labels: matching step cross-entropy / ms.',fontsize=13)
        return fig,axes
    # Quality/latency is shown before interpreting routing.
    fig,axes=plt.subplots(2,3,figsize=(18,10),layout='constrained')
    for i,name in enumerate(NAMES):
        axes[0,0].plot([0,100,200],[ce(name,s) for s in [0,100,200]],marker='o',color=COLORS[i],label=LABELS[i])
        for ax,batch,sequence in [(axes[0,1],4,128),(axes[0,2],8,512)]:
            values=samples(name,batch=batch,sequence=sequence);mid=np.median(values);q=np.quantile(values,[.25,.75])
            ax.errorbar(mid,ce(name),xerr=[[mid-q[0]],[q[1]-mid]],fmt='o',color=COLORS[i])
            ax.annotate(LABELS[i],(mid,ce(name)),xytext=(5,5 if i%2 else -12),textcoords='offset points',fontsize=8)
    axes[0,0].set(title='Validation over training',xlabel='Optimizer step',ylabel='Validation cross-entropy ↓',xticks=[0,100,200]);axes[0,0].legend(fontsize=8)
    for ax,batch,sequence in [(axes[0,1],4,128),(axes[0,2],8,512)]:
        ax.set(title=f'Step 200: batch {batch} × {sequence} prefill',xlabel='Median domain-averaged latency (ms) ↓',ylabel='Validation cross-entropy ↓')
        ax.grid(alpha=.2)
    quality=np.array([[ce(name,domain=d) for d in domains] for name in NAMES])
    speed=np.array([[ms(name,domain=d) for d in domains] for name in NAMES])
    for ax,data,title in [(axes[1,0],quality,'Validation cross-entropy by dataset ↓'),(axes[1,1],speed,'Prefill ms by dataset ↓ (4 × 128)')]:
        im=ax.imshow(data,aspect='auto',cmap='viridis_r')
        ax.set(yticks=range(5),yticklabels=LABELS,xticks=range(5),xticklabels=[DOMAIN_LABELS[d] for d in domains],title=title)
        ax.tick_params(axis='x',rotation=25,labelsize=8)
        for i in range(5):
            for d in range(5):ax.text(d,i,f'{data[i,d]:.3f}' if title.startswith('Validation') else f'{data[i,d]:.1f}',ha='center',va='center',fontsize=8,color='white',bbox=dict(facecolor='black',alpha=.3,edgecolor='none',pad=1))
        fig.colorbar(im,ax=ax,shrink=.7)
    for i,name in enumerate(NAMES):
        axes[1,2].plot([0,100,200],[ms(name,s) for s in [0,100,200]],marker='o',color=COLORS[i],label=LABELS[i])
    axes[1,2].set(title='Routing-dependent latency over training',xlabel='Checkpoint step',ylabel='Median domain-averaged prefill ms ↓',xticks=[0,100,200]);axes[1,2].legend(fontsize=8)
    fig.suptitle('Early capacity study: quality / latency tradeoff, one seed, 6.55M training tokens per model\nSame A100; native BF16 forwards; 12 randomized rounds; error bars are interquartile timing variation, not seed uncertainty',fontsize=13)
    save(fig,'quality_latency','Validation quality versus native inference latency, including two prefill workloads and every dataset.')
    # Individual expert lines, preserving all 200 observations in the raw export.
    fig,axes=grid('Expert selection trajectories · 10-update token-weighted window · average over eight layers')
    for i,name in enumerate(NAMES):
        values=models[name]['smooth'].mean(2)
        for d in range(5):
            ax=axes[i,d]
            for expert in range(16):
                color=plt.cm.tab20(expert/19)
                ax.plot(steps,values[:,d,expert],color=color,lw=1.1 if expert>=12 and name in ['mixed','shared_large'] else .65,
                        alpha=.95,label=str(expert))
            ax.axhline(.25,color='black',lw=.6,ls='--',alpha=.6)
            ax.set(ylim=(0,1),xlim=(1,200))
            if i==4:ax.set_xlabel('Optimizer step',fontsize=8)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,title='Expert ID (12–15 are large in mixed banks; 12 always on in shared)',loc='outside lower center',ncol=16,fontsize=8)
    save(fig,'selection_trajectories','Individual expert selection frequencies over all training updates. Lines use a trailing ten-update token-weighted window; layers are averaged. Dashed line is 0.25.')
    fig,axes=grid('Raw selection heatmaps · expert × training step · average over eight layers')
    for i,name in enumerate(NAMES):
        values=models[name]['frequency'].mean(2)
        for d in range(5):
            ax=axes[i,d];im=ax.imshow(values[:,d].T,origin='lower',aspect='auto',extent=[.5,200.5,-.5,15.5],vmin=0,vmax=1,cmap='viridis')
            ax.set_yticks([0,4,8,12,15])
            if name in ['mixed','shared_large']:ax.axhline(11.5,color='white',lw=.6)
            if i==4:ax.set_xlabel('Optimizer step',fontsize=8)
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.6,label='Fraction of valid tokens selecting expert')
    save(fig,'selection_heatmaps','All 200 unsmoothed training updates, split by dataset and model. Large experts are IDs 12–15 in mixed banks. Shared expert 12 is forced to frequency one.')
    # Fixed-text probes: three snapshots, identical two-document samples/domain.
    probe_counts={};probe_values={}
    for name in NAMES:
        probes=models[name]['probes']
        counts=np.array([[d['selection_count'] for d in p['domains']] for p in probes],dtype=float)
        probe_counts[name]=counts
        probe_values[name]=np.array([[d['selection_probability'] for d in p['domains']] for p in probes],dtype=float)
    fig,axes=grid('Fixed held-out text · selection at steps 0, 100, 200 · average over eight layers')
    for i,name in enumerate(NAMES):
        values=probe_values[name].mean(2)
        for d in range(5):
            ax=axes[i,d];im=ax.imshow(values[:,d],aspect='auto',vmin=0,vmax=1,cmap='viridis')
            ax.set(yticks=[0,1,2],yticklabels=[f'{st}: {ce(name,st,domains[d]):.2f} / {ms(name,st,domains[d]):.1f}ms' for st in [0,100,200]],xticks=[0,4,8,12,15])
            if d==0:ax.set_ylabel(LABELS[i]+'\nStep: cross-entropy / ms',fontsize=9)
            if i==4:ax.set_xlabel('Expert ID',fontsize=8)
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.6,label='Selection frequency on identical held-out text')
    save(fig,'fixed_probe_routing','Fixed text removes changing-training-batch composition. Each dataset uses the same two reserved 128-token documents across snapshots and variants. Row labels include full validation cross-entropy at the matching checkpoint and measured latency.')
    fig,axes=grid('Fixed held-out text · routing change from initialization to step 200')
    limit=max(abs((probe_values[n][-1]-probe_values[n][0])).max() for n in NAMES)
    for i,name in enumerate(NAMES):
        delta=probe_values[name][-1]-probe_values[name][0]
        for d in range(5):
            ax=axes[i,d];im=ax.imshow(delta[d],aspect='auto',origin='lower',vmin=-limit,vmax=limit,cmap='RdBu_r')
            ax.set(yticks=[0,3,7],xticks=[0,4,8,12,15])
            if d==0:ax.set_ylabel(LABELS[i]+'\nLayer',fontsize=9)
            if i==4:ax.set_xlabel('Expert ID',fontsize=8)
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.6,label='Step 200 − step 0 selection frequency')
    save(fig,'fixed_probe_change','Per-layer changes on identical held-out text; red means increased selection, blue decreased selection. Forced expert frequency stays one and therefore has zero change.')
    # Gates and activations: pool using selection counts, rather than averaging conditional means.
    diagnostic={}
    for name in NAMES:
        counts=probe_counts[name];probes=models[name]['probes'];totals=counts.sum(2)
        gate=np.array([[d['selected_gate_mean'] for d in p['domains']] for p in probes])
        raw=np.array([[d['output_rms'] for d in p['domains']] for p in probes])
        weighted=np.array([[d['gated_output_rms'] for d in p['domains']] for p in probes])
        frequency=probe_values[name].mean(2)
        diagnostic[name]=dict(gate=ratio((counts*gate).sum(2),totals),
            raw_rms=np.sqrt(ratio((counts*raw**2).sum(2),totals)),
            gated_rms=np.sqrt(ratio((counts*weighted**2).sum(2),totals)))
        diagnostic[name]['token_rms']=np.sqrt(frequency)*diagnostic[name]['gated_rms']
        diagnostic[name]['token_rms']=np.where(frequency==0,0,diagnostic[name]['token_rms'])
    for key,title,caption in [
        ('gate','Mean contribution weight conditional on selection','Actual contribution weights at fixed probe steps, pooled by selection counts. The always-on expert has coefficient one; its router probability is zero.'),
        ('raw_rms','Expert output RMS before gating, conditional on selection','Raw expert output magnitude at steps 0, 100 and 200. Values are pooled over selected tokens and layers.'),
        ('gated_rms','Expert output RMS after gating, conditional on selection','Actual weighted expert output magnitude when selected. This is a conditional diagnostic, not a causal contribution estimate.'),
        ('token_rms','Weighted expert output RMS across all probe tokens','Unselected tokens contribute zero: sqrt(selection frequency × conditional weighted mean-square output). This combines routing frequency, gate weight and output magnitude; it is not additive across experts.')]:
        fig,axes=grid(title+' · fixed held-out steps 0, 100, 200')
        allvalues=np.concatenate([diagnostic[n][key].reshape(-1) for n in NAMES])
        positive=allvalues[np.isfinite(allvalues)&(allvalues>0)]
        low=max(float(np.quantile(positive,.01)),1e-7);high=float(positive.max())
        cmap=plt.get_cmap('magma').copy();cmap.set_bad('#dddddd')
        for i,name in enumerate(NAMES):
            for d in range(5):
                ax=axes[i,d];values=diagnostic[name][key][:,d]
                im=ax.imshow(np.ma.masked_invalid(np.where(values>0,values,np.nan)),aspect='auto',cmap=cmap,norm=LogNorm(vmin=low,vmax=high))
                ax.set(yticks=[0,1,2],yticklabels=[f'{st}: {ce(name,st,domains[d]):.2f} / {ms(name,st,domains[d]):.1f}ms' for st in [0,100,200]],xticks=[0,4,8,12,15])
                if d==0:ax.set_ylabel(LABELS[i]+'\nStep: cross-entropy / ms',fontsize=9)
                if i==4:ax.set_xlabel('Expert ID',fontsize=8)
        fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.6,label=key+' (log scale; grey = zero/unobserved)')
        save(fig,'probe_'+key,caption)
    # Dataset specificity, before size-group summaries hide expert-level differences.
    fig,axes=plt.subplots(1,5,figsize=(20,4.5),layout='constrained')
    for i,name in enumerate(NAMES):
        values=probe_values[name][-1].mean(1)
        im=axes[i].imshow(values,aspect='auto',vmin=0,vmax=1,cmap='viridis')
        axes[i].set(title=f'{LABELS[i]}\ncross-entropy {ce(name):.3f} | {ms(name):.1f} ms',xticks=[0,4,8,12,15],xlabel='Expert ID')
        axes[i].set_yticks(range(5));axes[i].set_yticklabels([DOMAIN_LABELS[d] for d in domains] if i==0 else [])
    fig.colorbar(im,ax=axes.tolist(),shrink=.8,label='Fixed-probe selection frequency')
    fig.suptitle('Dataset preferences at step 200 · averaged layers\nValidation cross-entropy ↓ | BF16 prefill ms ↓ (batch 4 × 128)')
    save(fig,'dataset_specialization','Dataset preference overview. Averaging layers can hide opposite specializations; use the layer atlas for the full measurements.')
    fig,axes=plt.subplots(2,5,figsize=(20,8),layout='constrained')
    for i,name in enumerate(['mixed','shared_large']):
        smooth=models[name]['smooth'].mean(2)
        for d,domain in enumerate(domains):
            ax=axes[i,d]
            small=smooth[:,d,:12].mean(-1)
            large=smooth[:,d,12 if name=='mixed' else 13:].mean(-1)
            ax.plot(steps,small,color='#2274a5',label='Small experts (mean per expert)')
            ax.plot(steps,large,color='#da821d',label='Learned large experts (mean per expert)')
            probe_small=probe_values[name][:,d,:,:12].mean((1,2))
            probe_large=probe_values[name][:,d,:,12 if name=='mixed' else 13:].mean((1,2))
            ax.scatter([0,100,200],probe_small,color='#2274a5',marker='D',s=35,edgecolors='black',linewidths=.4,zorder=5)
            ax.scatter([0,100,200],probe_large,color='#da821d',marker='D',s=35,edgecolors='black',linewidths=.4,zorder=5)
            ax.axhline(.25 if name=='mixed' else .2,color='black',ls='--',lw=.7,label='Uniform learned-routing baseline')
            ax.set(title=f'{DOMAIN_LABELS[domain]}\ncross-entropy {ce(name,domain=domain):.3f} | {ms(name,domain=domain):.1f} ms',
                   xlabel='Optimizer step',ylim=(0,.5),xlim=(-3,203))
            if d==0:ax.set_ylabel(('Mixed sizes' if name=='mixed' else 'Always-on large')+'\nMean selection frequency')
    axes[0,0].legend(fontsize=7,loc='upper left')
    fig.suptitle('Do freely routed large experts become generalists?\nLines: 10-update training window. Diamonds: identical held-out text. Shared expert 12 excluded from learned-large mean (always selected).\nEach panel: step-200 dataset validation cross-entropy ↓ | BF16 prefill latency ↓, batch 4 × 128')
    save(fig,'large_expert_preference','Larger experts versus small experts, normalized per expert. The always-on expert is excluded from the learned-large group; its uniform learned-routing baseline is 3/15 = 0.20. Diamonds are the fixed held-out probes.')
    # Unsmoothed per-layer atlas includes every expert, dataset, layer, and update.
    detail=out/'layers';detail.mkdir(exist_ok=True)
    detail_files=[]
    for name in NAMES:
        values=models[name]['frequency']
        for layer in range(values.shape[2]):
            fig,axes=plt.subplots(1,5,figsize=(20,3.8),layout='constrained')
            for d,domain in enumerate(domains):
                ax=axes[d];im=ax.imshow(values[:,d,layer].T,origin='lower',aspect='auto',extent=[.5,200.5,-.5,15.5],vmin=0,vmax=1,cmap='viridis')
                ax.set(title=f'{DOMAIN_LABELS[domain]}\ncross-entropy {ce(name,domain=domain):.3f} | {ms(name,domain=domain):.1f} ms',xlabel='Optimizer step',yticks=[0,4,8,12,15])
                if d==0:ax.set_ylabel('Expert ID')
            fig.colorbar(im,ax=axes.tolist(),shrink=.8,label='Selection frequency')
            fig.suptitle(f'{LABELS[NAMES.index(name)]}, layer {layer} · unsmoothed · step-200 quality / native prefill latency')
            filename=f'{name}_layer_{layer:02d}.png';fig.savefig(detail/filename,dpi=140);plt.close(fig)
            detail_files.append((name,layer,filename))
    # Export raw observations and fully specified timing summaries.
    with (out/'expert_timeseries.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['variant','step','tokens_seen','domain','layer','expert','valid_tokens','selection_count','selection_frequency','router_probability_mean','actual_selected_gate_mean'])
        for name in NAMES:
            for row in models[name]['history']:
                for d,domain in enumerate(domains):
                    n=row['valid_tokens'][d]
                    for layer in range(8):
                        for expert in range(16):
                            count=row['selection_count'][d][layer][expert]
                            writer.writerow([name,row['step'],row['tokens_seen'],domain,layer,expert,n,count,count/n if n else '',
                                row['router_probability_sum'][d][layer][expert]/n if n else '',row['selected_gate_sum'][d][layer][expert]/count if count else ''])
    with (out/'probe_experts.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['variant','step','domain','layer','expert','selection_frequency','selected_gate_mean','raw_rms','gated_rms','all_token_weighted_rms'])
        for name in NAMES:
            for p in models[name]['probes']:
                for domain in p['domains']:
                    for layer in range(8):
                        for expert in range(16):
                            freq=domain['selection_probability'][layer][expert]
                            writer.writerow([name,p['step'],domain['domain'],layer,expert,freq,domain['selected_gate_mean'][layer][expert],domain['output_rms'][layer][expert],domain['gated_output_rms'][layer][expert],np.sqrt(freq)*domain['gated_output_rms'][layer][expert]])
    with (out/'quality_latency.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['variant','step','domain','validation_loss','batch_size','sequence_length','precision','median_prefill_ms','q25_ms','q75_ms'])
        for c in cases:writer.writerow([c['variant'],c['step'],c['domain'],ce(c['variant'],c['step'],c['domain']),c['batch_size'],c['sequence_length'],c['precision'],c['median_wall_ms'],c['q25_wall_ms'],c['q75_wall_ms']])
    summary=dict(variants={},protocol=latency['protocol'],gpu=latency['gpu'],probe_document_sha256=reference,
                 caveat='One seed, 200 updates, no causal expert ablations; prefill timings do not measure decoding.')
    for name in NAMES:
        selection=probe_values[name][-1].mean(1)
        initial=probe_values[name][0].mean(1)
        summary['variants'][name]=dict(validation_loss=ce(name),median_prefill_4x128_ms=ms(name),
            median_prefill_8x512_ms=float(np.median(samples(name,batch=8,sequence=512))),
            by_domain={d:dict(validation_loss=ce(name,domain=d),prefill_4x128_ms=ms(name,domain=d),
                large_mean_selection=float(selection[j,12:].mean()),small_mean_selection=float(selection[j,:12].mean()),
                large_initial_selection=float(initial[j,12:].mean()),
                other_large_selection=float(selection[j,13:].mean())) for j,d in enumerate(domains)})
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    # Keep the Git gallery useful without committing the large expanded CSV duplicate.
    raw_links=''.join(f'<li><a href="../{name}/routing_history.jsonl">{label}: every-step JSONL</a></li>' for name,label in zip(NAMES,LABELS))
    (out/'per_step_data.html').write_text('<!doctype html><meta charset="utf-8"><title>Per-step routing data</title><h1>Per-step routing data</h1><ul>'+raw_links+'</ul><p>Generate the expanded CSV locally with:</p><pre>python -m looped_moe.experiments.plot_capacity '+str(root)+'</pre><p>The output is plots/expert_timeseries.csv. It is omitted from Git because the raw JSONL already contains every observation.</p>')
    # Standalone portable gallery: relative paths, no network or external dependencies.
    sections=[]
    for filename,caption in figures:
        sections.append(f'<section id="{filename}"><h2>{html.escape(filename.replace("_"," ").title())}</h2><p>{html.escape(caption)}</p><a href="{filename}.svg">SVG</a><a href="{filename}.png"><img loading="lazy" src="{filename}.png" alt="{html.escape(caption)}"></a></section>')
    links=''.join(f'<li><a href="layers/{filename}">{html.escape(LABELS[NAMES.index(name)])}, layer {layer}</a></li>' for name,layer,filename in detail_files)
    table=''.join(f'<tr><td>{LABELS[NAMES.index(name)]}</td><td>{ce(name):.4f}</td><td>{ms(name):.2f}</td><td>{np.median(samples(name,batch=8,sequence=512)):.2f}</td></tr>' for name in NAMES)
    report=f'''<!doctype html><html><head><meta charset="utf-8"><title>Expert capacity pilot — routing, quality and latency</title><style>body{{font:16px system-ui;max-width:1700px;margin:30px auto;padding:0 24px;color:#172333;background:#fafbfc}}img{{width:100%;height:auto}}section{{margin:35px 0;padding:20px;background:white;border:1px solid #ddd;border-radius:8px}}table{{border-collapse:collapse}}td,th{{padding:10px;border-bottom:1px solid #ccc;text-align:left}}a{{color:#156294}}li{{margin:6px}}.note{{background:#eef4f9;padding:16px}}</style></head><body><h1>Expert capacity pilot: routing, quality and latency</h1><p>Five variants · seed 42 · 200 optimizer updates · 6,552,064 training tokens/model · 8 layers · 16 experts · 4 active/token</p><p class="note">Quality: full held-out validation cross-entropy (lower is better). Latency: native BF16 full-sequence prefill on the same {html.escape(latency['gpu'])}, two warmups and twelve randomized rounds; no profiling/observers. Main panels report batch 4 × 128. This is not autoregressive decode latency. All plots retain the step-200 quality and latency context.</p><table><tr><th>Variant</th><th>Validation cross-entropy ↓</th><th>Prefill 4×128 ms ↓</th><th>Prefill 8×512 ms ↓</th></tr>{table}</table><p>Always-on expert 12 has coefficient one and three learned companions. Its gain includes different output weighting and active compute. Mixed large experts are IDs 12–15. There are no causal ablation results or training-seed error bars.</p><p><a href="per_step_data.html">Every-step raw data / CSV export</a> · <a href="probe_experts.csv">Fixed-probe CSV</a> · <a href="quality_latency.csv">Quality/latency CSV</a> · <a href="summary.json">Summary JSON</a></p>{''.join(sections)}<section><h2>Every layer: unsmoothed routing atlas</h2><p>All five datasets and all 200 updates for each layer, with dataset validation cross-entropy and latency.</p><ul>{links}</ul></section></body></html>'''
    (out/'index.html').write_text(report)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory')
    result=render(parser.parse_args().directory)
    print(json.dumps(result['variants'],indent=2))
