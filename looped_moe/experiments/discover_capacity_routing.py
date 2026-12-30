"""Explore routing evolution and validation associations from saved aggregates only."""
from looped_moe.metrics import read_metrics
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .analyze_capacity_1000 import load,group_probe
from .compare_capacity_routing import assignment_entropy,domain_js
from .plot_capacity import NAMES,LABELS,COLORS,DOMAIN_LABELS

CORE=['normal','mixed','uniform_capacity']


def js_distance(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    middle=(a+b)/2
    def h(p):return -(p*np.log2(np.maximum(p,1e-30))).sum(-1)
    return np.maximum(0,h(middle)-(h(a)+h(b))/2)


def nearest_checkpoint(validation,target):
    return min(validation,key=lambda step:(abs(validation[step]-target),step))


def render(directory):
    root=Path(directory);out=root/'discovery';out.mkdir(exist_ok=True)
    models=load(root);domains=models['normal']['protocol']['domains'];checkpoints=models['normal']['probe_steps']
    latency=json.loads((root/'latency_1000.json').read_text())['cases'];figures=[];metrics={}
    def ce(name,step,domain=None):return models[name]['validation'][step]['validation/loss' if domain is None else f'validation/{domain}/loss']
    def ms(name,step=1000,domain=None):
        cases=[c for c in latency if c['variant']==name and c['step']==step and c['batch_size']==4 and c['sequence_length']==128 and (domain is None or c['domain']==domain)]
        if not cases:return None
        return float(np.median(np.array([c['wall_samples_ms'] for c in cases]).mean(0)))
    def context(name,step):
        value=ms(name,step)
        return f'cross-entropy {ce(name,step):.3f} | '+(f'{value:.1f} ms' if value is not None else 'latency unmeasured')
    def label(name):return LABELS[NAMES.index(name)]
    def color(name):return COLORS[NAMES.index(name)]
    def legend(name):return f"{label(name)} · final cross-entropy {ce(name,1000):.4f} / {ms(name):.1f} ms"
    def save(fig,name,caption):
        fig.savefig(out/(name+'.png'),dpi=160,bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)
        figures.append((name,caption))
    # Metrics use full validation routing, avoiding changing training batches.
    for name in NAMES:
        freq=models[name]['validation_routing']
        entropy=assignment_entropy(freq)
        js=np.stack([domain_js(f) for f in freq])
        broad=freq.min(1)
        drift=js_distance(freq[1:]/4,freq[:-1]/4).mean((1,2))
        router_entropy=[];topk_mass=[]
        for step in checkpoints:
            snapshot=json.loads((root/name/f'routing_step_{step:08d}.json').read_text())
            router_entropy.append(float(np.asarray(snapshot['router_entropy']).mean()/np.log(2)))
            topk_mass.append(float(np.asarray(snapshot['topk_mass']).mean()))
        metrics[name]=dict(mean_router_entropy=router_entropy,mean_topk_mass=topk_mass,assignment_entropy=entropy,domain_js=js,broad_usage=broad,
            drift=drift,mean_entropy=entropy.mean((1,2)),mean_js=js.mean(1),
            max_broad=broad.max((1,2)),full_frequency=freq)
    # 1. Fixed-order distribution snapshots, domain/layer averaged.
    snapshot_steps=[0,100,200,500,1000]
    fig,axes=plt.subplots(3,5,figsize=(20,9),layout='constrained')
    for i,name in enumerate(CORE):
        for col,step in enumerate(snapshot_steps):
            freq=models[name]['validation_routing'][checkpoints.index(step)].mean((0,1))
            fills=['#2274a5']*16
            if name=='mixed':fills[12:]=['#da821d']*4
            axes[i,col].bar(range(16),freq,color=fills,width=.85)
            axes[i,col].axhline(.25,color='black',ls='--',lw=.7)
            axes[i,col].set(title=f'Step {step}\n{context(name,step)}',xlabel='Expert ID',xticks=[0,4,8,12,15],ylim=(0,.5))
            if col==0:axes[i,col].set_ylabel(label(name)+'\nMean selection frequency')
    fig.suptitle('How normal and mixed-size routing distributions evolve\nEqual-weight averages over five validation domains and eight banks; orange = large experts in mixed. IDs are not matched learned functions.',fontsize=12)
    save(fig,'distribution_snapshots','Compare the same expert order at five actual checkpoints. Equal-domain/layer means can hide specialization; the interactive explorer and layer maps retain those dimensions. Only checkpoints 200/1000 have latency measurements.')
    # 2. Rank distributions and Lorenz curves remove arbitrary expert ID effects.
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for name in CORE:
        for step,style in [(200,'--'),(1000,'-')]:
            freq=models[name]['validation_routing'][checkpoints.index(step)]
            ranked=np.sort(freq,axis=-1)[...,::-1].mean((0,1))
            lorenz=np.concatenate([np.zeros((5,8,1)),np.cumsum(np.sort(freq/4,axis=-1),axis=-1)],axis=-1).mean((0,1))
            axes[0].plot(range(1,17),ranked,ls=style,color=color(name),label=f'{label(name)} {step} · {context(name,step)}')
            axes[1].plot(np.arange(17)/16,lorenz,ls=style,color=color(name))
    axes[0].axhline(.25,color='grey',ls=':',lw=.7);axes[0].set(xlabel='Expert rank within each real bank/domain',ylabel='Mean selection frequency',title='Are the busiest experts becoming busier?');axes[0].legend(fontsize=7)
    axes[1].plot([0,1],[0,1],color='grey',ls=':',lw=.8);axes[1].set(xlabel='Cumulative fraction of experts',ylabel='Cumulative assignment share',title='Traffic concentration: closer to diagonal = more even')
    fig.suptitle('Ranked distributions · solid = step 1000, dashed = step 200\nEach bank/domain is sorted separately before averaging; identities are intentionally discarded.',fontsize=11)
    save(fig,'ranked_distributions','Sorted frequency curves and Lorenz curves distinguish concentration from expert-ID reshuffling. Selection frequencies are divided by four to obtain assignment shares. These are marginal counts, not per-token routing entropy.')
    # 3. How layer metrics evolve; softmax entropy is explicitly distinct.
    fig,axes=plt.subplots(3,3,figsize=(15,10),layout='constrained')
    max_js=max(metrics[n]['domain_js'].max() for n in CORE)
    for row,name in enumerate(CORE):
        router=[]
        for step in checkpoints:
            data=json.loads((root/name/f'routing_step_{step:08d}.json').read_text())
            router.append(np.asarray(data['router_entropy']).mean(0)/np.log(2))
        arrays=[metrics[name]['assignment_entropy'].mean(1).T,metrics[name]['domain_js'].T,np.array(router).T]
        for col,(data,title,low,high) in enumerate(zip(arrays,['Assignment entropy (bits)','Dataset routing JSD (bits)','Mean token softmax entropy (bits)'],[2,0,0],[4,max_js,4])):
            im=axes[row,col].imshow(data,origin='lower',aspect='auto',extent=[-50,1050,-.5,7.5],vmin=low,vmax=high,cmap='viridis')
            axes[row,col].set(title=f'{label(name)} · {title}\nFinal {context(name,1000)}',xlabel='Optimizer step',ylabel='Layer',yticks=[0,3,7]);fig.colorbar(im,ax=axes[row,col],shrink=.8)
    fig.suptitle('Where in the model do routing differences emerge or disappear?\nFull validation every 100 steps. Assignment entropy describes marginal usage; softmax entropy describes individual-token router distributions.',fontsize=12)
    save(fig,'layer_metric_evolution','Layer-by-checkpoint maps show whether global averages hide particular layers. Color scales are fixed across models within each metric. Dataset JSD measures differences in assignments across domains, not functional specialization.')
    # 4. Dataset affinity centered on each expert's own cross-domain mean.
    fig,axes=plt.subplots(3,3,figsize=(15,9),layout='constrained')
    affinities={}
    for name in CORE:
        affinities[name]={}
        for step in [0,200,1000]:
            f=models[name]['validation_routing'][checkpoints.index(step)]
            affinities[name][step]=(f-f.mean(0,keepdims=True)).mean(1)
    bound=max(abs(a).max() for v in affinities.values() for a in v.values())
    for row,name in enumerate(CORE):
        for col,step in enumerate([0,200,1000]):
            im=axes[row,col].imshow(affinities[name][step],aspect='auto',cmap='RdBu_r',vmin=-bound,vmax=bound)
            axes[row,col].set(title=f'{label(name)}, step {step}\n{context(name,step)}',xticks=[0,4,8,12,15],xlabel='Expert ID',yticks=range(5),yticklabels=[DOMAIN_LABELS[d] for d in domains] if col==0 else [])
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.7,label='Selection frequency − same expert cross-domain mean')
    fig.suptitle('Domain preferences beyond overall expert popularity\nCenter each physical expert across domains, then average banks. Red = more selected for that dataset; blue = less.',fontsize=12)
    save(fig,'domain_affinity','Centered routing highlights specialization-like preferences without confusing an expert that is popular everywhere with a dataset preference. Different experts share index labels across banks; layer means remain descriptive.')
    # 5. Compare different routing states at approximately the same validation quality.
    targets=[5.8,5.3,4.9,4.7];matches=[]
    fig,axes=plt.subplots(3,4,figsize=(17,9),layout='constrained')
    for row,name in enumerate(CORE):
        available={s:ce(name,s) for s in checkpoints}
        for col,target in enumerate(targets):
            step=nearest_checkpoint(available,target);f=models[name]['validation_routing'][checkpoints.index(step)].mean((0,1))
            fills=['#2274a5']*16
            if name=='mixed':fills[12:]=['#da821d']*4
            axes[row,col].bar(range(16),f,color=fills,width=.85);axes[row,col].axhline(.25,color='grey',ls='--',lw=.7)
            axes[row,col].set(title=f'Target cross-entropy {target:.2f} → actual {ce(name,step):.3f}\nStep {step} · '+(f'{ms(name,step):.1f} ms' if ms(name,step) is not None else 'latency unmeasured'),xticks=[0,4,8,12,15],xlabel='Expert ID',ylim=(0,.5))
            if col==0:axes[row,col].set_ylabel(label(name)+'\nMean selection frequency')
            matches.append(dict(variant=name,target_loss=target,step=step,actual_loss=ce(name,step),absolute_match_error=abs(ce(name,step)-target)))
    fig.suptitle('Does the routing difference remain at similar validation quality?\nNearest actual checkpoint, no interpolation. Training tokens/compute differ here; this complements same-step comparisons.',fontsize=12)
    save(fig,'quality_matched_distributions','Quality-matched snapshots select the nearest recorded global cross-entropy for each model and display the actual score, step and match error in the CSV. Different data exposures prevent a causal interpretation.')
    # 6. Quality and routing metrics together, with common-time confounding explicit.
    fig,axes=plt.subplots(1,3,figsize=(17,5.3),layout='constrained')
    for name in NAMES:
        for ax,key,title in zip(axes,['mean_entropy','mean_js','max_broad'],['Mean assignment entropy (bits)','Routing differences across datasets (JSD bits)','Largest minimum-domain selection']):
            x=metrics[name][key][1:];y=[ce(name,s) for s in checkpoints[1:]]
            ax.plot(x,y,color=color(name),alpha=.5,lw=.9,marker='.',label=legend(name))
            ax.scatter(x[-1],y[-1],color=color(name),s=45)
            ax.annotate(label(name),(x[-1],y[-1]),xytext=(5,5 if name in ['wide','uniform_capacity'] else -12),textcoords='offset points',fontsize=7)
            ax.set(xlabel=title,ylabel='Full validation cross-entropy ↓');ax.grid(alpha=.15)
    axes[0].legend(fontsize=7)
    fig.suptitle('Routing versus validation: joint trajectories, not causal effects\nDots follow checkpoints 100→1000; larger final dots. Shared model has broad usage = 1 by construction. Training step confounds these paths.',fontsize=12)
    save(fig,'routing_vs_quality','All five models show actual checkpoint trajectories. Observations within a run are correlated; do not fit significance tests treating checkpoints as independent seeds. No regression or causal claim is supplied.')
    # 7. Same-step paired metric/quality differences reduce the common training trend.
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for name in ['normal','mixed','shared_large','wide']:
        for ax,key,title in zip(axes,['mean_entropy','mean_js'],['Assignment entropy difference vs uniform (bits)','Domain routing-JSD difference vs uniform (bits)']):
            x=metrics[name][key][1:]-metrics['uniform_capacity'][key][1:]
            y=np.array([ce(name,s)-ce('uniform_capacity',s) for s in checkpoints[1:]])
            ax.plot(x,y,color=color(name),marker='.',alpha=.55,label=legend(name));ax.scatter(x[-1],y[-1],color=color(name),s=45)
            ax.set(xlabel=title,ylabel='cross-entropy difference vs same-step uniform control ↓')
            ax.axhline(0,color='grey',lw=.6);ax.axvline(0,color='grey',lw=.6)
    axes[0].legend(fontsize=7)
    fig.suptitle('Matched-step contrasts against the 101.2M uniform control\nMixed/shared have matched stored parameters; normal and wide do not. Paths remain descriptive; one training seed.',fontsize=12)
    save(fig,'paired_quality_differences','Paired checkpoint differences show whether changes in concentration or dataset separation align with a quality advantage beyond the shared training trend. Shared weighting/compute and unmatched normal/wide capacities still confound architecture attribution.')
    # 8. Do distribution changes settle before loss settles?
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for name in NAMES:
        axes[0].plot(checkpoints[1:],metrics[name]['drift'],color=color(name),marker='.',label=legend(name))
        improvement=[ce(name,a)-ce(name,b) for a,b in zip(checkpoints[:-1],checkpoints[1:])]
        axes[1].plot(checkpoints[1:],improvement,color=color(name),marker='.')
    axes[0].set(title='Assignment distribution drift since previous snapshot',xlabel='Optimizer step',ylabel='Mean adjacent-checkpoint JSD (bits)');axes[0].legend(fontsize=7)
    axes[1].set(title='Validation improvement over the same interval',xlabel='Optimizer step',ylabel='Previous cross-entropy − current cross-entropy ↑')
    fig.suptitle('Routing stabilization and continued learning can be different processes\nFixed validation data; 100-update intervals. Marginal-distribution drift does not reveal individual-token switching.',fontsize=12)
    save(fig,'routing_drift','Adjacent-checkpoint JSD tests whether aggregate usage settles while quality continues improving. It cannot establish whether the same tokens stayed with the same experts.')
    # 9. Marginal softmax probability versus top-k assignment share from training sums.
    fig,axes=plt.subplots(3,2,figsize=(12,11),layout='constrained')
    marginal_rows=[]
    for row,name in enumerate(CORE):
        for col,end in enumerate([200,1000]):
            history=models[name]['history'][end-100:end]
            token=np.array([r['valid_tokens'] for r in history]).sum(0)
            count=np.array([r['selection_count'] for r in history]).sum(0)
            probability=np.array([r['router_probability_sum'] for r in history]).sum(0)
            p=probability/token[:,None,None];q=count/token[:,None,None]/4
            small=np.ones(p.shape,dtype=bool);small[:,:,12:]=False
            ax=axes[row,col]
            if name=='mixed':
                ax.scatter(p[small],q[small],s=8,alpha=.35,color='#2274a5',label='Small')
                ax.scatter(p[~small],q[~small],s=12,alpha=.55,color='#da821d',marker='^',label='Large')
            else:ax.scatter(p.ravel(),q.ravel(),s=8,alpha=.35,color=color(name))
            maximum=max(p.max(),q.max())*1.05;ax.plot([0,maximum],[0,maximum],ls=':',color='grey',lw=.8)
            ax.set(title=f'{label(name)} · updates {end-99}–{end}\n{context(name,end)}',xlabel='Mean full-softmax probability',ylabel='Top-k assignment share (selection frequency / 4)',xlim=(0,maximum),ylim=(0,maximum))
            if name=='mixed':ax.legend(fontsize=8)
            for d,domain in enumerate(domains):
                for layer in range(8):
                    for expert in range(16):marginal_rows.append([name,end,domain,layer,expert,p[d,layer,expert],q[d,layer,expert]])
    fig.suptitle('Router probability mass and actual expert assignments need not coincide\nEach point is an expert/layer/domain aggregate over 100 training updates. The diagonal means equal marginal mass, not calibration.',fontsize=12)
    save(fig,'probability_vs_assignments','A full-softmax router can assign probability to experts it rarely selects. This scatter uses recorded training probability sums and selection counts, not reconstructed token-level choices.')
    # 10. Selection and observed output strength on identical tiny probes.
    fig,axes=plt.subplots(3,2,figsize=(12,11),layout='constrained')
    for row,name in enumerate(CORE):
        for col,step in enumerate([200,1000]):
            t=checkpoints.index(step);stats=models[name]['stats'];f=stats['frequency'][t];r=stats['raw_weighted'][t]
            observed=stats['counts'][t]>0;large=np.zeros(f.shape,dtype=bool);large[:,:,12:]=name=='mixed'
            ax=axes[row,col]
            ax.scatter(f[observed&~large],r[observed&~large],s=8,alpha=.4,color='#2274a5',label='Normal/small expert')
            if large.any():ax.scatter(f[observed&large],r[observed&large],s=12,alpha=.6,color='#da821d',marker='^',label='Large expert')
            ax.set(title=f'{label(name)}, step {step}\n{context(name,step)}',xlabel='Fixed-probe selection frequency',ylabel='Conditional gated output RMS',yscale='log',xlim=(0,1.02))
            if name=='mixed':ax.legend(fontsize=8)
    fig.suptitle('Are large experts more frequently used, or stronger when used?\nPoints are real expert/layer/domain cells, selected at least once in two fixed probe documents. Conditional magnitude is not causal usefulness.',fontsize=12)
    save(fig,'selection_vs_output','Selection and conditional output strength are distinct axes. Zero-observation cells are omitted from the logarithmic conditional-RMS plot, not treated as zero conditional effect. Probe coverage is small and cells are correlated.')
    fig,axes=plt.subplots(1,3,figsize=(17,5.3),layout='constrained')
    for name in ['normal','mixed','uniform_capacity','wide']:
        for ax,key,title in zip(axes,['mean_entropy','mean_router_entropy','mean_topk_mass'],
            ['Aggregate assignment entropy (bits)','Mean per-token softmax entropy (bits)','Mean top-4 softmax probability mass']):
            ax.plot(checkpoints,metrics[name][key],color=color(name),marker='.',label=legend(name))
            ax.set(xlabel='Optimizer step',ylabel=title,title=title)
    axes[0].legend(fontsize=7)
    fig.suptitle('More confident token choices can coexist with more even expert usage\nFour fully routed variants, same full validation cache. Entropy of marginal counts differs from average token softmax entropy.',fontsize=12)
    save(fig,'confidence_vs_balance','The router sharpens its per-token probabilities (falling softmax entropy, rising top-4 mass) while marginal assignment usage becomes more even. Shared is excluded because it has three learned routing slots and a forced branch. These associations do not establish that confidence or balance causes better validation.')
    # Structured evidence for readers and the interactive fragment builder.
    summary={}
    for name in NAMES:
        m=metrics[name]
        summary[name]=dict(final_loss=ce(name,1000),final_prefill_4x128_ms=ms(name),
            assignment_entropy_200=float(m['mean_entropy'][2]),assignment_entropy_1000=float(m['mean_entropy'][-1]),
            token_softmax_entropy_200=float(m['mean_router_entropy'][2]),token_softmax_entropy_1000=float(m['mean_router_entropy'][-1]),
            topk_mass_200=float(m['mean_topk_mass'][2]),topk_mass_1000=float(m['mean_topk_mass'][-1]),
            domain_js_200=float(m['mean_js'][2]),domain_js_1000=float(m['mean_js'][-1]),
            drift_0_to_100=float(m['drift'][0]),drift_900_to_1000=float(m['drift'][-1]))
    (out/'summary.json').write_text(json.dumps(dict(models=summary,quality_matches=matches),indent=2))
    with (out/'checkpoint_metrics.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['variant','step','validation_loss','assignment_entropy_bits','domain_routing_js_bits','max_min_domain_selection','prefill_4x128_ms'])
        for name in NAMES:
            for i,step in enumerate(checkpoints):writer.writerow([name,step,ce(name,step),metrics[name]['mean_entropy'][i],metrics[name]['mean_js'][i],metrics[name]['max_broad'][i],ms(name,step) if ms(name,step) is not None else ''])
    with (out/'probability_vs_assignments.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['variant','window_end_step','domain','layer','expert','mean_softmax_probability','assignment_share']);writer.writerows(marginal_rows)
    panels=''.join(f'<section><h2>{name.replace("_"," ").title()}</h2><p>{caption}</p><a href="{name}.svg">SVG</a><a href="{name}.png"><img loading="lazy" src="{name}.png" alt="{name}"></a></section>' for name,caption in figures)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Routing discovery gallery</title><style>body{font:16px system-ui;max-width:1700px;margin:32px auto;padding:0 22px;background:#fafbfc;color:#182938}section{background:white;border:1px solid #ddd;border-radius:8px;padding:18px;margin:25px 0}img{width:100%;height:auto}a{color:#176897}</style><h1>Routing distributions, training and validation</h1><p>Saved data only: no new training or inference jobs. Five variants, one seed, checkpoints 0–1000. Full-validation routing every 100 updates; training aggregates every update; small fixed output probes every 100. Expert IDs do not imply matched learned functions across models. Unmeasured latency is left missing.</p><p><a href="README.md">Interpretation and visualization ideas</a> · <a href="summary.json">Numeric summary</a> · <a href="checkpoint_metrics.csv">Checkpoint metrics CSV</a></p>'+panels)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory')
    print(json.dumps(render(parser.parse_args().directory),indent=2))
