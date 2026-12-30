"""Plot residual trajectories and paired, fixed-checkpoint attention-scale effects."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(directory):
    root=Path(directory);manifest=json.loads((root/'manifest.json').read_text())
    progress=json.loads((root/'progress.json').read_text());completed=set(progress['completed_conditions'])
    conditions=[c for c in manifest['conditions'] if c['name'] in completed]
    model_labels={'am_am':'AM AM','am_a_a_am':'AM A A AM','aam_aam':'AAM AAM'}
    scope_labels={'gap':'Intervening attention (gap)','moe_passes':'Attention on MoE passes (control)'}
    native=[c for c in conditions if c['name'].endswith('_native')]
    if not native:raise ValueError('No complete native conditions')
    fig,axes=plt.subplots(len(native),3,figsize=(15,3.5*len(native)),squeeze=False,layout='constrained')
    for row,c in enumerate(native):
        record=json.loads((root/f'{c["name"]}.json').read_text());a=np.load(root/f'{c["name"]}.npz');trace=record['trace']
        for ax,key,title in zip(axes[row],['residual_rms_after','update_residual_ratio','state_cosine'],
                               ['Residual RMS after branch','Update RMS / pre-residual RMS','Pre/post state cosine']):
            values=a[key].mean(axis=(0,2));ax.plot(values,lw=1)
            for branch,color in [('A','#2678b6'),('M','#dc7620')]:
                ids=[i for i,e in enumerate(trace) if e['branch']==branch]
                ax.scatter(ids,values[ids],s=10,color=color,label=branch)
            starts=[i for i,e in enumerate(trace) if e['layer']==0 and e['branch']=='A']
            ax.set(xticks=starts,xticklabels=[f'Pass {i+1}' for i in range(len(starts))],title=f'{model_labels.get(c["model"],c["model"])}: {title}')
            ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(root/'residual_profiles.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for c in native:
        record=json.loads((root/f'{c["name"]}.json').read_text());a=np.load(root/f'{c["name"]}.npz')
        ids=[i for i,e in enumerate(record['trace']) if e['branch']=='A']
        values=a['attention_entropy_normalized'][:,ids,1:].mean(axis=(0,2))
        axes[0].plot(range(len(ids)),values,label=model_labels.get(c['model'],c['model']))
        axes[1].plot(range(1,a['boundary_logit_lens_loss'].shape[1]+1),a['boundary_logit_lens_loss'].mean(axis=(0,2)),marker='o',label=model_labels.get(c['model'],c['model']))
    axes[0].set(title='Causal attention entropy / log(available keys)',xlabel='Executed attention update index',ylabel='Mean normalized entropy (position 0 excluded)')
    axes[1].set(title='Shared final-head logit lens: diagnostic only',xlabel='Completed attention passes',ylabel='Nats / token')
    for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.savefig(root/'attention_and_logit_lens.png',dpi=160);plt.close(fig)
    name='am_a_a_am_native'
    if name not in completed:return {'complete':progress['complete']}
    base=json.loads((root/f'{name}.json').read_text())['documents']
    keys=[(r['domain'],r['document_sha256']) for r in base];domains=sorted({r['domain'] for r in base})
    rng=np.random.default_rng(1729)
    draws=np.concatenate([rng.choice([i for i,r in enumerate(base) if r['domain']==d],size=(2000,sum(r['domain']==d for r in base)),replace=True) for d in domains],axis=1)
    effects=[]
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    for scope,color in [('gap','#2678b6'),('moe_passes','#dc7620')]:
        group=[c for c in conditions if c['model']=='am_a_a_am' and (c['scope']==scope or c['name']==name)]
        group=sorted(group,key=lambda c:c['alpha'])
        points=[]
        for c in group:
            rows=json.loads((root/f'{c["name"]}.json').read_text())['documents']
            assert [(r['domain'],r['document_sha256']) for r in rows]==keys
            delta=np.array([(r['nll_sum']-b['nll_sum'])/r['tokens'] for r,b in zip(rows,base)])
            lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
            entry=dict(condition=c['name'],scope=scope,alpha=c['alpha'],delta_loss=float(delta.mean()),
                ci95=[float(lo),float(hi)],unique_experts=float(np.mean([r['unique_experts'] for r in rows])),
                gap_rms_ratio=float(np.mean([r['gap_rms_ratio'] for r in rows])))
            effects.append(entry);points.append(entry)
        for ax,key in zip(axes,['delta_loss','unique_experts','gap_rms_ratio']):
            ax.plot([p['alpha'] for p in points],[p[key] for p in points],marker='o',color=color,label=scope_labels[scope])
            if key=='delta_loss':
                for p in points:ax.vlines(p['alpha'],*p['ci95'],color=color,lw=2)
    for ax,title,ylabel in zip(axes,['Final loss versus native checkpoint','Unique experts over two calls','Residual RMS across intervening gap'],
                              ['Delta nats / token','Mean per token / physical layer','Gap-end RMS / gap-start RMS']):
        ax.set(title=title,xlabel='Attention update scale (alpha)',ylabel=ylabel);ax.legend();ax.grid(alpha=.2)
    axes[0].axhline(0,color='gray',ls='--');fig.savefig(root/'scaling_effects.png',dpi=160)
    visible=[e for e in effects if not(e['scope']=='moe_passes' and e['alpha']==0)]
    low=min(e['ci95'][0] for e in visible);high=max(e['ci95'][1] for e in visible);padding=max(.005,(high-low)*.12)
    axes[0].set_ylim(low-padding,high+padding)
    axes[0].set_title('Final loss versus native (zoom)')
    axes[0].text(.02,.97,'Control alpha=0 is above range; see full plot',transform=axes[0].transAxes,va='top',fontsize=8)
    fig.savefig(root/'scaling_effects_zoom.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    for scope,color,offset in [('gap','#2678b6',-.12),('moe_passes','#dc7620',.12)]:
        target=next((c for c in conditions if c['model']=='am_a_a_am' and c['scope']==scope and c['alpha']==.5),None)
        if target is None:continue
        values=json.loads((root/f'{target['name']}.json').read_text())['summary']
        for index,domain in enumerate(domains):
            r=values[domain];value=r['delta_loss'];lo,hi=r['paired_document_bootstrap_delta_loss_95']
            ax.errorbar(value,index+offset,xerr=[[max(0,value-lo)],[max(0,hi-value)]],fmt='o',color=color,capsize=3,label=scope_labels[scope] if index==0 else None)
    ax.axvline(0,color='gray',ls='--');ax.set(yticks=range(len(domains)),yticklabels=domains,
        xlabel='Delta loss versus native (nats/token; positive = worse)',title='Predeclared half-scale interventions: paired document 95% intervals')
    ax.legend();ax.grid(alpha=.15);fig.savefig(root/'primary_effects.png',dpi=160);plt.close(fig)
    result=dict(complete=progress['complete'],completed_conditions=len(completed),effects=effects,
        primary_gap_half_scale=next((e for e in effects if e['scope']=='gap' and e['alpha']==.5),None),
        caveat='Fixed-checkpoint interventions, exploratory pointwise document intervals; not a training-FLOP-matched architecture comparison')
    control_name='am_a_a_am_moe_passes_alpha0.5'
    gap_name='am_a_a_am_gap_alpha0.5'
    if control_name in completed and gap_name in completed:
        gap_rows=json.loads((root/f'{gap_name}.json').read_text())['documents']
        control_rows=json.loads((root/f'{control_name}.json').read_text())['documents']
        assert [(r['domain'],r['document_sha256']) for r in gap_rows]==keys
        assert [(r['domain'],r['document_sha256']) for r in control_rows]==keys
        delta=np.array([(g['nll_sum']-c['nll_sum'])/g['tokens'] for g,c in zip(gap_rows,control_rows)])
        result['secondary_gap_minus_matched_control_half_scale']=dict(delta_loss=float(delta.mean()),
            ci95=np.quantile(delta[draws].mean(1),[.025,.975]).tolist())
    # Descriptive intervention means, not independent replicates or a causal regression.
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained');diversity=[]
    base_unique=np.array([r['unique_experts'] for r in base])
    for scope,color,marker in [('gap','#2678b6','o'),('moe_passes','#dc7620','^')]:
        selected_effects=[e for e in effects if e['scope']==scope and e['alpha']!=1]
        for index,effect in enumerate(selected_effects):
            rows=json.loads((root/f'{effect['condition']}.json').read_text())['documents']
            delta=np.array([r['unique_experts'] for r in rows])-base_unique
            lo,hi=np.quantile(delta[draws].mean(1),[.025,.975]);value=float(delta.mean())
            ax.errorbar(value,effect['delta_loss'],xerr=[[max(0,value-lo)],[max(0,hi-value)]],
                yerr=[[max(0,effect['delta_loss']-effect['ci95'][0])],[max(0,effect['ci95'][1]-effect['delta_loss'])]],
                fmt=marker,color=color,capsize=3,label=scope_labels[scope] if index==0 else None)
            ax.annotate(f"alpha={effect['alpha']:g}",(value,effect['delta_loss']),xytext=(5,6),textcoords='offset points',fontsize=8)
            diversity.append(dict(condition=effect['condition'],scope=scope,delta_unique_experts=value,
                                   ci95_delta_unique=[float(lo),float(hi)],delta_loss=effect['delta_loss']))
    ax.scatter([0],[0],color='black',marker='*',s=90,label='Native alpha=1')
    ax.axhline(0,color='gray',ls='--',lw=.8);ax.axvline(0,color='gray',ls='--',lw=.8)
    ax.set(xlabel='Change in unique experts versus native',ylabel='Change in final loss (nats/token)',
           title='Routing diversity versus prediction: paired intervention effects')
    ax.legend(fontsize=8);ax.grid(alpha=.15);fig.savefig(root/'diversity_vs_loss.png',dpi=160)
    visible=[e for e in diversity if not(e['scope']=='moe_passes' and e['condition'].endswith('alpha0'))]
    xmin=min(e['ci95_delta_unique'][0] for e in visible);xmax=max(e['ci95_delta_unique'][1] for e in visible)
    ymin=min([0]+[e['ci95'][0] for e in effects if not(e['scope']=='moe_passes' and e['alpha']==0)])
    ymax=max(e['ci95'][1] for e in effects if not(e['scope']=='moe_passes' and e['alpha']==0))
    ax.set_xlim(xmin-.04,xmax+.05);ax.set_ylim(ymin-.006,ymax+.012)
    ax.set_title('Routing diversity versus prediction (zoom; control alpha=0 outside range)')
    fig.savefig(root/'diversity_vs_loss_zoom.png',dpi=160);plt.close(fig)
    result['diversity_effects']=diversity
    (root/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory');args=parser.parse_args();print(json.dumps(render(args.directory),indent=2))
