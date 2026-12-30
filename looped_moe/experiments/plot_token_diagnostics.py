"""CPU-only report for paired token-difficulty and output-intervention probes."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


DOMAINS=['knowledge','programming','mathematics','stories','education']
LABELS=['Knowledge','Programming','Mathematics','TinyStories','Education']
COLORS={'normal':'#929c95','uniform_capacity':'#6f9dff','mixed':'#e58a5e','shared_large':'#62be86'}


def render(directory):
    root=Path(directory);summary=json.loads((root/'summary.json').read_text());protocol=json.loads((root/'protocol.json').read_text())
    if not summary['complete']:raise ValueError('Cannot render incomplete paired diagnostics')
    output=root/'plots';output.mkdir(exist_ok=True)
    plt.rcParams.update({'figure.facecolor':'#0c0e0d','axes.facecolor':'#0c0e0d','savefig.facecolor':'#0c0e0d',
        'text.color':'#c6cbc7','axes.labelcolor':'#c6cbc7','xtick.color':'#c6cbc7','ytick.color':'#c6cbc7',
        'axes.edgecolor':'#49544c','font.family':'DejaVu Sans Mono','font.size':9,'axes.titlesize':10,
        'axes.spines.top':False,'axes.spines.right':False,'grid.color':'#2a2f2c','svg.fonttype':'none'})
    figures=[]
    def save(fig,name,caption):
        fig.savefig(output/(name+'.svg'),bbox_inches='tight');fig.savefig(output/(name+'.png'),dpi=170,bbox_inches='tight');plt.close(fig)
        figures.append((name,caption))
    def values(seed,name,domain,metric):return [x[metric] for x in summary['models'][f'{seed}/{name}']['domains'][domain]['difficulty_bins']]
    fig,axs=plt.subplots(2,3,figsize=(12,6.5),layout='constrained')
    for d,ax,title in zip(DOMAINS,axs.flat,LABELS):
        for name in ['uniform_capacity','mixed']:
            ys=np.array([values(s,name,d,'group_selected_slot_share') for s in [42,43,44]])*100
            for y in ys:ax.plot(range(1,6),y,color=COLORS[name],alpha=.3,lw=1)
            ax.plot(range(1,6),ys.mean(0),marker='o',color=COLORS[name],label='Four large experts' if name=='mixed' else 'Uniform: paired four IDs')
        ax.axhline(25,color='#929c95',ls=':');ax.set(title=title,xlabel='Reference-loss quintile (easy → hard)',ylabel='Share of selected slots (%)',xticks=range(1,6));ax.grid(alpha=.4)
    axs.flat[5].axis('off');axs.flat[4].legend(frameon=False,fontsize=8)
    save(fig,'difficulty_routing','Within each dataset, fixed seed-42 uniform checkpoint loss defines five equally sized token bins. Thin lines: training seeds; thick: mean. Uniform uses the same four ID positions as its paired mixed model, not larger experts. This measures reference-model next-token surprisal, not semantic reasoning difficulty.')

    fig,axs=plt.subplots(2,3,figsize=(12,6.5),layout='constrained')
    for d,ax,title in zip(DOMAINS,axs.flat,LABELS):
        for metric,color,label in [('group_selected_slot_share','#6f9dff','Selected-slot share'),('group_gated_energy_share','#e58a5e','Gated-output energy share')]:
            ys=np.array([values(s,'mixed',d,metric) for s in [42,43,44]])*100
            for y in ys:ax.plot(range(1,6),y,color=color,alpha=.25,lw=1)
            ax.plot(range(1,6),ys.mean(0),marker='o',color=color,label=label)
        ax.axhline(25,color='#929c95',ls=':');ax.axhline(40,color='#929c95',ls='--')
        ax.set(title=title,xlabel='Reference-loss quintile (easy → hard)',ylabel='Large-expert share (%)',xticks=range(1,6));ax.grid(alpha=.4)
    axs.flat[5].axis('off');axs.flat[4].legend(frameon=False,fontsize=8)
    save(fig,'difficulty_contribution','Mixed models only. Four large experts are 25% of experts and about 40% of expert parameters (reference lines). Energy is summed squared gated output before residual addition; it excludes cross-expert terms and does not establish usefulness.')

    information={}
    def entropy(p):return -(p*np.log2(np.maximum(p,1e-30))).sum(-1)
    for key in summary['models']:
        counts=[]
        for d in DOMAINS:
            ids=np.load(root/'baseline'/key.replace('/','_')/(d+'.npz'))['selected_ids']
            counts.append([np.bincount(ids[:,:,layer,:].ravel(),minlength=16) for layer in range(8)])
        counts=np.array(counts);p=counts/counts.sum(-1,keepdims=True)
        information[key]=dict(entropy_by_dataset=entropy(p).mean(1).tolist(),mi_by_layer=(entropy(p.mean(0))-entropy(p).mean(0)).tolist())
    (root/'routing_information.json').write_text(json.dumps(information,indent=2)+'\n')
    fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for name in ['normal','uniform_capacity','mixed']:
        mi=np.array([information[f'{s}/{name}']['mi_by_layer'] for s in [42,43,44]])
        h=np.array([information[f'{s}/{name}']['entropy_by_dataset'] for s in [42,43,44]])
        for row in mi:axs[0].plot(range(8),row,color=COLORS[name],alpha=.25)
        axs[0].plot(range(8),mi.mean(0),marker='o',color=COLORS[name],label=name)
        axs[1].plot(range(5),h.mean(0),marker='o',color=COLORS[name],label=name)
    axs[0].set(xlabel='Physical layer',ylabel='Dataset–expert association (bits)',xticks=range(8));axs[1].set(ylabel='Selected-slot assignment entropy (bits)',xticks=range(5),xticklabels=LABELS)
    axs[1].tick_params(axis='x',rotation=25)
    for ax in axs:ax.grid(alpha=.4);ax.legend(frameon=False,fontsize=8)
    save(fig,'per_layer_routing','Same 32-document probes as the token analysis, not the larger full-validation cache. Mutual information uses equally weighted datasets and one selected expert slot, computed per physical layer. Assignment entropy differs from per-token softmax entropy. No semantic specialization claim.')

    # Average one-layer interventions within a seed; layers are not independent seeds.
    def delta(seed,condition,domain,subset):
        records=[r for r in summary['interventions'] if r['model']==f'{seed}/mixed' and (r['condition'].startswith('small_zero') if condition=='small_zero' else r['condition']==condition)]
        return np.mean([r['domains'][domain][subset]['delta_loss'] for r in records])
    fig,axs=plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
    for ax,subset,title in zip(axs,['easiest','all_tokens','hardest'],['Easiest quintile','All tokens','Hardest quintile']):
        for offset,condition,color,label in [(-.2,'large_zero','#e58a5e','Remove four large'),(0,'small_zero','#6f9dff','Remove four small'),(.2,'large_half','#62be86','Half-scale large')]:
            ys=np.array([[delta(s,condition,d,subset) for d in DOMAINS] for s in [42,43,44]])
            for row,marker in zip(ys,['o','s','^']):ax.scatter(np.arange(5)+offset,row,marker=marker,color=color,s=18,alpha=.7)
            ax.plot(np.arange(5)+offset,ys.mean(0),color=color,lw=1.5,label=label)
        ax.axhline(0,color='#929c95',ls=':');ax.set(title=title,ylabel='Mean one-layer intervention Δloss',xticks=range(5),xticklabels=LABELS);ax.tick_params(axis='x',rotation=35);ax.grid(alpha=.3)
    axs[-1].legend(frameon=False,fontsize=7)
    save(fig,'paired_ablation_effects','Positive delta means prediction worsens. Each point is one training seed after averaging separate one-layer interventions; this is not all-layer removal. Four-small controls average three disjoint groups, matching expert count but not parameters, energy or FLOPs. Downstream routes may change. Half-scaling is post-hoc, not a retrained gate.')

    fig,axs=plt.subplots(3,3,figsize=(12,8),layout='constrained');all_values=[]
    for i,s in enumerate([42,43,44]):
        for j,condition in enumerate(['large_zero','small_zero','large_half']):
            matrix=np.array([[np.mean([r['domains'][d]['all_tokens']['delta_loss'] for r in summary['interventions'] if r['model']==f'{s}/mixed' and r['layer']==layer and (r['condition'].startswith('small_zero') if condition=='small_zero' else r['condition']==condition)]) for layer in range(8)] for d in DOMAINS])
            all_values.append((axs[i,j],matrix,s,condition))
    limit=max(abs(m).max() for _,m,_,_ in all_values)
    for ax,m,s,condition in all_values:
        im=ax.imshow(m,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto');ax.set(title=f'Seed {s} · {condition}',xlabel='Intervened layer',xticks=range(8),yticks=range(5),yticklabels=LABELS)
    fig.colorbar(im,ax=axs,label='Paired change in cross-entropy (nats/token)',shrink=.6)
    save(fig,'layer_ablation_atlas','Each cell changes only the indicated physical layer. Native baseline is paired on identical text and checkpoint. Red increases loss; blue lowers loss. Small controls average three disjoint four-expert groups. No model weight or optimizer updates.')

    with (root/'token_difficulty.csv').open('w') as f:
        fields=['model','domain','bin','tokens','reference_mean_loss','model_mean_loss','group_selected_slot_share','group_gate_mass_share','group_gated_energy_share']
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader()
        for key,model in summary['models'].items():
            for d,record in model['domains'].items():
                for b in record['difficulty_bins']:w.writerow({k:v for k,v in dict(model=key,domain=d,**b).items() if k in fields})
    with (root/'paired_ablation.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['model','layer','condition','domain','token_subset','delta_loss','document_bootstrap_low','document_bootstrap_high','tokens'])
        for r in summary['interventions']:
            for d,sets in r['domains'].items():
                for name,value in sets.items():w.writerow([r['model'],r['layer'],r['condition'],d,name,value['delta_loss'],*value['document_bootstrap_95'],value['tokens']])
    sections=''.join(f'<section><h2>{name.replace("_"," ")}</h2><a href="{name}.svg"><img src="{name}.png" alt="{name}"></a><p>{caption}</p></section>' for name,caption in figures)
    (output/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Token difficulty and expert contributions</title><style>body{background:#0c0e0d;color:#c6cbc7;font:16px/1.6 monospace;max-width:1200px;margin:2rem auto;padding:1rem}img{width:100%;height:auto}section{margin:3rem 0}a{color:#62be86}</style><h1>Token difficulty and expert contributions</h1><p>Three seeds, saved step-1000 checkpoints, fixed held-out text. Inference-only paired diagnostics.</p>'+sections+'</html>')
    return dict(complete=True,figures=len(figures),output=str(output))
