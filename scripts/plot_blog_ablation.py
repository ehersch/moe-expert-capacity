"""Readable blog figure from completed paired inference interventions; no models."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
FOLLOWUP=ROOT/'results/token_diagnostics'
OUT=FOLLOWUP/'plots'
data=json.loads((FOLLOWUP/'summary.json').read_text())
assert data['complete'] and len(data['interventions'])==120
plt.rcParams.update({'figure.facecolor':'#0c0e0d','axes.facecolor':'#0c0e0d','savefig.facecolor':'#0c0e0d',
    'text.color':'#c6cbc7','axes.labelcolor':'#c6cbc7','xtick.color':'#c6cbc7','ytick.color':'#c6cbc7',
    'axes.edgecolor':'#49544c','font.family':'DejaVu Sans Mono','font.size':11,
    'axes.spines.top':False,'axes.spines.right':False,'grid.color':'#2a2f2c','svg.fonttype':'none'})
domains=['knowledge','programming','mathematics','stories','education']
labels=['Knowledge','Programming','Mathematics','TinyStories','Education']
fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained')
for offset,condition,color,label in [(-.25,'large_zero','#e58a5e','Zero four large'),
    (0,'small_zero','#6f9dff','Zero four small'),(.25,'large_half','#62be86','Half-scale large')]:
    values=[]
    for seed in [42,43,44]:
        rows=[r for r in data['interventions'] if r['model']==f'{seed}/mixed' and
              (r['condition'].startswith('small_zero') if condition=='small_zero' else r['condition']==condition)]
        values.append([np.mean([r['domains'][d]['all_tokens']['delta_loss'] for r in rows]) for d in domains])
    values=np.array(values);positions=np.arange(5)+offset
    ax.bar(positions,values.mean(0),width=.22,color=color,alpha=.72,label=label,zorder=2)
    for row,marker in zip(values,['o','s','^']):
        ax.scatter(positions,row,marker=marker,color='#f0f3f0',s=25,zorder=3)
ax.axhline(0,color='#929c95',lw=1)
ax.set(xticks=range(5),xticklabels=labels,ylabel='Increase in held-out loss (nats/token)',
       title='Are the larger outputs useful?')
ax.tick_params(axis='x',rotation=18);ax.grid(axis='y',alpha=.5,zorder=0)
condition_legend=ax.legend(loc='upper left',frameon=False,fontsize=9)
ax.add_artist(condition_legend)
seed_handles=[]
for seed,marker in [(42,'o'),(43,'s'),(44,'^')]:
    seed_handles.append(ax.scatter([],[],color='#f0f3f0',marker=marker,s=25,label=f'Seed {seed}'))
ax.legend(handles=seed_handles,loc='upper right',frameon=False,fontsize=8)
for extension in ['png','svg']:
    fig.savefig(OUT/f'ablation_usefulness.{extension}',dpi=180,bbox_inches='tight')
plt.close(fig)
print('Built blog ablation figure from saved one-layer intervention losses.')
