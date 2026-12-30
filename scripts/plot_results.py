"""Reproducible static figures and results-only website draft from saved data."""
import csv
import html
import json
from pathlib import Path
import shutil
import statistics
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from looped_moe.metrics import read_metrics
STUDY=ROOT/'results'
ORIGINAL=ROOT/'results/capacity/expert-capacity-1000-20261229'
OUT=STUDY
FIG=OUT/'figures'
FIG.mkdir(parents=True,exist_ok=True)
SEEDS=[42,43,44]
NAMES=['normal','uniform_capacity','mixed','shared_large']
LABEL={'normal':'Normal','uniform_capacity':'Uniform control','mixed':'Mixed sizes','shared_large':'Shared large'}
COLORS={'normal':'#929c95','uniform_capacity':'#6f9dff','mixed':'#e58a5e','shared_large':'#62be86'}
DOMAINS=['knowledge','programming','mathematics','stories','education']
DLABEL=['Knowledge','Programming','Mathematics','TinyStories','Education']
BG='#0c0e0d';FG='#c6cbc7';MUTED='#929c95'
plt.rcParams.update({'figure.facecolor':BG,'axes.facecolor':BG,'savefig.facecolor':BG,
 'text.color':FG,'axes.labelcolor':FG,'xtick.color':FG,'ytick.color':FG,'axes.edgecolor':'#49544c',
 'font.family':'DejaVu Sans Mono','font.size':10,'axes.titlesize':11,'axes.spines.top':False,
 'axes.spines.right':False,'grid.color':'#2a2f2c','svg.fonttype':'none'})
def load(p):return json.loads(p.read_text())
ROUTES=load(OUT/'routing.json')
CURVES=list(csv.DictReader((OUT/'validation_curves.csv').open()))
def config(seed,name):return {'model':ROUTES[f'{seed}/{name}']['model']}
def widths(seed,name):
    m=config(seed,name)['model'];return np.array(m.get('expert_hidden_dims') or [m['mlp_dim']//m['num_experts']]*m['num_experts'])
def large_ids(seed):
    w=widths(seed,'mixed');return np.where(w>w.min())[0]
def rows(seed,name):
    return [dict(optimizer_step=int(r['step']),tokens_seen=int(r['tokens_seen']),**{'validation/loss':float(r['validation_loss'])},
        **{f'validation/{d}/loss':float(r[d]) for d in DOMAINS}) for r in CURVES if int(r['seed'])==seed and r['variant']==name]
def final(seed,name):return next(r for r in rows(seed,name) if r['optimizer_step']==1000)
def routing(seed,name,step):return np.array(ROUTES[f'{seed}/{name}']['snapshots'][str(step)])
def save(fig,name):
    fig.savefig(FIG/f'{name}.svg',bbox_inches='tight');fig.savefig(FIG/f'{name}.png',dpi=180,bbox_inches='tight');plt.close(fig)
def legend(ax):ax.legend(frameon=False,labelcolor=FG,fontsize=9)

summary=load(OUT/'validation_summary.json');probes=load(OUT/'expanded_probes.json')
latency=load(OUT/'latency.json')
assert summary['complete']
assert len(probes['models'])==12 and latency['complete'] and len(latency['cases'])==120
for seed in SEEDS:
    assert config(seed,'mixed')['model']['num_experts']==16
    for name in NAMES:
        assert final(seed,name)['tokens_seen']==32762240
        for step in range(0,1001,100):
            a=routing(seed,name,step);assert a.shape==(5,8,16) and np.allclose(a.sum(-1),4,atol=1e-5)

fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
for seed in SEEDS:
    y=[final(seed,n)['validation/loss'] for n in NAMES]
    ax.plot(range(4),y,color=MUTED,alpha=.4,lw=1)
    for i,n in enumerate(NAMES):ax.scatter(i,y[i],color=COLORS[n],s=55,marker={42:'o',43:'s',44:'^'}[seed],zorder=3)
for i,n in enumerate(NAMES):
    mean=summary['aggregates'][n]['mean_validation_loss'];ax.hlines(mean,i-.18,i+.18,color=COLORS[n],lw=3)
    ax.annotate(f'{mean:.4f}',(i,mean),xytext=(-20,12),textcoords='offset points',ha='right',fontsize=9,color=COLORS[n])
ax.set_xticks(range(4),[LABEL[n] for n in NAMES]);ax.set_ylabel('Full-validation cross-entropy (nats/token) ↓')
ax.set_title('Step 1,000: every training seed, with mean bars');ax.grid(axis='y')
for seed,marker in [(42,'o'),(43,'s'),(44,'^')]:ax.scatter([],[],marker=marker,color=FG,label=f'Seed {seed}')
legend(ax);save(fig,'validation-by-seed')

fig,axs=plt.subplots(1,3,figsize=(11,3.7),sharey=True,layout='constrained')
for ax,seed in zip(axs,SEEDS):
    for n in NAMES:
        r=[r for r in rows(seed,n) if 'validation/loss' in r and 100<=r['optimizer_step']<=1000]
        # Recovery has an extra step-971 validation; retain its real position.
        ax.plot([x['optimizer_step'] for x in r],[x['validation/loss'] for x in r],color=COLORS[n],label=LABEL[n])
    ax.set_title(f'Seed {seed}');ax.set_xlabel('Optimizer step');ax.grid(alpha=.65)
axs[0].set_ylabel('Full-validation cross-entropy (nats/token) ↓');legend(axs[-1]);save(fig,'validation-over-time')

fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,n in zip(axs,['mixed','shared_large']):
    delta=np.array([[100*(final(s,n)[f'validation/{d}/loss']/final(s,'uniform_capacity')[f'validation/{d}/loss']-1) for d in DOMAINS] for s in SEEDS])
    im=ax.imshow(delta,cmap='RdBu_r',vmin=-2.5,vmax=2.5,aspect='auto')
    for i in range(3):
        for j in range(5):ax.text(j,i,f'{delta[i,j]:+.2f}%',ha='center',va='center',color='#fff' if abs(delta[i,j])>1.6 else '#15251c',fontsize=8)
    ax.set_xticks(range(5),DLABEL,rotation=40,ha='right');ax.set_yticks(range(3),[f'Seed {s}' for s in SEEDS]);ax.set_title(LABEL[n]+' vs uniform')
fig.colorbar(im,ax=axs,label='Relative cross-entropy change (%); negative is better',shrink=.8);save(fig,'dataset-validation-differences')

fig,axs=plt.subplots(1,2,figsize=(10,4.1),layout='constrained')
for ax,length,batch in zip(axs,[128,512],[4,8]):
    for n in NAMES:
        for seed in SEEDS:
            cases=[c for c in latency['cases'] if c['seed']==seed and c['variant']==n and c['sequence_length']==length]
            x=statistics.median(c['median_wall_ms'] for c in cases)
            ax.scatter(x,final(seed,n)['validation/loss'],color=COLORS[n],marker={42:'o',43:'s',44:'^'}[seed],s=55)
        ax.scatter([],[],color=COLORS[n],label=LABEL[n])
    ax.set_title(f'Native prefill: batch {batch} × {length}');ax.set_xlabel('Median wall latency (ms) ↓');ax.grid(alpha=.6)
axs[0].set_ylabel('Full-validation cross-entropy (nats/token) ↓');legend(axs[-1]);save(fig,'quality-versus-latency')

fig,axs=plt.subplots(3,3,figsize=(12,9),layout='constrained')
for i,seed in enumerate(SEEDS):
    for j,n in enumerate(['normal','uniform_capacity','mixed']):
        ax=axs[i,j];a=routing(seed,n,1000).mean(axis=1)*100
        im=ax.imshow(a,cmap='viridis',vmin=0,vmax=60,aspect='auto')
        if n=='mixed':
            for e in large_ids(seed):ax.add_patch(Rectangle((e-.5,-.5),1,5,fill=False,edgecolor='#e58a5e',lw=1.5))
        ax.set_xticks([0,4,8,12,15]);ax.set_yticks(range(5),DLABEL if j==0 else [])
        ax.set_title(f'{LABEL[n]} · seed {seed}');ax.set_xlabel('Expert ID within this model')
fig.colorbar(im,ax=axs,label='Tokens selecting each expert (%), mean across 8 layers',shrink=.55)
save(fig,'routing-heatmaps')

fig,axs=plt.subplots(2,3,figsize=(12,6.5),layout='constrained');steps=list(range(0,1001,100))
for di,ax in enumerate(axs.flat[:5]):
    for group,color in [('large',COLORS['mixed']),('small',COLORS['uniform_capacity'])]:
        traces=[]
        for seed in SEEDS:
            ids=large_ids(seed) if group=='large' else np.array([i for i in range(16) if i not in large_ids(seed)])
            vals=[routing(seed,'mixed',s)[di][:,ids].mean()*100 for s in steps];traces.append(vals)
            ax.plot(steps,vals,color=color,alpha=.25,lw=1)
        ax.plot(steps,np.mean(traces,axis=0),color=color,lw=2,label=group.title()+' experts')
    ax.axhline(25,color=MUTED,ls=':',lw=1);ax.set_title(DLABEL[di]);ax.set_xlabel('Optimizer step');ax.set_ylabel('Selection per expert (%)');ax.grid(alpha=.4)
axs.flat[5].axis('off');legend(axs.flat[4]);save(fig,'large-expert-routing-over-time')

fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for ax,kind in zip(axs,['traffic','energy']):
    for si,seed in enumerate(SEEDS):
        vals=[]
        for domain in probes['models'][f'{seed}/mixed']['domains']:
            count=np.array(domain['selection_count']);weight=count if kind=='traffic' else count*np.array(domain['gated_output_rms'])**2
            vals.append(100*weight[:,large_ids(seed)].sum()/weight.sum())
        ax.plot(range(5),vals,marker={42:'o',43:'s',44:'^'}[seed],color=['#6f9dff','#e58a5e','#62be86'][si],label=f'Seed {seed}')
    ax.axhline(25 if kind=='traffic' else 40,color=MUTED,ls=':',label='25% of experts' if kind=='traffic' else '40% of expert parameters')
    ax.set_xticks(range(5),DLABEL,rotation=30,ha='right');ax.set_ylabel('Large-expert share (%)');ax.grid(alpha=.4)
    ax.set_title('Share of selected expert slots' if kind=='traffic' else 'Share of summed gated-output energy')
legend(axs[0]);legend(axs[1]);save(fig,'routing-versus-contribution')

# Machine-readable summary with benchmark aggregation made explicit.
table=[]
for n in NAMES:
    aggregate=summary['aggregates'][n]
    table.append(dict(variant=n,parameters=next(r['parameters']['total'] for r in summary['per_seed'] if r['variant']==n),
        mean_loss=aggregate['mean_validation_loss'],sample_sd_loss=aggregate['sample_sd_validation_loss'],
        latency_4x128_ms=statistics.median(c['median_wall_ms'] for c in latency['cases'] if c['variant']==n and c['sequence_length']==128),
        latency_8x512_ms=statistics.median(c['median_wall_ms'] for c in latency['cases'] if c['variant']==n and c['sequence_length']==512)))
with (OUT/'results.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
# Original validation_summary.json is retained as the published source.
manifest=dict(source_group=STUDY.name,source_commit='e974807cf989ec45c8b8e6d2300c4f2351b9ead4',
    seeds=SEEDS,step=1000,table=table,figures=sorted(p.name for p in FIG.glob('*.svg')),
    latency_aggregation='Median of 15 seed/domain case medians per architecture and workload; same GPU session, 12 timed rounds per case',
    note='No new training or inference launched. Figures use saved measurements. Output energy excludes cross-expert vector terms and is not causal importance.')
manifest['metric']='cross_entropy_nats_per_token'
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


print("Regenerated seven result figures from compact saved measurements; no training or inference.")
