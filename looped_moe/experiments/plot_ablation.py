"""Plot only completed matched-document interventions; preserve missing measurements."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(directory):
    root=Path(directory);summary=json.loads((root/'summary.json').read_text())
    manifest=json.loads((root/'manifest.json').read_text());domains=manifest['domains']
    schedules=[c['name'] for c in manifest['conditions'] if 'ablation' not in c and c['name'] in summary]
    fig,axes=plt.subplots(1,len(domains),figsize=(18,4),layout='constrained',squeeze=False)
    for domain,ax in zip(domains,axes.flat):
        points=[summary[name][domain]['delta_loss'] for name in schedules]
        ci=np.array([summary[name][domain]['paired_document_bootstrap_delta_loss_95'] for name in schedules])
        ax.errorbar(range(len(schedules)),points,yerr=np.maximum(0,np.array([points-ci[:,0],ci[:,1]-points])),fmt='o',capsize=3)
        ax.axhline(0,color='gray',lw=.8);ax.set(title=domain,xticks=range(len(schedules)),xticklabels=schedules,ylabel='Delta loss (nats/token)')
        ax.tick_params(axis='x',rotation=65);ax.grid(alpha=.2)
    fig.suptitle('Schedule interventions: paired document bootstrap, pointwise 95% intervals')
    fig.savefig(root/'schedule_effects.png',dpi=160);plt.close(fig)
    targeted=[c['name'] for c in manifest['conditions'] if 'ablation' in c and c['name'] in summary]
    if targeted:
        data=np.array([[summary[name][domain]['delta_loss'] for domain in domains] for name in targeted])
        fig,ax=plt.subplots(figsize=(9,max(4,len(targeted)*.28)),layout='constrained')
        scale=max(float(abs(data).max()),1e-9)
        im=ax.imshow(data,aspect='auto',cmap='coolwarm',vmin=-scale,vmax=scale)
        ax.set(xticks=range(len(domains)),xticklabels=domains,yticks=range(len(targeted)),yticklabels=targeted,
               title='Targeted expert removals: delta loss; positive means worse')
        fig.colorbar(im,ax=ax,label='Nats / token');fig.savefig(root/'expert_ablation.png',dpi=160);plt.close(fig)
    timing=json.loads((root/'timing.json').read_text())
    if timing['median_seconds']:
        fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
        for name in schedules:
            if name not in timing['median_seconds']:continue
            record=json.loads((root/f'{name}.json').read_text())['documents']
            loss=sum(r['nll_sum'] for r in record)/sum(r['tokens'] for r in record)
            latency=timing['median_seconds'][name]*1000
            ax.scatter(latency,loss);ax.annotate(name,(latency,loss),xytext=(5,5),textcoords='offset points',fontsize=8)
        ax.set(xlabel='Median batch latency (ms; telemetry disabled)',ylabel='Confirmatory loss (nats/token)',
               title='Inference-time interventions: quality versus measured latency')
        ax.grid(alpha=.2);fig.savefig(root/'quality_latency.png',dpi=160);plt.close(fig)
    routing={}
    for name in schedules:
        a=np.load(root/f'{name}.npz');entropy=a['router_entropy'];mass=a['topk_mass'];selected=a['selections']
        loop_records=[]
        for loop in range(selected.shape[1]):
            if not np.isfinite(entropy[:,loop]).any():
                loop_records.append(dict(loop=loop,router_entropy=None,topk_mass=None,previous_executed_moe_overlap=None));continue
            previous=next((i for i in range(loop-1,-1,-1) if np.isfinite(entropy[:,i]).any()),None)
            overlap=None
            if previous is not None:
                overlap=float((selected[:,loop,...,None]==selected[:,previous,...,None,:]).any(-1).mean())
            loop_records.append(dict(loop=loop,router_entropy=float(np.mean(entropy[:,loop])),
                topk_mass=float(np.mean(mass[:,loop])),previous_executed_moe_overlap=overlap))
        routing[name]=loop_records
    (root/'routing_summary.json').write_text(json.dumps(routing,indent=2)+'\n')
    baseline=routing.get('baseline',[])
    if baseline:
        fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
        for ax,key,title in zip(axes,['router_entropy','topk_mass','previous_executed_moe_overlap'],
                               ['Full-router entropy','Top-k probability mass','Previous MoE invocation overlap']):
            points=[(r['loop']+1,r[key]) for r in baseline if r[key] is not None]
            ax.plot(*zip(*points),marker='o');ax.set(title=title,xlabel='Loop');ax.grid(alpha=.2)
        fig.savefig(root/'routing_dynamics.png',dpi=160);plt.close(fig)
    return dict(schedule_conditions=len(schedules),expert_conditions=len(targeted),routing=routing)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory');args=parser.parse_args()
    print(json.dumps(render(args.directory),indent=2))
