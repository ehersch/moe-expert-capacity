"""Validate and render a downloaded matched schedule-training study; no GPU required."""
from looped_moe.metrics import read_metrics
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def render(directory):
    root=Path(directory);recipe=json.loads((root/'recipe.json').read_text())
    study=json.loads((root/'study_progress.json').read_text());identity=json.loads((root/'identity.json').read_text())
    comparison=root/'comparison';manifest=json.loads((comparison/'manifest.json').read_text());timing=json.loads((comparison/'timing.json').read_text())
    assert study['complete'] and manifest['all_training_complete'],'Study is not an equal-token completed comparison'
    names=[v['name'] for v in recipe['variants']]
    labels={'am_am':'AM AM','am_a_a_am':'AM A A AM','aam_aam':'AAM AAM',
            'am_m':'AM M','single_narrow':'Single narrow M','shared_deep':'Shared M twice',
            'independent_deep':'Independent M1 M2','wide':'Double-width M'}
    labels={name:labels.get(name,name) for name in names}
    shared_backbone=recipe.get('initialization_mode')=='shared_backbone'
    if shared_backbone:
        assert len({v['backbone_sha256'] for v in identity['variants'].values()})==1
    matching='Matched backbone initialization' if shared_backbone else 'Same initialization'
    colors=dict(zip(names,['#2268aa','#d97924','#38936a','#9367b0']))
    domains=list(json.loads((comparison/f'{names[0]}.json').read_text())['summary'])
    progress={};rows={};details={};analysis={};reference=None
    for name in names:
        p=json.loads((root/name/'progress.json').read_text());progress[name]=p
        assert p['complete'] and p['tokens_seen']==recipe['token_budget_per_variant']*recipe.get('training_epochs',1) and p['steps']==manifest['checkpoint_details'][name]['steps']
        expected=identity['variants'][name] if shared_backbone else identity
        assert p['initial_model_sha256']==expected['initial_model_sha256']
        assert hashlib.sha256((root/name/'data_order.jsonl').read_bytes()).hexdigest()==p['data_order_sha256']
        if reference is None:reference=p['data_order_sha256']
        assert p['data_order_sha256']==reference,'Different data order'
        rows[name]=read_metrics(root/name/'metrics.jsonl')
        details[name]=json.loads((comparison/f'{name}.json').read_text())
        assert len(details[name]['documents'])==len(manifest['documents'])
        assert [(r['domain'],r['document_sha256']) for r in details[name]['documents']]==[(r['domain'],r['document_sha256']) for r in manifest['documents']]
        a=np.load(comparison/f'{name}.npz')
        assert a['token_loss'].shape==(len(manifest['documents']),details[name]['documents'][0]['tokens'])
        np.testing.assert_allclose(a['token_loss'].sum(-1),[r['nll_sum'] for r in details[name]['documents']],rtol=1e-6)
        checkpoint=manifest['checkpoint_details'][name]
        assert checkpoint['complete'] and checkpoint['tokens_seen']==p['tokens_seen'] and checkpoint['initial_model_sha256']==p['initial_model_sha256']
        final=[r for r in rows[name] if 'validation/loss' in r][-1]
        analysis[name]=dict(schedule=next(v['execution_schedule'] for v in recipe['variants'] if v['name']==name),
            tokens=p['tokens_seen'],steps=p['steps'],final_validation_loss=final['validation/loss'],
            heldout_loss=sum(r['nll_sum'] for r in details[name]['documents'])/sum(r['tokens'] for r in details[name]['documents']),
            training_update_minutes=p['optimizer_seconds']/60,training_elapsed_minutes=p['elapsed_seconds']/60,
            median_latency_ms=timing['median_seconds'][name]*1000,per_domain=details[name]['summary'])
    assert timing['balanced_rounds']==12
    for domain in domains:
        assert all(len(timing['per_domain_samples_seconds'][domain][name])==12 for name in names)
    def save(fig,name):
        fig.savefig(root/f'{name}.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for name in names:
        train=[r for r in rows[name] if 'train/loss' in r];val=[r for r in rows[name] if 'validation/loss' in r]
        axes[0].plot([r['tokens_seen']/1e6 for r in train],[r['train/loss'] for r in train],label=labels[name],color=colors[name],lw=1)
        axes[1].plot([r['tokens_seen']/1e6 for r in val],[r['validation/loss'] for r in val],label=labels[name],color=colors[name],marker='o')
    axes[0].set(title='Training loss: raw logged minibatches',ylabel='Nats / token',xlabel='Million training tokens')
    axes[1].set(title='Whole-cache validation',ylabel='Cross-entropy (nats/token)',xlabel='Million training tokens')
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.suptitle(f'{matching}, same data order, {recipe["token_budget_per_variant"]*recipe.get('training_epochs',1)/1e6:g}M token presentations each')
    save(fig,'learning_curves')
    fig,ax=plt.subplots(figsize=(7.5,4.5),layout='constrained')
    for name in names:
        seconds={r['optimizer_step']:r['train/optimizer_seconds'] for r in rows[name] if 'train/optimizer_seconds' in r}
        seconds[0]=0.;seconds[progress[name]['steps']]=progress[name]['optimizer_seconds']
        val=[r for r in rows[name] if 'validation/loss' in r and r['optimizer_step'] in seconds]
        ax.plot([seconds[r['optimizer_step']]/60 for r in val],[r['validation/loss'] for r in val],
                label=labels[name],color=colors[name],marker='o')
    ax.set(title='Validation versus measured training-update time',xlabel='Cumulative training-update minutes',ylabel='Cross-entropy (nats/token)')
    ax.legend();ax.grid(alpha=.2);save(fig,'validation_vs_update_time')
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for domain,ax in zip(domains,axes.flat):
        for name in names:
            val=[r for r in rows[name] if f'validation/{domain}/loss' in r]
            ax.plot([r['tokens_seen']/1e6 for r in val],[r[f'validation/{domain}/loss'] for r in val],label=labels[name],color=colors[name],marker='.')
        ax.set(title=domain,xlabel='Million training tokens',ylabel='Cross-entropy (nats/token)');ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes.flat[-1].set_visible(False);save(fig,'domain_learning_curves')
    fig,axes=plt.subplots(1,len(domains),figsize=(18,4.5),layout='constrained')
    for domain,ax in zip(domains,axes):
        for index,name in enumerate(names):
            r=details[name]['summary'][domain];lo,hi=r['paired_document_bootstrap_delta_loss_95'];value=r['delta_loss']
            ax.errorbar(index,value,yerr=[[max(0,value-lo)],[max(0,hi-value)]],fmt='o',color=colors[name],capsize=4)
        ax.axhline(0,color='gray',lw=.8);ax.set(title=domain,xticks=range(len(names)),xticklabels=[labels[n] for n in names],ylabel=f'Delta loss versus {labels[names[0]]} (nats/token)')
        ax.tick_params(axis='x',rotation=50);ax.grid(alpha=.2)
    fig.suptitle('FP32 held-out comparison: 32 paired documents per domain; pointwise bootstrap 95% intervals')
    save(fig,'paired_domain_effects')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for name in names:
        a=analysis[name];axes[0].scatter(a['median_latency_ms'],a['heldout_loss'],color=colors[name],s=55)
        axes[0].annotate(labels[name],(a['median_latency_ms'],a['heldout_loss']),xytext=(6,5),textcoords='offset points')
    axes[0].set(title='Same-GPU inference comparison',xlabel='Median batch latency (ms)',ylabel='Held-out loss (nats/token)');axes[0].margins(x=.3,y=.2);axes[0].grid(alpha=.2)
    updates=[analysis[name]['training_update_minutes'] for name in names]
    overhead=[analysis[name]['training_elapsed_minutes']-analysis[name]['training_update_minutes'] for name in names]
    axes[1].bar([labels[n] for n in names],updates,label='Training updates',color=[colors[n] for n in names])
    axes[1].bar([labels[n] for n in names],overhead,bottom=updates,color='#bbbbbb',label='Initialization / diagnostics / checkpoints')
    axes[1].set(title='BF16 training process elapsed time',ylabel='Minutes');axes[1].legend(fontsize=8)
    save(fig,'quality_and_cost')
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    routing={}
    for name in names:
        r=json.loads((root/name/'routing.json').read_text());entropy=np.array(r['router_entropy'],dtype=float);mass=np.array(r['topk_mass'],dtype=float)
        overlap=np.array(r['previous_loop_expert_overlap'],dtype=float);physical=len(r['selection_probability'][0])//len(r['execution_schedule'])
        points=[]
        for loop,op in enumerate(r['execution_schedule']):
            if op=='A':continue
            e=float(np.mean(entropy[:,loop*physical:(loop+1)*physical]));m=float(np.mean(mass[:,loop*physical:(loop+1)*physical]))
            o=None
            if loop>0 and np.isfinite(overlap[:,loop-1]).any():o=float(np.nanmean(overlap[:,loop-1]))
            points.append(dict(pass_index=loop+1,entropy=e,topk_mass=m,previous_executed_moe_overlap=o))
        routing[name]=points
        for ax,key in zip(axes,['entropy','topk_mass','previous_executed_moe_overlap']):
            values=[p for p in points if p[key] is not None]
            if values:ax.plot([p['pass_index'] for p in values],[p[key] for p in values],marker='o',color=colors[name],label=labels[name])
    for ax,title in zip(axes,['Full-router entropy (nats)','Top-4 probability mass','Previous executed-MoE overlap']):
        ax.set(title=title,xlabel='Within-block update' if shared_backbone else 'Whole-core pass');ax.legend(fontsize=8);ax.grid(alpha=.2);ax.set_xticks(range(1,1+max(len(v['execution_schedule']) for v in recipe['variants'])))
    fig.suptitle('Final whole-cache validation routing: skipped MoE passes have no observations')
    save(fig,'routing_dynamics')
    with (root/'comparison_effects.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['variant','domain','documents','tokens','loss','delta_loss_vs_baseline','ci95_low','ci95_high'])
        for name in names:
            for domain,r in details[name]['summary'].items():writer.writerow([name,domain,r['documents'],r['tokens'],r['loss'],r['delta_loss'],*r['paired_document_bootstrap_delta_loss_95']])
    output=dict(variants=analysis,routing=routing,validation=dict(all_complete=True,matched_initialization=not shared_backbone,matched_backbone_initialization=True,matched_data_order=True,matched_comparison_documents=True,
        raw_losses_verified=True,complete_balanced_timing_rounds=12,uncertainty='Pointwise paired-document bootstrap, exploratory single-seed screen'))
    (root/'analysis.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory');args=parser.parse_args()
    result=render(args.directory)
    print(json.dumps({name:{k:v for k,v in values.items() if k!='per_domain'} for name,values in result['variants'].items()},indent=2))
