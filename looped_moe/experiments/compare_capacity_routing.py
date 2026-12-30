"""Direct full-validation routing comparison for normal, mixed, and uniform MoEs."""
from looped_moe.metrics import read_metrics
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .plot_capacity import DOMAIN_LABELS

NAMES=['normal','mixed','uniform_capacity']
LABELS=['Normal · 84.4M params','Mixed sizes · 101.2M params','Uniform capacity · 101.2M params']
COLORS=['#2274a5','#da821d','#7054aa']


def assignment_entropy(frequency):
    q=np.asarray(frequency,dtype=float)/4
    return -(q*np.log2(np.maximum(q,1e-30))).sum(-1)


def domain_js(frequency):
    frequency=np.asarray(frequency,dtype=float)
    return assignment_entropy(frequency.mean(0))-assignment_entropy(frequency).mean(0)


def render(directory):
    root=Path(directory);output=root/'routing_comparison';output.mkdir(exist_ok=True)
    latency=json.loads((root/'latency_1000.json').read_text())['cases']
    freq={};validation={};domain_latency={}
    for name in NAMES:
        record=json.loads((root/name/'routing_step_00001000.json').read_text())
        freq[name]=np.array(record['selection_probability'])
        if not np.allclose(freq[name].sum(-1),4):raise ValueError('Expected top-4 selection frequencies')
        domains=record['domains']
        metrics=read_metrics(root/name/'metrics.jsonl')
        validation[name]=next(row for row in reversed(metrics) if row.get('optimizer_step')==1000 and 'validation/loss' in row)
        domain_latency[name]={}
        for domain in domains:
            case=next(c for c in latency if c['variant']==name and c['step']==1000 and c['domain']==domain and c['batch_size']==4 and c['sequence_length']==128)
            domain_latency[name][domain]=case['median_wall_ms']
    def context(name,domain):
        return f'{DOMAIN_LABELS[domain]} · cross-entropy {validation[name][f"validation/{domain}/loss"]:.3f} · {domain_latency[name][domain]:.1f} ms'
    fig,axes=plt.subplots(3,5,figsize=(20,9),layout='constrained')
    maximum=max(v.mean(1).max() for v in freq.values())
    for row,name in enumerate(NAMES):
        mean=freq[name].mean(1)
        for d,domain in enumerate(domains):
            ax=axes[row,d];colors=['#2274a5']*16
            if name=='mixed':colors[12:]=['#da821d']*4
            ax.bar(np.arange(16),mean[d],color=colors,width=.85)
            ax.axhline(.25,color='black',ls='--',lw=.8)
            ax.set(title=context(name,domain),ylim=(0,max(.45,float(maximum)*1.1)),xticks=[0,4,8,12,15],xlabel='Expert ID')
            ax.tick_params(labelsize=7)
            if d==0:ax.set_ylabel(LABELS[row]+'\nSelection frequency / expert',fontsize=9)
    fig.suptitle('Normal versus unequal expert sizes: routing distributions at step 1000\nFull validation cache, mean over eight banks; orange = double-width experts in mixed only. Dashed uniform baseline: 0.25.\nEach panel: full validation cross-entropy ↓ | native BF16 prefill ms ↓ (batch 4 × 128). IDs do not imply matched learned functions.',fontsize=12)
    for suffix in ['png','svg']:fig.savefig(output/f'expert_distributions.{suffix}',dpi=170,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(3,5,figsize=(20,9),layout='constrained')
    for row,name in enumerate(NAMES):
        for d,domain in enumerate(domains):
            ax=axes[row,d];im=ax.imshow(freq[name][d],origin='lower',aspect='auto',cmap='viridis',vmin=0,vmax=1)
            if name=='mixed':ax.axvline(11.5,color='white',lw=.9)
            ax.set(title=context(name,domain),xticks=[0,4,8,12,15],yticks=[0,3,7],xlabel='Expert ID')
            ax.tick_params(labelsize=7)
            if d==0:ax.set_ylabel(LABELS[row]+'\nLayer',fontsize=9)
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.7,label='Fraction of valid tokens selecting expert')
    fig.suptitle('Routing distributions by actual layer and expert · step 1000\nFull validation cross-entropy ↓ | same-GPU BF16 prefill ms ↓ (4 × 128); one seed. White divider marks large IDs 12–15 in mixed.',fontsize=12)
    for suffix in ['png','svg']:fig.savefig(output/f'layer_distributions.{suffix}',dpi=170,bbox_inches='tight')
    plt.close(fig)
    result={}
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    x=np.arange(5);width=.24
    for index,name in enumerate(NAMES):
        entropy=assignment_entropy(freq[name])
        js=domain_js(freq[name])
        timing_cases=[c for c in latency if c['variant']==name and c['step']==1000 and c['batch_size']==4 and c['sequence_length']==128]
        overall_ms=float(np.median(np.array([c['wall_samples_ms'] for c in timing_cases]).mean(0)))
        result[name]=dict(validation_loss=validation[name]['validation/loss'],
            median_prefill_4x128_ms=overall_ms,mean_assignment_entropy_bits=float(entropy.mean()),
            domain_routing_js_bits=float(js.mean()),
            by_domain={d:dict(assignment_entropy_bits=float(entropy[i].mean()),
                expert_selection_frequency=freq[name][i].mean(0).tolist(),
                validation_loss=validation[name][f'validation/{d}/loss'],prefill_4x128_ms=domain_latency[name][d])
                for i,d in enumerate(domains)},js_by_layer=js.tolist())
        axes[0].bar(x+(index-1)*width,entropy.mean(1),width=width,color=COLORS[index],label=f'{LABELS[index]} | cross-entropy {validation[name]["validation/loss"]:.4f} | {overall_ms:.1f} ms')
        axes[1].plot(range(8),js,marker='o',color=COLORS[index],label=f'{LABELS[index]} | cross-entropy {validation[name]["validation/loss"]:.4f} | {overall_ms:.1f} ms')
    axes[0].set(xticks=x,xticklabels=[DOMAIN_LABELS[d] for d in domains],ylabel='Assignment entropy (bits; uniform = 4)',ylim=(0,4.1),title='How evenly are selections spread over experts?');axes[0].tick_params(axis='x',rotation=20,labelsize=8);axes[0].legend(fontsize=7)
    axes[1].set(xlabel='Layer',ylabel='Routing-domain Jensen–Shannon divergence (bits)',title='How much do dataset routing distributions differ?');axes[1].legend(fontsize=8)
    fig.suptitle('Selection-distribution summaries · full validation at step 1000\nSelection counts normalized by top-k before entropy/JSD. Descriptive routing differences, not causal specialization or seed confidence intervals.',fontsize=11)
    for suffix in ['png','svg']:fig.savefig(output/f'distribution_metrics.{suffix}',dpi=170,bbox_inches='tight')
    plt.close(fig)
    with (output/'expert_distributions.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['variant','domain','layer','expert','width','selection_frequency'])
        for name in NAMES:
            cfg=json.loads((root/name/'config.json').read_text())['model'];widths=cfg.get('expert_hidden_dims') or [cfg['mlp_dim']//16]*16
            for d,domain in enumerate(domains):
                for layer in range(8):
                    for expert in range(16):writer.writerow([name,domain,layer,expert,widths[expert],freq[name][d,layer,expert]])
    (output/'summary.json').write_text(json.dumps(result,indent=2))
    (output/'README.md').write_text('''# Normal versus mixed-size expert routing

Full-validation routing at optimizer step 1000, seed 42, identical token exposure.
Normal has 16 width-512 experts and 84.4M stored parameters. Mixed has twelve
width-512 and four width-1024 experts, 101.2M stored parameters. The uniform control
has sixteen width-640 experts and the same 101.2M parameters as mixed.

![Mean expert distributions](expert_distributions.png)

![Actual layer/expert distributions](layer_distributions.png)

![Distribution summaries](distribution_metrics.png)

The bar plots average different layer banks for readability; the heatmaps retain
actual banks. Expert IDs are labels, not matched learned functions across models.
Uniform top-4 selection gives each expert frequency 0.25; sixteen frequencies sum
to four. Orange marks the four wider experts only in the mixed model.

Assignment entropy is computed from selection frequencies divided by four, not
from the router's per-token softmax. The domain JSD is H(mean domain assignment
probabilities) minus mean H(domain assignment probabilities), computed within
each layer and then averaged. This measures routing differences between datasets,
not functional specialization or causality. There is one training seed.

[Raw CSV](expert_distributions.csv) · [Numeric summaries](summary.json) ·
[Full experiment write-up](../README.md)
''')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory')
    print(json.dumps(render(parser.parse_args().directory),indent=2))
