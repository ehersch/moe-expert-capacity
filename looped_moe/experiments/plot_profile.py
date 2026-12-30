"""Render ordinary latency separately from instrumented component attribution."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


LABELS={'single_narrow':'Single narrow M','shared_deep':'Shared M twice',
        'independent_deep':'Independent M1 M2','wide':'Double-width M'}
COLORS=dict(zip(LABELS,['#2268aa','#d97924','#38936a','#9367b0']))
GROUPS={'Attention':['attention'],'Expert MLP':['expert_mlp'],
        'Selection / gather':['expert_selection','token_gather'],
        'Gate / scatter':['gate_weighting','scatter'],'Router':['routing'],
        'Embedding / readout':['embedding','final_norm','readout'],
        'Norm / allocation / residual':['ffn_norm','output_allocation','ffn_residual']}


def cpu_scope_components(profile):
    # The initial capture included CUDA user annotations as separate zero-CPU
    # entries. Keep the original capture, but exclude those overlapping spans.
    return [r for r in profile['components'] if r['cpu_inclusive_ms_per_forward']>0]


def render(directory):
    root=Path(directory)
    progress=json.loads((root/'progress.json').read_text())
    if not progress['complete']:raise ValueError('Profiling run is incomplete')
    timings=json.loads((root/'timings.json').read_text())['cases']
    profiles=json.loads((root/'profiles.json').read_text())['profiles']
    if len(timings)!=64 or len(profiles)!=8:raise ValueError('Missing benchmark/profile cases')
    for row in timings:
        if len(row['wall_samples_ms'])!=12:raise ValueError('Incomplete timing rounds')
    def save(fig,name):
        fig.savefig(root/(name+'.png'),dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for row,precision in enumerate(['fp32','bf16']):
        for col,sequence in enumerate([128,512]):
            ax=axes[row,col]
            for name,label in LABELS.items():
                cases=sorted([r for r in timings if r['variant']==name and r['precision']==precision and r['sequence_length']==sequence],key=lambda r:r['batch_size'])
                ax.plot([r['batch_size'] for r in cases],[r['median_wall_ms'] for r in cases],label=label,color=COLORS[name],marker='o')
            ax.set(title=f'{precision.upper()}, sequence {sequence}',xlabel='Batch size',ylabel='Median ordinary forward latency (ms)',xticks=[1,4,8,16])
            ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Same-GPU native forwards, 12 randomized paired timing rounds; profiler disabled')
    save(fig,'latency_by_batch')
    for precision in ['fp32','bf16']:
        cases=[r for r in profiles if r['precision']==precision]
        fig,axes=plt.subplots(1,2,figsize=(14,5.5),layout='constrained')
        for ax,metric,title in [(axes[0],'cpu_inclusive_ms_per_forward','CPU elapsed inside marked regions'),
                                (axes[1],'device_inclusive_ms_per_forward','Attributed GPU activity inside marked regions')]:
            bottom=[0.]*len(LABELS)
            for group,components in GROUPS.items():
                values=[]
                for name in LABELS:
                    case=next(c for c in cases if c['variant']==name)
                    values.append(sum(r[metric] for r in cpu_scope_components(case) if r['component'] in components))
                ax.bar(list(LABELS.values()),values,bottom=bottom,label=group)
                bottom=[b+v for b,v in zip(bottom,values)]
            ax.set(title=title,ylabel='Instrumented ms / forward');ax.tick_params(axis='x',rotation=20)
        axes[1].legend(fontsize=8,loc='upper left',bbox_to_anchor=(1,1))
        first=cases[0]
        fig.suptitle(f'{precision.upper()}: batch {first["batch_size"]}, sequence {first["sequence_length"]}\nInstrumented attribution; CPU and GPU times overlap and are not ordinary latency')
        save(fig,'components_'+precision)
    analysis=[]
    for profile in profiles:
        native=next(r for r in timings if all(r[k]==profile[k] for k in ['variant','precision','batch_size','sequence_length']))
        grouped={group:{metric:sum(r[metric] for r in cpu_scope_components(profile) if r['component'] in names)
                        for metric in ['cpu_inclusive_ms_per_forward','device_inclusive_ms_per_forward']}
                 for group,names in GROUPS.items()}
        analysis.append(dict(variant=profile['variant'],precision=profile['precision'],batch_size=profile['batch_size'],
            sequence_length=profile['sequence_length'],native_median_wall_ms=native['median_wall_ms'],
            native_median_device_elapsed_ms=native['median_device_elapsed_ms'],
            instrumented_median_wall_ms=profile['instrumented_median_wall_ms'],
            instrumentation_wall_ratio=profile['instrumented_median_wall_ms']/native['median_wall_ms'],
            kernel_launch_api_calls_per_forward=profile['kernel_launch_api_calls_per_forward'],
            cuda_activity_available=profile['cuda_activity_available'],grouped=grouped))
    result=dict(cases=analysis,all_timing_cases_complete=True,
        all_profiles_have_cuda_activity=all(r['cuda_activity_available'] for r in profiles),
        note='CPU scopes only: overlapping CUDA user-annotation spans are excluded. Component attribution comes from a separate instrumented run, not a decomposition of native latency. No backward/optimizer profiling.')
    (root/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory');args=parser.parse_args()
    result=render(args.directory)
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))
