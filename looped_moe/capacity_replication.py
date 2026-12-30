"""Seed-specific capacity assignments and metadata-driven replication summaries."""
import json
from pathlib import Path
import random

import numpy as np
from .metrics import read_metrics

from .capacity import configuration as pilot_configuration


def assignment(seed,num_experts=16,large_count=4):
    rng=random.Random(seed)
    ids=sorted(rng.sample(range(num_experts),large_count))
    return dict(large_expert_ids=ids,shared_expert_id=rng.choice(ids))


def expert_groups(model_settings):
    count=model_settings['num_experts']
    widths=model_settings.get('expert_hidden_dims') or [model_settings['mlp_dim']//count]*count
    shared=list(model_settings.get('shared_expert_ids',[]))
    large=[i for i,w in enumerate(widths) if w>min(widths)]
    return dict(widths=widths,large_expert_ids=large,small_expert_ids=[i for i in range(count) if i not in large],
                shared_expert_ids=shared,learned_large_expert_ids=[i for i in large if i not in shared])


def configuration(base,recipe,seed,name,data,output):
    if seed not in recipe['seeds'] or name not in recipe['variants']:raise ValueError('Seed/variant outside approved replication')
    chosen=assignment(seed,base['model']['num_experts'],recipe['large_expert_count'])
    widths=[recipe['large_expert_width'] if i in chosen['large_expert_ids'] else recipe['small_expert_width']
            for i in range(base['model']['num_experts'])]
    overrides={'mlp_dim':sum(widths)} if name=='uniform_capacity' else {'mlp_dim':base['model']['num_experts']*recipe['small_expert_width']}
    if name in ['mixed','shared_large']:overrides['expert_hidden_dims']=widths
    if name=='shared_large':overrides['shared_expert_ids']=[chosen['shared_expert_id']]
    local_recipe={**recipe,'seed':seed}
    c=pilot_configuration(base,local_recipe,dict(model_overrides=overrides),data,output)
    c['training'].update(max_runtime_seconds=recipe['training_soft_limit_seconds'],
                         save_interval=recipe['checkpoint_interval'],eval_interval=recipe['validation_interval'])
    c['experiments'].update(probe_seed=recipe['probe_seed'],
        probe_documents_per_domain=recipe['probe_documents_per_domain'],probe_interval=recipe['validation_interval'])
    c['replication']=dict(seed=seed,paired_large_expert_ids=chosen['large_expert_ids'],
                          paired_shared_expert_id=chosen['shared_expert_id'],size_assignment_policy=recipe['assignment_policy'])
    return c


def summarize_child(study,expected_step=1000):
    study=Path(study);recipe=json.loads((study/'recipe.json').read_text());rows={};orders=set();tokens=set();probe_ids=None
    for name in recipe['variants']:
        folder=study/name;c=json.loads((folder/'config.json').read_text())
        progress=json.loads((folder/'progress.json').read_text())
        if progress['steps']!=expected_step:raise ValueError('Incomplete replication checkpoint')
        orders.add(progress['data_order_sha256']);tokens.add(progress['tokens_seen'])
        validation={r['optimizer_step']:r for r in read_metrics(folder/'metrics.jsonl') if 'validation/loss' in r}
        routing=json.loads((folder/f'routing_step_{expected_step:08d}.json').read_text())
        freq=np.asarray(routing['selection_probability']);initial=np.asarray(json.loads((folder/'routing_step_00000000.json').read_text())['selection_probability'])
        protocol=json.loads((folder/'experiments/protocol.json').read_text())
        if probe_ids is None:probe_ids=protocol['document_sha256']
        if protocol['document_sha256']!=probe_ids:raise ValueError('Unmatched paired probe documents')
        large=c['replication']['paired_large_expert_ids'];small=[i for i in range(16) if i not in large]
        rows[name]=dict(seed=c['training']['seed'],step=expected_step,validation_loss=validation[expected_step]['validation/loss'],
            expert_groups=expert_groups(c['model']),paired_large_expert_ids=large,
            by_domain={domain:dict(validation_loss=validation[expected_step][f'validation/{domain}/loss'],
                paired_large_mean_selection=float(freq[d][:,large].mean()),paired_small_mean_selection=float(freq[d][:,small].mean()),
                initial_large_minus_small=float(initial[d][:,large].mean()-initial[d][:,small].mean()),
                final_large_minus_small=float(freq[d][:,large].mean()-freq[d][:,small].mean())) for d,domain in enumerate(routing['domains'])})
    if len(orders)!=1 or tokens!={32762240}:raise ValueError('Unmatched paired training order/token exposure')
    result=dict(seed=recipe['seed'],target_step=expected_step,variants=rows,data_order_sha256=next(iter(orders)),tokens_per_variant=next(iter(tokens)),probe_document_sha256=probe_ids)
    (study/'seed_summary.json').write_text(json.dumps(result,indent=2))
    return result


def summarize_group(group):
    """Three-seed paired quality summaries; no token-level pseudo-replication."""
    group=Path(group);recipe=json.loads((group/'recipe.json').read_text())
    sources={42:Path('/artifacts/studies')/recipe['existing_study'],
             **{seed:group/f'seed_{seed}' for seed in recipe['seeds']}}
    rows=[]
    for seed,study in sources.items():
        mixed=json.loads((study/'mixed/config.json').read_text())['model'];large=expert_groups(mixed)['large_expert_ids']
        for name in recipe['variants']:
            progress=json.loads((study/name/'progress.json').read_text())
            if progress['steps']!=recipe['target_step']:raise ValueError('Cannot summarize incomplete replication')
            validation={r['optimizer_step']:r for r in read_metrics(study/name/'metrics.jsonl') if 'validation/loss' in r}
            rows.append(dict(seed=seed,variant=name,validation_loss=validation[recipe['target_step']]['validation/loss'],
                             paired_large_expert_ids=large,parameters=progress['parameters']))
    aggregates={}
    for name in recipe['variants']:
        selected=[r for r in rows if r['variant']==name];values=[r['validation_loss'] for r in selected]
        differences=[r['validation_loss']-next(v['validation_loss'] for v in rows if v['seed']==r['seed'] and v['variant']=='uniform_capacity') for r in selected]
        aggregates[name]=dict(seeds=len(values),values=values,mean_validation_loss=float(np.mean(values)),
                              sample_sd_validation_loss=float(np.std(values,ddof=1)),
                              paired_difference_vs_uniform=differences,mean_paired_difference_vs_uniform=float(np.mean(differences)))
    result=dict(complete=True,target_step=recipe['target_step'],per_seed=rows,aggregates=aggregates,
                metric='cross_entropy_nats_per_token',note='Three training seeds; sample SD is descriptive. No independent-token or checkpoint p-values. Width/ID assignments differ by seed; use stored metadata, not index averaging.')
    (group/'seed_summary.json').write_text(json.dumps(result,indent=2))
    return result
