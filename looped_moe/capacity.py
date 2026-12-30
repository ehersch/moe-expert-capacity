"""Matched five-variant capacity pilot; fixed continuation schedule from step zero."""
import copy


def configuration(base, recipe, variant, data, output):
    c = copy.deepcopy(base)
    c['model'].update(num_loops=1, execution_schedule=['AM'], recurrence_unit='block',
                      ffn_sharing='shared', **variant['model_overrides'])
    c['training'].update(token_budget=recipe['cache_token_budget'], epochs=recipe['training_epochs'],
                         full_token_budget=recipe['planned_token_presentations'], seed=recipe['seed'],
                         log_interval=10, eval_interval=100, save_interval=100,
                         max_runtime_seconds=recipe['training_soft_limit_seconds'],
                         evaluate_initial=True, save_routing_history=True, routing_history_every_step=True)
    c['data']['root'] = str(data)
    c['output_dir'] = str(output)
    c['wandb']['enabled'] = False
    c['experiments'].update(enabled=True, probe_interval=100, probe_documents_per_domain=2,
                             probe_tokens=128, ablation=False, ablation_interval=0)
    return c
