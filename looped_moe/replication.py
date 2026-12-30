"""Budget admission and seed-level summaries for the staged depth/width study."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
from .metrics import read_metrics


@dataclass
class RuntimeBudget:
    limit_usd: float
    resource_usd_per_second: float = .00095
    overhead_reserve_usd: float = 1.
    startup_margin_seconds: int = 120
    elapsed_seconds: float = 0.

    def __post_init__(self):
        values=(self.limit_usd,self.resource_usd_per_second,self.overhead_reserve_usd,self.elapsed_seconds)
        if not all(math.isfinite(v) for v in values):raise ValueError('Budget values must be finite')
        if self.limit_usd<=self.overhead_reserve_usd or self.resource_usd_per_second<=0:
            raise ValueError('Budget must exceed overhead reserve; resource rate must be positive')
        if self.overhead_reserve_usd<0 or self.elapsed_seconds<0 or self.startup_margin_seconds<0:
            raise ValueError('Budget accounting values must be nonnegative')

    @property
    def accounted_usd(self):
        return self.overhead_reserve_usd+self.elapsed_seconds*self.resource_usd_per_second

    def can_start(self,hard_timeout_seconds):
        if type(hard_timeout_seconds) is not int or hard_timeout_seconds<=0:
            raise ValueError('Hard timeout must be a positive integer')
        reserve=(hard_timeout_seconds+self.startup_margin_seconds)*self.resource_usd_per_second
        return self.accounted_usd+reserve<=self.limit_usd

    def charge(self,elapsed_seconds):
        if not math.isfinite(elapsed_seconds) or elapsed_seconds<0:
            raise ValueError('Elapsed time must be finite and nonnegative')
        self.elapsed_seconds+=elapsed_seconds


def mean_std(values):
    return dict(mean=statistics.mean(values),std=statistics.stdev(values) if len(values)>1 else None,
                seeds=len(values),values=values)


def study_plan(recipe,budget_usd,short_only=False):
    long_seeds=[] if short_only else recipe['seeds'] if budget_usd>=40 else recipe['seeds'][:1]
    return [('short',seed,1) for seed in recipe['seeds']]+[
            ('long',seed,recipe['long_training_epochs']) for seed in long_seeds]


def summarize_group(directory):
    root=Path(directory);manifest=json.loads((root/'group_progress.json').read_text())
    phases={}
    for child in manifest['studies']:
        if not child.get('complete',False):continue
        folder=root.parent/child['study_id']
        recipe=json.loads((folder/'recipe.json').read_text())
        timing=json.loads((folder/'comparison/timing.json').read_text())
        metrics={}
        for variant in recipe['variants']:
            name=variant['name'];rows=read_metrics(folder/name/'metrics.jsonl')
            progress=json.loads((folder/name/'progress.json').read_text())
            documents=json.loads((folder/'comparison'/f'{name}.json').read_text())['documents']
            target=recipe['token_budget_per_variant']*recipe.get('training_epochs',1)
            if not progress['complete'] or progress['tokens_seen']!=target:raise ValueError('Incomplete token budget')
            final=[r for r in rows if 'validation/loss' in r][-1]
            metrics[name]=dict(validation_loss=final['validation/loss'],
                document_loss=sum(r['nll_sum'] for r in documents)/sum(r['tokens'] for r in documents),
                median_latency_ms=timing['median_seconds'][name]*1000,
                training_update_seconds=progress['optimizer_seconds'])
        phases.setdefault(child['phase'],[]).append(dict(seed=recipe['seed'],metrics=metrics))
    result={}
    for phase,studies in phases.items():
        names=list(studies[0]['metrics']);aggregates={};contrasts={}
        for name in names:
            aggregates[name]={key:mean_std([s['metrics'][name][key] for s in studies])
                              for key in studies[0]['metrics'][name]}
            if name!='wide':
                contrasts['wide_minus_'+name]={key:mean_std([
                    s['metrics']['wide'][key]-s['metrics'][name][key] for s in studies])
                    for key in ('validation_loss','document_loss')}
        result[phase]=dict(seeds=[s['seed'] for s in studies],per_seed=studies,
            aggregates=aggregates,paired_seed_differences=contrasts)
    output=dict(phases=result,group_complete=manifest['complete'],
        note='Seed standard deviations summarize training variation. Document bootstrap intervals are separate; no seed confidence claim from one seed.')
    (root/'seed_summary.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    return output
