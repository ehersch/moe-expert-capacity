"""Counterbalanced seeds preserve paired configs, probe text and optimizer behavior."""
import json
from pathlib import Path
import tempfile
import unittest

import torch
from looped_moe.capacity_replication import assignment,configuration,expert_groups
from looped_moe.replication import RuntimeBudget
from looped_moe.data import prepare
from looped_moe.train import run
from test_routing_study import RoutingStudyTest


class CapacityReplicationTest(unittest.TestCase):
    def recipe(self):return json.loads(Path('configs/capacity_replication.json').read_text())

    def test_size_assignment_is_deterministic_counterbalanced_and_does_not_touch_torch_rng(self):
        torch.manual_seed(123);before=torch.get_rng_state().clone()
        a=assignment(43);b=assignment(44)
        self.assertEqual(a,assignment(43));self.assertNotEqual(a['large_expert_ids'],b['large_expert_ids'])
        self.assertEqual(len(set(a['large_expert_ids'])),4)
        self.assertIn(a['shared_expert_id'],a['large_expert_ids'])
        torch.testing.assert_close(before,torch.get_rng_state(),rtol=0,atol=0)

    def test_four_configs_have_matched_exposure_and_metadata_driven_groups(self):
        base=json.loads(Path('configs/expertogenesis.json').read_text());recipe=self.recipe()
        for seed in recipe['seeds']:
            configs={name:configuration(base,recipe,seed,name,'/data','/output') for name in recipe['variants']}
            mixed=expert_groups(configs['mixed']['model']);shared=expert_groups(configs['shared_large']['model'])
            self.assertEqual(mixed['large_expert_ids'],assignment(seed)['large_expert_ids'])
            self.assertEqual(len(mixed['large_expert_ids']),4);self.assertEqual(len(mixed['small_expert_ids']),12)
            self.assertEqual(shared['shared_expert_ids'],[assignment(seed)['shared_expert_id']])
            self.assertEqual(len(shared['learned_large_expert_ids']),3)
            self.assertEqual(configs['mixed']['model']['expert_hidden_dims'],configs['shared_large']['model']['expert_hidden_dims'])
            self.assertEqual(configs['uniform_capacity']['model']['mlp_dim'],sum(mixed['widths']))
            for name,c in configs.items():
                self.assertEqual(c['training']['seed'],seed)
                self.assertEqual(c['training']['token_budget']*c['training']['epochs'],50000000)
                self.assertEqual(c['experiments']['probe_seed'],42)
                self.assertEqual(c['model']['active_experts'],4)
                self.assertEqual(c['replication']['paired_large_expert_ids'],mixed['large_expert_ids'])
        with self.assertRaises(ValueError):configuration(base,recipe,45,'normal','/data','/output')

    def test_full_call_admission_includes_eight_runs_and_final_evaluation(self):
        r=self.recipe();ledger=RuntimeBudget(r['budget_usd'],r['conservative_resource_usd_per_second'],r['overhead_reserve_usd'],r['startup_margin_seconds'])
        for _ in range(len(r['seeds'])*len(r['variants'])):
            self.assertTrue(ledger.can_start(r['gpu_hard_timeout_seconds']))
            ledger.charge(r['gpu_hard_timeout_seconds']+r['startup_margin_seconds'])
        self.assertTrue(ledger.can_start(r['final_diagnostic_hard_timeout_seconds']))
        self.assertLess(12+r['budget_usd'],50)

    def test_fixed_probe_documents_are_unchanged_when_training_seed_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);c=RoutingStudyTest().fixture(root);c['experiments']['probe_seed']=42
            prepare(c);run(c,'cpu',max_steps=1)
            first=json.loads((root/'chunked/experiments/protocol.json').read_text())
            c['training']['seed']=43;c['output_dir']=str(root/'seed43');run(c,'cpu',max_steps=1)
            second=json.loads((root/'seed43/experiments/protocol.json').read_text())
            self.assertEqual(first['document_sha256'],second['document_sha256'])
            self.assertEqual(second['training_seed'],43);self.assertEqual(second['probe_seed'],42)
            self.assertNotEqual(json.loads((root/'chunked/initialization.json').read_text())['model_sha256'],json.loads((root/'seed43/initialization.json').read_text())['model_sha256'])

    def test_checkpoint_callback_does_not_change_training_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);c=RoutingStudyTest().fixture(root);prepare(c)
            calls=[];run(c,'cpu',max_steps=2,checkpoint_callback=lambda step,tokens:calls.append((step,tokens)))
            observed=torch.load(root/'chunked/last.pt',weights_only=True)
            self.assertIn('best_validation_loss',observed)
            metrics=[json.loads(line) for line in (root/'chunked/metrics.jsonl').read_text().splitlines()]
            validation=next(r for r in reversed(metrics) if 'validation/loss' in r)
            domain_keys=[k for k in validation if k.startswith('validation/') and k.endswith('/loss') and len(k.split('/'))==3]
            tokens=sum(validation[k[:-4]+'tokens'] for k in domain_keys)
            weighted=sum(validation[k]*validation[k[:-4]+'tokens'] for k in domain_keys)/tokens
            self.assertAlmostEqual(validation['validation/loss'],weighted,places=6)
            self.assertEqual(validation['validation/tokens'],tokens)
            self.assertEqual([step for step,_ in calls],[1,2]);self.assertGreater(calls[-1][1],calls[0][1])
            c['output_dir']=str(root/'plain');run(c,'cpu',max_steps=2)
            plain=torch.load(root/'plain/last.pt',weights_only=True)
            for key in plain['model']:torch.testing.assert_close(observed['model'][key],plain['model'][key],rtol=0,atol=0)
            for key in plain['optimizer']['state']:
                for name,value in plain['optimizer']['state'][key].items():
                    if torch.is_tensor(value):torch.testing.assert_close(observed['optimizer']['state'][key][name],value,rtol=0,atol=0)

    def test_checkpoint_without_loss_field_still_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);c=RoutingStudyTest().fixture(root);prepare(c)
            run(c,'cpu',max_steps=1)
            path=root/'chunked/last.pt';state=torch.load(path,weights_only=True)
            state.pop('best_validation_loss');torch.save(state,path)
            result=run(c,'cpu',max_steps=2,resume=str(path))
            self.assertEqual(result['steps'],2)
            self.assertGreater(result['best_validation_loss'],0)
            self.assertLess(result['best_validation_loss'],float('inf'))


    def test_group_summary_uses_three_seed_pairs_and_actual_width_metadata(self):
        from looped_moe.capacity_replication import summarize_group
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);group=root/'group';group.mkdir()
            original=root/'seed42'
            recipe=dict(existing_study=str(original),seeds=[43,44],variants=['mixed','uniform_capacity'],target_step=1000)
            (group/'recipe.json').write_text(json.dumps(recipe))
            values={42:(2.0,2.1),43:(1.9,2.0),44:(2.2,2.05)}
            for seed,study in [(42,original),(43,group/'seed_43'),(44,group/'seed_44')]:
                for name,value in zip(recipe['variants'],values[seed]):
                    folder=study/name;folder.mkdir(parents=True)
                    model=dict(num_experts=4,mlp_dim=40,expert_hidden_dims=[8,16,16,8])
                    (folder/'config.json').write_text(json.dumps({'model':model}))
                    (folder/'progress.json').write_text(json.dumps(dict(steps=1000,parameters={'total':101})))
                    (folder/'metrics.jsonl').write_text(json.dumps({'optimizer_step':1000,'validation/loss':value})+'\n')
            summary=summarize_group(group)
            self.assertEqual(summary['aggregates']['mixed']['seeds'],3)
            self.assertAlmostEqual(summary['aggregates']['mixed']['mean_paired_difference_vs_uniform'],(-.1-.1+.15)/3)
            self.assertEqual(summary['per_seed'][0]['paired_large_expert_ids'],[1,2])


if __name__=='__main__':
    unittest.main()
