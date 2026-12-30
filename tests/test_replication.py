"""Epoch accounting, deterministic continuation and bounded job admission."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from looped_moe.train import EpochSampler,run
from looped_moe.replication import RuntimeBudget,mean_std,study_plan
from looped_moe.data import prepare
import test_routing_study


class ReplicationTest(unittest.TestCase):
    def test_epoch_sampler_visits_all_blocks_once_per_epoch(self):
        sampler=EpochSampler(list(range(17)),3,42)
        order=list(sampler)
        self.assertEqual(len(order),51)
        for epoch in range(3):self.assertEqual(sorted(order[17*epoch:17*(epoch+1)]),list(range(17)))
        self.assertEqual(order,list(EpochSampler(list(range(17)),3,42)))
        self.assertNotEqual(order[:17],order[17:34])
        self.assertNotEqual(order,list(EpochSampler(list(range(17)),3,43)))

    def test_three_epoch_training_and_resume_are_exact(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);c=test_routing_study.RoutingStudyTest().fixture(root)
            prepare(c);c['training'].update(epochs=3,eval_interval=100,save_interval=100)
            c['experiments']['enabled']=False
            run(c,'cpu',max_steps=7)
            resumed=run(c,'cpu',resume=root/'chunked/last.pt')
            self.assertTrue(resumed['complete']);self.assertEqual(resumed['tokens_seen'],480)
            self.assertEqual(resumed['target_token_presentations'],480)
            state=torch.load(root/'chunked/last.pt',weights_only=True)
            fresh=copy.deepcopy(c);fresh['output_dir']=str(root/'fresh')
            complete=run(fresh,'cpu');full=torch.load(root/'fresh/last.pt',weights_only=True)
            self.assertEqual(resumed['data_order_sha256'],complete['data_order_sha256'])
            for name,value in state['model'].items():torch.testing.assert_close(value,full['model'][name],rtol=0,atol=0)

    def test_invalid_epoch_counts(self):
        for value in [0,-1,1.5,True]:
            with tempfile.TemporaryDirectory() as directory:
                c=test_routing_study.RoutingStudyTest().fixture(Path(directory))
                c['training']['epochs']=value
                with self.assertRaisesRegex(ValueError,'epochs'):run(c,'cpu')

    def test_budget_reserves_hard_limits_before_admission(self):
        budget=RuntimeBudget(3.,resource_usd_per_second=.001,overhead_reserve_usd=1.,startup_margin_seconds=100)
        self.assertTrue(budget.can_start(1800))
        budget.charge(200)
        self.assertFalse(budget.can_start(1800))
        self.assertTrue(budget.can_start(1000))
        self.assertAlmostEqual(budget.accounted_usd,1.2)
        for value in [float('nan'),-1]:
            with self.assertRaises(ValueError):budget.charge(value)
        with self.assertRaises(ValueError):RuntimeBudget(float('nan'))
        with self.assertRaises(ValueError):RuntimeBudget(.5)

    def test_seed_std_is_not_document_uncertainty(self):
        self.assertIsNone(mean_std([2.])['std'])
        self.assertEqual(mean_std([1.,2.,3.])['std'],1.)
        recipe=json.loads(Path('configs/depth_width_replication.json').read_text())
        self.assertEqual(len(recipe['variants']),4)
        self.assertEqual(recipe['seeds'],[42,43,44])
        self.assertEqual(recipe['variants'][0]['name'],'single_narrow')

    def test_short_only_plan_cannot_schedule_long_runs(self):
        recipe=json.loads(Path('configs/depth_width_replication.json').read_text())
        expected=[('short',seed,1) for seed in [42,43,44]]
        self.assertEqual(study_plan(recipe,10,short_only=True),expected)
        self.assertEqual(study_plan(recipe,40,short_only=True),expected)
        self.assertEqual(len(study_plan(recipe,20)),4)
        self.assertEqual(len(study_plan(recipe,40)),6)


if __name__=='__main__':unittest.main()
