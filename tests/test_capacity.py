"""Unequal experts, always-on execution, and checkpoint continuation."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch
from looped_moe.model import LoopedMoE
from looped_moe.train import run
from looped_moe.data import prepare
from test_routing_study import RoutingStudyTest


class CapacityTest(unittest.TestCase):
    def test_forced_expert_and_finite_gradients(self):
        model = LoopedMoE(vocab_size=32, context_len=4, seq_len=4, num_layers=1,
                         d=8, num_heads=2, num_experts=4, active_experts=2,
                         expert_hidden_dims=[8,8,16,16], shared_expert_ids=[2], dropout=0.)
        captured = []
        model.layers[0].experiment_observer = lambda e,t,g,r,w: captured.append((e,g.detach()))
        out = model(torch.tensor([[1,2,3,4]]), return_router=True)
        self.assertTrue((out.selections[0][:,:,0] == 2).all())
        self.assertTrue((out.selections[0][:,:,1] != 2).all())
        shared_gates = next(g for e,g in captured if e == 2)
        torch.testing.assert_close(shared_gates, torch.ones(4))
        (out.logits.square().mean()+out.balance_loss+out.z_loss).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertGreater(sum(p.grad.abs().sum() for p in model.layers[0].experts[2].parameters()).item(), 0)
        counts = model.parameter_counts()
        self.assertLessEqual(counts['active_per_token_min'], counts['active_per_token'])
        self.assertLessEqual(counts['active_per_token'], counts['active_per_token_max'])

    def test_shared_large_resume_matches_uninterrupted_and_disabled_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            c = RoutingStudyTest().fixture(root)
            c['model'].update(expert_hidden_dims=[32,32,64,64],shared_expert_ids=[2],dropout=0.)
            c['training'].update(epochs=2,evaluate_initial=True)
            prepare(c)
            run(c,'cpu',max_steps=2)
            checkpoint=root/'chunked/step_00000002.pt'
            run(c,'cpu',resume=checkpoint,max_steps=4)
            split=torch.load(root/'chunked/last.pt',weights_only=True)
            split_history=[json.loads(line) for line in (root/'chunked/routing_history.jsonl').read_text().splitlines()]
            c['output_dir']=str(root/'full')
            run(c,'cpu',max_steps=4)
            full=torch.load(root/'full/last.pt',weights_only=True)
            for key in full['model']:
                torch.testing.assert_close(split['model'][key],full['model'][key],rtol=0,atol=0)
            self.assertEqual(split_history,[json.loads(line) for line in (root/'full/routing_history.jsonl').read_text().splitlines()])
            for row in split_history:
                for domain,n in enumerate(row['valid_tokens']):
                    for depth in range(2):
                        self.assertEqual(row['selection_count'][domain][depth][2], n)
                        self.assertEqual(row['selected_gate_sum'][domain][depth][2], n)
            c['output_dir']=str(root/'unobserved')
            c['training']['routing_history_every_step']=False
            run(c,'cpu',max_steps=4)
            unobserved=torch.load(root/'unobserved/last.pt',weights_only=True)
            for key in full['model']:
                torch.testing.assert_close(full['model'][key],unobserved['model'][key],rtol=0,atol=0)

    def test_recipe_has_five_matched_four_slot_variants(self):
        from looped_moe.capacity import configuration
        from looped_moe.train import build_model
        base=json.loads(Path('configs/expertogenesis.json').read_text())
        recipe=json.loads(Path('configs/expert_capacity_pilot.json').read_text())
        counts={}
        for variant in recipe['variants']:
            c=configuration(base,recipe,variant,'/data','/output')
            counts[variant['name']]=build_model(c['model']).parameter_counts()['total']
            self.assertEqual(c['model']['active_experts'],4)
            self.assertEqual(c['training']['epochs']*c['training']['token_budget'],50000000)
        self.assertEqual(counts['mixed'],counts['shared_large'])
        self.assertEqual(counts['mixed'],counts['uniform_capacity'])
        self.assertEqual(counts['normal'],84386432)
        self.assertEqual(counts['wide'],151560832)


if __name__ == '__main__':
    unittest.main()
