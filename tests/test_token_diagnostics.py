"""Token diagnostics must preserve native predictions and paired interventions."""
import contextlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from looped_moe.train import build_model
from looped_moe.experiments.token_diagnostics import difficulty_bins,document_bootstrap_delta,observe_batch,output_intervention,expert_groups


class TokenDiagnosticsTest(unittest.TestCase):
    def model(self):
        torch.manual_seed(19)
        return build_model(dict(vocab_size=64,context_len=8,num_layers=2,d=16,num_heads=2,
            num_experts=4,active_experts=2,mlp_dim=64,expert_hidden_dims=[8,8,16,16],dropout=0.,num_loops=1)).eval()

    def test_observer_preserves_predictions_and_counts(self):
        model=self.model();x=torch.randint(64,(2,8));y=torch.randint(64,(2,8))
        with torch.inference_mode():expected=model(x)
        measured=observe_batch(model,x,y,[2,3],contextlib.nullcontext)
        actual=torch.nn.functional.cross_entropy(expected.flatten(0,1),y.flatten(),reduction='none').reshape_as(y)
        np.testing.assert_array_equal(measured['loss'],actual.numpy())
        np.testing.assert_array_equal(measured['total_count'],2)
        np.testing.assert_array_equal(measured['group_count'],(measured['selected_ids']>=2).sum(-1))
        self.assertTrue((measured['group_gated_energy']<=measured['total_gated_energy']+1e-8).all())
        self.assertTrue(all(layer.experiment_observer is None for layer in model.layers))

    def test_one_expert_zeroing_matches_native_ablation_and_restores(self):
        model=self.model();x=torch.randint(64,(2,8))
        with torch.inference_mode():
            before=model(x)
            model.layers[0].ablated_expert=2;expected=model(x);model.layers[0].ablated_expert=None
            with output_intervention(model,0,[2],0.):actual=model(x)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            torch.testing.assert_close(model(x),before,rtol=0,atol=0)
            with output_intervention(model,0,[2,3],1.):torch.testing.assert_close(model(x),before,rtol=0,atol=0)

    def test_fixed_difficulty_bins_are_balanced_and_stable(self):
        loss=np.ones((4,5));a=difficulty_bins(loss,5)
        np.testing.assert_array_equal(a,difficulty_bins(loss,5))
        np.testing.assert_array_equal(np.bincount(a.ravel()),[4]*5)
        b=difficulty_bins(np.arange(20).reshape(4,5),5)
        self.assertEqual(int(b[0,0]),0);self.assertEqual(int(b[-1,-1]),4)

    def test_bootstrap_pairs_whole_documents(self):
        base=np.zeros((8,4));changed=np.full_like(base,.5);mask=np.ones_like(base,dtype=bool)
        out=document_bootstrap_delta(changed,base,mask)
        self.assertEqual(out['delta_loss'],.5);self.assertEqual(out['document_bootstrap_95'],[.5,.5])
        self.assertEqual(out['tokens'],32)

    def test_controls_partition_small_experts_and_budget_fits(self):
        from looped_moe.replication import RuntimeBudget
        groups=expert_groups(dict(num_experts=16,expert_hidden_dims=[512]*12+[1024]*4),[12,13,14,15],42)
        self.assertEqual(sorted(sum(groups['small_control_groups'],[])),list(range(12)))
        self.assertEqual(groups['group_ids'],[12,13,14,15])
        budget=RuntimeBudget(3,.00095,1,60);self.assertTrue(budget.can_start(1800))
        self.assertLess(25.78+3,50)

    def test_saved_array_protocol_produces_complete_paired_summary(self):
        from looped_moe.experiments.token_diagnostics import summarize
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);protocol=dict(domains=['fixture'],models={},completed_interventions=[])
            recipe=dict(reference_model='42/uniform_capacity',difficulty_bins=5,bootstrap_documents=16)
            for seed in [42,43,44]:
                for name in ['normal','uniform_capacity','mixed','shared_large']:
                    key=f'{seed}/{name}';protocol['models'][key]={'groups':{'group_role':'large' if name=='mixed' else 'control'}}
                    folder=root/'baseline'/key.replace('/','_');folder.mkdir(parents=True)
                    a=np.ones((2,5,2),dtype=np.float32)
                    np.savez(folder/'fixture.npz',loss=np.arange(10,dtype=np.float32).reshape(2,5),
                        group_count=a,total_count=a*4,group_gate=a,total_gate=a*4,
                        group_gated_energy=a*2,total_gated_energy=a*4)
                for layer in range(8):
                    for condition in ['large_zero','small_zero_0','small_zero_1','small_zero_2','large_half']:
                        case_id=f'{seed}_{layer}_{condition}';folder=root/'interventions'/case_id;folder.mkdir(parents=True)
                        np.savez(folder/'fixture.npz',loss=np.arange(10,dtype=np.float32).reshape(2,5)+.5)
                        protocol['completed_interventions'].append(dict(case_id=case_id,model=f'{seed}/mixed',layer=layer,condition=condition))
            (root/'protocol.json').write_text(json.dumps(protocol))
            result=summarize(root,recipe)
            self.assertTrue(result['complete']);self.assertEqual(len(result['interventions']),120)
            self.assertEqual(result['interventions'][0]['domains']['fixture']['hardest']['delta_loss'],.5)
            bins=result['models']['43/mixed']['domains']['fixture']['difficulty_bins']
            self.assertEqual([row['group_selected_slot_share'] for row in bins],[.25]*5)


if __name__=='__main__':unittest.main()
