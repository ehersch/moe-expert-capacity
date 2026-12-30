"""Trainable whole-core schedules: math, sharing, data pairing and checkpoint identity."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from looped_moe.train import build_model,run
from looped_moe.data import prepare
from looped_moe.screening import configuration,fingerprint
import test_routing_study


class ScheduleTest(unittest.TestCase):
    def settings(self,schedule):
        return dict(vocab_size=300,context_len=8,num_layers=2,num_loops=len(schedule),execution_schedule=schedule,
                    d=16,num_heads=2,mlp_dim=128,num_experts=4,active_experts=2,dropout=0.)

    def test_manual_execution_and_executed_moe_loss_normalization(self):
        for schedule in [['AM','AM'],['AM','A','A','AM'],['A','AM','A','AM'],['A','A'],['AM','M'],['M','AM']]:
            model=build_model(self.settings(schedule));reference=copy.deepcopy(model)
            x=torch.randint(300,(2,8));out=model(x,return_router=True)
            hidden=reference.embedding(x);balances=[];zs=[]
            for op in schedule:
                for layer in reference.layers:
                    if 'M' in op:
                        hidden,balance,z,_=layer(hidden,torch.ones_like(x,dtype=torch.bool),return_router=True,execute_attention='A' in op)
                        balances.append(balance);zs.append(z)
                    else:hidden=hidden+layer.attn_dropout(layer.attention(layer.layer_norm_1(hidden)))
            expected=reference.lm_head(reference.final_norm(hidden))
            torch.testing.assert_close(out.logits,expected)
            from looped_moe.experiments.ablate import forward_intervention
            with torch.no_grad():
                intervened,_,trace=forward_intervention(model,x,dict(schedule=['M' in op for op in schedule],
                    attention_schedule=['A' in op for op in schedule]),telemetry=True)
            torch.testing.assert_close(intervened,expected)
            self.assertEqual(trace,model.execution_trace())
            self.assertEqual(sum(t['attention'] for t in trace),sum('A' in op for op in schedule)*2)
            if balances:
                torch.testing.assert_close(out.balance_loss,torch.stack(balances).mean())
                torch.testing.assert_close(out.z_loss,torch.stack(zs).mean())
            else:
                self.assertEqual(float(out.balance_loss),0.);self.assertEqual(float(out.z_loss),0.)
            for depth,selected in enumerate(out.selections):
                self.assertEqual(selected is None,schedule[depth//2]=='A')
            loss=out.logits.square().mean()+.01*out.balance_loss+.001*out.z_loss
            loss.backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
            changed=x.clone();changed[:,4:]=0
            torch.testing.assert_close(model(x)[:,:4],model(changed)[:,:4])
            self.assertEqual(sum(t['moe'] for t in model.execution_trace()),sum('M' in op for op in schedule)*2)
            self.assertEqual(model.parameter_counts()['total'],reference.parameter_counts()['total'])

    def test_expert_only_pass_does_not_call_attention(self):
        model=build_model(self.settings(['AM','M']))
        calls=[]
        handles=[layer.attention.register_forward_hook(
            lambda module,args,out: calls.append(1)) for layer in model.layers]
        try:
            model(torch.randint(300,(2,8)),return_router=True)
        finally:
            for handle in handles:handle.remove()
        self.assertEqual(len(calls),2)

    def test_bad_schedule_rejected(self):
        for value in [[],['AM'],['BAD','AM'],'AMAM',[True,False]]:
            options=self.settings(['AM','AM']);options['execution_schedule']=value
            with self.assertRaises(ValueError):build_model(options)

    def test_three_fresh_runs_use_identical_initial_weights_and_training_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);base=test_routing_study.RoutingStudyTest().fixture(root)
            prepare(base)
            recipe=json.loads(Path('configs/attention_ratio_pilot.json').read_text())
            recipe.update(token_budget_per_variant=160,probe_documents_per_domain=2,checkpoint_interval=2,
                          evaluation_interval=2,training_soft_limit_seconds=60)
            torch.manual_seed(recipe['seed']);model=build_model(base['model'])
            initial=root/'initial.pt';torch.save(model.state_dict(),initial);identity=fingerprint(model.state_dict())
            results=[]
            for variant in recipe['variants']:
                c=configuration(base,recipe,variant,root/'data',root/variant['name'],initial,identity)
                c['experiments']['probe_tokens']=8
                result=run(c,'cpu');results.append(result)
                self.assertTrue(result['complete']);self.assertEqual(result['tokens_seen'],160)
                self.assertEqual(result['initial_model_sha256'],identity)
                state=torch.load(Path(c['output_dir'])/'last.pt',weights_only=True)
                self.assertEqual(state['config']['model']['execution_schedule'],variant['execution_schedule'])
                routing=json.loads((Path(c['output_dir'])/'routing.json').read_text())
                for depth,row in enumerate(routing['selection_probability'][0]):
                    if variant['execution_schedule'][depth//base['model']['num_layers']]=='A':self.assertTrue(all(v is None for v in row))
                    else:self.assertAlmostEqual(sum(row),2.)
                # Resume enforces the exact stored schedule, even when state keys match.
                wrong=copy.deepcopy(c);wrong['model']['execution_schedule']=list(reversed(variant['execution_schedule']))
                if wrong['model']['execution_schedule']!=c['model']['execution_schedule']:
                    before=(Path(c['output_dir'])/'config.json').read_bytes()
                    with self.assertRaisesRegex(ValueError,'Resume config'):
                        run(wrong,'cpu',resume=Path(c['output_dir'])/'last.pt')
                    self.assertEqual((Path(c['output_dir'])/'config.json').read_bytes(),before)
            self.assertEqual(len({r['data_order_sha256'] for r in results}),1)

if __name__=='__main__':unittest.main()
