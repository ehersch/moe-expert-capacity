"""Depth/width execution, bank independence, initialization and training controls."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from looped_moe.train import build_model,run
from looped_moe.data import prepare
from looped_moe.screening import (backbone_state,configuration,depth_width_initializations,fingerprint)
import test_routing_study


class DepthWidthTest(unittest.TestCase):
    def settings(self,sharing='shared',width=128,wide=False):
        return dict(vocab_size=300,context_len=8,num_layers=2,d=16,num_heads=2,
            num_experts=4,active_experts=2,mlp_dim=width,dropout=0.,
            num_loops=1 if wide else 2,execution_schedule=['AM'] if wide else ['AM','M'],
            recurrence_unit='block',ffn_sharing=sharing)

    def test_block_local_math_gradients_causality_and_execution_order(self):
        for sharing,wide in [('shared',False),('independent',False),('shared',True)]:
            model=build_model(self.settings(sharing,width=256 if wide else 128,wide=wide))
            reference=copy.deepcopy(model);x=torch.randint(300,(2,8))
            calls=[];handles=[]
            for i,layer in enumerate(model.layers):
                handles.append(layer.attention.register_forward_hook(
                    lambda m,a,o,i=i:calls.append(('A',i))))
                handles.append(layer.expert_router[1].register_forward_hook(
                    lambda m,a,o,i=i:calls.append(('M',i))))
            if sharing=='independent':
                for i,layer in enumerate(model.additional_ffns):
                    handles.append(layer.expert_router[1].register_forward_hook(
                        lambda m,a,o,i=i:calls.append(('M2',i))))
            out=model(x,return_router=True)
            for h in handles:h.remove()
            expected_calls=[];hidden=reference.embedding(x);balances=[];zs=[]
            for i,layer in enumerate(reference.layers):
                expected_calls.extend([('A',i),('M',i)])
                hidden,b,z,_=layer(hidden,return_router=True);balances.append(b);zs.append(z)
                if not wide:
                    second=reference.additional_ffns[i] if sharing=='independent' else layer
                    hidden,b,z,_=second(hidden,execute_attention=False,return_router=True)
                    balances.append(b);zs.append(z)
                    expected_calls.append(('M2' if sharing=='independent' else 'M',i))
            self.assertEqual(calls,expected_calls)
            torch.testing.assert_close(out.logits,reference.lm_head(reference.final_norm(hidden)))
            torch.testing.assert_close(out.balance_loss,torch.stack(balances).mean())
            torch.testing.assert_close(out.z_loss,torch.stack(zs).mean())
            torch.testing.assert_close(out.logits,model(x))
            (out.logits.square().mean()+.01*out.balance_loss+.001*out.z_loss).backward()
            for _,branch in model.routing_modules():
                grad=sum(float(p.grad.abs().sum()) for p in branch.experts.parameters() if p.grad is not None)
                self.assertGreater(grad,0.)
            if sharing=='independent':
                self.assertFalse(hasattr(model.additional_ffns[0],'attention'))
                self.assertNotEqual(model.layers[0].experts[0][0].weight.data_ptr(),
                                    model.additional_ffns[0].experts[0][0].weight.data_ptr())
            changed=x.clone();changed[:,4:]=0
            torch.testing.assert_close(model(x)[:,:4],model(changed)[:,:4])
            trace=model.execution_trace()
            self.assertEqual([(v['layer'],v['loop']) for v in trace],
                             [(i,j) for i in range(2) for j in range(1 if wide else 2)])

    def test_parameter_matching(self):
        shared=build_model(self.settings()).parameter_counts()
        deep=build_model(self.settings('independent')).parameter_counts()
        wide=build_model(self.settings(width=256,wide=True)).parameter_counts()
        self.assertGreater(deep['total'],shared['total'])
        self.assertEqual(deep['total']-wide['total'],2*(4*16+(16+1)*4+16))
        self.assertEqual(deep['experts']-wide['experts'],2*4*16)
        # No uncounted independent expert bank in active-parameter reporting.
        self.assertGreater(deep['active_per_token'],shared['active_per_token'])

    def test_matched_backbone_and_full_tiny_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);base=test_routing_study.RoutingStudyTest().fixture(root)
            prepare(base)
            recipe=json.loads(Path('configs/depth_width_pilot.json').read_text())
            recipe.update(token_budget_per_variant=160,probe_documents_per_domain=2,
                checkpoint_interval=2,evaluation_interval=2,training_soft_limit_seconds=60)
            recipe['variants'][2]['model_overrides']['mlp_dim']=2*base['model']['mlp_dim']
            identity=depth_width_initializations(base,recipe,root)
            self.assertEqual(len({v['backbone_sha256'] for v in identity.values()}),1)
            self.assertEqual(len({v['initial_model_sha256'] for v in identity.values()}),3)
            results=[];states={}
            for variant in recipe['variants']:
                name=variant['name'];ident=identity[name]
                initial=torch.load(root/ident['initial_file'],weights_only=True)
                self.assertEqual(fingerprint(backbone_state(initial)),ident['backbone_sha256'])
                c=configuration(base,recipe,variant,root/'data',root/name,
                    root/ident['initial_file'],ident['initial_model_sha256'])
                c['experiments']['probe_tokens']=8
                result=run(c,'cpu');results.append(result)
                self.assertTrue(result['complete']);self.assertEqual(result['tokens_seen'],160)
                state=torch.load(root/name/'last.pt',weights_only=True);states[name]=state
                model=build_model(state['config']['model']);model.load_state_dict(state['model'])
                self.assertEqual(model.parameter_counts(),ident['parameters'])
                routing=json.loads((root/name/'routing.json').read_text())
                for row in routing['selection_probability'][0]:
                    self.assertAlmostEqual(sum(row),base['model']['active_experts'])
                probe=json.loads((root/name/'experiments/protocol.json').read_text())
                self.assertEqual(len(probe['gradient_banks']),len(list(model.routing_modules())))
                if name=='independent_deep':
                    second='additional_ffns.0.expert_router.0.weight'
                    self.assertFalse(torch.equal(initial[second],state['model'][second]))
            self.assertEqual(len({r['data_order_sha256'] for r in results}),1)

    def test_invalid_modes(self):
        for key,value in [('recurrence_unit','invalid'),('ffn_sharing','invalid')]:
            settings=self.settings();settings[key]=value
            with self.assertRaises(ValueError):build_model(settings)
        settings=self.settings('independent',wide=True)
        with self.assertRaises(ValueError):build_model(settings)


if __name__=='__main__':unittest.main()
