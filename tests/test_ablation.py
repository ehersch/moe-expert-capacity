"""Evaluation must preserve baseline behavior, identity pairing and skipped-router semantics."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from looped_moe.experiments.ablate import forward_intervention, sample_documents, summarize, run, digest
from looped_moe.train import build_model
from looped_moe.data import prepare
import test_routing_study


class AblationTest(unittest.TestCase):
    def settings(self):
        return dict(vocab_size=300,context_len=8,num_layers=2,num_loops=3,d=16,num_heads=2,
                    mlp_dim=128,num_experts=4,active_experts=2,dropout=0.)

    def test_baseline_and_skips_are_exact_and_observers_cleaned(self):
        model=build_model(self.settings()).eval();x=torch.randint(300,(2,8));y=torch.randint(300,(2,8))
        original=copy.deepcopy(model.state_dict())
        with torch.inference_mode():
            expected=model(x)
            actual,data,trace=forward_intervention(model,x,dict(name='baseline',schedule=[True]*3,_labels=y),True)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            no_moe,data,_=forward_intervention(model,x,dict(name='none',schedule=[False]*3,_labels=y),True)
            self.assertTrue(np.isnan(data['router_entropy']).all());self.assertTrue((data['selections']==-1).all())
            hidden=model.embedding(x)
            for _ in range(3):
                for layer in model.layers:hidden=hidden+layer.attn_dropout(layer.attention(layer.layer_norm_1(hidden)))
            torch.testing.assert_close(no_moe,model.lm_head(model.final_norm(hidden)),rtol=0,atol=0)
            for p in model.layers:
                self.assertIsNone(p.routing_observer);self.assertIsNone(p.ablated_expert)
            for key,value in original.items():torch.testing.assert_close(value,model.state_dict()[key],rtol=0,atol=0)

    def test_loop_specific_expert_removal_and_cleanup(self):
        model=build_model(self.settings()).eval();x=torch.randint(300,(1,8));calls=[]
        # Record the actual scope seen by the expert layer, without changing computation.
        hook=model.layers[0].register_forward_pre_hook(lambda layer,args:calls.append((layer.current_loop,layer.ablated_expert)))
        with torch.inference_mode():
            forward_intervention(model,x,dict(name='target',schedule=[True]*3,ablation=dict(layer=0,expert=1,loop=1)))
        hook.remove();self.assertEqual(calls,[(0,None),(1,1),(2,None)])
        self.assertIsNone(model.layers[0].ablated_expert)

    def test_sampling_and_paired_bootstrap(self):
        class Encoding:
            ids=list(range(20))
        class Tokenizer:
            def encode(self,*args,**kwargs):return Encoding()
        texts=[f'document {i}' for i in range(8)]
        heldout={'a':[(hashlib.sha256(t.encode()).hexdigest(),t) for t in texts]}
        excluded={heldout['a'][0][0]}
        a=sample_documents(heldout,Tokenizer(),excluded,['a'],count=3,length=8)
        self.assertEqual(a,sample_documents(heldout,Tokenizer(),excluded,['a'],count=3,length=8))
        self.assertFalse(excluded&{r['document_sha256'] for r in a})
        base=[dict(domain='a',document_sha256=str(i),nll_sum=10.,tokens=10,bytes=20) for i in range(3)]
        changed=[{**row,'nll_sum':12.} for row in reversed(base)]
        s=summarize(changed,base)['a']
        self.assertAlmostEqual(s['delta_loss'],.2)
        np.testing.assert_allclose(s['paired_document_bootstrap_delta_loss_95'],[.2,.2])

    def test_offline_evaluation_records_every_document_and_no_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);c=test_routing_study.RoutingStudyTest().fixture(root)
            c['model']['num_loops']=3
            prepare(c);inputs=root/'data';output=root/'evaluation'
            state=dict(config=c,model=build_model(c['model']).state_dict(),
                       data_identity=dict(identity=dict(tokenizer_sha256=digest(inputs/'tokenizer.json')),
                                          domains=[dict(domain=str(i)) for i in range(2)]))
            torch.save(state,inputs/'last.pt')
            heldout=json.loads((inputs/'heldout.json').read_text())
            (inputs/'discovery_protocol.json').write_text(json.dumps(dict(document_sha256=[[rows[0][0]] for rows in heldout.values()])))
            with patch('looped_moe.experiments.ablate.subprocess.run',side_effect=FileNotFoundError):
                result=run(inputs,output,device='cpu',documents=2,targeted=False,timing_repeats=1,max_seconds=30)
            self.assertTrue(result['complete']);self.assertEqual(len(result['completed_conditions']),5)
            manifest=json.loads((output/'manifest.json').read_text());self.assertEqual(len(manifest['documents']),4)
            self.assertEqual(manifest['git_revision'],'uploaded-snapshot')
            self.assertEqual(json.loads((output/'timing.json').read_text())['balanced_rounds'],1)
            a=np.load(output/'skip_middle_moe.npz')
            self.assertTrue((a['selections'][:,1]==-1).all())
            self.assertTrue(np.isnan(a['router_entropy'][:,1]).all())
            self.assertTrue(np.isfinite(a['boundary_loss']).all())
            baseline=json.loads((output/'baseline.json').read_text())
            self.assertTrue(all(r['delta_loss']==0 for r in baseline['summary'].values()))
            restored=torch.load(inputs/'last.pt',weights_only=True)
            for key,value in state['model'].items():torch.testing.assert_close(value,restored['model'][key],rtol=0,atol=0)

if __name__=='__main__':unittest.main()
