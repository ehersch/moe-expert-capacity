"""Residual diagnostics are non-destructive; scale controls and masks have exact semantics."""
import json
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from looped_moe.train import build_model
from looped_moe.data import prepare
from looped_moe.screening import fingerprint
from looped_moe.experiments.ablate import forward_intervention,digest
from looped_moe.experiments.residual import diagnose,attention_stats,conditions,run
import test_routing_study


class ResidualTest(unittest.TestCase):
    def model(self,schedule):
        return build_model(dict(vocab_size=300,context_len=8,d=16,num_heads=2,num_layers=2,
            mlp_dim=128,num_experts=4,active_experts=2,dropout=0.,num_loops=len(schedule),execution_schedule=schedule)).eval()

    def test_native_parity_metrics_and_no_weight_updates(self):
        for schedule in [['AM','AM'],['AM','A','A','AM'],['A','AM','A','AM']]:
            model=self.model(schedule);x=torch.randint(300,(2,8));y=torch.randint(300,(2,8))
            before=fingerprint(model.state_dict());expected=model(x)
            actual,data,trace=diagnose(model,x,y)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            self.assertEqual(fingerprint(model.state_dict()),before)
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            self.assertEqual(len(trace),len(schedule)*2+schedule.count('AM')*2)
            self.assertTrue(np.isfinite(data['residual_rms_before']).all())
            for i,event in enumerate(trace):
                if event['branch']=='M':self.assertTrue(np.isnan(data['attention_entropy'][:,i]).all())
                else:
                    self.assertTrue(np.isnan(data['router_entropy'][:,i]).all())
                    self.assertTrue(np.isnan(data['attention_entropy_normalized'][:,i,0]).all())
            np.testing.assert_array_equal(data['boundary_logit_lens_loss'][:,-1],data['token_loss'])
            self.assertTrue(all(len(module._forward_hooks)==0 and len(module._forward_pre_hooks)==0 for module in model.modules()))

    def test_zero_gap_updates_equal_two_full_passes(self):
        model=self.model(['AM','A','A','AM']);x=torch.randint(300,(2,8));y=torch.randint(300,(2,8))
        actual,data,trace=diagnose(model,x,y,alpha=0.,scope='gap')
        with torch.inference_mode():expected,_,_=forward_intervention(model,x,dict(schedule=[True,True]))
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        gap=[i for i,event in enumerate(trace) if event['branch']=='A' and event['loop'] in (1,2)]
        self.assertTrue((data['update_rms'][:,gap]==0).all())
        self.assertTrue((data['update_residual_ratio'][:,gap]==0).all())
        self.assertTrue(np.isnan(data['update_residual_cosine'][:,gap]).all())
        np.testing.assert_allclose(data['gap_rms_ratio'],1.,rtol=0,atol=1e-6)
        np.testing.assert_allclose(data['gap_cosine'],1.,rtol=0,atol=1e-6)
        _,_,control_trace=diagnose(model,x,y,alpha=.5,scope='moe_passes')
        scaled=[e for e in control_trace if e['attention_scale']!=1]
        self.assertEqual(len(scaled),len(gap));self.assertTrue(all(e['loop'] in (0,3) and e['branch']=='A' for e in scaled))

    def test_uniform_attention_entropy_and_exception_cleanup(self):
        model=self.model(['AM','A','A','AM']);module=model.layers[0].attention
        with torch.no_grad():
            module.Q.weight.zero_();module.Q.bias.zero_();module.V.weight.zero_()
        stats=attention_stats(module,torch.randn(2,8,16))
        np.testing.assert_allclose(stats['attention_entropy'][0].detach().numpy(),np.log(np.arange(1,9)),atol=1e-6)
        np.testing.assert_allclose(stats['attention_entropy_normalized'][:,1:].detach().numpy(),1.,atol=1e-6)
        self.assertTrue(torch.isnan(stats['attention_entropy_normalized'][:,0]).all())
        with self.assertRaises((IndexError,RuntimeError)):
            diagnose(model,torch.randint(300,(1,8)),torch.full((1,8),999))
        self.assertTrue(all(len(m._forward_hooks)==0 and len(m._forward_pre_hooks)==0 for m in model.modules()))
        self.assertTrue(all(layer.routing_observer is None for layer in model.layers))

    def test_offline_sweep_uses_fresh_documents_and_completes_all_conditions(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);base=test_routing_study.RoutingStudyTest().fixture(root)
            prepare(base);data_root=root/'data';study=root/'study';(study/'comparison').mkdir(parents=True)
            (study/'study_progress.json').write_text(json.dumps(dict(complete=True)))
            (study/'base.json').write_text(json.dumps(base))
            metadata=json.loads((data_root/'tokens-160/manifest.json').read_text())
            (data_root/'tokens-10000000').mkdir();(data_root/'tokens-10000000/manifest.json').write_text(json.dumps(metadata))
            heldout=json.loads((data_root/'heldout.json').read_text())
            old_docs=[dict(domain=d,document_sha256=rows[1][0]) for d,rows in heldout.items()]
            excluded=[rows[2][0] for rows in heldout.values()];checkpoint_details={}
            for name,ops in [('am_am',['AM','AM']),('am_a_a_am',['AM','A','A','AM']),('aam_aam',['A','AM','A','AM'])]:
                settings={**base['model'],'num_loops':len(ops),'execution_schedule':ops}
                model=build_model(settings);folder=study/name;folder.mkdir()
                torch.save(dict(model=model.state_dict(),config={**base,'model':settings},data_identity=metadata,tokens_seen=160),folder/'last.pt')
                checkpoint_details[name]=dict(checkpoint_sha256=digest(folder/'last.pt'))
            (study/'comparison/manifest.json').write_text(json.dumps(dict(checkpoint_details=checkpoint_details,excluded_discovery_hashes=excluded,documents=old_docs)))
            output=root/'output';progress=run(study,data_root,output,count=1,device='cpu',max_seconds=60)
            self.assertTrue(progress['complete']);self.assertEqual(len(progress['completed_conditions']),11)
            manifest=json.loads((output/'manifest.json').read_text())
            selected={r['document_sha256'] for r in manifest['documents']}
            forbidden=set(excluded)|{r['document_sha256'] for r in old_docs}
            forbidden.update(rows[0][0] for rows in heldout.values())
            self.assertFalse(selected&forbidden)
            for condition in conditions():
                records=json.loads((output/f'{condition["name"]}.json').read_text())['documents']
                self.assertEqual({r['document_sha256'] for r in records},selected)
            self.assertEqual(len({c['name'] for c in conditions()}),11)
            if importlib.util.find_spec('matplotlib') is not None:
                from looped_moe.experiments.plot_residual import render
                analysis=render(output)
                self.assertTrue(analysis['complete'])
                self.assertIsNotNone(analysis['primary_gap_half_scale'])
                self.assertIn('secondary_gap_minus_matched_control_half_scale',analysis)
                self.assertTrue((output/'scaling_effects.png').exists())

if __name__=='__main__':unittest.main()
