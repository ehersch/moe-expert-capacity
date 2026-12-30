"""The profiling path preserves checkpoint math and restores scoped patches."""
import unittest
from types import SimpleNamespace

import torch

from looped_moe.train import build_model
from looped_moe.screening import fingerprint
from looped_moe.experiments.profile_moe import instrument,summarize_profile


class ProfileMoETest(unittest.TestCase):
    def model(self,sharing='shared',wide=False,narrow=False):
        return build_model(dict(vocab_size=300,context_len=8,num_layers=2,d=16,num_heads=2,
            num_experts=4,active_experts=2,mlp_dim=256 if wide else 128,dropout=0.,
            num_loops=1 if wide or narrow else 2,
            execution_schedule=['AM'] if wide or narrow else ['AM','M'],
            recurrence_unit='block',ffn_sharing=sharing)).eval()

    def test_all_architectures_have_exact_cpu_parity(self):
        torch.set_num_threads(1)
        for model in [self.model(narrow=True),self.model(),self.model('independent'),self.model(wide=True)]:
            x=torch.randint(300,(2,8));before=fingerprint(model.state_dict())
            originals=[m.forward.__func__ for _,m in model.routing_modules()]
            with torch.inference_mode():
                expected=model(x)
                with instrument(model):
                    actual=model(x)
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                torch.testing.assert_close(model(x),expected,rtol=0,atol=0)
            self.assertEqual(fingerprint(model.state_dict()),before)
            self.assertEqual(originals,[m.forward.__func__ for _,m in model.routing_modules()])
            self.assertNotIn('forward',model.embedding.__dict__)
            self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_patches_restore_on_failure_and_training_is_rejected(self):
        model=self.model();model.train()
        with self.assertRaisesRegex(ValueError,'eval inference'):
            with instrument(model):model(torch.randint(300,(1,8)))
        for _,module in model.routing_modules():self.assertNotIn('forward',module.__dict__)
        model.eval();model(torch.randint(300,(1,8)))

    def test_cpu_profile_reports_categories_and_no_fictitious_cuda_time(self):
        model=self.model('independent');x=torch.randint(300,(1,8))
        with torch.inference_mode(),instrument(model):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                model(x)
        summary=summarize_profile(prof,1)
        categories={r['component']:r for r in summary['components']}
        for name in ['attention','routing','expert_selection','token_gather','expert_mlp','scatter','embedding','readout']:
            self.assertIn(name,categories)
            self.assertGreater(categories[name]['cpu_inclusive_ms_per_forward'],0)
            self.assertEqual(categories[name]['device_inclusive_ms_per_forward'],0)
        self.assertEqual(categories['attention']['calls'],2)
        self.assertEqual(categories['routing']['calls'],4)
        self.assertFalse(summary['cuda_activity_available'])
        self.assertEqual(summary['cuda_activity_events_per_forward'],0)

    def test_cuda_user_annotations_do_not_double_count_component_time(self):
        cpu=SimpleNamespace(key='moe_profile/expert_mlp',name='moe_profile/expert_mlp',
            device_type=torch.autograd.DeviceType.CPU,count=3,cpu_time_total=6000.,
            device_time_total=3000.,self_device_time_total=0.)
        gpu=SimpleNamespace(key='moe_profile/expert_mlp',name='moe_profile/expert_mlp',
            device_type=torch.autograd.DeviceType.CUDA,count=3,cpu_time_total=0.,
            device_time_total=9000.,self_device_time_total=9000.)
        fake=SimpleNamespace(key_averages=lambda:[cpu,gpu],events=lambda:[gpu])
        result=summarize_profile(fake,3)
        self.assertEqual(len(result['components']),1)
        self.assertEqual(result['components'][0]['device_inclusive_ms_per_forward'],1.)
        self.assertEqual(result['cuda_activity_events_per_forward'],0.)


if __name__=='__main__':unittest.main()
