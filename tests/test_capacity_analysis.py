"""Probe pooling uses actual counts and distinguishes output proxies from routing."""
import unittest
import numpy as np

from looped_moe.experiments.analyze_capacity_1000 import deduplicate_probes,summarize_probes,group_probe


class CapacityAnalysisTest(unittest.TestCase):
    def test_resume_boundary_probe_duplicates_keep_last_snapshot(self):
        rows=[{'kind':'probe','step':0,'value':'initial'},
              {'kind':'training','step':1},
              {'kind':'probe','step':200,'value':'before'},
              {'kind':'probe','step':200,'value':'after'},
              {'kind':'probe','step':1000,'value':'final'}]
        probes,duplicates=deduplicate_probes(rows)
        self.assertEqual([p['step'] for p in probes],[0,200,1000])
        self.assertEqual(probes[1]['value'],'after')
        self.assertEqual(duplicates,{200:1})

    def test_group_gates_and_rms_pool_by_selected_tokens(self):
        domain=dict(selection_probability=[[.5,.5],[1.,0.]],selection_count=[[5,5],[10,0]],
                    selected_gate_mean=[[.1,.1],[.3,0.]],output_rms=[[2.,1.],[4.,0.]],
                    gated_output_rms=[[.2,.1],[1.2,0.]])
        stats=summarize_probes([{'step':0,'domains':[domain]}])
        group=group_probe(stats,[0])
        self.assertAlmostEqual(group['selection'][0,0],.75)
        self.assertAlmostEqual(group['gate'][0,0],(5*.1+10*.3)/15)
        self.assertAlmostEqual(group['raw_rms'][0,0],np.sqrt((5*4+10*16)/15))
        self.assertAlmostEqual(group['gated_rms'][0,0],np.sqrt((5*.04+10*1.44)/15))
        self.assertAlmostEqual(group['energy_share'][0,0],1.46/1.465)
        self.assertAlmostEqual(group_probe(stats,[0,1])['energy_share'][0,0],1.)
        self.assertAlmostEqual(stats['token_rms'][0,0,0]**2,1.46/2)
