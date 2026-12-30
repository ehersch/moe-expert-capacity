"""Exploratory comparisons preserve observed checkpoints and valid JS distances."""
import unittest
import numpy as np
from looped_moe.experiments.discover_capacity_routing import js_distance,nearest_checkpoint


class RoutingDiscoveryTest(unittest.TestCase):
    def test_js_distance_zero_for_identical_and_one_for_disjoint(self):
        self.assertAlmostEqual(float(js_distance([.5,.5],[.5,.5])),0.)
        self.assertAlmostEqual(float(js_distance([1.,0.],[0.,1.])),1.)

    def test_js_distance_is_symmetric_and_keeps_bank_axes(self):
        a=np.array([[[.25,.75],[.5,.5]]]);b=np.array([[[.6,.4],[.8,.2]]])
        result=js_distance(a,b)
        self.assertEqual(result.shape,(1,2))
        np.testing.assert_allclose(result,js_distance(b,a))
        self.assertTrue((result>=0).all())

    def test_quality_matching_selects_real_checkpoint_and_breaks_ties_early(self):
        scores={100:2.1,200:1.9,300:1.8}
        self.assertEqual(nearest_checkpoint(scores,2.),100)
        self.assertEqual(nearest_checkpoint(scores,1.81),300)
        self.assertIn(nearest_checkpoint(scores,1.85),scores)


if __name__=='__main__':
    unittest.main()
