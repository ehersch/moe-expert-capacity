"""Selection entropy is normalized by top-k and is separate from softmax entropy."""
import unittest
import numpy as np
from looped_moe.experiments.compare_capacity_routing import assignment_entropy,domain_js


class RoutingComparisonTest(unittest.TestCase):
    def test_uniform_assignment_distribution_has_four_bits(self):
        np.testing.assert_allclose(assignment_entropy(np.full((5,8,16),.25)),4.)

    def test_always_selecting_the_same_four_has_two_bits(self):
        freq=np.zeros(16);freq[:4]=1
        self.assertAlmostEqual(float(assignment_entropy(freq)),2.)

    def test_identical_dataset_distributions_have_zero_js(self):
        freq=np.zeros((5,8,16));freq[:,:,:4]=1
        np.testing.assert_allclose(domain_js(freq),0.)

    def test_disjoint_dataset_assignments_have_two_bits_js(self):
        freq=np.zeros((4,2,16))
        for domain in range(4):freq[domain,:,domain*4:(domain+1)*4]=1
        np.testing.assert_allclose(domain_js(freq),2.)


if __name__=='__main__':
    unittest.main()
