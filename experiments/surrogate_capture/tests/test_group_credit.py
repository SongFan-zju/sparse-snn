"""Same current and adjoint, distinct mean-trajectory Jacobians."""
import unittest

import torch

from src.conversion.group_neuron import GroupSequence
from src.conversion.triangular_density_horizon import TriangularDensityHorizonSequence


class TimeCreditTest(unittest.TestCase):
    def test_retraction_and_delayed_charge(self):
        x = torch.tensor([[.70], [-.45], [.60], [.31]], dtype=torch.float64, requires_grad=True)
        theta = x.new_tensor(1.)
        g = x.new_tensor([[0.], [1.], [-1.], [0.]])
        for neuron, expected_y, expected_h in (
            (GroupSequence(theta, 4, 'gn_full_j'), [.75, 0., 0., .5], [0., -1., -1., 0.]),
            (TriangularDensityHorizonSequence(theta, 4), [1., -1., 1., 0.], [-.298, .502, -1., 0.]),
        ):
            with self.subTest(neuron=type(neuron).__name__):
                y = neuron(x)
                h, = torch.autograd.grad(y, x, g)
                torch.testing.assert_close(y[:, 0], x.new_tensor(expected_y))
                torch.testing.assert_close(h[:, 0], x.new_tensor(expected_h))
