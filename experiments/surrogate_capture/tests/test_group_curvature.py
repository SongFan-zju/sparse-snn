import math
import unittest

import torch

from src.conversion.group_curvature import GroupCurvatureController, diagonal_curvature_vjp
from src.conversion.group_neuron import full_j_vjp, hard_group


def expected_cost(currents, delta, gradient, hard, diagonal, strength):
    low, high = -.5 * delta, 1.5 * delta
    cuts = [low, high]
    prefix = 0.
    for time, current in enumerate(currents):
        prefix += current
        cuts.extend(k * delta - prefix for k in range(1, 4 * (time + 1) + 1)
                    if low < k * delta - prefix < high)
    cuts = sorted(set(cuts))

    def cdf(phase):
        z = phase / delta
        return .5 * (z + .5)**2 if z <= .5 else 1 - .5 * (1.5 - z)**2

    expectation = 0.
    for left, right in zip(cuts, cuts[1:]):
        voltage = (left + right) / 2
        cost = 0.
        for current, g, center, h in zip(currents, gradient, hard, diagonal):
            voltage += current
            count = min(4, max(0, math.floor(voltage / delta)))
            q = count * delta
            voltage -= q
            cost += g * q + strength * .5 * h * (q - center)**2
        expectation += (cdf(right) - cdf(left)) * cost
    return expectation


class GroupCurvatureTests(unittest.TestCase):
    def test_moment_vjp_matches_finite_difference(self):
        currents = torch.randn(4, 20, dtype=torch.float64, generator=torch.Generator().manual_seed(42)) * .6
        currents[:, 0] = torch.tensor([1.03, .09, -.15, .13])
        currents[:, 1] = torch.tensor([-.24, -.31, .82, .51])
        delta = currents.new_tensor(.25)
        gradient = currents.new_tensor([.2, -.5, 1.7, .37])[:, None].expand_as(currents)
        diagonal = currents.new_tensor([.31, .83, 1.4, 1.2])[:, None].expand_as(currents)
        hard, _ = hard_group(currents, delta)
        actual = diagonal_curvature_vjp(currents, delta, gradient, hard, diagonal, .7)
        expected = torch.empty_like(actual)
        eps = 1e-6
        for neuron, trace in enumerate(currents.T):
            for j in range(len(trace)):
                plus, minus = trace.tolist(), trace.tolist()
                plus[j] += eps
                minus[j] -= eps
                args = (.25, gradient[:, neuron].tolist(), hard[:, neuron].tolist(),
                        diagonal[:, neuron].tolist(), .7)
                expected[j, neuron] = (expected_cost(plus, *args) - expected_cost(minus, *args)) / (2 * eps)
        torch.testing.assert_close(actual, expected, atol=2e-8, rtol=2e-8)
        torch.testing.assert_close(diagonal_curvature_vjp(currents, delta, gradient, hard, diagonal, 0.),
                                   full_j_vjp(currents, delta, gradient), atol=2e-12, rtol=2e-12)

    def test_probe_rng_resume(self):
        controller = GroupCurvatureController(1., 42)
        logits = torch.arange(20).reshape(4, 5).float()
        controller.probe_root(logits)
        saved = controller.get_probe_rng_state()
        expected = controller.probe_root(logits)
        other = GroupCurvatureController(1., 42)
        other.set_probe_rng_state(saved)
        torch.testing.assert_close(other.probe_root(logits), expected, atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_triton_moment_vjp(self):
        from src.conversion.group_curvature_triton import corrected_vjp
        from src.conversion.group_neuron_triton import hard_forward

        rng = torch.Generator(device='cuda').manual_seed(42)
        threshold = torch.linspace(.3, 1.2, 5, device='cuda').reshape(1, 5, 1, 1)
        values = [torch.randn(12, 5, 3, 7, generator=rng, device='cuda') for _ in range(3)]
        for dtype in (torch.float32, torch.bfloat16):
            for memory in (torch.contiguous_format, torch.channels_last):
                with self.subTest(dtype=dtype, memory=memory):
                    current, gradient, probe = [v.to(dtype).contiguous(memory_format=memory) for v in values]
                    hard = hard_forward(current, threshold, 4)
                    seq = [v.float().unflatten(0, (4, -1)) for v in (current, gradient, hard, probe)]
                    expected = diagonal_curvature_vjp(
                        seq[0], threshold / 4, seq[1], seq[2], seq[3].square(), .7
                    ).flatten(0, 1).to(dtype)
                    result = corrected_vjp(current, threshold, gradient, hard, probe, .7)
                    tolerance = 3e-6 if dtype == torch.float32 else 8e-3
                    torch.testing.assert_close(result, expected, atol=tolerance, rtol=tolerance)


if __name__ == '__main__':
    unittest.main()
