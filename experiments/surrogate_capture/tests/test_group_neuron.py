"""Regression tests for the GN hard event and its backward rules."""
import unittest

import torch

from src.conversion.group_neuron import GROUP_METHODS, GroupSequence, set_gn_adali_epoch


class GroupNeuronTests(unittest.TestCase):
    def test_saturation_redistributes_credit_to_the_following_step(self):
        currents = torch.tensor([[1.03], [.09], [-.15], [.13]], dtype=torch.float64, requires_grad=True)
        threshold = torch.tensor(1., dtype=currents.dtype)
        neuron = GroupSequence(threshold, 4, 'gn_full_j')
        charges = neuron(currents)
        torch.testing.assert_close(charges, torch.tensor([[1.], [0.], [0.], [0.]], dtype=charges.dtype))
        upstream = charges.new_tensor([[0.], [1.], [0.], [0.]])
        local, = torch.autograd.grad(charges, currents, upstream)
        torch.testing.assert_close(local, currents.new_tensor([[.62], [1.], [0.], [0.]]))

    def test_exact_threshold_is_a_positive_event(self):
        currents = torch.tensor([[.125], [-1.], [.5], [1.]])
        expected = torch.tensor([[.25], [0.], [0.], [.5]])
        for method in GROUP_METHODS:
            torch.testing.assert_close(GroupSequence(torch.tensor(1.), 4, method)(currents), expected)

    def test_adali_checkpoint_preserves_the_active_window(self):
        original = GroupSequence(torch.tensor(1.), 4, 'gn_adali')
        restored = GroupSequence(torch.tensor(1.), 4, 'gn_adali')
        set_gn_adali_epoch(original, 40, 160)
        restored.load_state_dict(original.state_dict())
        torch.testing.assert_close(restored.adali_window, original.adali_window, atol=0, rtol=0)
        self.assertLess(restored.adali_window[0].item(), 1.5)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_fused_channel_thresholds_and_gradients(self):
        try:
            import triton  # noqa: F401
        except ImportError:
            self.skipTest('Triton is not installed')
        generator = torch.Generator(device='cuda').manual_seed(2026100321)
        threshold = torch.linspace(.25, 2.5, 9, device='cuda').reshape(1, 9, 1, 1)
        base = torch.randn(20, 9, 7, 5, generator=generator, device='cuda')
        adjoint = torch.randn(base.shape, generator=generator, device='cuda')
        for method in GROUP_METHODS:
            for layout in (torch.contiguous_format, torch.channels_last):
                for dtype in (torch.float32, torch.bfloat16):
                    with self.subTest(method=method, layout=layout, dtype=dtype):
                        inputs = base.to(dtype).contiguous(memory_format=layout).requires_grad_()
                        expected = GroupSequence(threshold, 4, method, use_triton=False)(inputs)
                        actual = GroupSequence(threshold, 4, method)(inputs)
                        self.assertTrue(actual.is_contiguous(memory_format=layout))
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                        expected_grad, = torch.autograd.grad(expected, inputs, adjoint.to(dtype))
                        actual_grad, = torch.autograd.grad(actual, inputs, adjoint.to(dtype))
                        tolerance = 2e-6 if dtype == torch.float32 else 8e-3
                        torch.testing.assert_close(actual_grad, expected_grad, atol=tolerance, rtol=tolerance)


if __name__ == '__main__':
    unittest.main()
