"""Triton kernels for VGG's nonoverlapping 2x2 average pools in channels-last layout."""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _pool(source, result, size, height: tl.constexpr, width: tl.constexpr,
          channels: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    col = index // channels % (width // 2)
    row = index // (channels * (width // 2)) % (height // 2)
    batch = index // (channels * (width // 2) * (height // 2))
    offset = ((batch * height + row * 2) * width + col * 2) * channels + index % channels
    a = tl.load(source + offset, index < size, other=0).to(tl.float32)
    b = tl.load(source + offset + channels, index < size, other=0).to(tl.float32)
    c = tl.load(source + offset + width * channels, index < size, other=0).to(tl.float32)
    d = tl.load(source + offset + (width + 1) * channels, index < size, other=0).to(tl.float32)
    tl.store(result + index, ((a + b) + c + d) * .25, index < size)


@triton.jit
def _unpool(gradient, result, size, height: tl.constexpr, width: tl.constexpr,
            channels: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    col = index // channels % width
    row = index // (channels * width) % height
    batch = index // (channels * width * height)
    offset = ((batch * (height // 2) + row // 2) * (width // 2)
              + col // 2) * channels + index % channels
    g = tl.load(gradient + offset, index < size, other=0).to(tl.float32)
    tl.store(result + index, g * .25, index < size)


class _AveragePool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, output_bf16):
        batch, channels, height, width = x.shape
        ctx.input_shape = x.shape
        dtype = torch.bfloat16 if output_bf16 else x.dtype
        result = torch.empty((batch, channels, height // 2, width // 2),
                             device=x.device, dtype=dtype, memory_format=torch.channels_last)
        _pool[(triton.cdiv(result.numel(), 512),)](
            x, result, result.numel(), height, width, channels, 512, enable_fp_fusion=False)
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        _, channels, height, width = ctx.input_shape
        result = torch.empty(ctx.input_shape, device=gradient.device, dtype=torch.float32,
                             memory_format=torch.channels_last)
        gradient = gradient.contiguous(memory_format=torch.channels_last)
        _unpool[(triton.cdiv(result.numel(), 512),)](
            gradient, result, result.numel(), height, width, channels, 512, enable_fp_fusion=False)
        return result, None


def avg_pool_2x2(x, layer, *, output_bf16=False):
    """Fall back to the native operator outside the optimized training layout."""
    if (x.is_cuda and x.dtype == torch.float32 and x.ndim == 4 and 0 < x.numel() <= 2**31 - 512
            and x.is_contiguous(memory_format=torch.channels_last)
            and x.shape[-2] % 2 == x.shape[-1] % 2 == 0
            and layer.kernel_size in (2, (2, 2))
            and layer.stride in (2, (2, 2)) and layer.padding in (0, (0, 0))
            and not layer.ceil_mode and layer.divisor_override is None):
        return _AveragePool.apply(x, output_bf16)
    return layer(x)
