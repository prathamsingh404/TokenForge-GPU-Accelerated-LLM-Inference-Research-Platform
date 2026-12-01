"""Launch the device portions of the CUDA extensions using an optional CuPy runtime."""

from functools import cache
from importlib.util import find_spec

import numpy as np
import torch


@cache
def use_nvrtc():
    return find_spec("cupy") is not None


def fp32(tensor):
    return tensor.float().cuda().contiguous()


def reduction_threads(width):
    return min(1024, 1 << (width - 1).bit_length())


@cache
def _kernel(source, name):
    import cupy
    return cupy.RawKernel(source, name, backend="nvrtc")


def launch(source, name, grid, block, tensors, scalars, shared_bytes=0):
    import cupy

    if any(t.numel() > np.iinfo(np.int32).max for t in tensors):
        raise ValueError("CUDA kernels use 32-bit element indices")
    device = tensors[0].device
    stream = torch.cuda.current_stream(device)
    with cupy.cuda.Device(device.index), cupy.cuda.Stream.from_external(stream):
        arrays = tuple(cupy.from_dlpack(t.detach()) for t in tensors)
        values = tuple(np.float32(s) if isinstance(s, float) else np.int32(s) for s in scalars)
        _kernel(source, name)(grid, block, arrays + values, shared_mem=shared_bytes)
