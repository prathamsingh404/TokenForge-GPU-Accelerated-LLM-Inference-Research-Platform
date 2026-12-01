"""Compare the handwritten kernels with PyTorch on a non-default CUDA stream."""

import os

import pytest
import torch
from torch.nn import functional as F

from cuda_kernels.flash_attention import flash_attention, standard_attention
from cuda_kernels.layernorm import layernorm
from cuda_kernels.matmul import matmul_naive, matmul_tiled
from cuda_kernels.softmax import softmax
from cuda_kernels.vector_add import vector_add


pytestmark = pytest.mark.skipif(
    os.environ.get("TOKENFORGE_TEST_CUDA_KERNELS") != "1", reason="requires a CUDA compiler and GPU",
)


@pytest.fixture
def stream():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        yield
    stream.synchronize()


def test_vector_tail_and_empty(stream):
    a, b = torch.randn(2, 1030, device="cuda")[:, ::2]
    torch.testing.assert_close(vector_add(a, b), a + b)
    assert vector_add(a[:0], b[:0]).shape == (0,)


@pytest.mark.parametrize("operation", [matmul_naive, matmul_tiled])
def test_matmul_rectangular_tail(stream, operation):
    a = torch.randn(17, 38, device="cuda")[:, ::2]
    b = torch.randn(19, 31, device="cuda")
    torch.testing.assert_close(operation(a, b), (a.double() @ b.double()).float(),
                               rtol=2e-5, atol=1e-5)


def test_softmax_wide_and_extreme(stream):
    x = 100 * torch.randn(11, 2051, device="cuda")
    torch.testing.assert_close(softmax(x), x.softmax(dim=-1), atol=1e-6, rtol=1e-5)


def test_layernorm_non_power_of_two(stream):
    x = torch.randn(7, 2051, device="cuda")
    w, b = torch.randn(2, 2051, device="cuda")
    torch.testing.assert_close(layernorm(x, w, b, 0.001), F.layer_norm(x, (2051,), w, b, 0.001))


def test_attention_partial_tile(stream):
    q, k, v = torch.randn(3, 35, 21, device="cuda")
    expected = standard_attention(q.double(), k.double(), v.double()).float()
    torch.testing.assert_close(flash_attention(q, k, v), expected, atol=3e-6, rtol=1e-5)
