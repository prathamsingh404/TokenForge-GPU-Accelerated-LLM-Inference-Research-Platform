"""Opt-in differential tests for the standalone GPU kernels."""
import os
import unittest

import torch
import torch.nn.functional as F


@unittest.skipUnless(os.environ.get("TOKENFORGE_TEST_TRITON"), "set TOKENFORGE_TEST_TRITON=1 for device tests")
class TritonKernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(61401)
        if not torch.cuda.is_available():
            raise RuntimeError("The requested Triton experiment requires a CUDA device")

    def test_vector_add_tail_and_stride(self):
        from triton_kernels.vector_add import add_triton
        a, b = torch.randn(2, 2051, device="cuda")[:, ::2]
        torch.testing.assert_close(add_triton(a, b), a + b)

    def test_matmul_edge_tiles(self):
        from triton_kernels.matmul import matmul_triton
        # Include a third partial GROUP_SIZE_M group and a one-column K tail.
        for m, n, k in [(1, 1, 1), (67, 73, 35), (1031, 78, 65)]:
            a = torch.randn(m, k, device="cuda", dtype=torch.float16)
            b = torch.randn(k, n, device="cuda", dtype=torch.float16)
            torch.testing.assert_close(matmul_triton(a, b), (a.float() @ b.float()).half(), rtol=3e-3, atol=8e-3)

    def test_layernorm_non_power_of_two_and_stride(self):
        from triton_kernels.layernorm import layernorm_triton
        x = torch.randn(7, 202, device="cuda")[:, ::2]
        w, b = torch.randn(2, 202, device="cuda")[:, ::2]
        result = layernorm_triton(x, w, b)
        torch.testing.assert_close(result, F.layer_norm(x, (101,), w, b), rtol=1e-5, atol=2e-6)

    def test_softmax_stability_and_tail(self):
        from triton_kernels.softmax import softmax_triton
        x = 120 * torch.randn(11, 443, device="cuda")
        x = x[:, ::2]
        torch.testing.assert_close(softmax_triton(x), x.softmax(dim=-1), rtol=2e-5, atol=2e-7)

    def test_attention_ragged_tiles_distinct_strides(self):
        from triton_kernels.fused_attention import attention_triton
        for seq in (1, 64, 65, 139):
            q = torch.randn(2, 3, seq, 32, device="cuda", dtype=torch.float16)
            k = torch.randn(2, seq, 3, 32, device="cuda", dtype=torch.float16).transpose(1, 2)
            v = torch.randn(2, 3, seq, 64, device="cuda", dtype=torch.float16)[..., ::2]
            ref = ((q.float() @ k.float().transpose(-1, -2) / (32 ** 0.5)).softmax(-1) @ v.float()).half()
            torch.testing.assert_close(attention_triton(q, k, v), ref, rtol=3e-3, atol=1.5e-3)
