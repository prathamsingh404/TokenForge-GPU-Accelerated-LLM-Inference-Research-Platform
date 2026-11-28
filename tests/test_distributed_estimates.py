"""Compare analytical accounting to hand-computable one-stage and one-expert controls."""
import os

import pytest
import torch
from torch import nn

from tokenforge.distributed.expert_parallel import ExpertParallelSimulator
from tokenforge.distributed.pipeline_parallel import PipelineParallelSimulator


@pytest.mark.skipif(not os.getenv("TOKENFORGE_GPU_TEST_MODEL"), reason="opt-in CUDA experiment")
def test_one_device_accounting():
    # Seeded small operators intentionally isolate scheduling arithmetic.
    class Block(nn.Linear):
        pass

    body = nn.Sequential(Block(8, 8), Block(8, 8)).half().cuda().eval()
    stats = PipelineParallelSimulator(body, pp_degree=1, num_microbatches=2).run(
        seq_len=3, batch_size=4, warmup_iters=1, timed_iters=2)
    assert stats.total_time_ms > 0
    assert stats.actual_speedup == pytest.approx(1.0)
    assert stats.bubble_ratio == pytest.approx(0.0)

    expert = ExpertParallelSimulator(num_experts=1, experts_per_token=1, ep_degree=1,
                                     expert_hidden_size=8, expert_intermediate_size=16)
    result = expert.run(seq_len=4, batch_size=2, warmup_iters=1, timed_iters=2)
    assert result.all_to_all_bytes == result.coefficient_of_variation == 0
    assert result.compute_time_ms > 0 and result.compute_time_ms == result.total_time_ms
