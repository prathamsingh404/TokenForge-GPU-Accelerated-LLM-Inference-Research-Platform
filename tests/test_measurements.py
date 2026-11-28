from types import SimpleNamespace

import pytest
import torch

from benchmark_engine.runner import BenchmarkRunner
from core.generation import generated_rows
from core.metrics import compute_latency_stats
from profiling.roofline import RooflinePoint
from tokenforge.model_registry import detect_architecture


def test_percentiles_interpolate_small_samples():
    stats = compute_latency_stats([1, 9])
    assert stats.p50 == stats.median == 5
    assert stats.p95 == pytest.approx(8.6)
    assert stats.p99 < stats.max


def test_generated_tokens_include_first_eos_even_when_pad_equals_eos():
    output = torch.tensor([[0, 5, 7, 0, 0], [0, 5, 3, 4, 1]])
    assert generated_rows(output, 2, [0, 1]) == [[7, 0], [3, 4, 1]]
    assert generated_rows(output[:1], 2, None) == [[7, 0, 0]]


def test_runner_respects_zero_warmup_and_rejects_zero_samples():
    runner = BenchmarkRunner("x", "y", "z", 0, 1, 0)
    assert runner.warmup_runs == runner.cooldown_seconds == 0
    with pytest.raises(ValueError):
        BenchmarkRunner("x", "y", "z", timed_runs=0)


def test_declared_head_dimension_and_roofline_ridge():
    config = SimpleNamespace(hidden_size=256, num_attention_heads=8, head_dim=64)
    assert detect_architecture("fixture", config).head_dim == 64
    point = RooflinePoint("fixture", 200, 10, 2)
    assert point.predicted_memory_bound(30)
    assert not point.predicted_memory_bound(15)


def test_partial_recording_rolls_back_whole_experiment(tmp_path):
    from core.database import ExperimentDB
    import sqlite3

    with ExperimentDB(tmp_path / "test.sqlite") as db:
        with pytest.raises(sqlite3.IntegrityError), db.transaction():
            eid = db.create_experiment("one", "inference", "local")
            db.record_metric(eid, "invalid", None)
        assert db.list_experiments() == []


def test_energy_integrates_timestamped_samples_and_marks_absent_readings():
    from core.gpu_monitor import GPUMonitor, GPUSnapshot
    from dataclasses import replace

    monitor = GPUMonitor()
    assert monitor.summarize() is None
    first = GPUSnapshot(0, 2, 4, 40, 10, 1200, 0)
    monitor._snapshots = [first]
    assert monitor.summarize().energy_joules is None
    monitor._snapshots.append(replace(first, timestamp=2, power_draw_w=30))
    assert monitor.summarize().energy_joules == 40
    monitor._snapshots.append(replace(first, timestamp=3, power_draw_w=None))
    assert monitor.summarize().energy_joules is None
    assert monitor.summarize().avg_power_w is None
