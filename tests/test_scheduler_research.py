"""Deterministic policy, cache payload, trace and reporting regressions."""

import json
import math

import pytest
import torch

from tokenforge import Benchmark, WorkloadConfig
from tokenforge.cache.adaptive_eviction import AdaptiveEvictionCache, EvictionPolicy
from tokenforge.cache.compressed import CompressedKVCache
from tokenforge.cache.hierarchical import HierarchicalKVCache
from tokenforge.profiling.interactive import generate_html_report
from tokenforge.schedulers import get_scheduler, list_schedulers
from tokenforge.schedulers.base import SchedulerRequest
from tokenforge.workloads.arrival import burst_arrivals, poisson_arrivals, uniform_arrivals


@pytest.mark.parametrize("name", list_schedulers())
def test_replay_drains_work_and_reproduces_policy(name, tmp_path):
    workload = WorkloadConfig(num_users=2, duration_seconds=.22, arrival_rate=30, arrival_pattern="uniform",
                              output_length_min=1, output_length_max=5, seed=11)
    opts = dict(scheduler=name, step_seconds=.05, max_batch_size=3, max_tokens_in_batch=2)
    bench = Benchmark("unused-checkpoint")
    result = bench.run(workload, **opts)
    planned = {r.request_id: r for r in workload.generate_requests()}
    records = result.extra["request_records"]
    assert result.to_dict() == bench.run(workload, **opts).to_dict()
    assert {r["request_id"] for r in records} == planned.keys()
    assert len(records) == result.num_runs == len(planned)
    assert all(r["tokens"] == planned[r["request_id"]].max_new_tokens for r in records)
    assert all(r["arrival_s"] <= r["first_token_s"] <= r["completion_s"] for r in records)
    elapsed = max(workload.duration_seconds, max(r["completion_s"] for r in records))
    assert result.avg_tokens_per_sec == pytest.approx(sum(r["tokens"] for r in records) / elapsed)
    assert result.peak_tokens_per_sec <= 2 / opts["step_seconds"]
    assert result.phase == "scheduler_simulation" and "gpu_summary" not in result.to_dict()
    result.export_report(tmp_path / "report.html")
    assert "request_records" in (tmp_path / "report.html").read_text()


def test_round_robin_resumes_decode_and_virtual_zero_timestamp():
    scheduler = get_scheduler("round_robin", max_batch_size=1, quantum=1)
    scheduler.clock = lambda: .25
    first, second = [SchedulerRequest(i, "", 3, arrival_time=0.0) for i in ("a", "b")]
    scheduler.add_requests([first, second])
    for req in [first, second]:
        assert scheduler.schedule().prefill_requests == [req]
        scheduler.mark_token_generated(req.request_id)
    assert scheduler.schedule().decode_requests == [first]
    assert first.ttft == .25


def test_empty_invalid_and_piecewise_arrivals():
    assert Benchmark("unused").run(WorkloadConfig(arrival_rate=0)).num_runs == 0
    for generator in (poisson_arrivals, uniform_arrivals):
        for bad in (-1, math.inf, math.nan):
            with pytest.raises(ValueError):
                generator(bad, 1)
    events = burst_arrivals(0, 20, 4, burst_duration=.25, burst_interval=1, seed=13)
    assert events and all(e.timestamp % 1 < .25 for e in events)
    with pytest.raises(ValueError):
        Benchmark("unused").run(step_seconds=0)


def test_packed_snapshot_storage_and_error_bound():
    x = torch.randn((1, 2, 6, 7), generator=torch.Generator().manual_seed(13)).half()
    x[:, :, 0, :] = 0
    with CompressedKVCache(2, 2, 7, recent_window=1, medium_window=2, device="cpu") as cache:
        cache.update(0, x, -x)
        assert cache.get_cache(1) is None
        k, v = cache.get_cache(0)
        for start, stop, qmax in [(0, 3, 7), (3, 5, 127)]:
            orig = x[:, :, start:stop]
            bound = orig.abs().amax(-1, keepdim=True).float() / (2 * qmax) + .002
            for actual, target in [(k, orig), (v, -orig)]:
                assert ((actual[:, :, start:stop] - target).abs().float() <= bound).all()
        assert torch.equal(k[:, :, -1], x[:, :, -1])
        s = cache.get_compression_stats()
        assert (s.int4_entries, s.int8_entries, s.fp16_entries) == (6, 4, 2)
        assert s.total_bytes_compressed == 2 * 2 * (3 * (4 + 2) + 2 * (7 + 2) + 1 * 14)
        assert s.total_bytes_uncompressed == 2 * x.numel() * 2
        cache.update(0, x[:, :, :1, :], x[:, :, :1, :])
        assert cache.get_cache(0)[0].shape == (1, 2, 1, 7)


def test_evict_only_selected_layer_when_capacity_exceeds_active_length():
    x = torch.arange(5).reshape(1, 1, -1, 1).half()
    with AdaptiveEvictionCache(2, 1, 1, max_seq_len=8, budget=3, policy=EvictionPolicy.HEAVY_HITTER,
                               sink_tokens=1, recent_window=1, device="cpu") as cache:
        for layer in (0, 1):
            cache.update(layer, x, -x)
        cache.update_importance(0, torch.tensor([[[[0., 0., 9., 2., 0.]]]]))
        assert cache.maybe_evict(0)
        assert cache.get_cache(0)[0].flatten().tolist() == [0, 2, 4]
        assert torch.equal(cache.get_cache(1)[0], x)
        assert cache.get_stats().total_entries == 8


def test_two_tier_overwrite_oversized_promotion_and_prefetch():
    x = torch.ones(3)
    size = 2 * x.numel() * x.element_size() / 2**20
    cache = HierarchicalKVCache(3, 1, 1, gpu_budget_mb=size, cpu_budget_mb=4 * size, device="cpu")
    cache.store(0, x, x)
    cache.store(0, x * 2, x)
    assert cache.get_summary()["gpu"]["used_mb"] == size
    cache.store(1, x, x)
    cache.store(2, x.repeat(2), x.repeat(2))
    for _ in range(2):
        assert torch.equal(cache.get(2)[0], x.repeat(2))
    worker = cache.prefetch(0)
    worker.join(timeout=5)
    assert not worker.is_alive() and torch.equal(cache.get(0)[0], 2 * x)
    assert cache.get_summary()["gpu"]["entries"] == 1
    assert cache.get_summary()["cpu"]["used_mb"] == 3 * size
    cache.free()
    assert all(t.used_mb == 0 for t in cache.get_tier_stats())


def test_trace_event_list_and_escaping(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps([dict(cat="kernel", name="<example>", dur=0)]))
    report = tmp_path / "trace.html"
    generate_html_report(trace, report, title="<run>")
    content = report.read_text()
    assert "Kernels: 1" in content and "&lt;example&gt;" in content and "&lt;run&gt;" in content


def test_analyze_real_sqlite_rows(tmp_path, monkeypatch, capsys):
    from core.config import get_config
    from core.database import ExperimentDB
    from tokenforge.analyze import run_analysis
    monkeypatch.setattr(get_config(), "db_path", tmp_path / "experiment.db")
    with ExperimentDB() as db:
        experiment = db.create_experiment("fixture", "timing", "model", batch_size=1)
        db.record_metric(experiment, "throughput", 2.125, "tokens/s")
    run_analysis(experiment_id=experiment)
    assert "2.125" in capsys.readouterr().out
    with pytest.raises(ValueError, match="Unknown experiment"):
        run_analysis(experiment_id="missing")
