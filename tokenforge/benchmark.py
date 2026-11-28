"""Discrete-event experiments for scheduling synthetic token-service requests."""

from dataclasses import asdict, replace
from html import escape
import json
import math
from pathlib import Path

from core.metrics import BenchmarkResult, compute_latency_stats
from tokenforge.schedulers import get_scheduler
from tokenforge.schedulers.base import SchedulerRequest
from tokenforge.workloads.generator import WorkloadConfig
from tokenforge.workloads.presets import get_preset


class SimulationResult(BenchmarkResult):
    """Rates and latencies use the simulated clock. No accelerator is sampled."""

    def to_dict(self):
        data = super().to_dict()
        for key in ("gpu_summary", "total_energy_joules", "joules_per_token", "tokens_per_watt"):
            data.pop(key, None)
        return data

    def export_report(self, path):
        body = escape(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))
        Path(path).write_text(
            f'<!doctype html><meta charset="utf-8"><title>Scheduler simulation</title>'
            f'<h1>Scheduler simulation</h1><pre>{body}</pre>', encoding="utf-8",
        )

    def compare(self, baseline):
        if baseline.phase != self.phase or baseline.avg_tokens_per_sec <= 0:
            raise ValueError("A nonempty scheduler simulation is required as baseline")
        return self.avg_tokens_per_sec / baseline.avg_tokens_per_sec


class Benchmark:
    """Model and device identify the proposed scenario. The workload runs in virtual time."""

    def __init__(self, model: str, quantization="auto", device="cuda", trust_remote_code=False):
        self.model_id = model
        self.device = device
        self.quantization = quantization
        self.trust_remote_code = trust_remote_code

    def run(self, workload="chatgpt", scheduler="fifo", duration=None, *, step_seconds=0.01, **kwargs):
        """Give each selected request one output token per fixed-duration batch step.

        The arrival horizon limits admission. Service drains all admitted requests.
        The simplified service model excludes prefill, weights, EOS, and device costs.
        """
        if not math.isfinite(step_seconds) or step_seconds <= 0:
            raise ValueError("step_seconds must be positive and finite")
        if isinstance(workload, str):
            config = get_preset(workload)
            config.duration_seconds = 60 if duration is None else duration
        elif isinstance(workload, WorkloadConfig):
            config = workload if duration is None else replace(workload, duration_seconds=duration)
        else:
            raise TypeError("workload must be a preset name or WorkloadConfig")

        requests = config.generate_requests()
        policy = get_scheduler(scheduler, **kwargs)
        # Every simulated step costs one token per selected request.
        effective_size = min(policy.max_batch_size, policy.max_tokens_in_batch)
        policy.max_batch_size = effective_size
        now = 0.0
        policy.clock = lambda: now
        index = 0
        peak_batch = 0
        while index < len(requests) or policy.has_work:
            if not policy.has_work:
                now = max(now, requests[index].arrival_time)
            arriving = []
            while index < len(requests) and requests[index].arrival_time <= now:
                req = requests[index]
                arriving.append(SchedulerRequest(
                    req.request_id, req.prompt, req.max_new_tokens,
                    arrival_time=req.arrival_time, priority=req.priority, deadline_ms=req.deadline_ms,
                ))
                index += 1
            if arriving:
                policy.add_requests(arriving)
            batch = policy.schedule()
            if batch.is_empty:
                raise RuntimeError("Scheduler returned no work for runnable requests")
            peak_batch = max(peak_batch, batch.total_size)
            now += step_seconds
            for req in batch.all_requests:
                policy.mark_token_generated(req.request_id)
                if req.remaining_tokens == 0:
                    policy.mark_completed(req.request_id)

        completed = policy.completed_requests
        records = [
            dict(request_id=r.request_id, arrival_s=r.arrival_time, first_token_s=r.first_token_time,
                 completion_s=r.completion_time, tokens=r.generated_tokens, priority=r.priority,
                 deadline_ms=r.deadline_ms)
            for r in completed
        ]
        elapsed = max(config.duration_seconds, now)
        return SimulationResult(
            experiment_name=f"{self.model_id}_{scheduler}", model_name=self.model_id,
            phase="scheduler_simulation", quantization="not_applicable", batch_size=effective_size,
            avg_tokens_per_sec=sum(r.generated_tokens for r in completed) / elapsed if elapsed else 0.0,
            peak_tokens_per_sec=peak_batch / step_seconds,
            end_to_end_latency=compute_latency_stats([r.total_latency for r in completed]),
            ttft=compute_latency_stats([r.ttft for r in completed]) if completed else None,
            num_runs=len(completed),
            extra=dict(
                clock="virtual_seconds", service_model="one token per request per fixed batch step",
                model_loaded=False, scheduler=scheduler, scheduler_options=kwargs,
                step_seconds=step_seconds, elapsed_virtual_seconds=elapsed,
                workload=asdict(config), request_records=records, scheduler_stats=policy.get_stats(),
            ),
        )
