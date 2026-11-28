# TokenForge GPU-Accelerated LLM Inference Platform
"""
Continuous batching engine.

Implements iteration-level scheduling where the GPU processes
a dynamic batch that changes composition every decode step.
Requests enter and leave independently, keeping utilization high.

This is a simplified version of the engine powering vLLM, Orca,
and similar production serving systems.
"""

import time
from typing import Optional, Union

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rich.console import Console

from core.config import get_config
from tokenforge.schedulers.base import BaseScheduler, SchedulerRequest
from tokenforge.schedulers import get_scheduler

console = Console()


class ContinuousBatchingEngine:
    """
    Core engine that runs the continuous batching loop.

    The main loop:
    1. Scheduler builds a batch from active + new requests
    2. Engine runs one forward pass for the batch
    3. Each request gets its next token
    4. Finished requests are evicted, new ones admitted
    5. Repeat until all requests are served
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        max_batch_size: int = 8,
        dtype: torch.dtype = torch.float16,
        scheduler: Union[str, BaseScheduler] = "fifo",
    ):
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        cfg = get_config()
        model_name = model_name or cfg.models.small_model

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, device_map="cuda",
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device

        if isinstance(scheduler, str):
            self.scheduler = get_scheduler(scheduler, max_batch_size=max_batch_size)
        else:
            self.scheduler = scheduler

        # Per-request state: maps request_id -> current token sequence
        self._sequences: dict[str, torch.Tensor] = {}


    def submit(self, requests: list[SchedulerRequest]):
        """Submit new requests for processing."""
        pending = {}
        for req in requests:
            if req.request_id in self._sequences or req.request_id in pending:
                raise ValueError(f"Duplicate active request ID {req.request_id}")
            if req.max_new_tokens < 1:
                raise ValueError("max_new_tokens must be positive")
            ids = self.tokenizer.encode(req.prompt, return_tensors="pt")
            if not ids.numel():
                raise ValueError("Each prompt must encode at least one token")
            pending[req.request_id] = ids.to(self.device)
        self._sequences.update(pending)
        self.scheduler.add_requests(requests)

    def step(self) -> int:
        """
        Run one iteration of the continuous batching loop.
        Returns number of tokens generated in this step.
        """
        batch = self.scheduler.schedule()

        if batch.is_empty:
            return 0

        requests = batch.all_requests
        sequences = [self._sequences[req.request_id][0] for req in requests]
        lengths = torch.tensor([seq.numel() for seq in sequences], device=self.device)
        # Full-context recomputation permits admission/removal at every step.
        # Right padding preserves each real token's absolute position.
        padded = torch.nn.utils.rnn.pad_sequence(
            sequences, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        positions = torch.arange(padded.shape[1], device=self.device)
        attention_mask = positions[None, :] < lengths[:, None]
        with torch.inference_mode():
            outputs = self.model(padded, attention_mask=attention_mask, use_cache=False)
            rows = torch.arange(len(requests), device=self.device)
            next_ids = outputs.logits[rows, lengths - 1].argmax(dim=-1)
        # Materialization also waits for device work before recording first-token time.
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (tuple, list)) else [eos])
        for i, (req, token) in enumerate(zip(requests, next_ids.tolist())):
            sequence = torch.cat((sequences[i], next_ids[i:i+1])).unsqueeze(0)
            self._sequences[req.request_id] = sequence
            self.scheduler.mark_token_generated(req.request_id)
            if req.generated_tokens >= req.max_new_tokens or token in eos_ids:
                del self._sequences[req.request_id]
                req.output_text = self.tokenizer.decode(sequence[0], skip_special_tokens=True)
                self.scheduler.mark_completed(req.request_id)
        return len(requests)

    def run_to_completion(self) -> list[SchedulerRequest]:
        """Run until all submitted requests are complete."""
        total_tokens = 0
        total_steps = 0
        start_time = time.monotonic()

        while self.scheduler.has_work:
            tokens = self.step()
            if tokens == 0 and self.scheduler.has_work:
                raise RuntimeError("Scheduler made no progress with requests pending")
            total_tokens += tokens
            total_steps += 1

        elapsed = time.monotonic() - start_time

        console.print(
            f"[dim]  Completed in {total_steps} steps, "
            f"{total_tokens} tokens, {elapsed:.2f}s "
            f"({total_tokens/max(elapsed,1e-9):.1f} tok/s)[/]"
        )

        return self.scheduler.completed_requests

    def cleanup(self):
        self._sequences.clear()
        del self.model, self.tokenizer
        torch.cuda.empty_cache()
