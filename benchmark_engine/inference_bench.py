# TokenForge GPU-Accelerated LLM Inference Platform
"""
End-to-end inference benchmarks.

Measures throughput (tokens/sec), time-to-first-token (TTFT),
and end-to-end latency for full generation runs. This is the
primary benchmark that most users care about.
"""

from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from core.generation import generated_rows, timed_generate
from core.config import get_config
from core.metrics import TimingResult
from benchmark_engine.runner import BenchmarkRunner


def load_model_and_tokenizer(
    model_name: str,
    dtype: torch.dtype = torch.float16,
    device: str = "cuda",
    revision: Optional[str] = None,
):
    """Load a model and tokenizer with the given precision."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype, revision=revision,
        device_map=device,
    )
    model.eval()
    return model, tokenizer


def make_inference_fn(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 128,
    batch_size: int = 1,
):
    """
    Create a benchmark callable that runs one inference iteration.

    Returns a function that produces a TimingResult on each call.
    """
    device = next(model.parameters()).device

    if batch_size < 1 or max_new_tokens < 1 or not prompt.strip():
        raise ValueError("Provide a nonempty prompt, positive batch size and positive token budget")
    inputs = tokenizer([prompt] * batch_size, return_tensors="pt", padding=True).to(device)
    input_length = inputs["input_ids"].shape[1]
    limit = getattr(model.config, "max_position_embeddings", None)
    if limit and input_length + max_new_tokens > limit:
        raise ValueError(f"Prompt plus generation budget exceeds model context {limit}")
    input_count = int(inputs["attention_mask"].sum().item())

    def run_iteration() -> TimingResult:
        outputs, total_time, ttft = timed_generate(
            model, inputs, max_new_tokens=max_new_tokens,
            do_sample=False, pad_token_id=tokenizer.pad_token_id,
        )
        rows = generated_rows(outputs, input_length, model.generation_config.eos_token_id)
        return TimingResult(
            total_time_s=total_time, time_to_first_token_s=ttft,
            tokens_generated=sum(map(len, rows)), input_tokens=input_count,
            output_token_ids=rows,
        )

    return run_iteration


def run_inference_benchmark(
    model_name: Optional[str] = None,
    prompt: str = "Explain the concept of attention mechanisms in transformer architectures.",
    max_new_tokens: int = 128,
    batch_size: int = 1,
    num_runs: int = 10,
    warmup: int = 3,
    quantization: str = "fp16",
    revision: Optional[str] = None,
    output_dir: Optional[Path] = None,
    save_to_db: bool = True,
):
    """
    Run a full inference benchmark with GPU monitoring.

    This is the high-level entry point that most experiment scripts call.
    """
    cfg = get_config()
    model_name = model_name or cfg.models.medium_model

    from tokenforge.model import TokenForgeModel
    if num_runs < 1 or warmup < 0:
        raise ValueError("Timed runs must be positive and warmup nonnegative")
    loaded = TokenForgeModel.load(model_name, quantization=quantization, device="cuda", revision=revision)
    model, tokenizer = loaded.model, loaded.tokenizer
    inference_fn = make_inference_fn(
        model, tokenizer, prompt,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )

    runner = BenchmarkRunner(
        name=f"inference-{quantization}-bs{batch_size}",
        phase="inference",
        model_name=model_name,
        warmup_runs=warmup,
        timed_runs=num_runs,
    )

    result = runner.run(
        benchmark_fn=inference_fn,
        batch_size=batch_size,
        quantization=quantization,
        save_to_db=save_to_db, output_dir=output_dir,
        extra_params={
            "prompt": prompt, "max_new_tokens": max_new_tokens,
            "revision": getattr(model.config, "_commit_hash", None) or revision,
            "backend": "transformers.generate", "do_sample": False,
            "observed_dtype": str(model.dtype),
        },
    )

    # Cleanup
    del model, tokenizer
    torch.cuda.empty_cache()

    return result


if __name__ == "__main__":
    run_inference_benchmark(num_runs=5, warmup=2)
