# TokenForge GPU-Accelerated LLM Inference Platform
"""
FP16 (half-precision) inference runner.

Serves as the baseline for quantization comparisons.
FP16 is the standard precision for inference on modern GPUs —
good balance of speed and numerical fidelity.
"""

from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from core.config import get_config
from benchmark_engine.inference_bench import make_inference_fn
from benchmark_engine.runner import BenchmarkRunner


def load_fp16_model(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="cuda",
    )
    model.eval()

    # Report memory footprint
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"  Model loaded in FP16: {param_bytes / 1024**2:.0f} MB parameters")

    return model, tokenizer


def run_fp16_benchmark(
    model_name: Optional[str] = None,
    prompt: str = "Describe the mechanisms behind neural network backpropagation.",
    max_new_tokens: int = 128,
    batch_size: int = 1,
    num_runs: int = 10,
):
    cfg = get_config()
    model_name = model_name or cfg.models.medium_model

    model, tokenizer = load_fp16_model(model_name)
    benchmark_fn = make_inference_fn(model, tokenizer, prompt, max_new_tokens, batch_size)

    runner = BenchmarkRunner(
        name=f"quant-fp16-bs{batch_size}",
        phase="quantization",
        model_name=model_name,
        timed_runs=num_runs,
    )

    result = runner.run(
        benchmark_fn=benchmark_fn,
        batch_size=batch_size,
        quantization="fp16",
    )

    torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    run_fp16_benchmark(num_runs=5)
