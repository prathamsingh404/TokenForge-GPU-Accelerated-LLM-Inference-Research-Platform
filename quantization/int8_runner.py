# TokenForge GPU-Accelerated LLM Inference Platform
"""
INT8 quantized inference via bitsandbytes.

Uses LLM.int8() — mixed-precision decomposition that keeps outlier
features in FP16 while quantizing the rest to 8-bit. Significant
memory savings with minimal quality loss.
"""

from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from core.config import get_config
from benchmark_engine.inference_bench import make_inference_fn
from benchmark_engine.runner import BenchmarkRunner


def load_int8_model(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = BitsAndBytesConfig(
        load_in_8bit=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        device_map="cuda",
    )
    model.eval()

    # Memory after quantization
    mem_allocated = torch.cuda.memory_allocated() / (1024 ** 2)
    print(f"  Model loaded in INT8: {mem_allocated:.0f} MB GPU memory allocated")

    return model, tokenizer


def run_int8_benchmark(
    model_name: Optional[str] = None,
    prompt: str = "Describe the mechanisms behind neural network backpropagation.",
    max_new_tokens: int = 128,
    batch_size: int = 1,
    num_runs: int = 10,
):
    cfg = get_config()
    model_name = model_name or cfg.models.medium_model

    model, tokenizer = load_int8_model(model_name)
    benchmark_fn = make_inference_fn(model, tokenizer, prompt, max_new_tokens, batch_size)

    runner = BenchmarkRunner(
        name=f"quant-int8-bs{batch_size}",
        phase="quantization",
        model_name=model_name,
        timed_runs=num_runs,
    )

    result = runner.run(
        benchmark_fn=benchmark_fn,
        batch_size=batch_size,
        quantization="int8",
    )

    torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    run_int8_benchmark(num_runs=5)
