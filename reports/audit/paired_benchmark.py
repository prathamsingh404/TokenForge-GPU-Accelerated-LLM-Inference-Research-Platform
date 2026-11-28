"""Run from an installed TokenForge checkout. Writes one JSON document to stdout."""
import json
import math
import random
import statistics
import time

import torch
from benchmark_engine.inference_bench import make_inference_fn
from tokenforge.environment import EnvironmentManifest
from tokenforge.model import TokenForgeModel

MODEL = "EleutherAI/gpt-neo-125m"
REVISION = "21def0189f5705e2521767faed922f1f15e7d7db"
PROMPTS = ["The capital of France is", "A transformer processes a sequence of tokens by",
           "In Python, the purpose of a for loop is"]
BUDGET = 12
BLOCKS = 6
SEED = 90517


def reference(model, inputs, pad_id, use_cache):
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=BUDGET, do_sample=False,
                                pad_token_id=pad_id, use_cache=use_cache)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return output[0, inputs["input_ids"].shape[1]:].tolist(), elapsed


def summarize(rows, treatment):
    reference_times = {r["block"]: r["seconds"] for r in rows if r["method"] == "hf_cached"}
    ratios = [math.log(reference_times[r["block"]] / r["seconds"])
              for r in rows if r["method"] == treatment]
    rng = random.Random(SEED)
    boot = sorted(math.exp(statistics.mean(rng.choices(ratios, k=len(ratios)))) for _ in range(10000))
    return dict(reference_over_treatment_geomean=math.exp(statistics.mean(ratios)),
                paired_block_bootstrap_95=[boot[250], boot[9749]])


def main():
    loaded = TokenForgeModel.load(MODEL, device="cuda", quantization="fp16", revision=REVISION)
    tok, model = loaded.tokenizer, loaded.model
    rng = random.Random(SEED)
    rows = []
    methods = ["hf_cached", "hf_uncached", "tokenforge_cached"]

    def run(method, prompt, inputs, measured):
        if method == "tokenforge_cached":
            timing = measured()
            ids, elapsed = timing.output_token_ids[0], timing.total_time_s
        else:
            ids, elapsed = reference(model, inputs, tok.pad_token_id, method == "hf_cached")
        return dict(method=method, prompt=prompt, token_ids=ids, seconds=elapsed,
                    tokens_per_second=len(ids) / elapsed, text=tok.decode(ids))

    for block in range(BLOCKS):
        prompt = PROMPTS[block % len(PROMPTS)]
        inputs = tok([prompt], padding=True, return_tensors="pt").to(loaded.device)
        measured = make_inference_fn(model, tok, prompt, BUDGET)
        if block == 0:
            for method in methods:
                run(method, prompt, inputs, measured)
        order = rng.sample(methods, len(methods))
        for position, method in enumerate(order):
            rows.append(dict(block=block, position=position, **run(method, prompt, inputs, measured)))

    for row in rows:
        ref = next(r for r in rows if r["block"] == row["block"] and r["method"] == "hf_cached")
        row["matches_cached_reference"] = row["token_ids"] == ref["token_ids"]
    manifest = EnvironmentManifest.capture(MODEL, "fp16", dict(
        revision=REVISION, max_new_tokens=BUDGET, blocks=BLOCKS, order_seed=SEED,
        batch_size=1, warmup="one execution per method before timed blocks",
    )).to_dict()
    print(json.dumps(dict(environment=manifest, rows=rows,
                          summary={m: summarize(rows, m) for m in methods[1:]}), indent=2))


if __name__ == "__main__":
    main()
