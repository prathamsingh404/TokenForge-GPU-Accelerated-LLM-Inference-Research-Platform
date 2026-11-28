"""Local inference dashboard and experiment log streams."""

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Literal

import pynvml
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from transformers import RepetitionPenaltyLogitsProcessor

from core.config import get_config
from tokenforge.model import TokenForgeModel

app = FastAPI(title="TokenForge Inference Lab")
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
REPORTS = get_config().reports_dir
REPORTS.mkdir(parents=True, exist_ok=True)
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
app.mount("/reports", StaticFiles(directory=REPORTS), name="reports")


class EngineState:
    def __init__(self):
        self.loaded = None
        self.use_kv_cache = True
        self.lock = asyncio.Lock()
        try:
            pynvml.nvmlInit()
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except pynvml.NVMLError:
            self.handle = None


engine = EngineState()


class LoadModelRequest(BaseModel):
    model_id: str = Field(min_length=1)
    quantization: Literal["fp32", "fp16", "int8", "int4"]


@app.post("/api/model/load")
async def load_model(req: LoadModelRequest):
    async with engine.lock:
        if engine.loaded is not None:
            engine.loaded.cleanup()
            engine.loaded = None
        try:
            engine.loaded = await asyncio.to_thread(
                TokenForgeModel.load, req.model_id, quantization=req.quantization,
                device="cuda" if torch.cuda.is_available() else "cpu",
            )
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            raise HTTPException(422, f"Model loading failed: {exc}") from exc
    return {"status": "success", "message": f"Loaded {req.model_id} ({req.quantization})"}


class ToggleOptimizationRequest(BaseModel):
    optimization: Literal["kv_cache"]
    enabled: bool


@app.post("/api/optimization/toggle")
async def toggle_optimization(req: ToggleOptimizationRequest):
    engine.use_kv_cache = req.enabled
    return {"status": "success", "state": req.enabled}


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/api/stats")
async def get_stats():
    loaded = engine.loaded
    gpu = None
    if engine.handle:
        try:
            info = pynvml.nvmlDeviceGetMemoryInfo(engine.handle)
            name = pynvml.nvmlDeviceGetName(engine.handle)
            gpu = dict(name=name.decode() if isinstance(name, bytes) else name,
                       vram_used_mb=info.used / 2**20, vram_total_mb=info.total / 2**20)
        except pynvml.NVMLError:
            pass
    return {"env": dict(pytorch_version=torch.__version__, cuda_version=torch.version.cuda,
                        model=loaded.model_id if loaded else None, quantization=loaded.quantization if loaded else None,
                        chat_template=bool(loaded and loaded.tokenizer.chat_template),
                        kv_cache=engine.use_kv_cache), "gpu": gpu}


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    prompt_format: Literal["auto", "completion"] = "completion"
    max_new_tokens: int = Field(default=128, ge=1)
    temperature: float = Field(default=0.0, ge=0, allow_inf_nan=False)


def sse(payload):
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


@torch.inference_mode()
def decode_step(model, ids, past, use_cache, temperature, penalty_processor=None, history=None):
    outputs = model(ids, past_key_values=past, use_cache=use_cache)
    logits = outputs.logits[:, -1, :]
    if penalty_processor is not None:
        logits = penalty_processor(history, logits)
    if temperature:
        token = torch.multinomial(torch.softmax(logits.float() / temperature, dim=-1), 1)
    else:
        token = logits.argmax(dim=-1, keepdim=True)
    return token.item(), token, outputs.past_key_values if use_cache else None


async def generate_stream(prompt, max_new_tokens, temperature=0.0, prompt_format="completion"):
    async with engine.lock:
        loaded = engine.loaded
        if loaded is None:
            yield sse({"error": "Load a model before generating."})
            return
        use_cache = engine.use_kv_cache
        started = time.perf_counter()
        try:
            tokenizer = loaded.tokenizer
            if prompt_format == "auto" and tokenizer.chat_template:
                inputs = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], tokenize=True,
                    add_generation_prompt=True, return_dict=True, return_tensors="pt",
                )
                ids = inputs["input_ids"].to(loaded.device)
            else:
                ids = tokenizer.encode(prompt, return_tensors="pt").to(loaded.device)
            if ids.shape[-1] == 0:
                raise ValueError("The prompt contains no input tokens")
            past = None
            eos = loaded.model.generation_config.eos_token_id
            if eos is None:
                eos = loaded.tokenizer.eos_token_id
            stop_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
            generated = []
            penalty = getattr(loaded.model.generation_config, "repetition_penalty", None)
            processor = (RepetitionPenaltyLogitsProcessor(penalty)
                         if prompt_format == "auto" and tokenizer.chat_template and penalty and penalty != 1.0
                         else None)
            history = ids
            for step in range(1, max_new_tokens + 1):
                tick = time.perf_counter()
                value, token, past = await asyncio.to_thread(
                    decode_step, loaded.model, ids, past, use_cache, temperature, processor, history,
                )
                now = time.perf_counter()
                generated.append(value)
                # Decode the whole prefix so multi-token UTF-8 sequences and BPE
                # whitespace are rendered exactly as in one-shot tokenizer.decode.
                text = loaded.tokenizer.decode(generated, skip_special_tokens=True)
                yield sse(dict(text=text, token_id=value, step=step,
                               active_throughput=step / (now - started),
                               active_latency_ms=1000 * (now - tick),
                               elapsed_ms=1000 * (now - started)))
                if value in stop_ids:
                    break
                if processor is not None or past is None:
                    history = torch.cat((history, token), dim=-1)
                ids = token if past is not None else history
        except (ValueError, RuntimeError, OSError) as exc:
            yield sse({"error": str(exc)})


@app.post("/api/generate")
async def generate(req: GenerateRequest):
    return StreamingResponse(generate_stream(req.prompt, req.max_new_tokens, req.temperature, req.prompt_format),
                             media_type="text/event-stream")


SUITES = {
    "benchmark_engine": "benchmark_engine.inference_bench",
    "quantization": "quantization.fp16_runner",
    "continuous_batching": "continuous_batching.benchmark",
    "speculative_decoding": "speculative_decoding.benchmark",
    "kv_cache": "kv_cache.benchmark",
    "prefix_caching": "prefix_caching.benchmark",
    "cuda_kernels": "cuda_kernels.benchmark",
    "triton_kernels": "triton_kernels.benchmark",
}


async def stream_benchmark_process(suite):
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-u", "-m", SUITES[suite], stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT, cwd=PROJECT_ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    try:
        async for line in process.stdout:
            yield sse({"output": line.decode(errors="replace").rstrip()})
        status = await process.wait()
        state = "complete" if status == 0 else "failed"
        yield sse({"output": f"[{suite} {state}, exit {status}]", "exit_code": status})
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


@app.get("/api/benchmark/run")
async def run_benchmark(suite: str = "benchmark_engine"):
    if suite not in SUITES:
        raise HTTPException(422, "Unknown benchmark suite")
    return StreamingResponse(stream_benchmark_process(suite), media_type="text/event-stream")


@app.post("/api/profile/run")
async def run_profiler(model_id: str = "gpt2"):
    from profiling.torch_profiler import profile_inference
    from tokenforge.profiling.interactive import generate_html_report
    from tempfile import TemporaryDirectory

    async with engine.lock:
        with TemporaryDirectory() as tmp:
            profile = await asyncio.to_thread(profile_inference, model_name=model_id, output_dir=Path(tmp))
            trace = Path(profile["trace_path"])
            traces = [trace] if trace.is_file() else list(trace.rglob("*.json"))
            if len(traces) != 1:
                raise HTTPException(500, f"Expected one profiler trace, found {len(traces)}")
            await asyncio.to_thread(generate_html_report, str(traces[0]), str(REPORTS / "latest_profile.html"))
    return {"status": "success", "report": "/api/profile/results"}


@app.get("/api/profile/results", response_class=HTMLResponse)
async def profile_results():
    report = REPORTS / "latest_profile.html"
    if not report.exists():
        raise HTTPException(404, "Run a profile first")
    return report.read_text(encoding="utf-8")


@app.get("/api/experiments/compare")
async def compare_experiments(phase: str = "continuous_batching", metric: str = "throughput"):
    from core.database import ExperimentDB
    with ExperimentDB() as db:
        return {"status": "success", "data": db.get_comparison_data(phase, metric)}


@app.post("/api/visualizations/generate")
async def trigger_visualization_generation():
    raise HTTPException(422, "Supply measured data to the plotting APIs, or run a profiler trace.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
