# TokenForge

TokenForge is a Python laboratory for measuring causal language model inference and studying batching, caches and scheduling. The single-prompt CLI runs pretrained Hugging Face models on a CUDA GPU. The workload CLI runs a discrete-event scheduler simulation. Its time unit is a virtual second.

## Run a measured experiment

The audit used Windows 11, an RTX 5050 Laptop GPU, Python 3.13.15, CUDA-enabled PyTorch 2.13.0 and Transformers 5.6.2. The following PowerShell commands reproduce the tested environment using uv and the pinned Windows dependency list. The CUDA wheel requires a compatible NVIDIA driver.

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match -r reports/audit/windows-requirements.txt
uv pip install --python .venv/Scripts/python.exe --no-deps -e .
$env:TOKENFORGE_DB = "experiments/local.sqlite"
.venv/Scripts/tokenforge.exe info
.venv/Scripts/tokenforge.exe benchmark --model EleutherAI/gpt-neo-125m --revision 21def0189f5705e2521767faed922f1f15e7d7db --prompt "The capital of France is" --quantization fp16 --max-tokens 8 --warmup 2 --num-runs 5 --output experiments/local --json-only
```

The first online invocation downloads the tokenizer and checkpoint. A local snapshot path also works. JSON contains each timed generation, token IDs, timestamps, device and software versions, precision, sample counts and the experiment ID when SQLite persistence is enabled. Model loading, tokenization and detokenization fall outside the generation timer. Add `--no-db` for a JSON-only persistence policy. `setup_env.py` checks the active installation. `TOKENFORGE_DATA_DIR` selects the root for reports, traces and experiment outputs.

## Ask a model a question locally

Start the dashboard with `.venv/Scripts/tokenforge.exe dashboard`, open the printed local URL, and select **Open workbench**. Choose **Qwen/Qwen2.5-0.5B-Instruct** in FP16, click **Load model**, enter a question, and click **Generate text**. **HuggingFaceTB/SmolLM2-360M-Instruct** is a smaller alternative. The first load downloads the weights to your Hugging Face cache. To run offline afterward, set `HF_HUB_OFFLINE=1` before starting the server, or enter a downloaded snapshot directory in Model setup.

The console formats each question with the checkpoint’s chat template when available. Each submission is independent. Base models such as GPT-Neo continue the text you enter. The generation API accepts `"prompt_format": "auto"` for the console behavior and defaults to raw completion for benchmark clients.

## Other entry points

To run the handwritten CUDA benchmarks with the tested CUDA 13.0 PyTorch wheel, install the optional runtime compiler dependencies in the same environment. The dashboard's **CUDA kernels** suite and the module command below compile the same device code. CuPy uses NVIDIA NVRTC when installed. Environments using the existing PyTorch C++ extension build require Ninja, nvcc, and a compatible host C++ compiler.

```powershell
uv pip install --python .venv/Scripts/python.exe "cupy-cuda13x>=14,<15" "nvidia-cuda-runtime>=13.0,<13.1" "nvidia-cuda-crt>=13.0,<13.1"
.venv/Scripts/python.exe -m cuda_kernels.benchmark
```

```powershell
.venv/Scripts/tokenforge.exe benchmark --workload coding --scheduler round_robin --duration 2 --num-users 10 --batch-size 4 --output experiments/simulation
.venv/Scripts/tokenforge.exe profile --model EleutherAI/gpt-neo-125m --depth kernel --max-tokens 4 --output experiments/traces
.venv/Scripts/tokenforge.exe dashboard
.venv/Scripts/python.exe -m pytest tests -q
```

`Benchmark.run` provides the scheduler simulation in Python. `TokenForgeModel.load` and the dashboard provide direct inference. Continuous batching, prefix caching, speculative decoding, quantization comparisons, and CUDA/Triton kernels have their own experimental modules. The [architecture and validation report](reports/audit/assessment.md) maps those entry points and their dependencies. The historical SQLite file contains two upstream runs. The PNGs at the top level of `reports/` illustrate concepts with synthetic data.

## Results and reproducibility

The original README reported a 6.33× speedup on an RTX 4090 and a 2.58× cache compression ratio at 32k context. The upstream artifacts do not substantiate either result. For the repaired checkout, see the [audit and reproduction commands](reports/audit/assessment.md), [raw paired GPU runs](reports/audit/evidence/paired.json) and [prior-art comparison](reports/audit/prior-art.md). The comparison uses a public GPT-Neo checkpoint and short prompts. It measures generation and instrumentation on a single GPU. Long-context quality, production throughput and tail latency require separate experiments.

## Enabling the CUDA kernel tests

Set `TOKENFORGE_TEST_CUDA_KERNELS=1` in the CUDA environment before running `python -m pytest -q tests/test_cuda_kernels.py`. All six tests passed on an RTX 5050 Laptop GPU. The CPU workflow runs measurement and scheduling checks without compiling CUDA. A skipped GPU suite provides no kernel correctness evidence.

## Reproducing precision-sensitive prefix reuse

Set `TOKENFORGE_TEST_MODEL` to a local checkpoint directory and run `python -m pytest -s tests/test_inference_algorithms.py -k real_pretrained`. The test checks the first request and the repeated request against a fresh Transformers cache. It also runs the model in FP32 and checks both requests against full recomputation.

With Qwen2.5-0.5B-Instruct on CPU, the prompt “Water freezes at” exposed a BF16 tie. Full recomputation gave token IDs 15 and 18 the same logit of 22.125. Incremental decoding raised ID 18 to 22.25. The resulting three-token continuations were “ 0 degrees” and “ 32”. FP32 picked ID 15 on both paths. Applications that require exact outputs should validate the precision and decoding path they deploy.

## Request and cache regression tests

Run `python -m pytest -q tests/test_batch_lifecycle.py tests/test_trie_pressure.py`. These CPU cases check that a duplicate request cannot overwrite an active request, failed work stays retired, and a rejected insertion cannot evict a valid prefix. The byte-pressure test keeps a parent prefix available after its longer child is evicted. These are state transitions and accounting checks. Throughput requires a separate timed workload.
