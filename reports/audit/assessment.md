# TokenForge engineering and research assessment

**Overall verdict — partially functional.** The repaired checkout performs real inference, records raw measurements, and exposes testable implementations of several inference techniques. Its primary measured CLI is an instrumented Hugging Face backend. The original description of a unified, faster, paged-KV serving engine exceeds what these paths implement. The repository is useful for education and controlled experiments. Scientific originality and a production performance advantage remain unestablished.

## Evidence and scope

The original repository was fully cloned at `95cc11cef8a041f4264f504c3d0f81fe663bea04`, including its 64-commit history. The frozen-tree inventory covers all 117 tracked files, including 98 Python modules, parses/compiles Python, records imports and source locations, validates image structure, and inspects the database. Those checks establish file coverage. Numerical and end-to-end verification cover the explicitly named paths below. No line-coverage percentage or exhaustive defect claim is available. The project contains no quantum experiment.

- [Per-file inventory](inventory.jsonl) and [reproduction script](inventory.py)
- [Inference algorithms, mathematical audit, defects and corrections](algorithms.md)
- [International primary-source research matrix, eight novelty dimensions and ranked experiments](prior-art.md)
- [Dashboard audit and browser evidence](design.md)
- [Machine-readable hardware run](evidence/inference.json), [paired experiment](evidence/paired.json), [scheduler simulation](evidence/scheduler.json), and [final all-hardware test log](evidence/final-tests.log)

The upstream SQLite file passed integrity checking and contains 2 experiments, 29 metrics and 245 GPU snapshots. Its two mean throughputs are 51.78 tok/s for GPT-2 (`5629e63fc883`) and 15.60 tok/s for TinyLlama FP16 (`80b2508bbb70`). They are historical records with limited provenance. Neither used Llama‑3‑8B, a 32k cache study or the advertised 4090 configuration. A source search connects the four committed example plots to illustrative visualization code. Their appearance cannot establish performance.

## Architecture and execution boundaries

| Entry and inputs | Actual data flow | Verification |
|---|---|---|
| Measured CLI, text and checkpoint revision | `tokenforge/cli.py` → `benchmark_engine/inference_bench.py` → tokenizer and `TokenForgeModel.load` → GPU `generate` → first-step callback, token suffixes and elapsed times → `BenchmarkRunner` → JSON and optional SQLite | Real FP16 weights, repeated generation, raw IDs and hardware telemetry. INT8 and NF4 numerical checks used the quantization test path. |
| Workload CLI and Python `Benchmark.run` | Seeded preset → arrivals and output budgets → registered policy → virtual token steps → per-request completion and latency records → JSON/HTML | Six policy families exercised in regression tests. The coding CLI run drained 50 requests in 10.3006 virtual seconds. No accelerator inference occurs in this mode. |
| Continuous batching, speculative decoding, prefix reuse | Independent model loaders and execution loops in their top-level packages. The continuous engine performs batched full-context forwards. Prefix reuse snapshots model states. Speculation uses draft proposals and target verification. | Pretrained, ragged GPU generation, CPU prefix hit/miss and greedy self-draft control. See [algorithm results](algorithms.md) for fixtures, coverage and limitations. |
| Dense, packed, adaptive and hierarchical caches | `kv_cache/` manages dense tensors. `tokenforge/cache/` implements separate compression, selection and tiering experiments. Restoring quantized states allocates full-precision temporaries. | Storage, reconstruction, capacity, per-layer eviction and overwrite tests. Hierarchical tests use CPU tensors for both logical tiers. No integrated paged attention, NVMe tier or measured 32k quality result. |
| Profiling and standalone kernels | Profiler loads a model and records CUDA events. Layer hooks time selected modules. Roofline code times memory copy and FP16 GEMM. Custom CUDA and Triton packages have separate entry points. | Ran the CUDA profiler on actual generation, saved a Chrome trace, and generated a browser-accessible report. Kernel certification is separate from profiler success. |
| Dashboard, analysis and plugins | Local FastAPI app → checkpoint load → per-token forward passes → SSE text, throughput and latency. Experiment actions spawn allowlisted programs. Analyzer reads recorded SQLite rows. Plugin registry stores extension classes. | Browser generation, shader-free local assets, SQLite comparison, error propagation and profile report exercised. No authentication or multi-tenant isolation. Plugin registration alone does not attach a kernel or cache to the inference engine. |
| Distributed experiments | TP times selected linear partitions and estimates communication. PP times successive layer groups and models a pipeline. EP generates synthetic assignments and estimates expert imbalance. | Single-device models. No measured multi-GPU speedup, collective latency, routing quality or network contention results. |

## Measurement defects and repairs

Line references below identify upstream source. The named files and regression suites in the working tree implement the corrections.

| Severity and location | Observed failure and consequence | Correction and verification |
|---|---|---|
| Critical, `tokenforge/benchmark.py:106`, `tokenforge/cli.py:198` | Notebook returned 125.4 tok/s regardless of requests. Workload CLI generated requests and stopped with a future-integration message. | Execute the selected scheduling policy against deterministic virtual arrivals, retain request records, expose virtual time. `test_scheduler_research.py` checks drainage, empty input, replay and scheduler behavior. |
| High, `benchmark_engine/inference_bench.py:72,97,132` and `tokenforge/model.py:218` | A separate one-token generation measured TTFT for a different call. EOS could be deducted as padding and the count forced to one. INT8/INT4 CLI labels could mean FP16 execution. | Measure first token and total time on one call. Count each suffix through its first EOS. Route precision to the loader and bitsandbytes configuration. Save raw IDs and actual model dtype. |
| High, `tokenforge/cli.py:215`, `benchmark_engine/runner.py` | Upstream command with `--no-db --json-only` wrote database experiment `7b81b4a05e8c` in the isolated baseline copy and mixed console output with JSON. Persisted manifest was null. | Wire output and DB controls, put progress on stderr, capture manifest before persistence, save each experiment's DB rows transactionally, including original sample times. |
| High, `core/gpu_monitor.py:93`, `core/metrics.py:74` | Zeroes represented missing measurements. Integrated inner-sample energy and exported zeros disagreed. | Sample at observation-window endpoints, integrate trapezoids across monotonic timestamps, retain raw readings and mark missing energy unavailable. Unit tests include zero/one sample and missing power. Board energy includes unrelated GPU activity. |
| Medium, `core/metrics.py:109` | Lower-index percentiles gave p99 equal to the smaller observation for two samples. | Linear interpolation matches the median at p50; two-sample regression checks p95 and p99. Sample p99 from five runs is still unsuitable as a service-level tail estimate. |
| High, `profiling/torch_profiler.py:76`, `profiling/roofline.py:50` | CPU time could substitute for CUDA time. A constant intensity threshold ignored the benchmarked ridge. | Aggregate CUDA device events, require real GPU events; compare modeled intensity to measured GEMM/copy ridge. No hardware-counter DRAM-byte inference. |
| Medium, `setup_env.py:66`, `tokenforge/model.py:182`, packaging | Invalid device property, mocked no-GPU attributes, undeclared base packages, and omitted template assets could break installation or report false hardware. | Use reported device metadata, identify absent devices, declare dependencies, package local UI assets and give the exact tested environment. |
| High, `tokenforge/distributed/{pipeline_parallel,expert_parallel,tensor_parallel}.py` | PP compared different amounts of work and swallowed failed layers. EP counted imbalance twice. TP compared a full model to partial projections. | PP charges equal work and propagates stage failures. EP uses the mean load per GPU and balanced ownership. TP withholds whole-model speedup. Remaining projections omit topology, startup and contention. |

The checkout includes additional corrections to prefix state isolation, speculative sampling, static and continuous batch accounting, cache byte accounting, scheduler clocks, trace analysis and dashboard input/output. The algorithm report identifies original locations, consequences and test evidence. The original README performance showcase and promotion of synthetic outputs were removed. The license string in upstream metadata says MIT, but its tree lacks a project LICENSE file. No rights text was created on the author's behalf.

## Mathematics, baselines and uncertainty

Let each timed generation emit N output tokens in T seconds across its batch. Each run's rate is N/T. The CLI reports the arithmetic mean of these run rates; pooled throughput would instead be sum(N)/sum(T). Server-side first-token time starts after tokenization in the benchmark and at request processing in the dashboard; use a consistent boundary for comparisons. For a single row with N > 1, mean subsequent-token time is (T − TTFT)/(N − 1). Board energy over sampled intervals is the sum of (Pᵢ + Pᵢ₊₁)(tᵢ₊₁ − tᵢ)/2 in joules. Divide by all emitted tokens for estimated board J/token. This includes host gaps inside the monitored batch of runs. No independent power meter calibration was performed.

For dense KV states, payload bytes equal 2 × layers × batch × KV heads × stored positions × head width × bytes per scalar. The factor 2 is for K and V. This excludes allocator metadata, weights, scratch and retained snapshots. For age-tier compression, compare actual stored tensors including scales and odd-width padding. For a deterministic pipeline of M equal microbatches and per-stage costs tᵢ, modeled makespan is sum(tᵢ) + (M−1)max(tᵢ) under no transfer stalls; matched serial work is M sum(tᵢ). For E experts on P devices, the load multiplier is maximum per-device load divided by total assignments/P. These identities have limiting case one for equal one-device work. No theorem about scheduling optimality, attention preservation after eviction or model quality follows from these accounting equations.

| Experiment | Matched evidence | Interpretation |
|---|---|---|
| Original CLI on isolated upstream clone | GPT-Neo-125M, FP16, 8 generated tokens, two timed runs, 27.16 tok/s. Torch 2.11.0+cu128. Separate TTFT generation. | Demonstrates original GPU inference existed. Different software, timing and run count preclude a before/after speedup claim. |
| Repaired CLI `a69f783c97ce` | GPT-Neo-125M, FP16, RTX 5050 Laptop, 5 timed runs after 2 warmups. Five prompt tokens, eight identical output IDs in each run. Mean 34.04 tok/s; mean generation 237.11 ms, mean TTFT 36.33 ms. | End-to-end hardware execution for this input. Token IDs decode to “ the capital of the Kingdom of France.” This verifies computation, not answer quality. |
| Direct HF with KV cache | Six blocks, three supplied prompts, 12 new tokens, median 23.28 tok/s. | Matched control using one model instance, same GPU, dtype and deterministic decoding. |
| Instrumented TokenForge with KV cache | Median 21.15 tok/s. Geometric mean of paired direct-HF latency / TokenForge latency = **0.935**, exploratory block bootstrap interval **[0.836, 1.055]**. | All paired token IDs match. Instrumentation can add synchronization overhead. Evidence does not distinguish a gain from noise. |
| Direct HF without KV cache | Median 23.49 tok/s. Paired cached/uncached latency ratio 1.004, interval [0.931, 1.128]. | Short-context cache ablation. Longer contexts may give a different answer. |
| Earlier claimed Llama-3-8B, RTX 4090, 32k compression; vLLM/TensorRT-LLM comparison | No matching original raw runs or apparatus in this checkout. | Unverified. No numeric cross-engine ranking. |

The paired study used one GPU, one process, one warmup per method, six within-process randomized order blocks and two observations per prompt. Intervals resample observed blocks, not independent machines or workloads. Prompt correlations, thermal drift and limited sample size restrict inference. Test equality of emitted tokens before interpreting throughput. A confirmatory superiority trial would predefine the smallest useful effect and acceptable quality loss, randomize independent restart blocks, and use the lower confidence bound of the matched effect against a contemporary serving baseline. For long-context compression, add measured peak allocation, task-level loss and realistic request arrival traces. The research review ranks experiments and specifies outcomes that would refute each.

## Reproduction and remaining work

Follow the [installation instructions](../../README.md). The pinned pretrained weight file has SHA-256 `52738cbfb54e25a232598242f60ef19ee193d36090b98fe649b10c02724b3521`. Both IDs and weights originate from the [published model snapshot](https://huggingface.co/EleutherAI/gpt-neo-125m/tree/21def0189f5705e2521767faed922f1f15e7d7db). The prompts are hand-written functional probes. There is no held-out application dataset in these experiments.

~~~powershell
.venv/Scripts/Activate.ps1
$env:PYTHONUTF8 = "1"
hf download EleutherAI/gpt-neo-125m --revision 21def0189f5705e2521767faed922f1f15e7d7db --include "*.json" "*.txt" "*.safetensors"
$env:TOKENFORGE_TEST_MODEL = (Resolve-Path "$env:USERPROFILE/.cache/huggingface/hub/models--EleutherAI--gpt-neo-125m/snapshots/21def0189f5705e2521767faed922f1f15e7d7db").Path
$env:TOKENFORGE_GPU_TEST_MODEL = $env:TOKENFORGE_TEST_MODEL
$env:TOKENFORGE_DASHBOARD_MODEL = $env:TOKENFORGE_TEST_MODEL
$env:HF_HUB_OFFLINE = "1"
$env:TOKENFORGE_DB = "experiments/reproduction.sqlite"
$env:TOKENFORGE_TEST_TRITON = "1"
python -m pytest tests -q -rs
python reports/audit/paired_benchmark.py > experiments/paired-reproduction.json
python reports/audit/inventory.py --out experiments/reproduced-inventory.jsonl
~~~

## Verification outcome

The complete run with all checkpoint and Triton test flags enabled passed **41 tests and three precision subtests** with 16 dependency warnings. The five Triton operations passed on the physical GPU after addressing a removed compiler API. The handwritten C++/CUDA extension suite failed because its native build prerequisites were unavailable; that independent suite sits outside the passing pytest count. Python correctness lint, JavaScript syntax, the Windows environment check and wheel build passed. A separate two-row, one-token CLI run honored zero warmups, wrote parsable JSON, and created no database with `--no-db`. The browser design audit records additional checks outside pytest. Source paths in the environment manifests refer to the upstream base plus local modifications at measurement time.

[Full test output](evidence/final-tests.log) · [Triton failure and correction](algorithms.md) · [Wheel build](evidence/build.log) · [Environment check](evidence/setup.log) · [Original CLI artifact](evidence/upstream-baseline.json)

A fresh installation also needs a CUDA-compatible driver for measured benchmarks. HF access or a populated local cache is required for pretrained runs. Source builds for handwritten CUDA require the toolkit and compiler; execution with Torch's CUDA runtime alone does not validate those extensions. Disk offload, production reliability, zero fragmentation, distributed scaling and a defensible cross-engine advantage remain open. The strongest publishable direction is a matched study of when actual KV byte savings outweigh dequantization and reconstruction costs at fixed quality on power-limited hardware. Today's results support an experimental harness and identify that question; they do not resolve it.
