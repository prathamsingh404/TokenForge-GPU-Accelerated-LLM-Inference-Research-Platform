# TokenForge dashboard and local inference validation

Tested on Windows with the NVIDIA GeForce RTX 5050 Laptop GPU. The dashboard uses the supplied Aura AI Automation 84 HTML export. The workbench runs against the existing FastAPI service.

## Prompt behavior

GPT-Neo 125M in INT4 continued “What is the capital of France? Answer in one word.” with “The name of the land, the name of the land, the name”. The console now applies the instruction checkpoint’s chat template and respects its configured repetition penalty. Raw completion remains available through the API.

| Locally cached FP16 checkpoint | Weights on disk | Capital of France in one word | 2 + 3, just the number |
| --- | ---: | --- | --- |
| Qwen/Qwen2.5-0.5B-Instruct | 988,097,824 bytes | Paris | 5 |
| HuggingFaceTB/SmolLM2-360M-Instruct | 723,674,912 bytes | Paris | 2 + 3 = 5 |

Both checkpoints generated through the local service with Hugging Face offline mode enabled. Each question started a fresh conversation. [Raw responses](answer-check.json)

## Verification

| Check | Result |
| --- | --- |
| Python suite with GPU, Triton, handwritten CUDA, and checkpoint tests enabled | 51 tests and 3 precision subtests passed on the RTX 5050 Laptop GPU. [Test log](pytest-cuda-nvrtc.log) |
| Instruction decoder | Qwen's first 16 greedy token IDs matched Transformers with the KV cache on and off. [Parity test](instruct-parity.log) |
| Browser | Real generation, benchmark selection, mobile navigation, saved-run access, keyboard dismissal and layout checks from 320 to 1920 px. [Browser results](browser.log) |
| Template animation | Chrome with hardware acceleration rendered the local Unicorn Studio scene. The browser requested 15 distinct local paths and made zero external requests with off-origin traffic blocked. [Desktop capture](desktop-motion.png) |
| Measured CLI and persistence | Qwen FP16 generated tokens and saved two timed runs to JSON and SQLite. [Measured result](cli.json) |
| Workload CLI | Round-robin simulation completed and saved its output. [Run log](simulation.log) |
| GPU profiler | Captured a CUDA trace and retrieved its HTML report through the dashboard API. |
| Small-model benchmark suite | Inference, FP16 quantization baseline, continuous batching, KV cache, prefix caching, and speculative decoding completed. The last used GPT-Neo as both draft and target as a correctness control. [Suite results](local-suites.txt) |
| Default model benchmarks | Inference, quantization, continuous batching, speculative decoding with separate GPT-2 checkpoints, KV cache and prefix caching all completed. The first default prefix run exposed FP16 ranking ties on two of six queries. The strict benchmark now reports its precision and defaults to FP32, where all six matched. [Initial statuses](suite-results.txt) · [Logit comparison](prefix-numerics.log) · [Prefix retest](prefix_caching-retest.log) |
| Triton benchmarks | All five benchmark operations completed through the HTTP streaming endpoint. [Run log](triton_kernels-api.log) |
| Handwritten CUDA kernels | The dashboard ran all five benchmark groups using CuPy 14.2 and NVIDIA NVRTC on Windows. Six tests compared vector addition, both matrix multiplication kernels, softmax, layer normalization, and attention against PyTorch on a non-default CUDA stream. The separate nvcc/MSVC extension build remains unverified on this machine. [Benchmark output](cuda-nvrtc.log) · [Original extension build attempt](cuda_kernels-api.log) |

The model weights live in the local Hugging Face cache. The test logs, screenshots, wheel, and SQLite outputs live in this validation directory.
