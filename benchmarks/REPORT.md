# FERRUM Consolidated Benchmark Report (Phases P00–P10)

> **Reproducibility Guarantee**: Generated automatically by [scripts/generate_benchmark_report.py](../scripts/generate_benchmark_report.py) strictly from preserved raw JSON artifacts in `benchmarks/results/`. Raw CSV export: [benchmarks/results/p11_summary_metrics.csv](results/p11_summary_metrics.csv). Negative results, regressions, single-host simulations, and `BLOCKED` hardware items are reported explicitly.

## 1. Verified Hardware & Software Baseline

| Field | Verified Value |
| :--- | :--- |
| OS / Arch | `Windows 11 (26300)` (`x86_64`) |
| CPU / RAM | `Intel(R) Core(TM) Ultra 7 255HX` (20 cores / 20 threads), `31.43 GiB` RAM |
| GPU | `NVIDIA GeForce RTX 5070 Laptop GPU` (`sm_120`, `8123.44 MiB` usable VRAM, `36` SMs, `317.73 GB/s` empirical `float4` copy BW) |
| CUDA Driver / Toolkit | Driver API `13.4` (`WDDM/Standard`), `Cuda compilation tools, release 13.5, V13.5.79` |
| Rust Toolchain | `rustc 1.101.0 (4fe83d837 2026-12-22)` (`rust-toolchain.toml` pinned `1.101.0`) |
| Pinned Model | `Qwen/Qwen2.5-0.5B-Instruct` (`rev 7ae557604adf67be50417f59c2c2f167def9a775`, Apache-2.0, `988,097,824` B, `290` BF16 tensors) |

## 2. Single-Node GPU Decode Optimization Ladder (P06 -> P07 CUDA Graphs)
Source: [p07_t03_cuda_graphs_bench.json](results/p07_t03_cuda_graphs_bench.json) (`Qwen2.5-0.5B-Instruct`, `BF16`, RTX 5070, `30` measured iterations).

| Workload | Bucket | P06 p50 (ms) | P07-T02 Eager p50 (ms) | P07-T03 Graph p50 (ms) | Graph tok/s | vs P06 | % Empirical BW | Max Logit Diff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `decode_b1_ctx128` | `1` | `9.51` | `6.29` | **`5.23`** | **`191.1`** | **`1.82x`** | `59.6%` | `0.0` |
| `decode_b1_ctx1024` | `1` | `17.10` | `6.17` | **`5.30`** | **`188.7`** | **`3.23x`** | `59.5%` | `0.0` |
| `decode_b3_padded_to_4_ctx128` | `4` | `9.22` | `6.60` | **`5.92`** | **`506.5`** | **`1.56x`** | `53.0%` | `0.0` |
| `decode_b4_ctx128` | `4` | `10.55` | `7.28` | **`6.47`** | **`617.9`** | **`1.63x`** | `48.6%` | `0.0` |
| `decode_b8_ctx128` | `8` | `12.22` | `8.20` | **`7.81`** | **`1024.3`** | **`1.56x`** | `40.8%` | `0.0` |

### External Baseline Comparison (PyTorch 2.12 / HuggingFace Transformers 5.27 Eager)
Source: [p07_external_triton_pytorch_compare.json](results/p07_external_triton_pytorch_compare.json) (strictly external Python script; zero runtime dependency).

| Workload | HF Eager p50 (ms) | HF Eager tok/s | FERRUM CUDA Graph tok/s | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `hf_transformers_eager_decode_b1_ctx128` | `25.82` | `38.7` | `191.1` | 4.93x FERRUM vs HF eager |
| `hf_transformers_eager_decode_b8_ctx128` | `24.45` | `327.2` | `1024.3` | 3.13x FERRUM vs HF eager |
- **OpenAI Triton status**: **`BLOCKED`** (`ModuleNotFoundError: No module named 'triton'`).

## 3. Continuous Batching Trace & Live HTTP/SSE Serving (P06 vs P07)
Sources: [p06_scheduling_bench.json](results/p06_scheduling_bench.json), [p07_scheduling_bench.json](results/p07_scheduling_bench.json), [p06_serve_concurrency.json](results/p06_serve_concurrency.json), [p07_serve_concurrency.json](results/p07_serve_concurrency.json).

### Fixed 16-Request Heterogeneous Trace (SLO: TTFT <= 500 ms, TPOT <= 40 ms)
| Phase | Mode | Output tok/s | TTFT p95 (ms) | TPOT p50 (ms) | SLO Attainment | Goodput (req/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| P06 | `Sequential` | **`111.8`** | `2127.7` | `8.51` | `25.0%` | `1.56` |
| P06 | `StaticBatch` | **`249.1`** | `607.3` | `11.42` | `75.0%` | `10.45` |
| P06 | `Continuous` | **`433.4`** | `149.7` | `13.48` | `100.0%` | `24.24` |
| P07 | `Sequential` | **`190.5`** | `1159.7` | `4.95` | `31.2%` | `3.33` |
| P07 | `StaticBatch` | **`404.6`** | `317.7` | `7.30` | `100.0%` | `22.40` |
| P07 | `Continuous` | **`604.1`** | `71.4` | `9.32` | `100.0%` | `33.79` |

### Live `ferrum serve` HTTP/SSE Concurrency Sweep (`C = 1, 2, 4, 8`, `0.0%` errors, `0` KV leaks)
| Concurrency | P06 out/s | P07 out/s | Speedup | P07 TTFT p50 (ms) | P07 TPOT p50 (ms) | P07 Error Rate |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C = 1` | `111.1` | **`201.9`** | **`1.82x`** | `6.3` | `4.91` | `0.0%` |
| `C = 2` | `219.2` | **`351.2`** | **`1.60x`** | `13.0` | `5.43` | `0.0%` |
| `C = 4` | `380.5` | **`587.7`** | **`1.54x`** | `14.6` | `6.63` | `0.0%` |
| `C = 8` | `637.3` | **`895.2`** | **`1.40x`** | `23.3` | `8.59` | `0.0%` |

## 4. Weight-Only Quantization & Speculative Decoding (P08 — Including Honest Negatives)
Sources: [p08_t01_quant_perplexity.json](results/p08_t01_quant_perplexity.json), [p08_t02_quant_gpu_bench.json](results/p08_t02_quant_gpu_bench.json), [p08_speculative_bench.json](results/p08_speculative_bench.json).

### Perplexity (Fixed 252-Token Licensed Sample) & E2E Decode Crossover (`B = 1` vs `B = 8`)
| Variant | Batch | Weight VRAM (MiB) | p50 (ms) | tok/s | vs BF16 | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `bf16_p07_graph` | `1` | `942.3` | `4.01` | **`249.6`** | **`1.00x`** | Baseline / moderate |
| `bf16_p07_graph` | `8` | `942.3` | `6.82` | **`1173.0`** | **`1.00x`** | Baseline / moderate |
| `w8a16_lm_bf16_graph` | `1` | `602.2` | `3.33` | **`300.6`** | **`1.20x`** | Baseline / moderate |
| `w8a16_lm_bf16_graph` | `8` | `602.2` | `6.51` | **`1228.0`** | **`1.05x`** | Baseline / moderate |
| `w8a16_lm_w8_graph` | `1` | `732.6` | `2.91` | **`343.8`** | **`1.38x`** | Baseline / moderate |
| `w8a16_lm_w8_graph` | `8` | `732.6` | `6.71` | **`1192.7`** | **`1.02x`** | Baseline / moderate |
| `w4a16_g128_lm_bf16_graph` | `1` | `435.7` | `3.02` | **`331.5`** | **`1.33x`** | Baseline / moderate |
| `w4a16_g128_lm_bf16_graph` | `8` | `435.7` | `8.33` | **`959.9`** | **`0.82x`** | Honest negative (Tensor Core BF16 wins at B=8) |
| `w4a16_g128_lm_w4_graph` | `1` | `502.7` | `2.36` | **`423.3`** | **`1.70x`** | Beats 320 tok/s BF16 DRAM wall |
| `w4a16_g128_lm_w4_graph` | `8` | `502.7` | `9.10` | **`879.5`** | **`0.75x`** | Honest negative (Tensor Core BF16 wins at B=8) |
| `w4a16_g64_lm_bf16_graph` | `1` | `441.1` | `2.95` | **`339.0`** | **`1.36x`** | Baseline / moderate |
| `w4a16_g64_lm_bf16_graph` | `8` | `441.1` | `8.83` | **`906.0`** | **`0.77x`** | Honest negative (Tensor Core BF16 wins at B=8) |

### Speculative Decoding Summary (`max_tokens = 64`, `0` KV leaks across all 14 runs)
| Prompt | Draft | Mode | Policy | Accept Rate | tok/s | vs Baseline | Verdict |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `code_rust_binary_search` | `w4a16_g128_lm_w4` | `greedy` | `fixed_k4` | `64.3%` | `206.1` | **`0.85x`** | Honest negative |
| `code_rust_binary_search` | `w4a16_g128_lm_w4` | `greedy` | `adaptive_k1_6` | `76.5%` | `201.2` | **`0.83x`** | Honest negative |
| `code_rust_binary_search` | `w8a16_lm_w8` | `greedy` | `fixed_k4` | `96.2%` | `251.8` | **`1.04x`** | Near-neutral / slight gain |
| `code_rust_binary_search` | `w8a16_lm_w8` | `greedy` | `adaptive_k1_6` | `96.0%` | `245.0` | **`1.01x`** | Near-neutral / slight gain |
| `code_rust_binary_search` | `w8a16_lm_w8` | `stochastic_rejection_t0.8_k40_p0.9` | `adaptive_k1_6` | `100.0%` | `179.7` | **`0.74x`** | Honest negative |
| `technical_gpu_explanation` | `w4a16_g128_lm_w4` | `greedy` | `fixed_k4` | `62.0%` | `199.2` | **`0.86x`** | Honest negative |
| `technical_gpu_explanation` | `w4a16_g128_lm_w4` | `greedy` | `adaptive_k1_6` | `65.4%` | `180.9` | **`0.78x`** | Honest negative |
| `technical_gpu_explanation` | `w8a16_lm_w8` | `greedy` | `fixed_k4` | `100.0%` | `260.4` | **`1.12x`** | Lossless speedup |
| `technical_gpu_explanation` | `w8a16_lm_w8` | `greedy` | `adaptive_k1_6` | `100.0%` | `274.9` | **`1.18x`** | Lossless speedup |
| `technical_gpu_explanation` | `w8a16_lm_w8` | `stochastic_rejection_t0.8_k40_p0.9` | `adaptive_k1_6` | `98.1%` | `178.5` | **`0.77x`** | Honest negative |

## 5. Isolated Experimental Native CUDA Rust vs CUDA C++ (P09 — Alpha, Excluded from Stable)
Source: [p09_cuda_rust_bench.json](results/p09_cuda_rust_bench.json) (`50` CUDA-event iters, `sm_120`, `6/6` `compute-sanitizer` runs `0` findings).

| Kernel & Shape | CUDA C++ (`nvcc`) us (GB/s) | `cuda-oxide v0.5.0` us (GB/s) | `cutile-rs` us (GB/s) | `cutile-rs` 1st Launch (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `vector_add_f32` (`N=1048576`) | `18.14` (`693.5`) | `19.36` (`649.9`) | `20.67` (`608.7`) | `166.5` |
| `vector_add_f32` (`N=16777216`) | `577.41` (`348.7`) | `576.74` (`349.1`) | `585.63` (`343.8`) | `0.6` |
| `rms_norm_f32` (`M=1,H=896`) | `12.96` (`0.8`) | `9.95` (`1.1`) | `16.99` (`0.6`) | `334.0` |
| `rms_norm_f32` (`M=512,H=896`) | `14.69` (`250.1`) | `14.98` (`245.3`) | `58.27` (`63.0`) | `0.1` |
| `rms_norm_f32` (`M=4096,H=4096`) | `393.95` (`340.7`) | `393.44` (`341.2`) | `543.39` (`247.0`) | `0.6` |

## 6. Isolated Distributed Research (P10 — CPU Loopback, Labeled Simulation & Blocked Multi-GPU)
Sources: [p10_t01_loopback_tcp_kv_bench.json](results/p10_t01_loopback_tcp_kv_bench.json), [p10_t02_routing_simulation.json](results/p10_t02_routing_simulation.json), [p10_t03_hardware_audit.json](results/p10_t03_hardware_audit.json).

- **P10-T01 CPU Loopback TCP (`127.0.0.1`, NOT RDMA)**: `0.75 MiB` = `0.872 ms` (`7.21 Gbps`), `12.0 MiB` = `22.233 ms` p50 (`55.91 ms` p95, SHA-256 `2.894 ms`), `24.0 MiB` = `43.138 ms` p50.
- **P10-T02 Labeled Discrete-Event Simulation** (*SYNTHETIC DISCRETE-EVENT SIMULATION ON SINGLE-HOST CPU — NOT REAL MULTI-GPU, NVLINK, OR RDMA HARDWARE MEASUREMENTS*):

| Modeled Link | Policy | Succeeded / Failed | Dedup | Sim Prefix Hit Rate | Sim TTFT p50 (ms) | Sim TTFT p95 (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `10 Gbps` (modeled) | `RoundRobin` | `68 / 0` | `4` | `21.68%` | `32.054` | `37.813` |
| `10 Gbps` (modeled) | `LeastLoaded` | `68 / 0` | `4` | `23.03%` | `31.675` | `35.821` |
| `10 Gbps` (modeled) | `CacheAware` | `68 / 0` | `4` | `56.90%` | `12.096` | `36.485` |
| `200 Gbps` (modeled) | `RoundRobin` | `68 / 0` | `4` | `21.68%` | `28.212` | `33.896` |
| `200 Gbps` (modeled) | `LeastLoaded` | `68 / 0` | `4` | `23.03%` | `27.870` | `32.101` |
| `200 Gbps` (modeled) | `CacheAware` | `68 / 0` | `4` | `56.90%` | `7.734` | `32.528` |

## 7. Explicitly Blocked Items (Zero Fabricated Numbers)

| Item | Status | Verified Blocker |
| :--- | :---: | :--- |
| Nsight Compute (`ncu`) hardware counters | **BLOCKED** | `ERR_NVGPUCTRPERM` in non-admin Windows session |
| Docker GPU container build | **BLOCKED** | Local Docker Desktop daemon unavailable |
| OpenAI Triton external comparison | **BLOCKED** | `ModuleNotFoundError` on Windows Python 3.13 |
| `cute-rs-preview` CUTLASS compiler (P09) | **BLOCKED** | `libCutlassCompiler.so 4.8.1` is Linux-only |
| P10-T03 `two_gpu_deployment` | **`BLOCKED`** | Detected 1 NVIDIA GPU(s) on windows; real disaggregated multi-GPU deployment requires >= 2 physical GPUs. Do not fake multi-GPU scaling on 1 GPU. |
| P10-T03 `nixl_integration` | **`BLOCKED`** | BLOCKED: OS is `windows` (NVIDIA NIXL requires Linux); only 1 GPU detected (need >= 2); NIXL unavailable (Windows host: NVIDIA NIXL / UCX GPUDirect RDMA requires Linux); no RDMA HCA or multi-GPU NVLink/P2P (Windows Get-NetAdapterRdma enabled adapters = 0 (no GPUDirect RDMA on WDDM laptop)) |
| P10-T03 `nccl_tensor_parallel` | **`BLOCKED`** | BLOCKED: OS is `windows` (NVIDIA NCCL is Linux-only); only 1 GPU detected (need >= 2 for TP>=2); NCCL unavailable (Windows host (NCCL is Linux-only); torch=2.12.0.dev20260408+cu128, cuda_devices=1, nccl=False) |
