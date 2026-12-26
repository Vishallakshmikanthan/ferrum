# FERRUM — modular implementation specification
Revision: 2026-12-26 | Design proposal, not implemented software

## 1. Mission and scope
Build a usable local LLM inference runtime in Rust with custom CUDA kernels. Serve real open-weight decoder-only models without PyTorch in the primary execution path. Expose a CLI, streaming HTTP API and Python client. Measure latency, throughput, memory and correctness. Start with a single NVIDIA GPU and one model family. Extend only after correctness gates pass. This is a research-grade student project, not a production replacement for vLLM.

Target machine assumption: RTX 5070 laptop, 8 GB VRAM, 32 GB RAM. Verify actual hardware and available VRAM. Use Linux or WSL2 only after checking CUDA and profiler support. Start with Qwen2.5-0.5B-Instruct (verify license and revision); optionally extend to a compatible 1.5B model. No promise that larger models or every Blackwell instruction will fit or work. Use CPU-only tests when GPU unavailable, but mark GPU validation blocked.

## 2. Architecture and dependency direction
```mermaid
flowchart TD
  CLI[CLI] --> API[Axum HTTP / SSE]
  SDK[Python client] --> API
  API --> S[Scheduler and admission control]
  CLI --> S
  S --> E[Inference engine]
  E --> M[Model and tokenizer]
  E --> K[KV cache manager]
  E --> T[Tensor and backend traits]
  K --> T
  T --> C[CPU reference]
  T --> G[CUDA backend / cuBLAS]
  G --> N[Custom CUDA kernels]
  T --> X[Experimental CUDA Rust backend]
  S --> O[Metrics and traces]
  G --> O
```
Use dependency injection at backend boundary. Keep network types out of engine and CUDA code. Use a dedicated GPU worker thread owning context and streams; communicate via bounded channels. The async HTTP runtime must not block on GPU work. Keep metrics out of correctness decisions except explicit scheduling policies.

## 3. Repository layout
```text
ferrum/
  AGENTS.md
  IMPLEMENTATION.md
  Cargo.toml
  Cargo.lock
  rust-toolchain.toml
  crates/
    ferrum-core/       # errors, dtype, shape, checked size, config
    ferrum-tensor/     # tensor views, backend trait, CPU reference
    ferrum-cuda/       # context, buffers, streams, events, FFI, cuBLAS
    ferrum-model/      # Safetensors, tokenizer, Qwen adapter
    ferrum-kv/         # block pool, tables, refcounts, prefix cache
    ferrum-engine/     # forward pass, sampling, sequence state
    ferrum-scheduler/  # admission, token budget, batching, cancellation
    ferrum-server/     # HTTP/SSE, auth, limits, metrics
    ferrum-cli/        # doctor, model, run, serve, bench
    ferrum-telemetry/  # tracing, counters, NVTX integration
    ferrum-bench/      # load generator and benchmark output
  kernels/cuda/       # .cu sources and C ABI launch wrappers
  experiments/cuda-rust/ # separate pinned workspace
  experiments/distributed/
  python/             # reference oracle and optional client
  tests/fixtures/     # tiny deterministic tensors; no full weights
  configs/
  scripts/
  docs/learning/INDEX.md
  docs/adr/
  docs/STATUS.md
  benchmarks/results/
  .github/workflows/
```
Stable host Rust + Cargo, Tokio, Axum, Serde, tracing, Safetensors, tokenizers, clap, CUDA Driver API, cuBLAS/cuBLASLt, CMake or build.rs for CUDA build. Use CUTLASS only when a measured workload warrants it. Pin versions after checking compatibility; do not invent version numbers. Python/PyTorch/Transformers are differential test tools. Use Prometheus-format metrics and optional OpenTelemetry. Optional PyO3 bindings only after HTTP client works.

## 4. Core contracts and invariants
- Tensor: dtype, shape, strides, storage offset, device, shared storage ownership. Checked byte length and view bounds. Start contiguous; reject unsupported layouts. Backend trait: allocate, upload, download, matmul, rms_norm, rope, softmax, attention, silu_mul, add. Return typed Result; no hidden device transfers.
- GPU storage: context/device ID, pointer, byte length, ownership, completion fence. Do not free/reuse while in flight. Use a narrow C ABI; validate input before launch; propagate driver and launch errors. Use explicit stream/event dependencies.
- Model adapter: validated config, named weight map, tokenizer and chat template, forward_prefill and forward_decode. Validate GQA head mapping, RoPE variant, dimensions and model-specific biases. Reject unsupported config rather than guessing.
- Sequence: request ID, tenant ID, token IDs, positions, block table, sampling parameters, RNG, state and stop reason. State machine: queued -> prefill -> decode -> finished/cancelled/failed. Exactly one terminal outcome; release resources on all paths.
- KV pool: fixed token blocks per layer, free list, block generation IDs, reference counts. Shared full blocks immutable; copy on write for shared partial blocks. Reclaim only after GPU completion. Prefix key includes model revision, adapter, dtype, tokenizer/config, exact token prefix and tenant scope. Verify equality on hash collision.
- Scheduler: bounded queue, max active sequences, token budget, memory reservation, fair scheduling, cancellation and backpressure. Never allocate beyond configured budget. Use explicit overload response.
- API: typed validation, request limits, streaming backpressure, cancellation on disconnect, no prompt logging by default. Use loopback default. API compatibility is a documented subset, not full OpenAI equivalence.

## 5. Phase plan (implement in order)
Each numbered task requires a separate lesson under docs/learning, tests and actual command output. Phase gates are mandatory. Time estimates are planning ranges, not promises.

### P00 — Environment and reproducibility (1–2 days)
- T01: `nvidia-smi`, `nvcc --version`, `rustc -Vv`, `cargo -V`, OS and compiler checks; query device properties using driver API. Record actual compute capability, memory and supported features.
- T02: create workspace, CI CPU job, GPU feature flag, error types, formatting and linting; create doctor CLI and machine-readable manifest.
- Gate: cargo test --workspace (CPU configuration) passes; GPU probe runs or reports actionable blocked status. No hardcoded GPU capability.

### P01 — Tensor and Rust fundamentals (3–5 days)
- T01: ownership, borrowing, RAII, Result, traits, checked shapes/strides; implement tensor metadata and CPU buffers.
- T02: CPU matmul, stable softmax, RMSNorm, SiLU and RoPE with hand-computed fixtures. Add randomized differential tests against PyTorch.
- T03: backend trait and typed device/dtype dispatch; document contiguous layout and unsupported cases.
- Gate: deterministic CPU tests, invalid shape and overflow tests; compare each op with reference using declared tolerance.

### P02 — CUDA execution layer (4–7 days)
- T01: context, allocation, H2D/D2H copies, stream, event and RAII. Write vector-add kernel; teach grid, block, thread, warp and coalescing.
- T02: reduction, stable softmax and RMSNorm CUDA kernels; test non-multiple block sizes, zero/invalid inputs and extreme logits.
- T03: RoPE, fused SiLU multiplication, residual add; use cuBLAS for GEMM first. Explain row/column-major layout and leading dimensions.
- T04: pinned host buffers, memory pool and event-based lifetime tracking. Use CUDA events for device timing and wall clock for end-to-end timing. Run compute-sanitizer memcheck and racecheck where applicable.
- Gate: all GPU operators match CPU/PyTorch within declared tolerances; no sanitizer findings on tested kernels; no unsupported GPU claim.

### P03 — Real transformer inference (5–8 days)
- T01: load pinned Safetensors weights and tokenizer; validate all tensor names/shapes. No remote code execution. Record license and download size.
- T02: implement embeddings, RMSNorm, Q/K/V projections, GQA, RoPE, causal attention, output projection, SwiGLU MLP, residuals and LM head. Use FP32 reference, then supported FP16/BF16 GPU path with appropriate accumulation.
- T03: prefill and single-token decode with simple contiguous KV cache; implement greedy generation, seeded temperature/top-k/top-p sampling, EOS and max token stop.
- T04: compare layer outputs and logits to Transformers on identical tokens and model revision. Test short prompts, varying lengths and chat template.
- Gate: real model generates text locally without PyTorch in runtime; greedy tokens agree on fixed non-tie fixtures; numerical deviations documented. Never use text plausibility alone as proof.

### P04 — Usable developer product (3–5 days)
- T01: CLI doctor, model fetch/inspect, run, serve, bench; clear errors and JSON output. Support offline local model directory.
- T02: Axum server: GET /health, /ready, /v1/models, /metrics; POST /v1/chat/completions with non-stream and SSE stream. Validate parameters; reject unsupported features. Emit finish_reason and [DONE] for supported streaming protocol.
- T03: bounded channels, request timeouts, disconnect cancellation, optional API key and rate limits; Python client and curl examples. Add Docker build only if GPU runtime is verified.
- Gate: integration tests with OpenAI-compatible client subset; cancellation releases resources; no network exposure by default.

### P05 — Paged KV cache and prefix reuse (5–8 days)
- T01: derive KV memory = 2 * layers * KV heads * head dimension * tokens * bytes per element (per sequence, before overhead). Example 24 layers, 4 KV heads, 64 head dimension, 2 bytes: 24 KiB/token. Teach internal/external fragmentation.
- T02: implement block allocator, logical-to-physical tables, generation IDs, reference counts, event-safe reclaim and copy-on-write. Property-test allocate/free/share/rollback sequences.
- T03: custom paged attention decode kernel; compare against contiguous attention over randomized block permutations and partial last blocks.
- T04: tenant-scoped prefix cache, exact token matching, LRU eviction of unreferenced blocks, cache hit metrics; optional pinned CPU offload only after measuring transfer cost.
- Gate: no leaks/double frees, correct attention, no cross-tenant reuse, measured memory utilization against contiguous baseline.

### P06 — Continuous batching and scheduling (4–7 days)
- T01: iteration-level scheduling with bounded token and memory budgets. Batch variable-length decode requests; admit new requests between iterations.
- T02: chunked prefill, fair queueing, cancellation, overload rejection and backpressure. Prevent starvation and measure queue delay.
- T03: compare sequential, static batch and continuous batch using fixed request traces. Report TTFT, TPOT, throughput, p50/p95/p99 latency and SLO goodput.
- Gate: concurrent real requests complete correctly; memory remains bounded; cancellation and overload tests pass. Report regressions.

### P07 — Hardware-aware optimization (5–8 days)
- T01: profile with Nsight Systems/Compute and NVTX where supported; identify memory vs compute bottlenecks. Calculate achieved bandwidth and arithmetic intensity with stated assumptions.
- T02: fused RMSNorm/residual or SwiGLU; tiled GEMM experiment with CUTLASS/cuBLASLt comparison. Use autotuning cache keyed by device, dtype and shape.
- T03: CUDA Graphs for stable decode shape buckets with fixed addresses; fallback to eager for unsupported dynamic shapes. Validate replay and cancellation interactions.
- T04: optional Triton comparison as an external benchmark, not hidden runtime dependency.
- Gate: correctness unchanged; benchmark improvements or negative results with raw data; no requirement to beat vendor libraries.

### P08 — Quantization and speculative decoding (6–10 days)
- T01: implement weight-only INT8 then groupwise INT4 packing, scales, dequantization and reference matmul. Define quantization format and group size. Measure perplexity on a fixed licensed text sample and memory/latency.
- T02: fused dequantization/GEMM where justified. Explore FP8/NVFP4 only if actual hardware, library and kernel support is verified; distinguish storage compression from native arithmetic.
- T03: speculative greedy decoding with compatible draft model/tokenizer; verify accepted prefix, correct rejected token and rollback KV state. Then optional exact stochastic rejection sampling with residual distribution and statistical tests. Do not label greedy-only implementation distribution-preserving sampling.
- T04: adaptive draft length based on acceptance and measured latency; compare same target model and sampling settings. Both models must fit budget or use smaller fixtures.
- Gate: quantized error/quality measured, speculative greedy matches baseline, cache rollback tests pass; report acceptance rate and end-to-end speed.

### P09 — Experimental native CUDA Rust (3–6 days)
- T01: inspect NVIDIA cuda-rust releases, pin exact commit/toolchain in separate workspace. Build cuda-oxide vector add and cutile-rs tile example on supported hardware.
- T02: port one verified kernel (RMSNorm or elementwise) and compare output, latency, code complexity and safety boundary with CUDA C++.
- T03: optional cute-rs or Lean verification preview only if supported; document precisely what is verified and what is not.
- Gate: experimental results reproducible or clearly blocked; stable runtime unaffected. Do not claim alpha software is production-ready.

### P10 — Distributed inference research (optional, 5–10 days)
- T01: separate prefill/decode worker interfaces; versioned KV transfer metadata, checksum, model identity and cancellation. Test loopback TCP transfer with CPU fixtures.
- T02: cache-aware routing and worker health, bounded retries and idempotency. Simulate multi-worker scheduling with labeled simulation results.
- T03: optional real two-GPU deployment, NIXL integration or NCCL tensor parallel experiment only with suitable hardware. Do not claim RDMA or multi-GPU speedup from single-GPU simulation.
- Gate: transfer correctness and failure recovery; real distributed metrics only if actual hardware available.

### P11 — Release and recruitment evidence (3–5 days)
- T01: reproducible installation, CLI help, API compatibility matrix, model support table, architecture diagrams, threat model, license/NOTICE, known limitations.
- T02: benchmark report and raw JSON/CSV; demo script; CI CPU and optional GPU jobs; dependency audit, fuzz parsers and stress scheduler.
- T03: publish tagged release only after owner approval. Write case study explaining one bottleneck, failed approach, measured improvement and trade-off. Create interview guide and owner-led demo.
- Gate: fresh checkout reproduction by owner; no fake numbers or unsupported claims.

## 6. Developer experience and proposed commands
These are target interfaces, not existing commands. Implement help and validation before documenting them as available.
```bash
ferrum doctor --json
ferrum model fetch Qwen/Qwen2.5-0.5B-Instruct --revision <verified-commit>
ferrum run --model ./models/qwen --prompt 'Explain GPU memory' --max-tokens 64
ferrum serve --model ./models/qwen --host 127.0.0.1 --port 8080
ferrum bench --url http://127.0.0.1:8080 --concurrency 1,2,4,8 --output results.json
```
```python
from openai import OpenAI
client = OpenAI(base_url='http://127.0.0.1:8080/v1', api_key='local')
response = client.chat.completions.create(model='ferrum-local', messages=[{'role':'user','content':'Hello'}], stream=True)
for chunk in response:
    print(chunk.choices[0].delta.content or '', end='')
```
Document supported fields and model aliases. Provide one-command smoke test after model setup. Keep a dashboard optional; CLI, API and benchmark reproducibility are higher priority.

## 7. Benchmark protocol
Use fixed model revision, tokenizer, prompt token IDs, generation settings, dtype, context length, batch size and seed. Record hardware, driver, toolkit, power/thermal conditions, commit and dependency versions. Compare CPU reference for correctness, PyTorch for logits, and llama.cpp/vLLM/Candle only where comparable model, precision and workload are supported. Clearly label differences. Separate cold load, warmup and steady state; synchronize GPU timings; use at least 30 measured iterations for microbenchmarks where practical and report sample counts. Use fixed concurrency sweeps and seeded request traces. Report TTFT (request to first token), TPOT (time per output token after first), end-to-end latency, output tokens/s, peak VRAM, KV utilization, prefix hit rate, error rate and SLO goodput. Report p50/p95/p99 with enough samples and caveats. Preserve raw results and scripts. Never fabricate targets as measurements. Example goals: no numerical regression beyond declared tolerance; demonstrate at least one reproducible optimization or explain why it failed.

## 8. Research references and maturity
- NVIDIA CUDA Rust announcement (8 Sep 2026): https://developer.nvidia.com/blog/introducing-cuda-rust-two-tracks-for-writing-gpu-kernels/ — recent direction, not stable dependency.
- NVIDIA CUDA Rust docs and releases: https://nvidia.github.io/cuda-rust/ and https://github.com/NVIDIA/cuda-rust/releases — cuda-oxide, cutile-rs, cuda-core, cuda-async and experimental CuTe work. Verify current compatibility before use.
- NVIDIA Dynamo: https://docs.nvidia.com/dynamo/latest/cli/disaggregated-serving — prefill/decode separation, KV transport; actual disaggregation needs multiple GPUs in documented presets.
- CUDA programming guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- CUTLASS: https://github.com/NVIDIA/cutlass
- vLLM: https://github.com/vllm-project/vllm ; PagedAttention paper https://arxiv.org/abs/2309.06180
- FlashAttention paper: https://arxiv.org/abs/2205.14135 ; FlashInfer https://github.com/flashinfer-ai/flashinfer
- Speculative decoding paper: https://arxiv.org/abs/2211.17192
- Candle: https://github.com/huggingface/candle ; llama.cpp: https://github.com/ggml-org/llama.cpp ; SGLang: https://github.com/sgl-project/sglang
- Rust book: https://doc.rust-lang.org/book/ ; Tokio tutorial: https://tokio.rs/tokio/tutorial
These are learning and design references, not claims that FERRUM matches their performance or that specific employers use every listed technology internally.

## 9. Scope and schedule decision
P00–P04 form the minimum usable release. P05–P07 form the flagship systems release. P08–P10 are research extensions. P11 is mandatory for any public release. The complete plan is roughly 44–73 working days if every optional phase is attempted, and may take longer for a beginner. Do not sacrifice interview preparation or correctness to finish all features. Prefer one verified runtime over ten unfinished projects. No cloud spending or remote deployment without owner approval.
