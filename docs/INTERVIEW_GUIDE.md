# FERRUM Technical Interview Guide & Owner-Led Live Demo Runbook

This guide prepares you to present FERRUM clearly, accurately, and defensibly in AI systems, GPU engineering, and Rust infrastructure interviews—without overclaiming production readiness or hiding negative results.

---

## 1. Elevator Pitch (Honest & Concrete)

### 30-Second Version
> "I built **FERRUM**, a research-grade local LLM inference runtime from first principles in **Rust** (zero-`unsafe` host control plane, paged KV allocator, continuous batching scheduler, Axum OpenAI-subset server) and **CUDA C++** (custom Blackwell `sm_120` CUBIN kernels + dynamic `cuBLAS`/`cuBLASLt`), with zero PyTorch in the runtime path. Serving real `Qwen2.5-0.5B-Instruct` on an RTX 5070 laptop GPU, profiler-driven optimization—Split-K paged attention, vertical kernel fusion, and fixed-bucket decode CUDA Graphs—took single-stream decode to `191 tok/s` (`4.9x` vs HuggingFace eager), `B=8` decode to `1,024 tok/s`, live HTTP/SSE serving to `895 out/s`, and fused `W4A16` decode to `423 tok/s`, all verified with zero `compute-sanitizer` findings and zero KV leaks."

### What to Emphasize (Signals of Senior Systems Judgment)
- **Strict safety & correctness discipline**: `#![forbid(unsafe_code)]` across 8 of 9 stable crates; differential logits vs HuggingFace (`3.86e-5` max diff FP32); `compute-sanitizer` memcheck + racecheck (`0` errors/leaks/hazards); deterministic parser fuzzing and 128-request scheduler stress tests.
- **Honest negative results & blocked gates**: Openly discuss why hand-written SIMT tiled GEMM lost `4.15x–6.8x` to Tensor Core `cuBLASLt`, why `W4A16` lost at `B = 8` (`0.75x`) and failed as a speculative draft (`0.73x`), why `cutile-rs` trailed SIMT on multi-tile `RMSNorm`, and why `ncu`, Docker GPU, `triton`, `cute-rs`, and P10-T03 multi-GPU/NIXL/NCCL are honestly marked `BLOCKED`.

---

## 2. High-Frequency Systems Interview Questions & Grounded Answers

### A. Rust & CUDA FFI Safety (P00–P02)
- **Q: Why does Rust ownership alone NOT prove GPU memory safety?**
  - **A**: GPU kernels and DMA copies execute asynchronously on a `CUstream`. Dropping a Rust `DeviceBuffer` or `PinnedHostBuffer` when the host function returns would free or recycle VRAM while the GPU is still reading it! FERRUM ties every recycled pool block and KV block to a `CudaEvent` completion fence (`cuEventQuery` / `CompletionFence`) and keeps buffers alive until GPU completion is verified.
- **Q: How do you isolate `unsafe` in FERRUM?**
  - **A**: Eight of nine stable crates carry `#![forbid(unsafe_code)]`. Only `ferrum-cuda` contains `unsafe` (under `--features cuda`), enforcing `deny(undocumented_unsafe_blocks)` and `deny(multiple_unsafe_ops_per_block)` with explicit `// SAFETY:` comments, checked arithmetic before FFI, and zero-`unsafe` safe wrappers exposed upward.

### B. Paged KV Cache & Prefix Reuse (P05)
- **Q: How does FERRUM prevent ABA use-after-free bugs, Copy-on-Write races, and cross-tenant prefix leaks?**
  - **A**: Every `BlockHandle` carries `(BlockId, BlockGeneration)`—a monotonic `u64` generation incremented on every reallocation—catching stale handles in $O(1)$. Shared full blocks are immutable (`sealed`); mutating a shared or sealed partial tail triggers Copy-on-Write with deferred source release (`prepare_append_deferred_cow`) until the GPU copy fence completes. Prefix cache keys embed a 5-axis `PrefixNamespace` (`model_revision`, `adapter_id`, `dtype`, `tokenizer_config_hash`, `tenant_id`) plus explicit hash-collision chains verifying exact byte/token equality.

### C. Continuous Batching & Scheduling (P06)
- **Q: How does chunked prefill eliminate head-of-line blocking, and how does FERRUM pack ragged batches?**
  - **A**: Without chunking, a 512-token prompt stalls all active decode streams for `~40+ ms`. Chunked prefill caps each prefill slice at `prefill_chunk_size` (`64`), interleaving prefill chunks with active `1`-token decode steps inside one `[T_batch, hidden]` packed ragged tensor (zero padding tokens!) indexed by CSR block tables (`RaggedPagedKvMeta`), skipping the `151,936`-vocab LM head on intermediate chunks. On the 16-request trace, this cut `TTFT p95` by `14.2x` and lifted SLO goodput `15.5x` vs Sequential.

### D. Hardware-Aware Optimization & CUDA Graphs (P07)
- **Q: How did you diagnose the P06 bottleneck and safely capture CUDA Graphs with dynamic paged KV tables?**
  - **A**: Live `nsys` + NVTX3 showed `40.4%` GPU time in low-occupancy paged attention (`1.40 GB/s`) and `3.49 ms` WDDM host launch latency per token. After fixing attention with warp-cooperative Split-K FlashDecoding (`9.57x`) and vertical fusion, we allocated persistent fixed-address GPU + pinned-host staging buffers (`PersistentRaggedMeta`) updated via async H2D DMA before `cuGraphLaunch`, padded active batches into fixed shape buckets `[1, 2, 4, 8]` using `u32::MAX` masked slots, guarded capture against parallel threads with `CAPTURE_LOCK`, and verified `pool_id` + raw base pointers on every replay (`launch_verified`). Host dispatch dropped `147x` (`3,495 -> 23.8 us`) with `max_logit_diff = 0.0`.

### E. Quantization & Speculative Decoding (P08)
- **Q: Why did `W4A16` win by `1.70x` at `B = 1` yet lose at `B = 8`, and how does exact stochastic rejection sampling differ from speculative greedy decoding?**
  - **A**: At `B = 1`, decode is memory-bandwidth-bound (`AI ≈ 1 FLOP/B`), so loading 4-bit weights cuts DRAM traffic `~3.8x`. At `B = 8`, BF16 `cuBLAS` engages Blackwell Tensor Cores while our SIMT `W4A16` kernel hits a compute ceiling (`0.75x`). For speculative decoding, greedy checks `d_i == argmax(p_{i-1})` (matches greedy output only), whereas exact stochastic rejection accepts with $\min(1, p(d_i)/q(d_i))$ and samples the residual $\operatorname{norm}(\max(0, p - q))$ on rejection—proven mathematically and via `chi-squared` (`N = 30,000`) to preserve the exact target distribution $p(x)$—paired with exact paged KV block rollback (`0` leaks).

### F. Experimental CUDA Rust (P09) & Distributed Inference (P10)
- **Q: Should a team migrate CUDA C++ kernels to `cutile-rs` or `cuda-oxide` today?**
  - **A**: Not for production yet (ADR 0010). On RTX 5070, `cuda-oxide v0.5.0` matched CUDA C++ within `0.1%–2%` and Lean 4 `#[verify]` proved bounds/race/barrier safety while erasing PTX `trap;` blocks, and `cutile-rs` hit `98.6%` on `vector_add` with `0` `unsafe`. However, crates.io `cuda-bindings 0.5.1` broke on Windows MSVC, `cutile-rs` trailed `1.38x–3.97x` on multi-tile `RMSNorm` with `167–334 ms` cold JIT, `cuda-oxide` pins `rustc 1.99.1`, and `cute-rs` is Linux-only. Keep `nvcc` CUDA C++ for stability while tracking `cuda-rust` in isolated workspaces.
- **Q: What did P10 prove about disaggregated prefill/decode KV transfer and routing?**
  - **A**: P10 proved the full zero-`unsafe` control plane over loopback TCP (`2`-step `FKVT`/`FAKV` handshake, strict `ModelIdentity`, SHA-256 integrity, mid-stream cancellation, physical block remapping, `0` KV leaks, bit-for-bit greedy & seeded parity) plus tenant-isolated `CacheAware` routing with rotating RR tie-breaking, circuit breakers, bounded retries, and fingerprinted `IdempotencyLedger`. Measuring `22.2 ms` for `12 MiB` over host TCP empirically showed why real GPU disaggregation needs NIXL/RDMA/NVLink, and our live P10-T03 audit honestly marked multi-GPU/NIXL/NCCL `BLOCKED` on a 1-GPU Windows laptop.

---

## 3. 10-Minute Owner-Led Live Demo Runbook (Zero Agent Needed)

Run this exact sequence in PowerShell during a portfolio walkthrough or interview screen-share:

1. **Minute 0–1 — Show architecture & safety discipline**:
   - Open [README.md](../README.md) and [docs/learning/ARCHITECTURE.md](learning/ARCHITECTURE.md). Point out `#![forbid(unsafe_code)]` on 8/9 crates and `experiments/` isolation.
2. **Minute 1–3 — Run one-command live RTX 5070 end-to-end demo**:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\demo.ps1
   ```
   - Talk through what happens live:
     - `ferrum doctor` probes live RTX 5070 (`sm_120`) dynamically via `nvcuda.dll`.
     - `ferrum model inspect` validates all `290` Safetensors tensors offline (zero pickle, zero network).
     - `ferrum run --stream` streams live tokens locally with zero PyTorch.
     - `ferrum serve` starts loopback Axum HTTP/SSE with continuous batching + paged prefix cache, passes the official Python `openai` SDK suite, sweeps `C = 1, 2, 4`, prints live Prometheus metrics (`ferrum_prefix_cache_block_hits_total`, `ferrum_scheduler_iterations_total`), and proves `ferrum_kv_blocks_allocated 0` post-drain!
3. **Minute 3–6 — Walk through the engineering case study & raw benchmarks**:
   - Open [docs/CASE_STUDY.md](CASE_STUDY.md) and [benchmarks/REPORT.md](../benchmarks/REPORT.md).
   - Explain the `nsys` diagnosis -> Split-K (`9.57x`) -> CUDA Graphs (`147x` lower dispatch, `191 -> 1,024 tok/s`) -> `W4A16` (`423 tok/s` `B = 1`) **and** proactively highlight the 3 negative results!
4. **Minute 6–8 — Show hardening & reliability**:
   ```powershell
   cargo test --workspace --locked --test parser_fuzz --test protocol_fuzz --test stress_scheduler
   ```
   - Explain deterministic Safetensors/JSON mutation fuzzing (`0` panics across `2,000+` malformed inputs) and the 128-request multi-tenant scheduler stress test (`0` KV leaks).
5. **Minute 8–10 — Show P10 distributed research & honest hardware gate**:
   ```powershell
   Push-Location experiments\distributed
   cargo test --locked
   cargo run --release --locked --bin p10_t03_audit
   Pop-Location
   ```
   - Point out bit-for-bit loopback TCP KV transfer, live failover + idempotency, labeled `3P+3D` simulation disclaimer, and the honest `BLOCKED` P10-T03 multi-GPU gate.
