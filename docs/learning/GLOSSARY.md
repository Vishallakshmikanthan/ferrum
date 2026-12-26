# FERRUM Cumulative Glossary

This glossary grows with each completed phase. Every acronym and systems term introduced in the lessons is defined here in plain technical English.

| Term | Acronym | Phase | Plain definition |
| :--- | :--- | :--- | :--- |
| Application Binary Interface | ABI | P00 | Low-level binary calling contract between compiled modules (calling convention, type sizes, struct layout, exported symbol names). |
| Cargo Feature Flag | — | P00 | Compile-time toggle in `Cargo.toml` (such as `cuda`) that enables optional dependencies and `#[cfg(feature = "...")]` code paths. |
| Cargo Workspace | — | P00 | Root `Cargo.toml` managing multiple crates that share one `Cargo.lock` lockfile and one `target/` build directory. |
| Compute Capability | CC (`sm_XY`) | P00 | NVIDIA GPU architecture version (`major.minor`, such as `12.0` / `sm_120` for Blackwell) defining hardware instructions and resource limits. |
| Continuous Integration | CI | P00 | Automated check pipeline (GitHub Actions) that runs formatting, linting, and tests on every push or pull request. |
| CUDA Driver API | — | P00 | Low-level C API shipped inside the OS NVIDIA driver (`nvcuda.dll` on Windows, `libcuda.so.1` on Linux). Function names start with `cu`. |
| CUDA Toolkit | — | P00 | NVIDIA developer package containing `nvcc`, C/C++ headers (`cuda.h`), math libraries (`cuBLAS`), and debugging tools (`compute-sanitizer`). |
| Dynamic Library Loading | — | P00 | Opening a shared library at runtime (`LoadLibrary` / `dlopen`, via Rust's `libloading`) so missing drivers can be handled gracefully instead of crashing at startup. |
| Environment Manifest | — | P00 | Versioned JSON snapshot (`EnvironmentManifest`, schema v1) recording OS, CPU, RAM, compiler versions, GPU properties, and compatibility warnings. |
| Foreign Function Interface | FFI | P00 | Mechanism that lets Rust invoke C ABI functions in native shared libraries or compiled CUDA C++ wrappers. |
| Inference Runtime | — | P00 | Program that loads trained neural network weights, manages host/GPU memory, schedules requests, and runs tensor math to produce output tokens. |
| Key-Value Cache | KV Cache | P00 | GPU/host memory storing previously computed attention Keys and Values so decode steps do not recompute earlier prompt tokens. |
| Lockfile | `Cargo.lock` | P00 | Machine-generated file pinning exact crate versions and checksums for reproducible builds. |
| Out of Memory | OOM | P00 | Allocation failure when a process requests more host RAM or GPU VRAM than is available. |
| Streaming Multiprocessor | SM | P00 | Primary parallel compute unit on an NVIDIA GPU containing CUDA cores, Tensor Cores, warp schedulers, registers, and shared memory. |
| Tesla Compute Cluster | TCC | P00 | Compute-only NVIDIA Windows driver mode (available on workstation/datacenter GPUs) with lower launch overhead than WDDM. |
| Typed Error | `Result<T, E>` | P00 | Rust enum (`FerrumError`) modeling explicit failure cases so callers handle or propagate errors instead of panicking or hiding failures. |
| Video Random Access Memory | VRAM | P00 | High-bandwidth on-board GPU memory holding model weights, activations, and KV cache. |
| Warp | — | P00 | Group of 32 GPU threads executing in lockstep on an SM. |
| Windows Display Driver Model | WDDM | P00 | Standard Windows GPU driver model shared with desktop display rendering (`TCC_DRIVER = 0`). |
| Absolute / Relative Tolerance | `atol` / `rtol` | P01 | Numeric comparison threshold: $\|a - b\| \le \text{atol} + \text{rtol} \cdot \|b\|$. |
| Atomic Reference Counting | `Arc<T>` | P01 | Thread-safe smart pointer sharing immutable ownership of backing storage across zero-copy tensor views. |
| Backend Trait | `trait Backend` | P01 | Object-safe Rust interface (`Send + Sync`) implemented by CPU and (P02+) CUDA compute backends. |
| Borrowing | `&T` / `&mut T` | P01 | Lending access to a value without moving ownership; enforces either multiple readers or one exclusive writer at compile time. |
| Causal Mask | — | P01 | Attention rule preventing query token $i$ from attending to future keys $j > i$. |
| Checked Arithmetic | — | P01 | Integer operations (`checked_mul`, `checked_add`) returning `None` on overflow instead of silently wrapping. |
| Contiguous Layout | — | P01 | Row-major layout where elements sit back-to-back with rightmost stride `1` and no gaps. |
| Data Type | `DType` | P01 | Numeric element format (`F32`, `F16`, `Bf16`, `I32`, `U32`, `U8`). |
| Differential Testing | — | P01 | Comparing FERRUM operator outputs against an independent reference (PyTorch) on identical randomized inputs. |
| Grouped Query Attention | GQA | P01 | Attention layout where `H_q / H_kv` query heads share each Key/Value head to shrink KV cache VRAM. |
| Half Precision | `F16` / `Bf16` | P01 | 16-bit floating-point formats (IEEE binary16 and Google bfloat16). |
| Resource Acquisition Is Initialization | RAII | P01 | Tying buffer deallocation to object lifetime (`Drop`) so allocations cannot leak on error paths. |
| Root Mean Square Normalization | RMSNorm | P01 | Vector normalization dividing by $\sqrt{\frac{1}{D}\sum x_j^2 + \epsilon}$ and scaling by weight $w_j$. |
| Rotary Positional Embedding | RoPE | P01 | Position encoding rotating head dimension pairs by angles $\theta_i = \text{pos} \cdot \text{base}^{-2i/d}$ (half-split in Qwen2.5/Llama). |
| Sigmoid Linear Unit | SiLU | P01 | Smooth activation function $\text{SiLU}(x) = x / (1 + e^{-x})$. |
| Storage Offset | — | P01 | Element offset from the start of backing storage to logical element `(0, ..., 0)` of a tensor view. |
| Stride | — | P01 | Flat element step required to advance by `1` along a tensor axis. |
| SwiGLU | — | P01 | Gated MLP activation computing $\text{SiLU}(\text{gate}) \odot \text{up}$. |
| Zero-Sized Type | ZST | P01 | Rust struct with zero fields (`CpuBackend`, 0 bytes) used to attach trait implementations without memory overhead. |
| Block-Stride Loop | — | P02 | CUDA loop (`for (col = tid; col < cols; col += blockDim.x)`) letting a fixed block process arbitrary row widths without divergent barriers. |
| Coalesced Memory Access | — | P02 | Warp access pattern where 32 threads access 32 adjacent 4-byte floats, merging into one 128-byte memory transaction. |
| Column-Major Layout | — | P02 | Fortran / cuBLAS matrix layout storing consecutive elements along columns rather than rows. |
| Compute Sanitizer | — | P02 | NVIDIA GPU runtime verification suite (`memcheck` for bounds/leaks; `racecheck` for shared-memory hazards). |
| CUDA Binary | CUBIN | P02 | Ahead-of-time native GPU machine code (SASS) for a specific `sm_XY` architecture, loaded directly without PTX JIT. |
| Direct Memory Access | DMA | P02 | Hardware transfer engine copying pinned host RAM to/from GPU VRAM over PCIe asynchronously. |
| Event | `CUevent` | P02 | GPU stream marker used for non-blocking completion queries (`cuEventQuery`), stream dependencies, and device timing (`cuEventElapsedTime_v2`). |
| Event-Safe Reclamation | — | P02 | Quarantining released GPU memory blocks until their completion event signals `CUDA_SUCCESS` before recycling them into free lists. |
| General Matrix Multiply | GEMM | P02 | Matrix multiply $C = \alpha AB + \beta C$ accelerated by `cuBLAS`. |
| Kernel Fusion | — | P02 | Combining sequential memory-bound ops (such as `silu` + `mul`) into one kernel so intermediates stay in registers. |
| Leading Dimension | `lda`/`ldb`/`ldc` | P02 | Stride in elements between consecutive columns (column-major BLAS) or rows (row-major C/Rust). |
| Page-Locked (Pinned) Memory | — | P02 | Non-swappable host memory (`cuMemHostAlloc`) required for true asynchronous PCIe DMA. |
| Primary Context | — | P02 | Shared per-device CUDA context (`cuDevicePrimaryCtxRetain`) required for seamless `cuBLAS` interoperability. |
| Shared Memory | SMEM | P02 | Fast on-chip SRAM shared across threads inside one CUDA block. |
| Stream | `CUstream` | P02 | Ordered FIFO queue of asynchronous GPU copies and kernel launches. |
| Warp Shuffle | `__shfl_down_sync` | P02 | Register-to-register lane exchange inside a 32-thread warp without touching shared memory. |
| Byte-Pair Encoding | BPE | P03 | Subword tokenization algorithm merging frequent byte pairs into integer vocabulary IDs (`151,936` entries in Qwen2.5). |
| Chat Template (ChatML) | — | P03 | Deterministic multi-turn text wrapper (`<\|im_start\|>role\ncontent<\|im_end\|>\n`) matching instruction fine-tuning. |
| Contiguous KV Cache | — | P03 | Pre-allocated per-layer `[num_kv_heads, max_seq_len, head_dim]` buffer holding past attention Keys and Values (`12 KiB/token` in BF16 for Qwen2.5-0.5B). |
| Cosine Similarity | — | P03 | Directional vector agreement $\frac{a \cdot b}{\|a\|\|b\|}$ used to compare activations and full-vocabulary logits against HuggingFace Transformers. |
| Decode Phase | — | P03 | Memory-bandwidth-bound autoregressive loop processing one newly generated token (`S = 1`) per step against the KV cache. |
| Decoder-Only Transformer | — | P03 | Autoregressive stack of `L` blocks (Pre-RMSNorm -> Causal Self-Attention + Residual -> Pre-RMSNorm -> SwiGLU MLP + Residual) + final RMSNorm + LM head. |
| End-of-Sequence Token | EOS | P03 | Special stop token ID (`151645` `<\|im_end\|>` or `151643` `<\|endoftext\|>` in Qwen2.5-Instruct) terminating generation cleanly. |
| Greedy Decoding | — | P03 | Deterministic argmax selection ($\arg\max_v z_v$), breaking exact ties by lowest token ID. |
| Language Model Head | LM Head | P03 | Final linear projection mapping `[1, hidden_size]` last-token hidden state to `[vocab_size]` unnormalized next-token logits. |
| Logit Margin | — | P03 | Gap $z_{(1)} - z_{(2)}$ between top-1 and top-2 vocabulary logits; margins smaller than 16-bit ULP can flip under BF16 rounding. |
| Mixed-Precision Accumulation | — | P03 | Storing weights and activations in 16-bit (`BF16`/`FP16`) while accumulating dot products, norms, and softmax sums in 32-bit `FP32` (`CUBLAS_COMPUTE_32F`). |
| Nucleus Sampling (Top-p) | — | P03 | Keeping the smallest prefix of highest-probability tokens whose cumulative probability reaches `top_p`, renormalizing, and sampling via inverse CDF. |
| Online Softmax | — | P03 | Single-pass streaming softmax tracking running max $m$ and rescaled denominator $l$ across key tiles (`TILE_K = 256`) in $O(1)$ extra VRAM. |
| Pinned Revision | — | P03 | Immutable 40-character Git commit SHA (`7ae557604adf67be50417f59c2c2f167def9a775`) + SHA-256 verifying exact weights and license provenance. |
| Prefill Phase | — | P03 | Compute-bound initial pass over all $P$ prompt tokens (`S = P`) populating KV cache slots `0..P` and emitting the first token. |
| Safetensors | — | P03 | Zero-code binary tensor archive (8-byte header length + JSON metadata + raw contiguous bytes), preventing Python `pickle` code execution. |
| Tied Word Embeddings | — | P03 | Sharing one `[vocab_size, hidden_size]` weight matrix between `model.embed_tokens.weight` and `lm_head.weight` (`Arc` zero-copy in CPU RAM and VRAM). |
| Time Per Output Token | TPOT | P03 | Average latency per generated decode token after the first token (`decode_ms / decode_steps`). |
| Time To First Token | TTFT | P03 | End-to-end latency from prompt submission through prefill + first sampled token. |
| Unit in the Last Place | ULP | P03 | Spacing between adjacent representable floats at magnitude $|x|$ (`~|x| * 2^-7` in BF16, `~|x| * 2^-10` in FP16, `~|x| * 2^-23` in FP32). |
| Atomic File Write | — | P04 | Downloading bytes to a `.part` temporary file, verifying its SHA-256 digest, and renaming into place so crashes never leave corrupt checkpoints. |
| Backpressure | — | P04 | Bounded channel capacity forcing upstream callers to slow down or receive HTTP `503 Service Unavailable` rather than buffering unbounded memory. |
| Cancel-on-Drop Guard | — | P04 | RAII struct (`ActiveRequestGuard`) attached to an HTTP future or SSE stream whose `Drop` flips an `AtomicBool` cancel flag and decrements `active_requests` on disconnect. |
| Concurrency Sweep | — | P04 | Running fixed request batches across increasing simultaneous client counts (`1, 2, ...`) to measure queueing delay, tail latency, and saturation. |
| Constant-Time Comparison | — | P04 | Byte-wise XOR equality loop comparing API keys without short-circuiting on the first mismatched byte. |
| Cooperative Streaming Callback | — | P04 | Synchronous per-token callback (`FnMut(TokenEvent) -> StreamControl`) inside `ferrum-engine` delivering live tokens and stopping decode cleanly on cancel. |
| Latency Percentiles | `p50`/`p95`/`p99` | P04 | Quantiles where 50%, 95%, or 99% of requests finish within the reported latency, revealing tail spikes hidden by averages. |
| Liveness vs Readiness | `/health` vs `/ready` | P04 | `/health` confirms the HTTP server event loop is alive; `/ready` returns `200` only once model weights and the inference worker are ready (`503` otherwise). |
| Loopback Interface | `127.0.0.1` / `::1` | P04 | Host-only network interface reachable strictly from the local machine, preventing accidental LAN/WAN GPU exposure. |
| Offline-First Execution | — | P04 | Running `model inspect`, `run`, and `serve` strictly against local files with zero outbound internet calls. |
| OpenAI-Compatible Subset | — | P04 | Documented subset of `/v1/models` and `/v1/chat/completions` (`docs/API.md`) rejecting unsupported parameters explicitly with HTTP `400`. |
| Prometheus Exposition Format | — | P04 | Plain-text telemetry format (`# HELP`, `# TYPE`, counters, gauges) scraped from `GET /metrics`. |
| Server-Sent Events | SSE | P04 | Unidirectional HTTP streaming protocol (`text/event-stream`) delivering incremental `data: <json>\n\n` chunks ending with `data: [DONE]\n\n`. |
| Token-Bucket Rate Limiter | — | P04 | Admission control algorithm refilling permits at `rpm / 60` tokens/sec up to burst capacity and returning HTTP `429` + `Retry-After` when empty. |
| Tokio Async Runtime | — | P04 | Cooperative multi-threaded Rust async executor handling concurrent HTTP/SSE connections without spawning one OS thread per socket. |
| ABA Problem | ABA | P05 | Bug where a physical slot (`BlockId`) is freed and reallocated to a new owner, fooling a stale handle unless guarded by a monotonic `BlockGeneration`. |
| Automatic Prefix Caching | APC | P05 | Transparently indexing sealed full KV blocks by exact `(PrefixNamespace, block_size, token_prefix)` so matching future prompts skip prefill compute. |
| Block Generation ID | — | P05 | Monotonic `u64` counter incremented on every new physical block allocation so stale `BlockHandle`s fail in $O(1)$. |
| Block Table | — | P05 | Per-sequence mapping (`BlockTable`) from logical block indices to physical `BlockHandle`s plus exact logical `num_tokens`. |
| Completion Fence | — | P05 | Hardware-independent trait (`CompletionFence`) abstracting async completion (`CudaEventFence` on CUDA; `ImmediateFence` / `ManualFence` on CPU/tests). |
| Copy-on-Write | CoW | P05 | Deferring physical KV block duplication until a sequence mutates a shared (`ref_count > 1`) or `sealed` partial tail block (`ferrum_paged_kv_copy_block_*`). |
| External Fragmentation | — | P05 | Wasted free VRAM split into non-contiguous holes between allocations so a new contiguous allocation fails despite enough total free bytes; `0%` in paged pools. |
| Hash Collision Verification | — | P05 | Storing explicit collision chains (`HashMap<u64, Vec<CachedEntry>>`) and verifying exact byte-for-byte namespace + token equality on every lookup. |
| Internal Fragmentation | — | P05 | Wasted VRAM inside a request's own allocation (unused `max_seq_len` tail in contiguous caches; strictly `<= B - 1` tokens in paged caches). |
| Least Recently Used Eviction | LRU | P05 | Evicting the oldest unreferenced (`ref_count == 0`, `CachedEvictable`) cached block first after verifying its completion fence. |
| Paged Attention | — | P05 | Causal GQA kernel gathering Keys and Values from non-contiguous physical blocks via `block_table[k_pos / B]` and `k_pos % B` (`ferrum_paged_gqa_attention_*`). |
| Prefix Namespace | — | P05 | Strict isolation tuple `(model_revision, adapter_id, dtype, tokenizer_config_hash, tenant_id)` scoping all prefix cache lookups and insertions. |
| Sealed Block | — | P05 | Full physical KV block (`B` tokens) marked immutable so multiple sequences or the prefix cache can share it safely without in-place mutation. |
| Suffix Prefill | — | P05 | Running prefill strictly over uncached trailing prompt tokens starting at `start_pos = matched_prefix_tokens > 0` while attending to cached prefix blocks. |
| Chunked Prefill | — | P06 | Splitting a long prompt's uncached suffix into `<= prefill_chunk_size` slices executed across iterations alongside active decode tokens so no long prompt stalls active streams. |
| Continuous Batching | — | P06 | Iteration-level scheduling that adds waiting requests and removes finished/cancelled requests between single Transformer forward passes. |
| Fair Queueing (Tenant Round-Robin) | — | P06 | Rotating admission turns across per-tenant waiting queues so one flooding tenant cannot starve other tenants. |
| Fixed Request Trace | — | P06 | Deterministic list of `(arrival_offset_ms, tenant_id, prompt_tokens, max_new_tokens, seed)` replayed identically across scheduling modes for controlled comparisons. |
| Goodput (SLO Goodput) | — | P06 | Throughput counted strictly over requests meeting every declared latency SLO (`TTFT <= max_ttft_ms` AND `TPOT <= max_tpot_ms`). |
| Head-of-Line Blocking | HoL | P06 | Queue or batch stall where one long sequence blocks shorter or newer requests behind it. |
| Packed (Ragged) Batching | — | P06 | Concatenating variable-length active token slices into `[T_batch, hidden]` with zero padding tokens using CSR block tables (`RaggedPagedKvMeta`). |
| Queue Delay | — | P06 | Wall-clock duration from request arrival (`enqueue`) until scheduler admission (`Queued -> Prefill`). |
| Service Level Objective | SLO | P06 | Explicit user-facing latency bound (for example, `TTFT <= 500 ms` and `TPOT <= 40 ms`). |
| Starvation Prevention (Aging Boost) | — | P06 | Promoting any waiting request whose wait exceeds `max_wait_iterations_before_boost` ahead of younger requests so no request waits indefinitely. |
| Static Batching | — | P06 | Batching up to `B` requests together and holding admission closed until every sequence in the batch finishes. |
| Arithmetic Intensity | AI (FLOP/B) | P07 | Ratio of floating-point operations performed to total DRAM bytes read and written (`FLOPs / Bytes`); determines whether a kernel is memory-bound or compute-bound. |
| Autotuning Cache | — | P07 | Persistent JSON lookup table (`configs/gemm-autotune-*.json`) keyed by `(device, CC, dtype, M, K, N, bias)` storing the fastest empirically measured GEMM algorithm. |
| cuBLASLt | — | P07 | NVIDIA's lightweight matrix-multiply library exposing explicit algorithm heuristics, workspace caps, and fused bias epilogues (`CUBLASLT_EPILOGUE_BIAS`). |
| CUDA Graph | — | P07 | Immutable GPU execution DAG (`CUgraph` / `CUgraphExec`) recording hundreds of kernels and dependencies once so steady-state decode replays them via a single `cuGraphLaunch`. |
| Decode Shape Bucket | — | P07 | Fixed padded batch size (`[1, 2, 4, 8]`) used to capture reusable CUDA Graphs without recompiling a separate graph for every dynamic batch count. |
| External Baseline Comparison | — | P07 | Independent Python benchmark (`python/bench/p07_triton_pytorch_compare.py`) comparing FERRUM kernels and decode against PyTorch/Triton/HuggingFace with zero runtime coupling. |
| Fixed-Address Staging Buffer | — | P07 | Pre-allocated GPU and pinned-host buffers (`PersistentRaggedMeta`) whose device pointers stay constant across iterations so CUDA Graph replay updates metadata via async DMA without re-capture. |
| NVIDIA Tools Extension v3 | NVTX3 | P07 | Lightweight C/C++ profiling annotation API marking named CPU/GPU ranges (`NvtxRange`) on Nsight Systems timelines with near-zero overhead. |
| Nsight Compute / Nsight Systems | `ncu` / `nsys` | P07 | NVIDIA profilers: `nsys` captures system-wide CPU/API/NVTX/GPU timelines; `ncu` collects hardware SM/DRAM performance counters (requires admin/counter permissions on Windows). |
| Pool Identity Guard | `pool_id` | P07 | Monotonic `u64` identifier plus raw-pointer check (`CudaGraphExec::launch_verified`) preventing stale CUDA Graphs from launching against a replaced KV cache allocation. |
| Ridge Point | — | P07 | Hardware Roofline transition (`Peak FLOP/s / Peak DRAM BW`) separating memory-bandwidth-bound kernels (`AI < ridge`) from compute-bound kernels (`AI >= ridge`). |
| Roofline Model | — | P07 | Performance ceiling model bounding kernel throughput by `min(Peak Compute, AI * Peak Bandwidth)`. |
| Shared-Memory Tiled GEMM | — | P07 | Custom SIMT matrix multiply (`64x64x16` SMEM tiles with `+1` bank-conflict padding and `4x4` register blocking) contrasting hand-written CUDA C++ against Tensor Core `cuBLASLt`. |
| Split-K FlashDecoding | — | P07 | Attention parallelization splitting long KV contexts across `S` CUDA blocks per `(token, head)` and merging partial `(m, l, o)` states via log-sum-exp reduction (`ferrum_paged_gqa_splitk_reduce`). |
| Stream Capture | — | P07 | Recording GPU kernel launches and async copies on a non-blocking stream (`cuStreamBeginCapture_v2` .. `cuStreamEndCapture`) into a replayable `CUgraph` without executing them immediately. |
| Vertical Operator Fusion | — | P07 | Merging sequential elementwise/normalization/projection stages (`fused_add_rms_norm`, `fused_q_bias_rope`, `fused_kv_bias_rope_paged_write`) into one kernel so intermediates stay in registers. |
| Warp-Cooperative Coalescing | — | P07 | Mapping a 32-thread warp across `head_dim = 64` (2 elements/lane) so paged KV loads issue contiguous 128-byte DRAM transactions instead of strided scalar reads. |
| Acceptance Rate | $\alpha$ | P08 | Empirical fraction of drafted tokens accepted by the target model (`total_draft_accepted / total_draft_proposed`). |
| Adaptive Draft Controller | — | P08 | Closed-loop controller (`AdaptiveDraftController`) tracking EMA acceptance $\hat{\alpha}$ and measured draft/verify latencies to choose optimal draft lookahead $K^*$ dynamically. |
| Bits Per Weight | BPW | P08 | Effective average storage bits per quantized weight including scale metadata (`4 + 16/G` = `4.125` BPW for `W4 G=128` with `FP16` scales). |
| Bonus Token | $t_{K+1}$ | P08 | Extra free token emitted from target logit row $p_K$ whenever all $K$ drafted tokens are accepted in one verification pass. |
| Fused Dequant-GEMV | `W8A16` / `W4A16` | P08 | Warp-cooperative CUDA kernel (`quant_gemm.cu`) that loads packed `int8` or nibble-packed `int4` weights into registers via `uint32_t` loads and dequantizes on-the-fly without writing dequantized weights to VRAM. |
| Groupwise Quantization | `G = 64 / 128` | P08 | Partitioning each weight row into contiguous groups of `G` elements with local scales so single outlier weights do not crush precision across the entire row. |
| Native `FP8 E4M3` / `NVFP4 E2M1` | `FP8` / `NVFP4` | P08 | Blackwell `sm_120` native Tensor Core formats (`CUDA_R_8F_E4M3`, `CUDA_R_4F_E2M1 + VEC16_UE4M3`) executed directly in hardware via `cuBLASLt` (distinct from storage-compression register dequant). |
| Offset-Binary `S4` Nibble Packing | — | P08 | Storing two signed 4-bit weights $q \in [-7, +7]$ per byte as `(q + 8) & 0xF` (low nibble even `k`, high nibble odd `k`) for branchless unpacking `(nibble as i8) - 8`. |
| Perplexity | PPL | P08 | Exponentiation of mean teacher-forced next-token negative log-likelihood ($\exp(\text{mean NLL})$) on a fixed text fixture; quantitative metric for quantization fidelity. |
| Residual Distribution | $p_{\text{res}}$ | P08 | Normalized difference $\operatorname{norm}(\max(0, p - q))$ sampled upon rejection in exact stochastic speculative decoding so marginal output equals $p(x)$ mathematically. |
| Speculative Decoding | — | P08 | Generating $K$ draft tokens with a fast model and verifying all $K + 1$ positions in ONE target forward pass with exact KV rollback on rejection. |
| Speculative Greedy vs Stochastic Rejection | — | P08 | Greedy checks `d_i == argmax(p_{i-1})` (matches baseline greedy output only); Stochastic Rejection accepts with $\min(1, p/q)$ and samples $p_{\text{res}}$ (mathematically distribution-preserving). |
| Bounds-Check Elision | — | P09 | Deleting runtime `mir.assert` (`trap;`) slice/`SharedArray` checks from emitted PTX after compile-time Lean 4 proofs (`#[verify]`) discharge bounds obligations with `0 sorryAx`. |
| `cuda-oxide` (SIMT Rust) | — | P09 | Experimental NVIDIA custom `rustc` codegen backend (`rustc_codegen_cuda.dll`, pinned Rust `1.99.1`, `Rust MIR -> Pliron -> LLVM 23 -> PTX`) for writing SIMT GPU kernels directly in Rust. |
| `cute-rs-preview` | — | P09 | Experimental NVIDIA Rust port of CUTLASS CuTe (`cute-layout` pure Rust algebra + Linux-only `libCutlassCompiler.so 4.8.1` device backend; blocked on Windows). |
| `cutile-rs` (Tile IR Rust) | — | P09 | Experimental NVIDIA stable-Rust proc-macro DSL (`#[cutile::module]`) compiling tile-level tensor operations to CUDA Tile IR bytecode and JIT-assembling `sm_120` CUBIN via `tileiras.exe`. |
| `DisjointSlice<T>` | — | P09 | Device output slice wrapper in `cuda-oxide` restricting each 1-D thread to mutate only its own `ThreadIndex` slot, proving disjoint per-thread writes via Rust's type system. |
| Launch Contract (`#[launch_contract]`) | — | P09 | Compile-time attribute in `cuda-oxide` generating a checked `PreparedLaunch` host wrapper that validates grid/block geometry and buffer length preconditions before GPU submission. |
| Lean 4 Kernel Verification (`#[verify]`) | — | P09 | Preview `cuda-oxide` pass exporting `PostMem2Reg` MIR to Lean `v4.33.1` to machine-check `no_oob_idx`, `no_data_race`, `disjoint_writes`, `writes_all_elems`, and `uniform_barriers` at compile time (proves safety, NOT math formulas). |
| Bounded Retries | — | P10 | Capping failover attempts (`max_attempts`) with deterministic exponential backoff (`RetryPolicy`) and retrying ONLY transient/transport/capacity errors (`is_retryable()`), never deterministic identity or version mismatches. |
| Cache-Aware Routing | — | P10 | Selecting prefill workers by scoring tenant-scoped prefix cache hits minus live load and KV pressure, breaking exact score ties via rotating round-robin (`CacheAwareRouter`). |
| Circuit Breaker | — | P10 | Per-worker health state machine (`Healthy -> Degraded -> OpenCircuit -> HalfOpen`) temporarily excluding failing workers until cooldown probes succeed (`WorkerHealthTracker`). |
| Disaggregated Serving | P/D Split | P10 | Running compute-bound prefill and bandwidth-bound decode on separate worker pools connected by KV cache transfer (`PrefillWorker` -> `DecodeWorker`). |
| GPUDirect RDMA | GDR | P10 | Hardware path letting an InfiniBand/RoCE NIC DMA directly between remote GPUs' VRAM without staging through host RAM/TCP (blocked on single-GPU Windows laptop). |
| Idempotency Ledger | — | P10 | Bounded TTL per-tenant table keyed by `(tenant_id, idempotency_key)` storing a SHA-256 request fingerprint and outcome so duplicate retries return cached output and key reuse with different payloads fails closed (`IdempotencyConflict`). |
| Model Identity | — | P10 | Strict cross-worker compatibility tuple (`model_id`, `model_revision`, `adapter_id`, `tokenizer_config_hash`, `dtype`, `L`, `H_kv`, `D`) checked before accepting KV transfer bytes. |
| NVIDIA Collective Communications Library | NCCL | P10 | Linux-only multi-GPU collective communication library (`AllReduce`, `AllGather`) powering Tensor Parallelism (blocked on Windows / single GPU). |
| NVIDIA Inference Xfer Library | NIXL | P10 | Asynchronous point-to-point KV transfer library (`VRAM -> NVLink / GPUDirect RDMA -> VRAM`) used by NVIDIA Dynamo (blocked on Windows / single GPU). |
| Physical Block Remapping | — | P10 | Decoding canonical logical-order `[L, 2, H_kv, P, D]` KV wire payloads into fresh physical block IDs owned by the decode worker's independent `PagedKvManager`. |
| Tensor Parallelism | TP | P10 | Sharding Transformer layer weights across `TP` GPUs with `2 * L` `AllReduce` barriers per forward pass; latency-bound for small models over PCIe, essential for 70B+ models over NVLink. |
| Dependency & Provenance Audit | — | P11 | Automated verification (`scripts/dependency_audit.py` + CI `rustsec/audit-check`) inspecting `Cargo.lock` crate registry provenance, license allowlists, `#![forbid(unsafe_code)]` coverage, and security advisories. |
| Deterministic Mutation Fuzzing | — | P11 | Seeded corpus + byte/structural mutation test suites (`parser_fuzz.rs`, `protocol_fuzz.rs`) proving zero panics and fail-closed `Err(...)` handling across thousands of hostile inputs on stable Rust CI. |
| Fail-Closed Security | — | P11 | Defaulting to explicit denial whenever a safety invariant is missing or violated (e.g., refusing non-loopback binds without auth + rate limit, rejecting unknown JSON fields, refusing unpinned downloads). |
| Release Tag Gate | — | P11 | Mandatory pre-release checkpoint (`docs/RELEASE_CHECKLIST.md`) holding `git tag v0.1.0` until the owner completes a fresh-checkout reproduction and explicitly approves publishing the tag. |
| STRIDE Threat Model | STRIDE | P11 | Structured security analysis categorizing Spoofing, Tampering, Repudiation, Information Disclosure, Denial of Service, and Elevation of Privilege with concrete code mitigations (`docs/THREAT_MODEL.md`). |
