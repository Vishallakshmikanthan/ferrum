# P07-T03: Persistent Fixed-Address Metadata Buffers and CUDA Graphs for Decode Shape Buckets
Status: verified

## What problem does this solve?

Phase [P07-T02](P07-T02-kernel-fusion-splitk-attention-tiled-gemm-and-cublaslt.md) cut GPU kernel execution sharply (`9.57x` faster long-context paged attention, `1.46x–2.90x` faster end-to-end `Qwen2.5-0.5B-Instruct` BF16), yet two pure host/driver bottlenecks diagnosed in [P07-T01](P07-T01-profiling-nvtx-and-roofline-analysis.md) still limited decode latency:

1. **Per-step metadata allocation & synchronous round-trips**: Calling `DeviceBuffer::from_host_slice(...)` `7` times per `forward_paged_batch` invoked `7` `cuMemAlloc_v2`, `7` `cuStreamSynchronize`, and `7` `cuMemFree_v2` driver calls on every decode token.
2. **Per-step Windows WDDM kernel dispatch overhead**: Even after P07-T02 kernel fusion cut launches from `508 -> ~316` per step, submitting hundreds of individual `cuLaunchKernel` / `cuBLAS` calls per decode step still added `~1.0–1.5 ms` of host dispatch latency and WDDM submission gaps between kernels.

Solving this matters to AI infrastructure because **CUDA Graphs** (`cuStreamBeginCapture_v2` -> `cuGraphInstantiateWithFlags` -> `cuGraphLaunch`) let the runtime record an entire `340–388`-node Transformer decode DAG once and replay the whole pass in **one `22.1 us` `cuGraphLaunch` call**, driving single-stream decode down to **`5.23 ms`** (`191.1 tok/s`, **`59.6%`** of empirical GDDR7 bandwidth!) and batch-8 decode past **`1,024 tok/s`** on our laptop RTX 5070 with **`0.0` max logit diff** vs eager mode.

## Prerequisites and glossary

Read [P07-T01](P07-T01-profiling-nvtx-and-roofline-analysis.md), [P07-T02](P07-T02-kernel-fusion-splitk-attention-tiled-gemm-and-cublaslt.md), [P02-T04](P02-T04-pinned-memory-pool-events-timing-and-sanitizer.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| CUDA Graph | `CUgraph` / `CUgraphExec` | Captured Directed Acyclic Graph (DAG) of GPU kernels and dependencies instantiated into a replayable executable handle (`CUgraphExec`) submitted in a single `cuGraphLaunch` call. |
| Thread-Local Stream Capture | `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL` | Stream capture mode recording operations on the calling thread's stream without restricting unrelated host threads (such as HTTP `/health` or event polling). |
| Fixed-Address Buffers | — | Pre-allocated GPU buffers whose `CUdeviceptr` addresses stay constant across decode steps; dynamic step values (`token_ids`, `positions`, `token_seq_ids`, CSR block tables) are overwritten via async pinned H2D DMA before each replay. |
| Decode Shape Bucket | `B in {1, 2, 4, 8}` | Fixed padded batch size for which an isolated `DecodeGraphBucket` (scratch + metadata + `CudaGraphExec`) is captured; `N <= B` active decode sequences pad unused slots with sentinel `token_seq_ids[pad] = u32::MAX`. |
| Verified Graph Binding | `launch_verified` | Runtime check verifying that every live `(device_ptr, byte_len)` matches the captured fingerprint before invoking `cuGraphLaunch`, enabling zero-`unsafe` replay inside `#![forbid(unsafe_code)]` crates. |
| Pool Identity Guard | `pool_id` | Globally unique monotonic `u64` assigned to every `GpuPagedKvPool` and hashed into `DecodeGraphKey` so a captured graph can never replay against a freed or replaced KV pool even if VRAM addresses are reused. |

## Worked example (small numbers)

Suppose decode buckets are `[1, 2, 4, 8]`, `GRAPH_MAX_BT_ENTRIES = 16,384`, and `3` active sequences `{S0 (pos=120), S1 (pos=45), S2 (pos=310)}` are decoding:

1. **Bucket selection**: All `3` entries have `token_ids.len() == 1 && compute_logits == true`, `3 <= 8`, and total CSR block-table entries (`31 <= 16,384`). Smallest matching bucket is **`B = 4`**.
2. **Side-effect-free capture (paid once per bucket)**:
   - Initializes `bucket_meta.token_seq_ids = [u32::MAX, u32::MAX, u32::MAX, u32::MAX]`.
   - Runs 1 dry eager warmup pass (initializing `cuBLAS` internal workspaces for `M = 4` while every KV kernel sees `seq_i == u32::MAX >= 4` and touches **ZERO** KV pool slots!).
   - Captures `388` GPU nodes into `CudaGraph` and instantiates `CudaGraphExec` with the exact `(device_ptr, byte_len)` fingerprint of `bucket_scratch`, `bucket_meta`, and all `48` `k_pool`/`v_pool` layer buffers.
3. **Steady-state replay (paid on every decode step)**:
   - Writes `token_ids = [t0, t1, t2, 0]`, `positions = [120, 45, 310, 0]`, `token_seq_ids = [0, 1, 2, u32::MAX]`, `bt_offsets`, `bt_lens`, `flat_block_tables[0..31]` into pinned host RAM and enqueues `6` async H2D copies (`~88 us`, `0` allocs, `0` mid-step syncs).
   - Verifies live pointer bindings and invokes **`1` `cuGraphLaunch`** (`22.1 us`!).
   - Downloads ONLY the first `3 * vocab_size` logits via `copy_prefix_to_host_f32` (skipping padding slot `3`).
4. **Mid-decode cancellation (`3 -> 2` sequences)**:
   - Cancelling `S1` releases its blocks guarded by `CudaEventFence`. On the next step, `{S0, S2}` (`2` active sequences) selects bucket **`B = 2`** (or if `4 -> 3`, masks slot `3` to `u32::MAX`), touching **zero** cancelled blocks with **zero** stale pointers and **zero** KV leaks.

## Architecture and data flow

```mermaid
flowchart TD
  REQ["forward_paged_batch(entries, pool)"] --> CHECK{"Pure decode (all len==1 &amp; logits)<br/>AND N &lt;= max_bucket<br/>AND bt_entries &lt;= 16384<br/>AND graphs enabled?"}

  CHECK -- "No (prefill / chunk / mixed / oversized)" --> EAGER["Eager Fallback (eager_fallbacks++)<br/>Persistent Pinned eager_meta + self.scratch<br/>enqueue_paged_batch_kernels()"]
  CHECK -- "Yes -> smallest B &gt;= N" --> KEY["DecodeGraphKey<br/>(B, pool_id, num_blocks, block_size, splitk, fused)"]

  KEY --> HIT{"Cached in<br/>decode_graphs?"}
  HIT -- "Miss" --> CAP["Allocate isolated DecodeGraphBucket (scratch + meta)<br/>Mask seq_ids=u32::MAX -> 1 dry warmup -> capture_graph()<br/>instantiate_with_bindings(scratch + meta + pool)"]
  CAP --> META
  HIT -- "Hit" --> META["Async Pinned H2D Metadata Upload<br/>(slots N..B masked to seq_id=u32::MAX)<br/>0 cuMemAlloc, 0 mid-step sync"]

  META --> LAUNCH["exec.launch_verified(stream, live_bindings)<br/>1 cuGraphLaunch (22.1 us) -> 340..388 GPU nodes!"]
  LAUNCH --> D2H["copy_prefix_to_host_f32(N * vocab_size)<br/>(downloads only active rows, 0.0 diff vs eager)"]
```

## Implementation steps and code walkthrough

1. **CUDA Driver API Graph Bindings & Safe RAII Wrappers (`crates/ferrum-cuda`)**:
   - [`crates/ferrum-cuda/src/ffi.rs`](../../crates/ferrum-cuda/src/ffi.rs) (`lines 38–61, 185–208, 795–893`): resolved `cuStreamBeginCapture_v2`, `cuStreamEndCapture`, `cuStreamIsCapturing`, `cuGraphGetNodes`, `cuGraphInstantiateWithFlags`, `cuGraphLaunch`, `cuGraphExecDestroy`, and `cuGraphDestroy` dynamically from `nvcuda.dll` / `libcuda.so` using verified `CUDA 13.5` `cuda.h` signatures.
   - [`crates/ferrum-cuda/src/graph.rs`](../../crates/ferrum-cuda/src/graph.rs) (`CudaGraph`, `CudaGraphExec`, `StreamCaptureStatus`, `CudaStream::capture_graph`, `CudaGraphExec::launch_verified`, `lines 1–205`):
     - `capture_graph` guarantees `cuStreamEndCapture` runs even if the closure returns `Err(...)`, preventing stuck capture streams.
     - `launch_verified` verifies exact `(device_ptr, byte_len)` equality before invoking `cuGraphLaunch`, allowing `#![forbid(unsafe_code)]` crates to replay safely.
     - `Drop` synchronizes context before `cuGraphExecDestroy` so an in-flight graph is never destroyed prematurely.
   - [`crates/ferrum-cuda/src/memory.rs`](../../crates/ferrum-cuda/src/memory.rs) (`copy_prefix_from_pinned_async`, `copy_prefix_to_host_vec`, `GpuFloatBuffer::copy_prefix_to_host_f32`): enables zero-allocation fixed-address prefix H2D DMA and active-only logit D2H downloads.

2. **Monotonic KV Pool Identity & Live Binding Fingerprints**:
   - [`crates/ferrum-engine/src/paged_kv.rs`](../../crates/ferrum-engine/src/paged_kv.rs) (`NEXT_GPU_KV_POOL_ID`, `GpuPagedKvPool::pool_id`, `buffer_bindings`, `lines 13–21, 290–365`): assigns every new `GpuPagedKvPool` a monotonic `u64` ID and exposes all `2 * num_layers` `(device_ptr, byte_len)` pairs.

3. **Isolated Per-Bucket Decode Graphs & Persistent Metadata Staging (`crates/ferrum-engine/src/forward_cuda.rs`, `#![forbid(unsafe_code)]`)**:
   - `PinnedDeviceU32` & `PersistentRaggedMeta` (`forward_cuda.rs:95–218`): paired pinned host + fixed-address GPU `u32` buffers shared across both decode graph buckets and eager steady-state passes.
   - `DecodeGraphKey`, `DecodeGraphBucket`, and `CudaGraphStats` (`forward_cuda.rs:76–93, 220–236`): each bucket (`1, 2, 4, 8`) owns its OWN immutable `GpuScratch` and `PersistentRaggedMeta` (completely isolated from eager `self.scratch`, so chunked prefill resizes NEVER invalidate decode graphs!), capped at `MAX_CACHED_DECODE_GRAPHS = 16`.
   - `forward_paged_batch` & shared `enqueue_paged_batch_kernels` (`forward_cuda.rs:1015–1860`): zero duplicated layer logic between eager execution and stream capture; updates `captures`, `replays`, `eager_fallbacks`, `cache_evictions`, and `last_captured_nodes`.

## Why this design? Alternatives and trade-offs

- **Dedicated per-bucket `GpuScratch` (`< 9 MiB` total for buckets `1, 2, 4, 8`) vs shared mutable scratch**: Eliminates graph thrashing during continuous batching when `T = 64` chunked prefill steps interleave with `B = 1..8` decode steps.
- **Masking padded decode slots via `token_seq_ids = u32::MAX` vs launching exact `B = 3, 5, 6, 7` graphs**: Bounds VRAM & graph instantiation count logarithmically (`4` buckets cover `1..8` active sequences); our measured `B = 3` (padded to `4`) runs at **`5.92 ms` (`506.5 tok/s`)**, still **`1.11x` faster than unpadded eager `B = 3`** (`6.60 ms`) and **`1.56x` faster than P06** (`9.22 ms`), with **`0.0` max logit diff**!
- **Pool-ID + full `(ptr, byte_len)` binding verification vs trusting caller lifetimes**: Adds `~20 ns` of host slice comparison per step while mathematically eliminating GPU use-after-free bugs from `#![forbid(unsafe_code)]` engine code.

## Safety, complexity and memory costs

- **Unsafe boundary**: `ferrum-engine` and `ferrum-scheduler` stay strictly `#![forbid(unsafe_code)]`. All Graph FFI sits inside `ferrum-cuda/src/ffi.rs` and `graph.rs` with single-op `// SAFETY:` comments.
- **`compute-sanitizer` verification**: All **4** P07-T03 sanitizer runs (`memcheck --leak-check full` & `racecheck` on `gpu_ops p07_t03` and `qwen2_inference p07_t03`) passed with **`0` bytes leaked**, **`0` errors**, and **`0` hazards**.
- **Memory cost**: `4` decode buckets (`B = 1, 2, 4, 8`) on `Qwen2.5-0.5B-Instruct` (`BF16`) consume `~8.8 MiB` VRAM total (scratch + `64 KiB` CSR metadata per bucket) and `~256 KiB` pinned host RAM (`0.11%` of `8,123 MiB` VRAM).

## Commands and actual test results

Environment: Windows 11 Build 26300, RTX 5070 Laptop GPU (`sm_120`, `36` SMs, Driver `616.56`), `rustc 1.101.0`, `nvcc 13.5.79`, `compute-sanitizer 2026.4.0.0`, Nsight Systems `2026.5.2`, pinned `Qwen/Qwen2.5-0.5B-Instruct` (`BF16`).

```powershell
# 1. Low-level CUDA Graph + end-to-end bucket padding/cancellation/pool-swap + scheduler tests
cargo test -p ferrum-cuda --features cuda --test gpu_ops --locked -- p07_t03            # 1 passed
cargo test -p ferrum-engine --features cuda --test qwen2_inference --locked -- p07_t03  # 1 passed
cargo test -p ferrum-scheduler --features cuda --locked                                  # 5 passed

# 2. 4/4 compute-sanitizer passes (memcheck --leak-check full & racecheck) on gpu_ops + qwen2_inference p07_t03
# -> ALL 4: 0 bytes leaked in 0 allocations; 0 errors; 0 hazards

# 3. Release full optimization ladder benchmark (P06 Baseline -> P07-T02 Fused Eager -> P07-T03 CUDA Graphs)
cargo run --release --locked -p ferrum-engine --features cuda --example p07_t03_bench -- --model models/qwen2.5-0.5b-instruct --iters 30 --output benchmarks/results/p07_t03_cuda_graphs_bench.json

# 4. Live Nsight Systems (nsys) trace verifying single-call cuGraphLaunch
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o scratch\p07_t03_graphs target\release\examples\p07_t03_bench.exe --model models/qwen2.5-0.5b-instruct --iters 10 --graph-only
nsys stats --report nvtx_sum,cuda_api_sum,cuda_gpu_kern_sum scratch\p07_t03_graphs.nsys-rep
```

### Measured Full Optimization Ladder (`Qwen/Qwen2.5-0.5B-Instruct` `BF16`, `30` steady-state iters; `benchmarks/results/p07_t03_cuda_graphs_bench.json`)

| Workload | Bucket (`Nodes`) | P06 Baseline | P07-T02 Fused Eager | **P07-T03 CUDA Graph** | Graph vs Eager | **Total vs P06** | **P07-T03 Throughput** | Achieved BW (`%` of `317.7 GB/s`) | Max Diff vs Eager |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `decode_b1_ctx128` | `1` (`340`) | `9.511 ms` | `6.287 ms` | **`5.234 ms`** | `1.20x` | **`1.82x`** | **`191.1 tok/s`** | **`189.3 GB/s`** (`59.6%`) | **`0.0`** |
| `decode_b1_ctx1024` | `1` (`340`) | `17.104 ms` | `6.168 ms` | **`5.301 ms`** | `1.16x` | **`3.23x`** | **`188.7 tok/s`** | **`189.0 GB/s`** (`59.5%`) | **`0.0`** |
| `decode_b3_padded_to_4_ctx128` | `4` (`388`) | `9.218 ms` | `6.599 ms` | **`5.924 ms`** | `1.11x` | **`1.56x`** | **`506.5 tok/s`** | `168.3 GB/s` (`53.0%`) | **`0.0`** |
| `decode_b4_ctx128` | `4` (`388`) | `10.547 ms` | `7.283 ms` | **`6.474 ms`** | `1.13x` | **`1.63x`** | **`617.9 tok/s`** | `154.5 GB/s` (`48.6%`) | **`0.0`** |
| `decode_b8_ctx128` | `8` (`388`) | `12.220 ms` | `8.195 ms` | **`7.810 ms`** | `1.05x` | **`1.56x`** | **`1,024.3 tok/s`** | `129.6 GB/s` (`40.8%`) | **`0.0`** |

### Live Nsight Systems (`nsys`) Host Dispatch Collapse Proof

| Metric (`nsys stats`) | P07-T01 Unoptimized Baseline | P07-T03 CUDA Graphs (`100` decode replays) | Improvement |
| :--- | ---: | ---: | :--- |
| Host dispatch range (`nvtx_sum`) | `:ferrum::decoder_layers` med **`3,494.8 us`** | `:ferrum::cuda_graph_launch` med **`23.8 us`** | **`147x` lower host CPU dispatch** |
| Driver launch call (`cuda_api_sum`) | `25,270` `cuLaunchKernel` (`135.7 ms` total) | `100` `cuGraphLaunch` (`22.1 us` med, `3.84 ms` total) | **`0` `cuLaunchKernel` during decode replay** |
| Graph capture / instantiation | N/A | `3` captures (`1.25 ms` med `cuGraphInstantiateWithFlags`) | Amortized over all subsequent replays |

## Failures and debugging notes

1. **Test fixture vocab bound**: Initial `p07_t03_cuda_graph_decode_buckets_*` test passed token ID `41` to `tiny_test_qwen2_config()` (`vocab_size = 32`), correctly triggering `FerrumError::OutOfBounds` before any CUDA launch; updated to `[18, 19]` (`< 32`) and all assertions passed cleanly.
2. **Note on `decode_b8_ctx128` smaller relative graph speedup (`1.05x` vs `1.20x` at `B = 1`)**: At `B = 8`, GPU kernels run longer (`~7.5 ms`), overlapping more of the eager CPU launch queue behind active GPU execution; at `B = 1`, tiny kernels expose the full WDDM dispatch gap, so CUDA Graphs yield a bigger **`1.20x`** step-time gain (`6.29 -> 5.23 ms`).
3. **Multi-threaded CUDA Stream Capture invalidation (`CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`, code `901`)**: Under parallel `cargo test --workspace --features ferrum-cli/cuda`, sibling test threads sharing the primary CUDA context called legacy context-synchronizing APIs (`cuMemFree_v2`, `cuModuleUnload`, `cuCtxSynchronize`, `cublasDestroy_v2`, lazy `cuBLAS` loads) during another thread's `cuStreamBeginCapture_v2`..`cuStreamEndCapture` window, invalidating the capture even under `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`. Fixed cleanly in `crates/ferrum-cuda/src/graph.rs` with a process-wide `CAPTURE_LOCK: RwLock<()>` + thread-local `THREAD_IN_CAPTURE` guard (`acquire_non_capture_guard` in `ffi.rs`, `cublas.rs`, `cublaslt.rs`), keeping normal concurrent threads parallel, adding `0 ns` to steady-state `cuGraphLaunch` replay, and passing `5/5` parallel stress runs + fresh `compute-sanitizer --tool memcheck --leak-check full` (`0 bytes leaked`, `0 errors`).

## Interview questions and answers

1. **Why can a single captured CUDA Graph handle dynamic sequence lengths and changing physical KV block tables without re-capturing on every step?**
2. **Why must every `GpuPagedKvPool` carry a monotonic `pool_id` in addition to checking `CUdeviceptr` addresses?**
3. **Why did we give each decode bucket (`1, 2, 4, 8`) its own isolated `GpuScratch` instead of reusing `self.scratch`?**
4. **How do masked padding slots (`token_seq_ids[pad] = u32::MAX`) keep KV cache memory safe during padded bucket replay (`B = 3 -> 4`) and mid-decode cancellation?**
5. **Why does CUDA Graph capture run 1 dry warmup pass before `cuStreamBeginCapture_v2`?**

### Answers
1. The graph bakes in **fixed GPU pointers** (`token_ids`, `positions`, `token_seq_ids`, `flat_block_tables`, `bt_offsets`, `bt_lens`) — NOT the *contents* of those buffers. Before each `cuGraphLaunch`, the host overwrites those buffers asynchronously via pinned DMA with the new step's positions and block IDs, which the GPU kernels dereference dynamically at replay time.
2. When an old `GpuPagedKvPool` is dropped and a new one is allocated, the CUDA allocator can hand back the exact same GPU virtual address (`ABA` pointer reuse). Including a monotonic `pool_id: u64` in `DecodeGraphKey` guarantees a fresh pool with different geometry or lifecycle can never accidentally hit an old graph entry.
3. Under continuous batching, chunked prefill steps (`T = 64`) interleave with decode steps (`B = 4`). If they shared one `GpuScratch`, resizing scratch for prefill would free and reallocate the addresses baked into the `B = 4` graph, invalidating it on every prefill arrival.
4. Both `ferrum_fused_kv_bias_rope_paged_write_ragged_*` and `ferrum_paged_gqa_attention_ragged_*` check `if (seq_i >= num_seqs) return;` before touching `k_pool` or `v_pool`. Setting padding slots to `u32::MAX` makes them strict no-ops, and the host only downloads `active_seqs * vocab_size` logits.
5. Libraries such as `cuBLAS` may lazily load kernels or allocate internal workspaces on the first call for a given shape; doing that inside `cuStreamBeginCapture` fails with `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`. One dry warmup pass initializes all driver/cuBLAS state cleanly beforehand.

## Hands-on exercise

1. Run the full optimization ladder and inspect `benchmarks/results/p07_t03_cuda_graphs_bench.json`:
   ```powershell
   cargo run --release --locked -p ferrum-engine --features cuda --example p07_t03_bench -- --model models/qwen2.5-0.5b-instruct --iters 30 --output benchmarks/results/p07_t03_cuda_graphs_bench.json
   ```
2. Change `decode_graph_buckets` in `CudaOptimizationConfig` to `vec![1, 2, 3, 4, 8]` and re-run `decode_b3_padded_to_4_ctx128` to measure the exact trade-off between capturing a dedicated `B = 3` graph (`~1.6 MiB` extra VRAM) vs padding into bucket `B = 4` (`5.92 ms`).

## Sources and next step

- CUDA Driver API Graphs specification: `CUDA\v13.5\include\cuda.h` (`cuStreamBeginCapture_v2`, `cuGraphInstantiateWithFlags`, `cuGraphLaunch`).
- Raw P07-T03 artifact: [`benchmarks/results/p07_t03_cuda_graphs_bench.json`](../../benchmarks/results/p07_t03_cuda_graphs_bench.json).
- **Next step**: [P07-T04](P07-T04-external-triton-pytorch-comparison-and-p07-gate.md) — external Python/Triton/PyTorch CUDA kernel & throughput comparison (strictly external benchmark, zero runtime dependency) plus full P07 end-to-end `p06_bench` trace & live `ferrum serve` concurrency re-measurement!
