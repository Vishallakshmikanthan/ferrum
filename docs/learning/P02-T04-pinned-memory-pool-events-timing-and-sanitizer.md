# P02-T04: Pinned Host Buffers, Event-Safe Memory Pool, Timing, and Compute Sanitizer
Status: verified

## What problem does this solve?

Calling `cuMemAlloc` and `cuMemFree` on every token step in an LLM decode loop causes synchronization stalls, pageable host buffers force an extra CPU staging copy before PCIe DMA, recycling GPU memory without completion events causes async use-after-free corruption, and unverified GPU kernels can hide out-of-bounds accesses or shared-memory races.

In **P02-T04**, we built:
1. **`PinnedHostBuffer<T>`** (`cuMemHostAlloc` with automatic completion-event fence synchronization before host slice access or `Drop`).
2. **`CudaMemoryPool`** (256-byte bucketed caching allocator with strict `max_budget_bytes` enforcement and event-based deferred reclamation via `cuEventQuery`).
3. **`GpuTimer`** (paired `cuEventElapsedTime_v2` device timing + `std::time::Instant` wall-clock timing).
4. **Live `compute-sanitizer` verification** (`--tool memcheck --leak-check full` and `--tool racecheck`) on our RTX 5070 Laptop GPU!

## Prerequisites and glossary

Read [P02-T01](P02-T01-cuda-context-memory-streams-and-vector-add.md), [P02-T02](P02-T02-cuda-reduction-softmax-and-rmsnorm.md), [P02-T03](P02-T03-cuda-rope-silu-mul-residual-add-and-cublas-gemm.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Compute Sanitizer | — | NVIDIA GPU runtime verifier: `memcheck` detects out-of-bounds/leaked memory; `racecheck` detects shared-memory RAW/WAR/WAW hazards. |
| Direct Memory Access | DMA | Hardware engine transferring bytes over PCIe between pinned host RAM and GPU VRAM asynchronously. |
| Event-Safe Reclamation | — | Quarantining released GPU memory blocks until their recorded `CudaEvent` signals completion (`cuEventQuery == CUDA_SUCCESS`). |
| Memory Pool | — | Caching VRAM allocator reusing size-bucketed blocks within an explicit maximum byte cap. |
| Page-Locked (Pinned) Memory | — | Non-swappable host RAM allocated via `cuMemHostAlloc` enabling true async PCIe DMA transfers. |
| Device Time vs Wall Time | — | `cuEventElapsedTime_v2` measures GPU stream time; `Instant` measures end-to-end host wall-clock latency including driver submission and sync wakeup. |

## Worked example (small numbers)

Verified live in `p02_t04_pinned_async_dma_event_safe_pool_and_dual_timing` with `max_budget_bytes = 2048`:
1. `pool.alloc_zeros::<f32>(100, &stream)` (`400` B -> aligned to `512` B bucket): **cache miss** (`allocated = 512`, `in_use = 512`, `ptr1`).
2. `pool.release(b1, &stream)`: records `CudaEvent`, moves block to `pending_reclaim` (`in_use = 0`, `pending_reclaim = 512`, `cached_free = 0`).
3. `stream.synchronize()` then `pool.poll_reclaim()`: queries `cuEventQuery` -> `CUDA_SUCCESS` -> moves block to `free_lists[512]` (`reclaimed_blocks = 1`, `cached_free = 512`).
4. `pool.alloc_zeros::<f32>(120, &stream)` (`480` B -> `512` B bucket): **cache hit**, returns exact `ptr1` with zero `cuMemAlloc` calls!
5. `pool.alloc_zeros::<f32>(512, &stream)` (`2048` B while `512` B is `in_use`): `512 + 2048 = 2560 > 2048` -> returns `Err(FerrumError::InvalidInput)` cleanly!

## Architecture and data flow

```mermaid
flowchart TD
  Alloc["pool.alloc_zeros(len, stream)"] --> Bucket["align_bucket(bytes, 256)"]
  Bucket --> Poll["poll_reclaim(): cuEventQuery(E)<br/>Completed blocks -> free_lists"]
  Poll --> Hit{"Free block in bucket?"}
  Hit -->|Yes| Reuse["Cache HIT (0 cuMemAlloc)"]
  Hit -->|No| Budget{"allocated + bucket <= max_budget?"}
  Budget -->|No| Evict["Evict idle free_lists -> cuMemFree<br/>(Err if still over budget)"]
  Budget -->|Yes| New["Cache MISS -> cuMemAlloc_v2"]
  Reuse --> Use["Async Kernels on CudaStream"]
  New --> Use
  Use --> Release["pool.release(buf, stream)<br/>Record CudaEvent -> pending_reclaim"]
```

## Implementation steps and code walkthrough

- [crates/ferrum-cuda/src/memory.rs](../../crates/ferrum-cuda/src/memory.rs):
  - `DeviceBuffer::copy_from_pinned_async` (`L137`) and `copy_to_pinned_async` (`L174`): attach completion `CudaEvent` fences directly onto the `PinnedHostBuffer`.
  - `PinnedHostBuffer<T>` (`L259`): allocates via `cuMemHostAlloc(CU_MEMHOSTALLOC_PORTABLE)`, zero-initializes immediately, waits on `in_flight_fence` inside `as_slice()`, `as_mut_slice()`, and `Drop` before `cuMemFreeHost`.
  - `PoolStats` (`L385`), `PooledBuffer<T>` (`L415`), and `CudaMemoryPool` (`L485`): 256-byte bucket alignment, `poll_reclaim`, `alloc_zeros`, `release`, idle eviction, hard `max_budget_bytes` enforcement, and safe `Drop` (`L710`).
- [crates/ferrum-cuda/src/timing.rs](../../crates/ferrum-cuda/src/timing.rs): `TimingReport` (`L17`) and `GpuTimer` (`L26`, `measure` at `L39`).
- [crates/ferrum-cuda/tests/gpu_ops.rs](../../crates/ferrum-cuda/tests/gpu_ops.rs): `p02_t04_pinned_async_dma_event_safe_pool_and_dual_timing` (`L538`).

#### Annotated excerpt — event-safe deferred reclamation (`crates/ferrum-cuda/src/memory.rs:545-566`)
```rust
pub fn poll_reclaim(&mut self) -> Result<usize> {
    let mut reclaimed_now = 0usize;
    let mut still_pending = VecDeque::with_capacity(self.pending_reclaim.len());

    while let Some(block) = self.pending_reclaim.pop_front() {
        if block.ready_event.is_complete()? {     // Non-blocking cuEventQuery!
            self.pending_reclaim_bytes -= block.bucket_bytes;
            self.cached_free_bytes += block.bucket_bytes;
            self.reclaimed_blocks += 1;
            reclaimed_now += 1;
            self.free_lists
                .entry(block.bucket_bytes)
                .or_default()
                .push(block.ptr);
        } else {
            still_pending.push_back(block);       // Still in flight on GPU: keep quarantined!
        }
    }

    self.pending_reclaim = still_pending;
    Ok(reclaimed_now)
}
```

## Why this design? Alternatives and trade-offs

| Decision | Chosen approach | Alternative considered | Trade-off |
| :--- | :--- | :--- | :--- |
| Memory pool | Explicit `CudaMemoryPool` with `CudaEvent` quarantine + hard byte cap | `cuMemAllocAsync` black box only | Teaches event-safe lifetime tracking directly, exposes exact hit/miss/reclaim metrics, and guarantees strict VRAM budget enforcement. |
| Pinned DMA safety | Attach `in_flight_fence: Option<CudaEvent>` on `PinnedHostBuffer` | Raw unchecked slice borrow | Makes host-vs-DMA data races and premature frees impossible at the API boundary. |
| Dual timing | Record both `cuEventElapsedTime_v2` and `Instant` | CPU wall clock only | Clearly separates true GPU stream execution (`0.0645 ms`) from WDDM driver/sync overhead (`0.0966 ms`). |

## Safety, complexity and memory costs

- **Safety**: `PinnedHostBuffer::drop` synchronizes any in-flight fence before `cuMemFreeHost`. `CudaMemoryPool::drop` synchronizes every pending block's completion event before `cuMemFree_v2`. Verified **0 leaks, 0 memory errors, 0 shared-memory race hazards** under NVIDIA `compute-sanitizer`.
- **Complexity**: `poll_reclaim` is amortized $O(1)$ per block; free-list lookup is $O(\log B)$ over distinct bucket sizes.
- **Memory cost**: Strictly bounded by `max_budget_bytes`.

## Commands and actual test results

Ran on `2026-12-26`, Windows 11 Build 26300, RTX 5070 Laptop GPU (`sm_120`), Driver `616.56` (`13.4`), `nvcc 13.5.79`, `compute-sanitizer 2026.4.0.0`:

### 1. Live dual timing & pool verification
```text
> cargo test --locked -p ferrum-cuda --features cuda --test gpu_ops -- --nocapture --test-threads=1
test p02_t01_vector_add_handles_empty_non_multiple_and_large_lengths ... ok
test p02_t02_reduce_sum_softmax_and_rmsnorm_match_cpu_and_extreme_logits ... ok
test p02_t03_rope_silu_mul_and_cublas_gemm_match_cpu_and_pytorch_fixtures ... ok
test p02_t04_pinned_async_dma_event_safe_pool_and_dual_timing ... p02_t04 timing (N=8192 pinned H2D + vector_add + D2H): device=0.0645 ms, wall=0.0966 ms
ok
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.52s
```

### 2. NVIDIA `compute-sanitizer` (`memcheck` + leak check and `racecheck`)
```text
> C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe --tool memcheck --leak-check full <gpu_ops.exe> --test-threads=1
========= COMPUTE-SANITIZER
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 2.68s
========= LEAK SUMMARY: 0 bytes leaked in 0 allocations
========= ERROR SUMMARY: 0 errors
Exit code: 0

> C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe --tool racecheck <gpu_ops.exe> --test-threads=1
========= COMPUTE-SANITIZER
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 3.59s
========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
Exit code: 0
```

## Failures and debugging notes

- **WDDM timing gap observation**: On Windows WDDM, `N = 8192` pinned H2D + `vector_add` + D2H measured `device = 0.0645 ms` vs `wall = 0.0966 ms` (`+0.0321 ms` host/WDDM submission and wakeup overhead). This demonstrates concretely why Phase P07 uses kernel fusion and CUDA Graphs to amortize WDDM launch overhead.

## Interview questions and answers

### Questions
1. Why is copying from a pinned (`cuMemHostAlloc`) host buffer faster than copying from a standard Rust `Vec<f32>`?
2. Why does a CUDA memory pool need **event-based deferred reclamation** instead of immediately pushing freed blocks onto the free list?
3. Why was `wall_elapsed_ms` (`0.0966 ms`) larger than `device_elapsed_ms` (`0.0645 ms`) on our RTX 5070 run?
4. What classes of bugs does `compute-sanitizer --tool memcheck` catch vs `--tool racecheck`?
5. What happens if an LLM runtime pins 100% of host RAM with `cuMemHostAlloc`?

### Answers
1. Normal `Vec<f32>` memory is pageable, forcing the CUDA driver to stage through an internal pinned copy before PCIe DMA. Pinned memory is locked to fixed physical pages so the GPU DMA engine transfers directly and asynchronously.
2. GPU kernels execute asynchronously after Rust returns. Immediate reuse could let a new kernel overwrite VRAM while an earlier kernel is still reading it. Recording a `CudaEvent` on release and polling `cuEventQuery` guarantees the block is idle before reuse.
3. `device_elapsed_ms` measures GPU-side stream timestamps (`cuEventElapsedTime_v2`), whereas `wall_elapsed_ms` includes Rust overhead, Windows WDDM driver batch submission latency, and host wakeup delay after synchronization.
4. `memcheck` catches out-of-bounds global/shared memory accesses, misaligned accesses, use-after-free, and leaked device allocations. `racecheck` catches RAW, WAR, and WAW shared-memory hazards caused by missing or misplaced `__syncthreads()`.
5. Pinned RAM cannot be paged out by the OS; over-pinning starves the OS and other processes of physical memory, causing severe slowdowns or allocation failures.

## Hands-on exercise

You can run NVIDIA `compute-sanitizer` yourself without the coding agent:
```powershell
$exe = cargo test -p ferrum-cuda --features cuda --test gpu_ops --no-run --message-format=json |
  ForEach-Object { $_ | ConvertFrom-Json } |
  Where-Object { $_.reason -eq "compiler-artifact" -and $_.target.name -eq "gpu_ops" -and $_.executable } |
  Select-Object -First 1 -ExpandProperty executable

& "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe" --tool memcheck --leak-check full $exe --test-threads=1
& "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe" --tool racecheck $exe --test-threads=1
```
Confirm both report `0 errors`, `0 bytes leaked`, and `0 hazards displayed`.

## Sources and next step

- NVIDIA Compute Sanitizer User Manual: https://docs.nvidia.com/compute-sanitizer/
- NVIDIA CUDA Best Practices Guide — Pinned Memory & Asynchronous Transfers: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- [ADR 0003: CUDA Primary Context, Native CUBIN Compilation, Dynamic cuBLAS, and Event-Safe Memory Pool](../adr/0003-p02-cuda-primary-context-cubin-and-memory-pool.md)
- Next step: **Stop at the P02 gate** for owner review before starting **P03 — Real transformer inference**.
