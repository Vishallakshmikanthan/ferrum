# P06-T03: Fixed-Trace Scheduling Comparison (Sequential vs Static Batch vs Continuous Batch) and SLO Goodput
Status: verified

## What problem does this solve?

Implementing a complex scheduler is meaningless unless controlled, reproducible measurements on real model weights and real GPU hardware prove that continuous batching outperforms simpler baselines — and honestly reveal trade-offs such as higher per-request TPOT under larger batch sizes or floating-point batch non-associativity in BF16.

Measuring only aggregate output tokens/sec hides the user experience. Interactive LLM serving is governed by **Service Level Objectives (SLOs)** on both:
1. **TTFT (Time To First Token)**: includes queue delay + prefill latency.
2. **TPOT (Time Per Output Token)**: inter-token streaming cadence during decode.

A scheduler that gets higher raw throughput by holding requests in a static batch until the longest sequence finishes can still fail interactive TTFT SLOs and yield poor **SLO goodput**.

This matters to AI infrastructure because fixed-trace apples-to-apples comparisons across **Sequential**, **StaticBatch**, and **Continuous + Chunked Prefill** — plus live HTTP/SSE concurrency sweeps (`C = 1, 2, 4, 8`) — expose real queueing delays, tail latencies (`p95`/`p99`), throughput scaling, and goodput on actual GPU hardware.

## Prerequisites and glossary

Read [P06-T01](P06-T01-iteration-level-continuous-batching-and-budgets.md), [P06-T02](P06-T02-chunked-prefill-fair-queueing-cancellation-and-backpressure.md), [benchmarks/MANIFEST.md](../../benchmarks/MANIFEST.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Batch Invariance / Non-Associativity | — | Sensitivity of floating-point GEMM reductions (`(a + b) + c != a + (b + c)`) to batch row count `M` when cuBLAS chooses different Tensor Core tiles; in 7-bit-mantissa `BF16`, a `~1e-2` rounding difference can flip a near-tie greedy `argmax` even when the math is bug-free. |
| Fixed Request Trace | — | Deterministic list of `(arrival_offset_ms, tenant_id, prompt_tokens, max_new_tokens, seed)` replayed identically across every scheduling mode for apples-to-apples benchmarking. |
| Goodput (SLO Goodput) | — | Request throughput counted strictly over requests that satisfy **all** declared latency SLO thresholds (`TTFT <= max_ttft_ms` AND `TPOT <= max_tpot_ms`), reported as `good req/s` and attainment percentage. |
| Service Level Objective | SLO | Explicit user-facing latency contract evaluated here at `TTFT <= 500 ms` and `TPOT <= 40 ms` on RTX 5070. |
| Static Batching | — | Batching strategy that admits up to $B$ requests and holds admission closed until the longest sequence in the batch finishes. |
| Tail Latency (`p95`/`p99`) | — | High-quantile latency capturing worst-case queueing and prefill interference spikes hidden by arithmetic means. |

## Worked example (small numbers)

Consider our `16`-request real `Qwen/Qwen2.5-0.5B-Instruct` trace (`1,080` total prompt tokens, `286` total output tokens, `4` staggered bursts at `t = 0, 40, 120, 220 ms`, mixing short `12`-token and long `48`-token outputs across `16` distinct tenants so prefix caching does not confound scheduling):
- **Sequential (`max_active = 1`)**: Executes `286` separate iterations (`peak_active = 1`). Request #15 waits behind 15 full requests (`queue_delay p95 = 2,117.5 ms`), so only `4/16` (`25.0%`) meet the `500 ms` TTFT SLO (`1.56 good req/s`).
- **StaticBatch (`max_active = 8`)**: Cuts total iterations from `286` to `108` (`2.23x` faster throughput), BUT batch 2 cannot start until the `48`-token request inside batch 1 finishes, causing `queue_delay p95 = 582.5 ms` and `TTFT p95 = 607.3 ms` -> `12/16` (`75.0%`) SLO attainment (`10.45 good req/s`).
- **Continuous + Chunked Prefill (`max_active = 8`, `max_tokens_per_step = 256`, `prefill_chunk_size = 64`)**: Admits newly arrived requests immediately on the next iteration as `12`-token requests retire, executes just **`51` total iterations** (`22` prefill chunks + `270` batched decode tokens), cuts `TTFT p95` to **`149.7 ms`** (`14.21x` lower than Sequential, `4.06x` lower than StaticBatch), reaches **`433.35 out/s`** (`3.88x` vs Sequential, `1.74x` vs StaticBatch), and achieves **`16/16` (`100.0%`) SLO attainment (`24.24 good req/s` = `15.50x` Sequential goodput!)**.

## Architecture and data flow

```mermaid
flowchart LR
  Trace["Fixed 16-Request Trace<br/>(Qwen2.5-0.5B-Instruct,<br/>16 distinct tenants,<br/>staggered bursts 0..220 ms,<br/>mixed 12 & 48 tok outputs)"]
  Trace --> Seq["Sequential<br/>(max_active=1)"]
  Trace --> Stat["StaticBatch<br/>(max_active=8, hold batch)"]
  Trace --> Cont["Continuous + Chunked Prefill<br/>(max_active=8, budget=256, chunk=64)"]
  Seq --> Eval["run_fixed_trace() Evaluator<br/>TTFT / TPOT / E2E / Queue p50/p95/p99<br/>tok/s, SLO Goodput, Parity, 0 Leaks"]
  Stat --> Eval
  Cont --> Eval
  Eval --> JSON["benchmarks/results/p06_scheduling_bench.json"]
```

## Implementation steps and code walkthrough

### 1. Deterministic Fixed-Trace Evaluator (`crates/ferrum-scheduler/src/trace.rs`)

- **Data types (`trace.rs:19-145`)**:
  - `TraceRequest` (`trace.rs:20-35`) captures exact `arrival_offset_ms`, `tenant_id`, pre-tokenized `prompt_tokens`, `max_new_tokens`, `temperature`, and `seed`.
  - `SloThresholds` (`trace.rs:39-44`) sets `max_ttft_ms` and `max_tpot_ms`.
  - `LatencyStats::from_samples` (`trace.rs:62-77`) sorts millisecond samples with `f64::total_cmp` and computes exact `mean_ms`, `p50_ms`, `p95_ms`, `p99_ms`, and `max_ms`.
- **Arrival-honoring replay loop (`run_fixed_trace`, `trace.rs:150-291`)**:
  - Sorts trace entries by `arrival_offset_ms` (`trace.rs:166`) and initializes a fresh `PagedKvManager` + `ContinuousScheduler` per mode (`trace.rs:163-164`).
  - Records `trace_start = Instant::now()`. On each loop iteration, enqueues every request whose `arrival_offset_ms <= elapsed_ms`, tagging its exact logical `arrival_time = trace_start + Duration::from_millis(req.arrival_offset_ms)` (`trace.rs:180`) so queue delay includes any time spent waiting during an active GPU step.
  - When no requests are pending yet, sleeps precisely until the next arrival timestamp (`trace.rs:203-210`).
  - Collects every `SequenceStepEvent::Finished`, checks `met_slo = ttft_ms <= slo.max_ttft_ms && tpot_ms <= slo.max_tpot_ms` (`trace.rs:233`), drains all GPU completion fences via `wait_and_reclaim_all()` (`trace.rs:261`), and verifies `zero_kv_leaks_verified = allocated_blocks == 0 && assert_invariants().is_ok()` (`trace.rs:262-263`).

### 2. RTX 5070 Benchmark Harness (`crates/ferrum-scheduler/examples/p06_bench.rs`)

- Compiles with `#![forbid(unsafe_code)]`; supports `--model <DIR>`, `--dtype bf16|f16|f32` (`p06_bench.rs:73, 120-130`), and `--output <JSON>`.
- Without `--features cuda`, exits cleanly reporting `"BLOCKED: compiled without --features cuda"` (`p06_bench.rs:82-98`) rather than faking results.
- With `--features cuda`, loads pinned `Qwen/Qwen2.5-0.5B-Instruct` once onto RTX 5070, runs a 2-request GPU/cuBLAS warmup (`p06_bench.rs:207-232`), then executes `Sequential`, `StaticBatch`, and `Continuous` back-to-back on the exact same 16-request trace using fresh `512`-block (`96 MiB` BF16 / `192 MiB` FP32) KV pools (`p06_bench.rs:274-309`).
- Compares every request's `generated_tokens` against `Sequential` (`exact_greedy_parity_vs_sequential`) and computes direct throughput and `TTFT p95` speedup ratios (`p06_bench.rs:321-333`).

## Why this design? Alternatives and trade-offs

- **Distinct tenant per request (`trace-tenant-00..15`) in the fixed-trace benchmark**: Intentionally prevents Automatic Prefix Cache hits from confounding pure scheduling speedups; prefix caching is already isolated and measured in P05 ([P05-T04](P05-T04-tenant-prefix-cache-lru-eviction-and-metrics.md)), and live combined continuous-batching + prefix-cache behavior is measured in Benchmark 2 (`ferrum serve` + `ferrum bench`).
- **Honest reporting of `p99` sample-size limits**: With `N = 16` trace requests (and `N = 8` per concurrency level in `ferrum bench`), `p99` equals the observed maximum (`max_ms`). Every table states `N` explicitly per `IMPLEMENTATION.md` Section 7.
- **Honest reporting of TPOT trade-off under batching**: Batching `8` sequences amortizes the `942 MiB` BF16 weight reads (`3.88x` higher aggregate throughput!), but increases per-iteration GEMM + ragged attention work, so individual request `TPOT p50` rises from `8.51 ms` (`Sequential`) to `13.48 ms` (`Continuous` on the trace) and from `8.70 ms` (`C=1`) to `12.12 ms` (`C=8`) on live `ferrum serve` — still `~3x` comfortably under the `40 ms` interactive TPOT SLO (`~74–83 tok/s` per stream!).

## Safety, complexity and memory costs

- **Zero KV leaks verified across every run**: Every mode in both BF16 and FP32 trace runs verified `allocated_blocks == 0` and `assert_invariants().is_ok()` after `wait_and_reclaim_all()`. Peak KV allocation during the 16-request burst reached only `44` of `512` blocks (`8.25 MiB` BF16) in `Continuous` mode (`38` in `StaticBatch`, `10` in `Sequential`).
- **Live server memory accounting**: Post-drain `/metrics` after `34` live requests (`C = 1, 2, 4, 8` sweep + Python `openai` SDK smoke test) confirmed `ferrum_active_requests 0`, `ferrum_queued_requests 0`, `ferrum_kv_blocks_allocated 0`, `ferrum_kv_blocks_free 509`, `ferrum_kv_blocks_cached_evictable 3` (`509 + 3 = 512`), and `ferrum_kv_blocks_pending_reclaim 0`.

## Commands and actual test results

Environment: Windows 11 Build 26300, RTX 5070 Laptop GPU (`sm_120`, `7.93 GiB` VRAM, Driver `616.56`, CUDA `13.5.79`), `rustc 1.101.0`, pinned `Qwen/Qwen2.5-0.5B-Instruct` (`rev 7ae55760...`, `494M` params, `942.3 MiB` BF16).

### Benchmark 1: Fixed 16-Request Heterogeneous Trace (`p06_bench`)

```powershell
cargo run --release --locked -p ferrum-scheduler --features cuda --example p06_bench -- --model models/qwen2.5-0.5b-instruct --output benchmarks/results/p06_scheduling_bench.json
```

Raw artifact: [benchmarks/results/p06_scheduling_bench.json](../../benchmarks/results/p06_scheduling_bench.json) (`N = 16`, `1,080` prompt tokens, `286` output tokens, SLO: `TTFT <= 500 ms` & `TPOT <= 40 ms`, `BF16` with `FP32` accumulation):

| Metric (`N = 16`, `BF16`) | Sequential (`max=1`) | StaticBatch (`max=8`) | Continuous (`max=8, chunk=64`) | Continuous Gain |
| :--- | :---: | :---: | :---: | :---: |
| Total wall elapsed (`ms`) | `2,557.8` | `1,148.2` | **`660.0`** | **`3.88x` faster** vs Seq / **`1.74x`** vs Static |
| Output throughput (`tok/s`) | `111.81` | `249.08` | **`433.35`** | **`3.88x`** vs Seq / **`1.74x`** vs Static |
| Request throughput (`req/s`) | `6.26` | `13.93` | **`24.24`** | **`3.88x`** vs Seq / **`1.74x`** vs Static |
| SLO attainment (`<=500ms / <=40ms`) | `4/16 (25.0%)` | `12/16 (75.0%)` | **`16/16 (100.0%)`** | **`+75 pts`** vs Seq / **`+25 pts`** vs Static |
| **SLO goodput (`good req/s`)** | `1.56` | `10.45` | **`24.24`** | **`15.50x`** vs Seq / **`2.32x`** vs Static |
| Queue delay `p50 / p95 / p99` (`ms`) | `1,187.2 / 2,117.5 / 2,220.5` | `255.4 / 582.5 / 582.5` | **`9.5 / 135.6 / 135.6`** | **`15.6x`** lower `p95` vs Seq |
| **TTFT `p50 / p95 / p99` (`ms`)** | `1,196.8 / 2,127.7 / 2,235.4` | `292.4 / 607.3 / 607.3` | **`36.8 / 149.7 / 165.3`** | **`14.21x`** lower `p95` vs Seq / **`4.06x`** vs Static |
| TPOT `p50 / p95 / p99` (`ms`) | **`8.51 / 9.42 / 9.57`** | `11.42 / 12.65 / 12.65` | `13.48 / 13.66 / 14.03` | `+4.97 ms` honest batching cost (well under `40 ms` SLO) |
| E2E `p50 / p95 / p99` (`ms`) | `1,474.1 / 2,220.3 / 2,337.7` | `431.6 / 762.4 / 928.1` | **`234.4 / 487.6 / 619.8`** | **`4.55x`** lower `p95` vs Seq |
| Total scheduler iterations | `286` | `108` | **`51`** | `5.61x` fewer forward passes |
| Prefill chunks / batched decodes | `16 / 270` | `16 / 270` | `22 / 270` | `6` prompts split across chunks |
| Peak active / tokens / KV blocks | `1 / 119 / 10` | `8 / 461 / 38` | `8 / 202 / 44` | Strictly `<= 256` tok & `<= 512` blocks |
| Zero KV leaks verified | `true` | `true` | `true` | `0` leaks |
| Greedy token match vs Sequential (`BF16`) | `16/16` (ref) | `14/16` *(2 BF16 near-ties)* | `15/16` *(1 BF16 near-tie)* | **See FP32 `16/16` proof below!** |

#### Controlled FP32 Parity Proof (Isolating BF16 cuBLAS Batch Non-Associativity)

```powershell
.\target\release\examples\p06_bench.exe --model models/qwen2.5-0.5b-instruct --dtype f32
```

| Mode (`N = 16`, `FP32` GPU) | Exact Greedy Parity vs Sequential | Output `tok/s` | TTFT `p95` (`ms`) | TPOT `p50` (`ms`) | SLO Attainment | Zero Leaks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sequential` | **`16/16` (`100%`)** | `81.62` | `3,030.2` | `11.07` | `12.5%` | `true` |
| `static_batch` | **`16/16` (`100%`)** | `178.52` | `988.3` | `14.49` | `75.0%` | `true` |
| `continuous` | **`16/16` (`100%`)** | **`273.51`** (`3.35x`) | **`473.5`** (`6.40x` lower) | `22.06` | **`93.75%`** | `true` |

**Root-cause diagnosis**: In `FP32` (23-bit mantissa), **all `16/16` (`100.0%`)** requests match token-for-token across `Sequential`, `StaticBatch`, and `Continuous` with chunked prefill — proving our ragged paged attention kernels, prefix sealing, and scheduler state machine have **zero numerical bugs**. In `BF16` (7-bit mantissa, `~0.78%` relative step), `cublasGemmEx` picks different Tensor Core reduction tile shapes for `M = 1` vs `M = 8` vs `M = 202`, and non-associative floating-point addition across `24` Transformer layers flips `1` near-tie argmax in `continuous` (`trace-req-04` token 3: `"An ABA bug..."` vs `"An ABA (Automatic Block Allocator) bug..."`) and `2` near-ties in `static_batch` (`"Key-Value"` vs `"KVS"`, `"Short Run Losses"` vs `"Service Level Objective"`). All `16` outputs remain fluent, coherent English.

### Benchmark 2: Live `ferrum serve` + `ferrum bench` HTTP/SSE Concurrency Sweep (`C = 1, 2, 4, 8`)

Server command:
```powershell
.\target\release\ferrum.exe serve --model models/qwen2.5-0.5b-instruct --backend cuda --dtype bf16 --host 127.0.0.1 --port 18083 --max-seq 512 --block-size 16 --kv-blocks 512 --max-active 8 --max-batch-tokens 256 --prefill-chunk-size 64 --max-queue 32
.\target\release\ferrum.exe bench --url http://127.0.0.1:18083 --model ferrum-local --concurrency 1,2,4,8 --requests-per-level 8 --max-tokens 32 --output benchmarks/results/p06_serve_concurrency.json
python python/client/ferrum_client.py --url http://127.0.0.1:18083 --model ferrum-local --smoke-test
```

Raw artifact: [benchmarks/results/p06_serve_concurrency.json](../../benchmarks/results/p06_serve_concurrency.json) (`N = 8` reqs/level, streaming SSE, `max_tokens = 32`, `BF16`):

| Concurrency | OK / Total | Err% | TTFT `p50` (`ms`) | TTFT `p95` (`ms`) | TPOT `p50` (`ms`) | E2E `p50` (`ms`) | E2E `p95` (`ms`) | Aggregate `out/s` | Scaling vs `C=1` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C = 1`** | `8/8` | `0.0` | `9.5` | `106.7` *(1st cold req)* | **`8.70`** | `278.8` | `402.3` | `111.1` | `1.00x` |
| **`C = 2`** | `8/8` | `0.0` | **`18.0`** *(vs P04 `285.5`!)* | `18.5` | `8.97` | `296.2` | `296.9` | **`219.2`** | **`1.97x`** |
| **`C = 4`** | `8/8` | `0.0` | `22.6` | `25.0` | `10.18` | `336.2` | `337.2` | **`380.5`** | **`3.42x`** |
| **`C = 8`** | `8/8` | `0.0` | **`27.3`** | **`27.4`** | `12.12` | `378.8` | `389.1` | **`637.3`** | **`5.74x`** |

- **Eliminated P04/P05 head-of-line queueing**: At `C = 2`, `TTFT p50` dropped **`15.9x`** vs P04's serial server (`285.5 ms -> 18.0 ms`) and throughput jumped from `115.9 out/s` to **`219.2 out/s`** (`+89%`), scaling cleanly to **`637.3 out/s`** at `C = 8` (`5.74x` over `C = 1`) with `0.0%` errors.
- **Bonus single-stream improvement over P05**: `C = 1` steady-state `TPOT p50` improved from `13.85 ms` (P05) to **`8.70 ms`** (P06) because `CudaQwen2Engine::forward_paged_batch` packs metadata into reusable `GpuScratch` vectors instead of doing per-step scratch allocations.
- **Official Python `openai 3.76.1` SDK smoke test**: All 7 checks passed (`GET /health`, `/ready`, `/v1/models`, non-stream + stream `/v1/chat/completions`, unsupported `tools` rejected with `HTTP 400`, `/metrics` validated).
- **Post-drain `/metrics` audit**: `ferrum_active_requests 0`, `ferrum_queued_requests 0`, `ferrum_kv_blocks_allocated 0`, `ferrum_kv_blocks_pending_reclaim 0`, `ferrum_prefix_cache_tokens_reused_total 1024`, `ferrum_scheduler_iterations_total 527`, `ferrum_scheduler_batched_decode_tokens_total 1026`, `ferrum_scheduler_queue_delay_seconds_total 0.000269`.

## Failures and debugging notes

1. **`exact_greedy_parity_vs_sequential: false` on first BF16 inspection**:
   - Inspecting raw `p06_scheduling_bench.json` revealed `15/16` exact matches for `continuous` and `14/16` for `static_batch` in BF16.
   - Instead of dismissing it, we decoded the differing tokens (`"An ABA bug..."` vs `"An ABA (Automatic..."`) and added `--dtype f32` to `p06_bench.rs` to test the exact same 16-request real model trace in FP32. FP32 returned **`16/16` (`100%`)** exact parity across all 3 modes — conclusively isolating BF16 Tensor Core batch non-associativity rather than a kernel or scheduler defect.
2. **PowerShell `/ready` readiness poll field name**:
   - First benchmark script polled `$r.ready -eq $true`, whereas `/ready` returns `{"status":"ready",...}` with HTTP `200`. Fixed script to check `StatusCode -eq 200` and verified clean server bring-up in `< 2 s`.

## Interview questions and answers

### Questions
1. Why did `Continuous` achieve **`15.50x`** higher SLO goodput than `Sequential` when raw output throughput increased by **`3.88x`**?
2. Why did `StaticBatch` still suffer `TTFT p95 = 607.3 ms` even though it used the same `max_active = 8` as `Continuous`?
3. Why did `FP32` produce `16/16` exact greedy token parity across all 3 modes while `BF16` flipped `1` token in `Continuous` (`15/16`)?
4. Why did `ferrum serve` throughput scale **`5.74x`** (not `8.00x`) when concurrency rose from `C = 1` to `C = 8`?
5. Why did `p06_bench` assign a distinct `tenant_id` (`trace-tenant-00..15`) to each of the `16` trace requests?

### Answers
1. Goodput only counts requests satisfying *both* `TTFT <= 500 ms` and `TPOT <= 40 ms`. Under `Sequential`, queueing pushed `12/16` requests past the `500 ms` TTFT cap (`25%` attainment), so `3.88x` faster request completion multiplied by `4.0x` higher SLO attainment (`25% -> 100%`) yielded `15.50x` higher goodput (`1.56 -> 24.24 good req/s`).
2. `StaticBatch` cannot admit batch 2 until the longest (`48`-token) request inside batch 1 completes, even after the shorter (`12`-token) requests in batch 1 have already been idle for `36` decode steps. `Continuous` frees those slots immediately on iteration `13`, dropping `TTFT p95` by `4.06x` (`607.3 -> 149.7 ms`).
3. `FP32` has `23` mantissa bits, keeping batch-size GEMM reduction differences below the argmax decision margin across all `286` tokens (`16/16`). `BF16` has only `7` mantissa bits (`~0.78%` step); when `cublasGemmEx` changes tile reduction order across `M = 1`, `M = 8`, and `M = 202`, accumulated rounding across `24` layers can flip one near-tie argmax.
4. At `C = 1`, decode is strictly weight-bandwidth-bound (`942 MiB` BF16 read per token -> `8.70 ms/step`). At `C = 8`, those same weight reads are amortized across `8` sequences, but compute (GEMM FLOPs + `8x` ragged paged attention KV reads + host SSE serialization) grows, nudging `TPOT p50` from `8.70 ms` to `12.12 ms` (`8 / (12.12/8.70) = 5.74x`).
5. Using distinct tenants forces `0` prefix-cache hits across the `16` trace requests so the measured `3.88x` throughput and `14.21x` TTFT `p95` gains isolate **pure continuous batching + chunked prefill** without double-counting P05's prefix reuse.

## Hands-on exercise

1. Re-run `p06_bench` with a tighter `prefill_chunk_size` (for example, edit `prefill_chunk_size: 32` vs `128` in `p06_bench.rs` temporarily) on `models/qwen2.5-0.5b-instruct` (`BF16`).
2. Compare `TPOT p95` and `TTFT p95` between `chunk = 32`, `chunk = 64`, and `chunk = 128`, and observe the classic Sarathi-Serve latency trade-off curve: smaller chunks tighten decode `TPOT p95` while slightly increasing long-prompt `TTFT` and total forward iterations.
3. Revert your temporary edit afterward and confirm `git diff` is clean.

## Sources and next step

- `IMPLEMENTATION.md` Sections 5 (P06-T03) and 7 (Benchmark Protocol)
- Raw benchmark artifacts: [p06_scheduling_bench.json](../../benchmarks/results/p06_scheduling_bench.json) and [p06_serve_concurrency.json](../../benchmarks/results/p06_serve_concurrency.json)
- Decision record: [ADR 0007](../adr/0007-p06-ragged-batched-paged-attention-continuous-scheduler-and-chunked-prefill.md)
- Next phase (after owner review of P06 gate): **P07 — Hardware-aware optimization** (Nsight Compute profiling, split-K FlashDecoding paged attention, reusable device metadata buffers, kernel fusion, and decode CUDA Graphs).
