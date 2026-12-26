# P10-T02: Cache-Aware Routing, Worker Health, Bounded Retries, Idempotency, and Labeled Multi-Worker Simulation
Status: verified

## What problem does this solve?

P10-T01 built the point-to-point KV handoff between one prefill worker and one decode worker. A real disaggregated cluster has **multiple prefill workers (`P_0..P_{m-1}`)** and **multiple decode workers (`D_0..D_{n-1}`)** serving concurrent tenants under real network and worker failures:

1. **Prefix cache fragmentation across prefill workers**: Simple Round-Robin routing scatters requests that share a 256-token tenant system prompt across all prefill workers, causing repeated cold prefills and LRU cache thrashing when the aggregate multi-tenant working set exceeds a single worker's KV cache. Conversely, naive "always pick the highest cache hit" routing creates a **hotspot** that overloads one worker until it hits `CapacityExceeded` or huge queue delays.
2. **Silent failures and cascading retries**: If a decode worker crashes, fills its KV pool, or drops TCP sockets, sending unbounded retries causes a retry storm that knocks over healthy workers too.
3. **Duplicate execution and KV leaks on timeout**: If a client or coordinator times out waiting for a response—even though the decode worker already imported the KV blocks—retrying blindly creates a second decode session, wastes KV memory, and can generate divergent output tokens.
4. **Honest multi-worker evaluation without multi-GPU hardware**: On a single-GPU laptop (RTX 5070), we cannot run 6 real GPUs in parallel. We need a **strictly labeled discrete-event simulator** calibrated from measured single-GPU P07 timings to study routing policies and fault recovery without ever misrepresenting simulated numbers as real multi-GPU hardware benchmarks.

**Why this matters to AI infrastructure**: Production disaggregated routers (such as NVIDIA Dynamo's KV-aware router and SGLang's cache-aware router) combine tenant-scoped prefix affinity, live worker load/KV pressure signals, health circuit breakers, bounded exponential backoff, and idempotent request keys so clusters achieve high prefix hit rates **and** survive worker failures without leaks or duplicate work.

## Prerequisites and glossary

Read [P05-T04](P05-T04-tenant-prefix-cache-lru-eviction-and-metrics.md), [P06-T02](P06-T02-chunked-prefill-fair-queueing-cancellation-and-backpressure.md), [P10-T01](P10-T01-disaggregated-prefill-decode-and-tcp-kv-transfer.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Cache-Aware Routing | — | Selecting a prefill worker by scoring both tenant-scoped cached prefix length AND live load / KV pressure so requests reuse KV blocks without creating hotspots (`RoutingPolicy::CacheAware`). |
| Circuit Breaker | — | Per-worker health state machine (`Healthy -> Degraded -> OpenCircuit -> HalfOpen`) that temporarily removes failing workers from routing until a cooldown probe succeeds (`WorkerHealthTracker`). |
| Bounded Retries | — | Limiting failover attempts (`max_attempts`) with capped exponential backoff (`RetryPolicy`) and retrying ONLY transient/transport/capacity errors (`err.is_retryable()`). |
| Idempotency Ledger | — | Bounded TTL per-tenant table keyed by `(tenant_id, idempotency_key)` storing a SHA-256 request fingerprint + outcome (`IdempotencyLedger`) so duplicate retries return the cached result and mismatched payloads fail closed (`IdempotencyConflict`). |
| Hotspot Load Shedding | — | Routing a request away from a worker holding a warm prefix cache once that worker's active queue reaches `max_active_requests` or its KV utilization exceeds `max_kv_utilization`. |
| Discrete-Event Simulation | DES | Deterministic virtual-clock model stepping through arrival, prefill, modeled KV transfer, decode, and injected worker failure events; explicitly stamped with `SIMULATION_DISCLAIMER`. |

## Worked example (small numbers)

Suppose a cluster has 2 prefill workers (`prefill-0`, `prefill-1`, each `max_active = 4`, `kv_blocks_total = 100`, `max_kv_utilization = 0.90`) and 2 decode workers (`decode-0`, `decode-1`):
- Tenant `alpha` already cached a 4-block (`64`-token) system prompt on `prefill-0`.
- A new `alpha` request arrives with `80` prompt tokens (`4` reusable full blocks before the trailing suffix token):
  - **Cache-Aware score** (higher is better):
    $$\text{score}(w) = 2.0 \cdot \frac{\text{matched\_blocks}(w)}{\text{total\_full\_blocks}} - 1.0 \cdot \frac{\text{active}(w)}{\text{max\_active}(w)} - 1.0 \cdot \frac{\text{kv\_used}(w)}{\text{kv\_total}(w)} - \text{degraded\_penalty}(w)$$
    - `prefill-0` (`active = 1/4`, `kv = 20/100`, `matched = 4/4`): `2.0*(1.0) - 0.25 - 0.20 = +1.55`.
    - `prefill-1` (`active = 0/4`, `kv = 0/100`, `matched = 0/4`): `0.0`.
    - Router picks `prefill-0` (`+1.55 > 0.0`) -> **100% prefix hit**!
  - Now push `prefill-0` KV usage to `95/100` (`0.95 > 0.90`): `WorkerHealthTracker::is_eligible` excludes `prefill-0` (hotspot load-shedding), so `alpha` safely spills to `prefill-1`.
  - Meanwhile, Tenant `beta` sends the exact same `80` tokens: `ClusterPrefixIndex` keys by `(PrefixNamespace { tenant_id, ... }, block_size, block_hash)`, so `beta` sees `matched_blocks(prefill-0) == 0` and routes to idle `prefill-1` -> **zero cross-tenant affinity leak**!
- For decode failover & idempotency:
  - `decode-0` is shut down (dead TCP port). `DisaggregatedCoordinator::execute` sends `idem-key-42` to `decode-0` (attempt 1) -> `TransportIo` (`ConnectionRefused`, `is_retryable() == true`) -> `WorkerHealthTracker` records failure and opens `decode-0`'s circuit -> bounded backoff (`5 ms`) -> attempt 2 sends the exact same KV artifact + `idem-key-42` to healthy `decode-1` -> succeeds bit-for-bit (`decode_attempts == 2`, `0` KV leaks).
  - Re-sending `idem-key-42` with the same prompt returns `served_from_idempotency_cache == true` with zero worker calls. Re-sending `idem-key-42` with a different prompt fails closed with `IdempotencyConflict`.

## Architecture and data flow

```mermaid
flowchart TD
  Client["Client Request<br/>(tenant_id, idempotency_key, prompt, sampling)"] --> FP["compute_request_fingerprint (SHA-256)"]
  FP --> Idem["IdempotencyLedger::lookup"]
  Idem -->|"exact hit"| Cached["Return Cached DisaggregatedResponse (0 worker load)"]
  Idem -->|"fingerprint mismatch"| ErrConflict["Err(IdempotencyConflict)"]
  Idem -->|"miss"| PRouter["CacheAwareRouter::select_prefill_worker<br/>(Tenant ClusterPrefixIndex + WorkerHealthTracker + RR tie-break)"]
  PRouter -->|"select healthy P_i"| Prefill["CpuPrefillWorker::run_prefill"]
  Prefill -->|"PrefillArtifact + record_prefill_blocks"| RetryLoop["Bounded Decode Retry Loop (1..=max_attempts)"]
  RetryLoop -->|"attempt 1 -> dead D_0"| D0["D_0 TCP ConnectionRefused<br/>-> record_failure() -> OpenCircuit"]
  D0 -.->|"is_retryable() == true -> exp backoff"| RetryLoop
  RetryLoop -->|"attempt 2 -> healthy D_1"| D1["TcpDecodeServer D_1 (TCP KV Import + CpuDecodeWorker)"]
  D1 -->|"non-retryable ModelIdentityMismatch"| FailFast["Fail Immediately on Attempt 1 (no silent retry)"]
  D1 -->|"DecodeOutput"| Commit["record_success() + IdempotencyLedger::record()"]
  Commit --> Client
```

## Implementation steps and code walkthrough

1. **Worker health & circuit breaker** ([health.rs](../../experiments/distributed/src/health.rs)):
   - `WorkerRole` ([health.rs#L10-L15](../../experiments/distributed/src/health.rs#L10-L15)), `HealthState` ([health.rs#L19-L35](../../experiments/distributed/src/health.rs#L19-L35)), and `HealthConfig` ([health.rs#L38-L50](../../experiments/distributed/src/health.rs#L38-L50)) define the per-worker circuit breaker (`failure_threshold`, `cooldown_ms`, `heartbeat_timeout_ms`, `max_kv_utilization`, `ewma_alpha`).
   - `WorkerHealthTracker` ([health.rs#L114-L300](../../experiments/distributed/src/health.rs#L114-L300)) implements deterministic state transitions: `Healthy -> Degraded -> OpenCircuit -> HalfOpen -> Healthy` (or back to `OpenCircuit` on failed probe), heartbeat expiry checks, EWMA latency updates, and KV/load eligibility caps.

2. **Cache-aware prefix router, bounded retries, idempotency ledger & live coordinator** ([router.rs](../../experiments/distributed/src/router.rs)):
   - `RoutingPolicy` ([router.rs#L26-L40](../../experiments/distributed/src/router.rs#L26-L40)) supports `RoundRobin`, `LeastLoaded`, and `CacheAware { hit_weight, load_weight, kv_pressure_weight }`.
   - `RetryPolicy` ([router.rs#L55-L84](../../experiments/distributed/src/router.rs#L55-L84)) enforces `max_attempts` and capped exponential backoff `min(max_backoff_ms, base * 2^(attempt-1))`.
   - `ClusterPrefixIndex` ([router.rs#L92-L173](../../experiments/distributed/src/router.rs#L92-L173)) indexes `(PrefixNamespace, block_size, PrefixBlockKey::hash_u64()) -> BTreeSet<worker_id>` so every lookup is strictly isolated by `(model_revision, adapter_id, dtype, tokenizer_config_hash, tenant_id)`.
   - `compute_request_fingerprint` ([router.rs#L178-L200](../../experiments/distributed/src/router.rs#L178-L200)) and `IdempotencyLedger` ([router.rs#L235-L347](../../experiments/distributed/src/router.rs#L235-L347)) provide bounded-memory, TTL-evicted per-tenant deduplication and fail-closed conflict detection.
   - `CacheAwareRouter` ([router.rs#L363-L565](../../experiments/distributed/src/router.rs#L363-L565)) breaks exact score ties with a rotating round-robin cursor (`prefill_rr_cursor` / `decode_rr_cursor`) so cold tenants spread evenly across idle workers instead of artificially piling onto `prefill-0`.
   - `DisaggregatedCoordinator` ([router.rs#L592-L810](../../experiments/distributed/src/router.rs#L592-L810)) drives real `CpuPrefillWorker`s and live loopback `TcpDecodeServer` endpoints end-to-end with health updates, retry filtering (`if !err.is_retryable() { return Err(err); }`), and idempotent caching.

3. **Explicitly labeled discrete-event multi-worker simulator** ([simulator.rs](../../experiments/distributed/src/simulator.rs)):
   - `SIMULATION_DISCLAIMER` is stamped onto every `PolicySimulationSummary` ([simulator.rs#L251-L289](../../experiments/distributed/src/simulator.rs#L251-L289)) and CLI report.
   - `SimulationModelParams::qwen25_05b_p07_calibrated` ([simulator.rs#L23-L81](../../experiments/distributed/src/simulator.rs#L23-L81)) transparently documents its calibration from P07 RTX 5070 single-GPU baselines (`5.23 ms` B=1 -> `7.81 ms` B=8, `12 KiB/tok` KV) alongside modeled `10 Gbps` and `200 Gbps` links.
   - `build_default_multi_tenant_trace` ([simulator.rs#L295-L370](../../experiments/distributed/src/simulator.rs#L295-L370)) generates 64 unique requests across 6 tenants (each with a distinct 256-token = `16`-block system prompt -> `96`-block aggregate working set > `48`-block single-worker prefix LRU cache, `< 144`-block 3-worker aggregate cache) plus 4 deliberate duplicate client retries.
   - `run_disaggregated_simulation` ([simulator.rs#L375-L680](../../experiments/distributed/src/simulator.rs#L375-L680)) replays arrivals, per-worker prefix LRU caches, decode active streams, injected `decode-0` (`300..900 ms`) and `prefill-0` (`1000..1500 ms`) outages, bounded failover retries, circuit breakers, and idempotent deduplication.

### Annotated excerpt: retry classification & RR tie-breaking (`router.rs`)
```rust
// Non-retryable protocol/model/cancellation errors MUST fail fast on attempt 1:
Err(err) => {
    if !err.is_retryable() {
        return Err(err);
    }
    st.router.health_mut().record_failure(&decode_id, self.now_ms());
    last_err = Some(err);
    if attempt < max_attempts {
        tokio::time::sleep(Duration::from_millis(self.retry_policy.backoff_ms(attempt))).await;
    }
}
```

## Why this design? Alternatives and trade-offs

- **Rotating RR tie-breaker on exact score ties vs lexicographic `worker_id` tie-breaking**: Lexicographic tie-breaking (`w.worker_id < best_id`) looks harmless until tested: when all 3 prefill workers are idle on cold traffic, lexicographic tie-breaking pins every cold tenant to `prefill-0`, leaving `prefill-2` at `0` requests and thrashing `prefill-0`'s prefix LRU cache! Rotating ties via `prefill_rr_cursor` partitions cold tenants evenly across all healthy workers so aggregate cluster VRAM acts as a unified distributed prefix cache.
- **Router-local approximate prefix index vs synchronous cluster-wide cache queries**: Keeping `ClusterPrefixIndex` in router memory gives $O(W \cdot B_{\text{prompt}})$ microsecond decisions with zero extra network RTTs. If a worker locally evicts an old block before the router learns about it, correctness is unaffected—the worker simply runs suffix prefill on the evicted tail and updates its cache.
- **Explicitly labeled DES simulator vs multi-process single-GPU time-slicing**: Time-slicing 6 workers onto 1 RTX 5070 laptop GPU would measure WDDM contention rather than multi-GPU scaling; a labeled discrete-event simulator cleanly isolates routing/failover algorithms while keeping hardware claims 100% honest.

## Safety, complexity and memory costs

- **Memory safety**: Zero `unsafe` code (`#![forbid(unsafe_code)]`).
- **Bounded memory**: `IdempotencyLedger` enforces both `max_entries` (FIFO eviction) and `ttl_ms` expiration; `ClusterPrefixIndex` supports `invalidate_worker` on worker resets; `RetryPolicy` bounds retries strictly to `max_attempts`.
- **Complexity**:
  - Prefill routing: $O(W_p \cdot \lfloor P / B \rfloor)$ SHA-256 block-hash lookups (`W_p` eligible prefill workers, `P / B` prompt blocks).
  - Decode routing: $O(W_d)$ over eligible decode workers.
  - Idempotency lookup/insert: $O(1)$ amortized hash lookup + $O(P)$ fingerprint hashing once per incoming request.

## Commands and actual test results

Environment: Windows 11 Build 26300 (`x86_64-pc-windows-msvc`), Rust `1.101.0`, `experiments/distributed`.

### 1. Format, Clippy (`-D warnings`), and P10-T02 Live Failover & Simulation Tests
```powershell
cd experiments/distributed
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --test p10_t02_routing -- --nocapture
```
Actual output:
```text
running 5 tests
test circuit_breaker_lifecycle_and_stale_heartbeat_exclusion ... ok
test cache_aware_router_isolates_tenants_and_sheds_hotspots ... ok
test non_retryable_model_mismatch_stops_immediately_on_attempt_one ... ok
test labeled_multi_worker_simulation_is_deterministic_and_improves_prefix_hits ... ok
test live_loopback_tcp_failover_bounded_retry_and_idempotency ... ok

test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 2.06s
```

### 2. Labeled Multi-Worker Simulation Results (`benchmarks/results/p10_t02_routing_simulation.json`)
> **SIMULATION DISCLAIMER**: SYNTHETIC DISCRETE-EVENT SIMULATION ON SINGLE-HOST CPU — **NOT** REAL MULTI-GPU, NVLINK, OR RDMA HARDWARE MEASUREMENTS.

```powershell
cd experiments/distributed
cargo run --release --bin p10_t02_sim -- --output ../../benchmarks/results/p10_t02_routing_simulation.json
```
Cluster: `3 Prefill + 3 Decode` simulated workers (`N+1` failover headroom), `64` unique requests (`6` tenants x `256`-token shared prompts, `48`-block per-worker prefix cache) + `4` duplicate idempotent retries (`68` total), injected outages on `decode-0` (`300..900 ms`) and `prefill-0` (`1000..1500 ms`), SLO `TTFT <= 35 ms` & `TPOT <= 15 ms`:

| Modeled Link | Policy | Succeeded / Failed | Dedup Hits | Failovers Recovered | Simulated Prefix Hit Rate | Sim TTFT p50 (ms) | Sim TTFT p95 (ms) | Sim TPOT p50 (ms) | Sim SLO Goodput | Prefill Distribution (`P0/P1/P2`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `10 Gbps` (modeled TCP) | `RoundRobin` | `68 / 0` | `4` | `8` | `21.68%` | `32.054` | `37.813` | `5.97` | `87.50%` | `16 / 25 / 23` |
| `10 Gbps` (modeled TCP) | `LeastLoaded` | `68 / 0` | `4` | `5` | `23.03%` | `31.675` | `35.821` | `5.97` | `93.75%` | `10 / 30 / 24` |
| `10 Gbps` (modeled TCP) | **`CacheAware`** | `68 / 0` | `4` | `7` | **`56.90%` (`2.62x`)** | **`12.096` (`2.65x`)** | `36.485` | `5.97` | `92.19%` | `12 / 22 / 30` |
| `200 Gbps` (modeled fast) | `RoundRobin` | `68 / 0` | `4` | `8` | `21.68%` | `28.212` | `33.896` | `5.97` | `98.44%` | `16 / 25 / 23` |
| `200 Gbps` (modeled fast) | `LeastLoaded` | `68 / 0` | `4` | `5` | `23.03%` | `27.870` | `32.101` | `5.97` | `100.00%` | `10 / 30 / 24` |
| `200 Gbps` (modeled fast) | **`CacheAware`** | `68 / 0` | `4` | `6` | **`56.90%` (`2.62x`)** | **`7.734` (`3.65x`)** | `32.528` | `5.97` | `98.44%` | `12 / 22 / 30` |

**Honest engineering trade-off revealed by the simulation**:
- `CacheAware` lifts simulated prefix hit rate **`2.62x`** (`21.68% -> 56.90%`) and cuts simulated median TTFT by **`2.65x`** (`10 Gbps`) to **`3.65x`** (`200 Gbps`).
- However, `CacheAware`'s simulated `p95` TTFT (`36.485 ms` at `10 Gbps`, `32.528 ms` at `200 Gbps`) is slightly (`~0.4–0.66 ms`) higher than `LeastLoaded` (`35.821 ms` / `32.101 ms`) during the injected `prefill-0` crash window (`1000..1500 ms`): tenants with sticky cache affinity on `prefill-0` pay a brief retry backoff + cold miss on `prefill-1`/`prefill-2` when `prefill-0` dies!

## Failures and debugging notes

1. **First simulation run caught an exact Little's Law capacity failure (`53/68` succeeded instead of `68/68`)**:
   - In our first draft (`3P + 2D`, `19 ms` mean inter-arrival = `~52 req/s`, `~310 ms` decode duration), Little's Law demanded $L = 52 \times 0.31 \approx 16.1$ concurrent decode slots—exactly equal to `2 * 8 = 16` slots. When we injected a `decode-0` crash, surviving decode capacity dropped to `8` slots, causing `15` legitimate admission-control rejections!
   - **Remedy**: Sized the cluster with realistic `N+1` failover headroom (`3P + 3D`, `24` normal / `16` N-1 surviving decode slots vs `~9` steady-state concurrent streams at `34.5 ms` mean inter-arrival) AND refreshed decode-worker active-stream pruning at `handoff_ms` (after prefill finishes) rather than only at `arrival_ms`.
2. **Lexicographic tie-breaking masked `CacheAware` vs `LeastLoaded`**:
   - Our first tie-breaker (`w.worker_id < best_id`) caused `LeastLoaded` to pin every request on an underloaded pool to `prefill-0` (`prefill-2: 0` requests!), artificially turning `LeastLoaded` into single-worker sticky routing. Switching to rotating round-robin tie-breaking fixed cold-start load distribution across all 3 prefill workers and exposed the real distributed-cache advantage of `CacheAware` when the multi-tenant working set (`96` blocks) exceeds any single worker's prefix cache (`48` blocks).

## Interview questions and answers

### Questions
1. Why does `CacheAware` routing need **both** a prefix-hit bonus AND a load/KV-pressure penalty (plus a hard `max_kv_utilization` cap)?
2. Why must `DisaggregatedCoordinator` check `err.is_retryable()` before retrying a failed KV transfer?
3. What real bug does `compute_request_fingerprint` inside `IdempotencyLedger` prevent?
4. Explain Little's Law in the context of sizing a disaggregated decode pool for `N-1` worker failure recovery.
5. Why did lexicographic tie-breaking hurt cold-start prefix caching in a 3-worker prefill pool?

### Answers
1. Pure prefix-hit routing creates severe hotspots whenever one tenant bursts traffic onto a single worker, causing queue spikes and `CapacityExceeded` errors. Adding load/KV penalties smoothly spills excess traffic to idle peers, and the hard `max_kv_utilization` cap prevents OOM crashes.
2. Retrying deterministic errors (`ModelIdentityMismatch`, `UnsupportedVersion`, `Cancelled`, `IdempotencyConflict`) wastes latency, burns retry budgets, and risks tripping healthy workers' circuit breakers without any chance of success. Only transient transport, timeout, checksum-corruption, or capacity errors should fail over to another worker.
3. If a buggy client accidentally reuses an old `idempotency_key` for a completely different prompt or sampling seed, returning the previous prompt's cached response would silently serve the wrong answer. Verifying the SHA-256 request fingerprint detects key misuse and fails closed with `IdempotencyConflict`.
4. By Little's Law ($L = \lambda \cdot W$), average concurrent active decode sequences equal arrival rate $\lambda$ times mean decode duration $W$. To maintain `0%` overload rejections when 1 of $D$ decode workers crashes, the remaining $(D - 1)$ workers must satisfy $(D - 1) \times \text{max\_active} \ge L_{\text{peak}}$.
5. When multiple workers are idle with equal score (`0.0`), lexicographic tie-breaking (`prefill-0 < prefill-1 < prefill-2`) sends every new cold tenant to `prefill-0`, overflowing `prefill-0`'s LRU prefix cache while `prefill-2` stays empty. Round-robin tie-breaking spreads cold tenants across all workers so aggregate cluster memory holds the full multi-tenant working set.

## Hands-on exercise

In `experiments/distributed/src/bin/p10_t02_sim.rs`:
1. Add a 4th scenario using `RoutingPolicy::CacheAware { hit_weight: 10.0, load_weight: 0.0, kv_pressure_weight: 0.0 }` (greedy cache-only affinity with zero load awareness) and increase traffic skew so `tenant-alpha` sends `80%` of requests.
2. Run `cargo run --release --bin p10_t02_sim` and compare its `prefill_worker_request_counts` and `simulated_ttft_p95_ms` against the balanced default `CacheAware { hit_weight: 2.0, load_weight: 1.0, kv_pressure_weight: 1.0 }`.
3. Observe how ignoring load/KV penalties creates a prefill hotspot and degrades tail TTFT.

## Sources and next step

- NVIDIA Dynamo KV-aware routing overview: https://docs.nvidia.com/dynamo/latest/cli/disaggregated-serving
- SGLang RadixAttention & cache-aware routing: https://github.com/sgl-project/sglang
- Next step: [P10-T03](P10-T03-multi-gpu-nixl-nccl-readiness-and-p10-gate.md) — Multi-GPU, NIXL, and NCCL hardware readiness audit and P10 phase gate.
