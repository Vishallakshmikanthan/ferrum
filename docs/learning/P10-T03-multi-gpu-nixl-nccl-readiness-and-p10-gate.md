# P10-T03: Multi-GPU Deployment, NIXL, and NCCL Tensor Parallel Readiness Audit & P10 Gate
Status: blocked (hardware audit verified; real multi-GPU / NIXL / NCCL execution BLOCKED on single-GPU Windows host)

## What problem does this solve?

In P10-T01 and P10-T02, FERRUM proved disaggregated prefill/decode KV transfer correctness, fault recovery, tenant-scoped cache-aware routing, bounded retries, idempotency, and labeled discrete-event multi-worker scheduling on a single Windows 11 host with one GPU (`NVIDIA GeForce RTX 5070 Laptop GPU`).

To move from single-host research to **real distributed GPU inference**, production systems rely on three hardware-coupled technologies:
1. **Real multi-GPU disaggregated deployment** (`>= 2` physical GPUs): pinning prefill workers on GPU `0` and decode workers on GPU `1+` so compute-bound prefill and bandwidth-bound decode execute on physically distinct silicon.
2. **NVIDIA NIXL (NVIDIA Inference Xfer Library)**: zero-copy asynchronous KV cache transport moving paged KV blocks directly between GPUs over NVLink (`900 GB/s` bidirectional on Hopper/Blackwell datacenter systems) or GPUDirect RDMA (`100–400 Gbps` InfiniBand / RoCE v2), replacing CPU-staged TCP copies and CPU SHA-256 hashing.
3. **NCCL Tensor Parallelism (TP)**: sharding each Transformer layer's linear projections across `TP` GPUs and executing `2` `AllReduce` collectives per layer (`2 * L` per token) so models exceeding one GPU's VRAM fit and aggregate memory bandwidth.

`IMPLEMENTATION.md` Section 5 (P10-T03) and `AGENTS.md` enforce a strict engineering honesty rule:
> "Optional real two-GPU deployment, NIXL integration or NCCL tensor parallel experiment **only with suitable hardware**. Do not claim RDMA or multi-GPU speedup from single-GPU simulation. Mark unavailable GPU tests **BLOCKED**, not PASS."

**Why this matters to AI infrastructure**: Real AI infrastructure engineers never fabricate distributed speedups from single-GPU mocks. Automating an explicit hardware readiness gate (`p10_t03_audit`) alongside exact first-principles communication equations proves **when** multi-GPU disaggregation or Tensor Parallelism helps, **why** it is blocked on a single-GPU Windows laptop, and **how** P10-T01's 2-step control plane plugs cleanly into NIXL on future Linux multi-GPU hardware.

## Prerequisites and glossary

Read [P00-T01](P00-T01-environment-and-hardware-probe.md), [P07-T01](P07-T01-profiling-nvtx-and-roofline-analysis.md), [P10-T01](P10-T01-disaggregated-prefill-decode-and-tcp-kv-transfer.md), [P10-T02](P10-T02-cache-aware-routing-health-retries-and-simulation.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| NVIDIA Collective Communications Library | NCCL | NVIDIA's Linux-only multi-GPU collective library (`AllReduce`, `AllGather`, `ReduceScatter`, `Broadcast`) optimized for NVLink, PCIe P2P, and InfiniBand/RoCE RDMA. |
| NVIDIA Inference Xfer Library | NIXL | Point-to-point asynchronous KV cache transfer library powering NVIDIA Dynamo (`VRAM -> NVLink / GPUDirect RDMA -> VRAM`) via memory registration descriptors and pluggable UCX/GDS backends. |
| Remote Direct Memory Access | RDMA | Network transfer (`InfiniBand` or `RoCE v2`) moving memory directly between remote NICs and RAM/VRAM without OS kernel TCP copies. |
| GPUDirect RDMA | GDR | Hardware path allowing an RDMA NIC (HCA) to DMA directly out of and into NVIDIA GPU VRAM over PCIe/NVLink without staging through host RAM. |
| Tensor Parallelism | TP | Splitting each Transformer layer's weight matrices column-wise (`Q/K/V`, `gate/up`) and row-wise (`O`, `down`) across `TP` GPUs, requiring `2` `AllReduce` synchronizations per layer (`2 * L` per forward pass). |
| NVLink / PCIe Peer-to-Peer | NVLink / P2P | Direct GPU-to-GPU memory interconnect bypassing host CPU memory (`~400 GB/s` unidirectional effective on NVLink 4/5 vs `~26–32 GB/s` PCIe). |
| Hardware Readiness Gate | — | Automated live probe (`evaluate_p10_t03_gates`) checking GPU count, OS support, NCCL, NIXL, and RDMA HCAs; explicitly marks unsupported hardware experiments `Blocked`. |

## Worked example (small numbers & first-principles communication math)

> **ANALYTICAL DISCLAIMER**: All tables below are **first-principles analytical equations**, NOT measured multi-GPU, NCCL, NIXL, or RDMA hardware benchmarks.

### 1. Disaggregated KV Transfer Time ($T_{\text{xfer}}$) vs Prefill Time (`P = 1,024` tokens, BF16)
Using P05's exact KV formula $\text{KV bytes}(P) = 2 \cdot L \cdot H_{\text{kv}} \cdot D \cdot P \cdot b_{\text{elem}}$:
- **Qwen2.5-0.5B-Instruct (BF16)**: $L=24, H_{\text{kv}}=2, D=64, b=2 \Rightarrow 12\text{ KiB/tok}$ -> `12,582,912` B (`12.0 MiB` at `P = 1,024`).
- **Llama-3-8B (BF16)**: $L=32, H_{\text{kv}}=8, D=128, b=2 \Rightarrow 128\text{ KiB/tok}$ -> `134,217,728` B (`128.0 MiB` at `P = 1,024`).

Computed by `estimate_kv_transfer` ($T_{\text{xfer}} = L_{\text{rtt}} + \text{KV bytes} / B_{\text{eff}}$):

| Assumed Interconnect (Analytical Only) | Assumed Eff. BW | Qwen2.5-0.5B (`12 MiB`) | Llama-3-8B (`128 MiB`) | Hides inside `~20 ms` prefill? |
| :--- | :--- | :--- | :--- | :--- |
| `10 Gbps` Ethernet TCP (`RTT 0.25 ms`) | `1.0 GB/s` | `12.833 ms` | `134.468 ms` | 0.5B: marginal; 8B: **NO** (stalls TTFT!) |
| `100 Gbps` RoCE v2 RDMA (`RTT 0.05 ms`) | `11.0 GB/s` | `1.194 ms` | `12.252 ms` | **YES** |
| `400 Gbps` InfiniBand NDR (`RTT 0.02 ms`) | `45.0 GB/s` | `0.300 ms` | `3.003 ms` | **YES** |
| NVLink 4/5 unidirectional (`RTT 0.01 ms`) | `400.0 GB/s` | `0.041 ms` | `0.346 ms` | **YES** (sub-millisecond) |

Compare the `10 Gbps` analytical row (`12.833 ms`) against our **real** P10-T01 CPU loopback TCP measurement (`22.233 ms` p50 at `12 MiB` including SHA-256 + CPU paged scatter): real host software overhead adds nearly `2x` on top of raw wire time!

### 2. Tensor Parallelism (`TP = 2`) `AllReduce` Latency Tax (`B = 1`, BF16)
In Megatron-style `TP = 2`, every layer runs `2` `AllReduce` collectives over `[1, H]` BF16 activations (`2 * H` bytes) — $2 \times L$ barrier synchronizations per decode token:

| Model (`L, H`) | Collectives / Token | Bytes / Collective (`B=1`) | Assumed Interconnect | Analytical Tax / Token | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen2.5-0.5B** (`24, 896`) | `48` | `1,792` B | NVLink (`15 us`/op) | `0.720 ms` | `+14%` tax on a `5.23 ms` single-GPU decode step |
| **Qwen2.5-0.5B** (`24, 896`) | `48` | `1,792` B | PCIe/host (`150 us`/op) | **`7.200 ms`** | **Slower than 1 GPU (`5.23 ms`)!** |
| **Llama-3-70B** (`80, 8192`) | `160` | `16,384` B | NVLink (`18 us`/op) | `2.880 ms` | Small tax vs `>25 ms` decode; required to fit `140 GB` weights |

## Architecture and data flow

```mermaid
flowchart LR
  subgraph Probe["Live Local Probes (hardware_audit.rs)"]
    GPU["nvidia-smi --query-gpu<br/>-> 1x RTX 5070 Laptop GPU (sm_120)"]
    NCCL["OS + PyTorch NCCL Probe<br/>-> Windows (Linux-only), nccl=False"]
    NIXL["OS + NIXL / Get-NetAdapterRdma<br/>-> Windows, 0 RDMA HCAs, no NVLink"]
  end

  subgraph Eval["Pure Testable Gate Evaluator (evaluate_p10_t03_gates)"]
    GPU --> G1["two_gpu_deployment: BLOCKED"]
    NCCL --> G2["nccl_tensor_parallel: BLOCKED"]
    NIXL --> G3["nixl_integration: BLOCKED"]
  end

  subgraph Future["Future Multi-GPU Linux Transport Plug-In"]
    CP["P10-T01 Control Plane<br/>(KvTransferMetadata + ModelIdentity + Cancel + Idempotency)"]
    CP -.->|"Replace TCP Chunk Body with NIXL Descriptors"| RDMA["Zero-Copy VRAM -> NVLink / GPUDirect RDMA -> VRAM"]
  end

  Eval --> JSON["benchmarks/results/p10_t03_hardware_audit.json"]
```

## Implementation steps and code walkthrough

1. **Automated Hardware & Transport Readiness Audit** ([hardware_audit.rs](../../experiments/distributed/src/hardware_audit.rs)):
   - `HostProbeFacts` ([hardware_audit.rs#L41-L63](../../experiments/distributed/src/hardware_audit.rs#L41-L63)) decouples raw OS/GPU/NCCL/NIXL/RDMA probes from decision logic so unit tests verify BOTH `Blocked` (single-GPU Windows) AND `Ready` (dual-GPU Linux + NCCL + NIXL) paths deterministically.
   - `evaluate_p10_t03_gates` ([hardware_audit.rs#L133-L215](../../experiments/distributed/src/hardware_audit.rs#L133-L215)) checks exact prerequisites for `two_gpu_deployment` (`gpus.len() >= 2`), `nixl_integration` (`linux && gpus >= 2 && nixl_available && (rdma > 0 || nvlink/p2p)`), and `nccl_tensor_parallel` (`linux && gpus >= 2 && nccl_available`).
   - `run_live_hardware_audit` ([hardware_audit.rs#L329-L360](../../experiments/distributed/src/hardware_audit.rs#L329-L360)) executes live `nvidia-smi`, Windows/PyTorch NCCL check, NIXL check, and `Get-NetAdapterRdma` (`ibv_devinfo` on Linux) probes.
   - `estimate_kv_transfer` ([hardware_audit.rs#L219-L241](../../experiments/distributed/src/hardware_audit.rs#L219-L241)) and `estimate_tp2_all_reduce` ([hardware_audit.rs#L244-L263](../../experiments/distributed/src/hardware_audit.rs#L244-L263)) compute checked analytical communication tables stamped with `ANALYTICAL_DISCLAIMER`.
2. **CLI & Audit Tests**:
   - [p10_t03_audit.rs](../../experiments/distributed/src/bin/p10_t03_audit.rs) runs `run_live_hardware_audit()` and writes `benchmarks/results/p10_t03_hardware_audit.json`.
   - [tests/p10_t03_audit.rs](../../experiments/distributed/tests/p10_t03_audit.rs) verifies single-GPU Windows `Blocked` enforcement, dual-GPU Linux `Ready` unlocking, exact hand-computed analytical math, and live host probe execution.

### Annotated excerpt: fail-closed gate classification (`hardware_audit.rs`)
```rust
let two_gpu = if gpu_count >= 2 {
    CapabilityGate {
        capability: "two_gpu_deployment".to_string(),
        status: CapabilityStatus::Ready,
        reason: format!("Detected {gpu_count} NVIDIA GPUs; real two-GPU P/D deployment eligible"),
    }
} else {
    CapabilityGate {
        capability: "two_gpu_deployment".to_string(),
        status: CapabilityStatus::Blocked,
        reason: format!(
            "Detected {gpu_count} NVIDIA GPU(s) on {}; real disaggregated multi-GPU deployment requires >= 2 physical GPUs. Do not fake multi-GPU scaling on 1 GPU.",
            facts.os
        ),
    }
};
```

## Why this design? Alternatives and trade-offs

- **Automated `BLOCKED` audit vs faking two workers on 1 RTX 5070**: Spawning two CUDA processes on one 8 GB WDDM GPU shares the same 36 SMs and 384 GB/s GDDR7 bus; it cannot demonstrate real multi-GPU throughput, NVLink, or RDMA and would violate `AGENTS.md`.
- **NIXL-ready control-plane separation**: Because P10-T01 cleanly separated Step 1–2 (`KvTransferMetadata` version, `ModelIdentity`, capacity, and idempotency handshake) from Step 3 (data transport body), migrating to NVIDIA NIXL on a future Linux multi-GPU host keeps the entire Rust control plane intact and swaps only the TCP chunk body for NIXL memory-registration descriptor transfers.

## Safety, complexity and memory costs

- **Memory safety**: `#![forbid(unsafe_code)]`; read-only subprocess probes (`nvidia-smi`, `py -3.13`, `Get-NetAdapterRdma`) with explicit error handling if a binary is missing.
- **Zero cost on stable runtime**: Isolated under `experiments/distributed/`; stable `crates/ferrum-*` remains untouched (`103/103` CPU tests pass).

## Commands and actual test results

### 1. Complete `experiments/distributed` Test Suite & Live P10-T03 Audit
```powershell
cd experiments/distributed
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --locked -- --nocapture
cargo run --release --locked --bin p10_t03_audit -- --output ../../benchmarks/results/p10_t03_hardware_audit.json
```
Actual output summary:
- `p10_t01_transfer`: **`4 passed; 0 failed`** (`0.09s`)
- `p10_t02_routing`: **`5 passed; 0 failed`** (`2.04s`)
- `p10_t03_audit`: **`4 passed; 0 failed`** (`3.48s`)
- **Total `experiments/distributed`**: **`13 passed; 0 failed`**, `0` Clippy warnings.

Live `p10_t03_hardware_audit.json` gate output on this machine:
| Capability | Live Status | Verified Blocker Evidence |
| :--- | :--- | :--- |
| `two_gpu_deployment` | **BLOCKED** | Detected **`1`** NVIDIA GPU (`NVIDIA GeForce RTX 5070 Laptop GPU`, `8151 MiB`, `sm_120`, driver `616.56`) on `windows`; requires `>= 2` physical GPUs. |
| `nixl_integration` | **BLOCKED** | `OS = windows` (NVIDIA NIXL / UCX GPUDirect RDMA requires Linux); `1` GPU (`need >= 2`); `nixl_available = false`; `Get-NetAdapterRdma` enabled adapters = **`0`** (no GPUDirect RDMA on WDDM laptop). |
| `nccl_tensor_parallel` | **BLOCKED** | `OS = windows` (NVIDIA NCCL is Linux-only); `1` GPU; live PyTorch cross-check `torch=2.12.0.dev20260408+cu128, cuda_devices=1, nccl=False`. |

### 2. Stable Root FERRUM Workspace Regression Check
```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked
```
Actual result: Exit code **`0`** — all **`103`** stable CPU tests pass unchanged, `0` warnings, `0` edits to `crates/ferrum-*`.

## Failures and debugging notes

- No code failures in P10-T03. All three multi-GPU hardware capabilities (`two_gpu_deployment`, `nixl_integration`, `nccl_tensor_parallel`) are **legitimately hardware-blocked** on this single-GPU Windows laptop and recorded honestly as `BLOCKED` in `benchmarks/results/p10_t03_hardware_audit.json`.

## Interview questions and answers

### Questions
1. Why is `TP = 2` Tensor Parallelism over PCIe (`~150 us`/collective) slower than running `Qwen2.5-0.5B-Instruct` on a single RTX 5070 GPU?
2. How does NVIDIA NIXL eliminate the two biggest CPU bottlenecks we measured in P10-T01's loopback TCP KV transfer?
3. What minimal hardware and OS changes are required to flip all three P10-T03 gates from `Blocked` to `Ready`?
4. Why does Llama-3-8B (`128 KiB/tok`) break `10 Gbps` Ethernet TCP disaggregation at `P = 1,024` tokens while `100 Gbps` RoCE v2 RDMA succeeds?
5. Why should a single-GPU simulation NEVER be reported as "2x multi-GPU speedup"?

### Answers
1. `Qwen2.5-0.5B` has `24` layers -> `48` `AllReduce` barriers per decode token, each moving only `1,792` bytes (`B = 1`). At `150 us` per barrier, synchronization alone adds `48 * 0.15 ms = 7.20 ms` per token — strictly worse than FERRUM's `5.23 ms` single-GPU decode step!
2. NIXL registers GPU VRAM KV pools directly with the NIC/NVLink fabric (`nixlRegisterMem`) and transfers paged blocks GPU-to-GPU via GPUDirect RDMA or NVLink DMA — eliminating both OS kernel TCP/host-RAM copies and CPU software SHA-256 hashing (relying on NIC hardware ICRC / NVLink ECC).
3. A Linux `x86_64`/`aarch64` host with `>= 2` NVIDIA GPUs (connected via NVLink or PCIe P2P / RDMA HCAs), `libnccl.so.2` installed, and NVIDIA `libnixl.so` + UCX/GDS installed.
4. At `P = 1,024` tokens, Llama-3-8B's KV cache is `128 MiB`. Over `10 Gbps` TCP (`~1.0 GB/s` effective), moving `128 MiB` takes `~134.5 ms` — adding over `130 ms` directly to TTFT. Over `100 Gbps` RoCE v2 (`~11.0 GB/s` effective), transfer drops to `~12.25 ms`, overlapping cleanly with prefill.
5. Single-GPU simulation relies on assumed interconnect models and single-GPU calibration parameters; it omits real PCIe/NUMA topology, NIC congestion, collective synchronization jitter, and multi-GPU thermal/power throttling. Reporting simulated outputs as hardware speedups is scientifically dishonest and fails real systems engineering scrutiny.

## Hands-on exercise

In `experiments/distributed/src/hardware_audit.rs`:
1. Add an analytical `estimate_kv_transfer` row for `Qwen2.5-7B-Instruct` (`L = 28`, `H_kv = 4`, `D = 128`, `BF16` -> compute its exact `KiB/token` first!) at `P = 4,096` tokens across `10 Gbps TCP`, `100 Gbps RoCE`, and `400 Gbps IB`.
2. Add a unit test in `experiments/distributed/tests/p10_t03_audit.rs` asserting exact `kv_bytes` and `analytical_transfer_ms`.
3. Run `cargo test --test p10_t03_audit -- --nocapture` inside `experiments/distributed/` to verify your calculation.

## Sources and next step

- NVIDIA Dynamo Disaggregated Serving & NIXL: https://docs.nvidia.com/dynamo/latest/cli/disaggregated-serving
- NVIDIA NCCL User Guide: https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/
- **Phase P10 Gate**: STOP here for owner review. Please explain Phase P10 (disaggregated P/D KV transfer, cache-aware routing & fault recovery, and why P10-T03 multi-GPU/NIXL/NCCL is honestly blocked on this host) in your own words before advancing to **P11 — Release and recruitment evidence**.
