# P09-T03: Compile-Time Lean 4 Kernel Verification (`#[verify]`) and `cute-rs` Preview Assessment
Status: verified

## What problem does this solve?

In [P09-T02](P09-T02-rmsnorm-port-and-cuda-cpp-comparison.md), we observed two real limits of plain unverified `cuda-oxide` SIMT Rust:
1. Rust's borrow checker stops at shared memory and block barriers—accessing `static mut WARP_SUMS: SharedArray<f32, 8>` triggered `E0133`, requiring manual `unsafe` blocks, and Rust could not detect shared-memory data races or divergent `sync_threads()` deadlocks at compile time.
2. Even with a host `#[launch_contract]`, Rust still emitted runtime slice bounds-check `trap;` blocks (`6` `trap;` blocks in `ferrum_oxide_exp.ptx`).

`cuda-oxide v0.5.0` ships two experimental research previews to address these frontiers:
1. **Compile-time Lean 4 verification (`#[verify(...)]` + `oxide-proofs-preview`, Lean `v4.33.1`)**: Exports `PostMem2Reg` MIR into Lean 4 theorem obligations, machine-checks memory safety and barrier uniformity with `0 sorryAx`, allows zero-`unsafe` `SharedArray` indexing, and **erases proven `mir.assert` bounds checks before PTX lowering**.
2. **`cute-rs-preview` (`cute-layout`, `cute-rs`, `cutlass-primitives`)**: Rust CuTe layout algebra and CUTLASS 4.8.1 MLIR backend targeting `sm_100a`/`sm_103a`/`sm_107a`/`sm_120a`.

**Why this matters to AI infrastructure**: Formal verification claims are often misunderstood as "the kernel is bug-free." Measuring both a **positive proof with PTX trap elision** AND **negative counterexamples rejected at compile time**, while documenting **precisely what IS verified vs what is NOT verified**, gives engineers an accurate mental model of formal methods on GPUs.

## Prerequisites and glossary

Read [P09-T01](P09-T01-cuda-rust-releases-toolchain-and-hello-kernels.md), [P09-T02](P09-T02-rmsnorm-port-and-cuda-cpp-comparison.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Lean 4 | — | Interactive theorem prover (`leanprover/lean4:v4.33.1`, Lake `5.0.0`) invoked by `cuda-oxide`'s `lean-exporter` (`lake.exe env lean`) at compile time. |
| `PostMem2Reg` MIR | — | SSA-promoted Mid-level IR inside `cuda-oxide` exported to Lean 4 proof obligations before PTX emission. |
| `sorryAx` | — | Lean 4 axiom marking an unproven theorem; `lean-exporter` rejects any proof whose axiom list contains `sorryAx`. |
| Bounds-Check Elision | — | Deleting runtime `mir.assert` (`trap;`) checks from emitted PTX after Lean 4 proves the index stays within `0..len`. |
| `omega` Counterexample | — | Linear integer arithmetic decision procedure in Lean 4 that reports concrete conflicting thread/block coordinate constraints when a safety property fails. |
| `cute-rs-preview` | — | Experimental Rust port of CUTLASS CuTe (`cute-layout` pure Rust algebra + `libCutlassCompiler.so` Linux-only device backend). |

## Worked example (small numbers)

Consider `block_sq_sum_verified` (`block = 256` threads = `8` warps) writing warp sums into `WARP_SUMS: SharedArray<f32, 8>`:
- **Phase 0 (`if lane == 0 { WARP_SUMS[tid / 32] = warp_sq_sum; }`)**:
  - Bounds: `0 <= tid < 256` implies `0 <= tid / 32 <= 7 < 8` (`MirNoOobShared`).
  - Race freedom: if threads `t1, t2` both have `t1 % 32 == 0`, `t2 % 32 == 0`, and `t1 / 32 == t2 / 32`, then `t1 == t2` (`MirNoSharedRace`).
- **Barrier (`thread::sync_threads()`)**: executes outside any thread-dependent branch (`UniformBarriers`).
- **Phase 1 (`while w < 8 { block_sq_sum += WARP_SUMS[w]; w += 1; }`)**: read-only across all threads, separated from Phase 0 writes by the uniform barrier.
- **When we inject a race (`--features buggy_race`, removing `if lane == 0`)**: Lean 4's `omega` solver finds two distinct threads `d < e` in the same warp `f = e / 32` (`0 <= d - 32*f <= 31`, `0 <= e - 32*f <= 31`) colliding on `WARP_SUMS[f]` and rejects the build before PTX emission!

## Architecture and data flow

```mermaid
flowchart TD
  Src["oxide-verify-exp/src/main.rs<br/>#[launch_contract] + #[verify(...)] (0 unsafe in kernels)"]
  Src --> MIR["rustc_codegen_cuda -> PostMem2Reg MIR"]
  MIR --> Lean["lean-exporter -> lake.exe env lean (Lean v4.33.1)"]
  Lean -->|"All theorems proved (0 sorryAx)"| Elide["Erase proven mir.assert checks -> PTX (0 trap;)"]
  Lean -->|"Proof fails (sorryAx / omega counterexample)"| Fail["Compile-time ERROR (no PTX emitted)"]
  Elide --> GPU["RTX 5070 (sm_120) + compute-sanitizer (0 errors/leaks/hazards)"]
```

## Implementation steps and code walkthrough

1. **Isolated Lean 4 verification crate** ([oxide-verify-exp/src/main.rs](../../experiments/cuda-rust/oxide-verify-exp/src/main.rs), [Cargo.toml](../../experiments/cuda-rust/oxide-verify-exp/Cargo.toml)):
   - `kernels::vecadd_verified`: annotated with `#[launch_contract(domain = 1, block = (256, 1, 1), requires = (a.len() >= c.len(), b.len() >= c.len()))]` and `#[verify(no_oob_idx(a, b, c), disjoint_writes(c), writes_all_elems(c))]`.
   - `kernels::block_sq_sum_verified`: 2-phase warp-shuffle + `static mut WARP_SUMS: SharedArray<f32, 8>` squared-sum block reduction (the reduction core of `RMSNorm`) with **ZERO `unsafe` blocks inside the kernel**, annotated with `#[verify(no_oob_idx(WARP_SUMS), no_data_race(WARP_SUMS), uniform_barriers)]`.
   - Opt-in bug features in `Cargo.toml` (`buggy_race` removes `if lane == 0`; `buggy_divergent_barrier` places `thread::sync_threads()` inside `if lane == 0`) so both negative compile-fail proofs are reproducible on demand while the default build always passes.
2. **Exact PTX Bounds-Check Elision Proof (Before vs After `#[verify]`)**:
   - Unverified `vecadd` ([P09-T01](P09-T01-cuda-rust-releases-toolchain-and-hello-kernels.md)): `2` `trap;` blocks (`$L__BB0_5`, `$L__BB0_6`), `6` predicate regs, `19` 64-bit regs.
   - Verified `vecadd_verified` + `block_sq_sum_verified` (`ferrum_oxide_verify_exp.ptx`, `5,147` bytes): **`total trap; count: 0`** (`4` proven `mir.assert` checks erased before PTX lowering—2 in `vecadd_verified`, 2 `SharedArray` checks in `block_sq_sum_verified`; `vecadd_verified` shrinks to `4` predicate regs, `17` 64-bit regs, matching hand-written CUDA C++!).
3. **`cute-rs-preview` Windows Audit**:
   - Live command `cargo oxide toolchain install cutlass` failed closed cleanly:
     `Error: could not install the CUTLASS compiler: CUTLASS compiler 4.8.1 is pinned to Linux x86_64 and aarch64; this host is windows x86_64`.
   - Therefore, **`cute-rs-preview` GPU codegen (`CUDA_OXIDE_DEVICE_BACKEND=cutlass-mlir`) is honestly BLOCKED on native Windows** (requires Linux `x86_64`/`aarch64` or WSL2).
   - Pure-Rust layout algebra (`cute-rs-preview/cute-layout`) DOES compile and pass **`67/67` tests** (`64` unit + `2` integration + `1` doctest) natively on Windows with Rust `1.99.1`.

## Precisely What IS Verified vs What Is NOT Verified

| Category | **PROVEN by Lean 4 `#[verify]` (0 `sorryAx`)** | **NOT Proven (Must Still Be Tested / Audited)** |
| :--- | :--- | :--- |
| **Memory Bounds** | Every verified slice / `SharedArray` index stays within `0..len` under host `requires` (`MirNoOobGlobal`, `MirNoOobShared`). | Values stored at those indices (`NaN`, `Inf`, denormals); unverified raw pointers or FFI buffers. |
| **Concurrency / Races** | No two threads write the same output slot (`MirDisjointWrites`) or collide on shared memory in the same barrier phase (`MirNoSharedRace`). | Shared-memory bank conflicts (performance only); cross-CTA / cross-stream races; host buffer reuse before stream completion. |
| **Control Flow / Barriers** | Every `sync_threads()` executes uniformly across all threads in the CTA (`UniformBarriers`). | Grid-wide synchronization across distinct thread blocks; host-side deadlocks. |
| **Functional Correctness** | Coverage: every output slot in `0..c.len()` has a writer (`MirWritesAllElems`). | **Mathematical formula correctness** (`a[i] - b[i]` passes all proofs just like `a[i] + b[i]`!), floating-point rounding/associativity, `eps` stability. |
| **Trusted Computing Base (TCB)** | Proof checker (`Lean 4.33.1`) checks exported `PostMem2Reg` MIR obligations. | Correctness of `rustc`, `mir-importer`, `lean-exporter` translation, LLVM 23 NVPTX, `ptxas`, NVIDIA driver `616.56`, and `unsafe { kernels::load(&ctx) }`. |

## Why this design? Alternatives and trade-offs

- **Feature-gated negative proofs (`buggy_race`, `buggy_divergent_barrier`)**: Keeping buggy code behind opt-in Cargo features lets the repository stay 100% green by default while giving the owner reproducible 1-command compile-fail proofs.
- **Why not install WSL2 Ubuntu just to force `cute-rs-preview`?** Our `AGENTS.md` contract explicitly requires honest `BLOCKED` reporting when a host OS lacks vendor binary support (`libCutlassCompiler.so` is Linux-only), rather than hiding platform boundaries. Meanwhile, Lean 4 `v4.33.1` + `cuda-oxide` + `cutile-rs` all ran natively on Windows 11 + RTX 5070!

## Safety, complexity and memory costs

- **Compile-time cost**: First-time `lake build` of `oxide-proofs-preview` took `~60 s` (one-time cache); subsequent verified incremental builds took **`0.99–1.13 s`** including live Lean 4 proof checking!
- **Runtime cost**: **Negative (faster / smaller PTX)**—eliding `4` `mir.assert` bounds checks reduces PTX from `6` `trap;` blocks (unverified) to **`0` `trap;` blocks** with zero runtime verification overhead.
- **`compute-sanitizer` cross-check**: Both `memcheck --leak-check full` (`0 bytes leaked`, `0 errors`) and `racecheck` (`0 hazards`) passed on `ferrum-oxide-verify-exp.exe`.

## Commands and actual test results

```powershell
# 1. Probe cute-rs CUTLASS compiler on Windows -> honestly BLOCKED
. .\experiments\cuda-rust\scripts\env.ps1
Push-Location experiments\cuda-rust\oxide-exp
cargo oxide toolchain install cutlass
# Output: Error: could not install the CUTLASS compiler: CUTLASS compiler 4.8.1 is pinned to Linux x86_64 and aarch64; this host is windows x86_64
Pop-Location

# 2. Pure-Rust cute-layout algebra unit tests on Windows -> PASS (67/67)
$ox = (Get-ChildItem "$env:USERPROFILE\.cargo\git\checkouts\cuda-rust-*\32b93c1" -Directory | Select-Object -First 1).FullName
cargo +1.99.1 test --manifest-path "$ox\cuda-oxide\cute-rs-preview\cute-layout\Cargo.toml"
# Output: 64 passed (lib) + 2 passed (public_paths) + 1 passed (doctest) = 67 passed, 0 failed

# 3. Positive Lean 4 proof build, RTX 5070 execution, PTX trap elision, and compute-sanitizer
Push-Location experiments\cuda-rust\oxide-verify-exp
cargo oxide run --arch sm_120
# Output:
#   [lean-verifier] Verified kernel `vecadd_verified` ... bounds elided: 2 proven `mir.assert` check(s) removed
#   [lean-verifier] Verified kernel `block_sq_sum_verified` ... bounds elided: 2 proven `mir.assert` check(s) removed
#   [PASS] vecadd_verified: N=1024, max_abs_err=0.00e0
#   [PASS] block_sq_sum_verified: N=1024 (4 blocks x 256 threads), max_abs_err=0.00e0 (0 unsafe in kernel!)
#   Verified PTX bytes: 5147, total trap; count: 0, bar.sync count: 1
Pop-Location
$cs = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe"
& $cs --tool memcheck --leak-check full experiments\cuda-rust\oxide-verify-exp\target\release\ferrum-oxide-verify-exp.exe
& $cs --tool racecheck experiments\cuda-rust\oxide-verify-exp\target\release\ferrum-oxide-verify-exp.exe
# Output: 0 bytes leaked, 0 errors, 0 hazards

# 4. Negative compile-fail proof A (shared-memory data race) -> REJECTED by Lean 4 omega
Push-Location experiments\cuda-rust\oxide-verify-exp
cargo oxide build --arch sm_120 -- --release --features buggy_race
# Output (exit 101):
#   omega could not prove the goal: a possible counterexample may satisfy:
#     0 <= e - 32*f <= 31, 0 <= d - 32*f <= 31, d - e <= -1 (d := hvc_511.tx, e := hvc_510.tx, f := e / 32)
#   'CudaOxide.Generated.verify_no_data_race_shared0' depends on axioms: [propext, sorryAx, Classical.choice, Quot.sound]

# 5. Negative compile-fail proof B (divergent barrier) -> REJECTED by Lean 4
cargo oxide build --arch sm_120 -- --release --features buggy_divergent_barrier
# Output (exit 101):
#   e - 32*f >= 1 (non-leader thread skips barrier), cfgBarriers_valid / verify_no_data_race_shared0 failed with sorryAx
Pop-Location
```

## Failures and debugging notes

1. **Passing `-- --features ...` without `--release` to `cargo oxide build`**: `cargo oxide build --arch sm_120 -- --features buggy_race` falls through to debug mode (`cargo build`), where unoptimized MIR fails early with `mir.store: verified slice, shared-memory, or mbarrier pointer cannot escape by being stored to memory` before reaching Lean 4. Passing `-- --release --features buggy_race` lowers optimized `PostMem2Reg` MIR into Lean 4 and yields the exact `omega` counterexample!
2. **`cute-rs-preview` CUTLASS compiler 4.8.1 on Windows**: `cargo oxide toolchain install cutlass` explicitly rejects `windows x86_64` because NVIDIA only publishes Linux `x86_64-cu13` and `aarch64-cu13` archives of `libCutlassCompiler.so`. Honestly recorded as **BLOCKED**.

## Interview questions and answers

1. **Q: If a GPU kernel passes Lean 4 `#[verify(no_oob_idx, no_data_race, uniform_barriers)]` with `0 sorryAx`, can it still produce wrong neural network outputs?**
   A: Yes! Lean 4 proves memory safety, race freedom, and barrier uniformity—**not** mathematical correctness. Changing `+` to `-` or dropping `eps` still passes every Lean 4 safety proof and must still be caught by numerical differential tests against CPU/PyTorch oracles.
2. **Q: How does Lean 4 verification improve runtime performance in addition to safety?**
   A: Once Lean 4 proves slice and `SharedArray` indices stay in bounds under the host launch contract, the compiler erases the `mir.assert` checks before PTX lowering (`trap;` count dropped from `6` to `0` in our experiments).
3. **Q: Why did `block_sq_sum_verified` compile with zero `unsafe` blocks while P09-T02's `rms_norm_f32` required two `unsafe` blocks for `static mut WARP_SUMS`?**
   A: Without `#[verify(...)]`, Rust's `E0133` forbids safe access to `static mut` shared memory because the borrow checker cannot reason about warp/barrier synchronization. With `#[verify(no_oob_idx(WARP_SUMS), no_data_race(WARP_SUMS), uniform_barriers)]`, the proc-macro lowers verified accesses safely only when Lean 4 discharges all three obligations.
4. **Q: What is inside the Trusted Computing Base (TCB) of `cuda-oxide`'s Lean 4 verifier?**
   A: Lean 4's kernel, `rustc`, `mir-importer`, `lean-exporter`'s MIR-to-Lean translation, LLVM 23 NVPTX, `ptxas`, the CUDA driver, and the single `unsafe { kernels::load(&ctx) }` call on the host. A bug in any TCB layer is outside the proof.
5. **Q: Why was `cute-rs-preview` marked `BLOCKED` on this machine while `cute-layout` passed 67 tests?**
   A: `cute-layout` is pure Rust layout algebra with no external binary dependency, whereas `cute-rs` device compilation requires NVIDIA's pinned `libCutlassCompiler.so` 4.8.1 which is only released for Linux `x86_64`/`aarch64`, not Windows.

## Hands-on exercise

1. In `experiments/cuda-rust/oxide-verify-exp/src/main.rs`, intentionally replace `*slot = a[i] + b[i];` with `*slot = a[i] - b[i];` inside `vecadd_verified` and run `cargo oxide build --arch sm_120`. Observe that **Lean 4 still approves the build with `0 sorryAx`**, proving concretely that safety verification does NOT replace differential correctness tests! Then run `cargo oxide run --arch sm_120` and watch the runtime assertion catch the math bug. Revert afterward.
2. Run `cargo oxide build --arch sm_120 -- --release --features buggy_race` and read the `omega` constraints (`d := hvc_511.tx`, `e := hvc_510.tx`, `f := e / 32`) to identify two concrete thread IDs (e.g., `d = 0, e = 1, f = 0`) that trigger the shared-memory race.

## Sources and next step

- NVIDIA `cuda-oxide v0.5.0` Verified Kernels book chapter (`oxide-proofs-preview`, `leanprover/lean4:v4.33.1`).
- [ADR 0010](../adr/0010-p09-experimental-cuda-rust-isolation-and-verification.md) and [STATUS.md](../STATUS.md) (Phase P09 Gate).
- Next step: Owner review and explanation of Phase P09 in their own words before deciding whether to explore optional Phase P10 (distributed inference research) or proceed to Phase P11 (release & recruitment evidence).
