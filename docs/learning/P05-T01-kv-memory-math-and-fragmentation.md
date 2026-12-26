# P05-T01: KV Cache Memory Derivation and Fragmentation Modeling
Status: verified

## What problem does this solve?

In Phases P03 and P04, FERRUM allocated one **contiguous** Key-Value (KV) cache per request sized up front to `max_seq_len`. That design is simple and fast for a single request, but it breaks down under concurrent LLM serving on an 8 GiB GPU like our RTX 5070 Laptop GPU (`7.93 GiB` usable VRAM):

1. **Unknown output length at admission time**: Before decoding starts, the runtime does not know whether a request will stop after 20 tokens or 2,048 tokens. A contiguous allocator must reserve the worst-case `max_seq_len` slab immediately.
2. **Internal fragmentation**: If a request reserves `max_seq_len = 2048` slots (`24.00 MiB` in BF16 on `Qwen2.5-0.5B-Instruct`) but only uses `120` tokens, `1,928` reserved slots (`94.1%`) sit empty in VRAM and cannot serve any other user.
3. **External fragmentation**: As variable-length contiguous KV buffers are allocated and freed in arbitrary order, free VRAM splits into non-adjacent gaps. Even when total free VRAM exceeds the next request's size, no single contiguous hole can fit it.
4. **No cross-request prefix sharing**: Contiguous per-request caches duplicate identical system prompts and few-shot instructions across every active request.

Solving this matters to AI infrastructure because KV cache memory — not model weights — is the primary bottleneck limiting concurrent batch size and throughput in LLM serving. Before writing a block allocator (P05-T02) or paged attention kernel (P05-T03), we built an exact, overflow-checked mathematical model of KV byte costs and fragmentation inside a dedicated `#![forbid(unsafe_code)]` crate (`crates/ferrum-kv`).

## Prerequisites and glossary

Read [P03-T03](P03-T03-prefill-decode-contiguous-kv-cache-and-sampling.md), [P02-T04](P02-T04-pinned-memory-pool-events-timing-and-sanitizer.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Block Size | $B$ | Fixed number of token positions stored inside one physical KV block (`DEFAULT_KV_BLOCK_SIZE = 16`). |
| External Fragmentation | — | Wasted free VRAM trapped in non-contiguous gaps between active allocations so a new contiguous allocation fails despite enough total free bytes. |
| Internal Fragmentation | — | Wasted VRAM allocated inside a request's own reservation that holds no valid tokens (unused `max_seq_len` tail in contiguous caches, or at most $B - 1$ unused slots in the final paged block). |
| KV Cache Geometry | — | Validated tuple `(num_layers, num_kv_heads, head_dim, dtype, block_size)` completely defining exact byte sizes per token and per physical block. |
| KV Memory Utilization | — | Ratio of useful live token KV bytes to total allocated (or reserved) KV bytes across active sequences. |
| Paged KV Cache | — | Virtual-memory-style KV storage partitioning each sequence into fixed-size logical blocks mapped to arbitrary non-contiguous physical blocks in a pre-allocated pool. |

## Worked example (small numbers)

### 1. Exact KV cache memory formula
For one decoder-only Transformer sequence, each token stores one Key vector and one Value vector (`factor = 2`) for every layer, every KV head, and every head dimension element:

$$\text{KV bytes (per sequence)} = 2 \times L \times H_{\text{kv}} \times D \times T \times \text{sizeof}(\text{dtype})$$

where $L$ is `num_layers`, $H_{\text{kv}}$ is `num_key_value_heads`, $D$ is `head_dim`, and $T$ is token count.

- **Specification example (`IMPLEMENTATION.md` P05-T01)**:
  - $L = 24$, $H_{\text{kv}} = 4$, $D = 64$, `dtype = BF16/FP16` (`2` bytes).
  - Per token: $2 \times 24 \times 4 \times 64 \times 2 = 24{,}576\text{ B} = 24\text{ KiB/token}$.
  - For $B = 16$ tokens/block: $24\text{ KiB} \times 16 = 384\text{ KiB/block}$.
- **Pinned local model (`Qwen/Qwen2.5-0.5B-Instruct`, rev `7ae55760...`)**:
  - $L = 24$, $H_{\text{kv}} = 2$, $D = 64$, `dtype = BF16` (`2` bytes).
  - Per token: $2 \times 24 \times 2 \times 64 \times 2 = 12{,}288\text{ B} = 12\text{ KiB/token}$ (`24 KiB/token` in FP32).
  - For $B = 16$ tokens/block: $12\text{ KiB} \times 16 = 196{,}608\text{ B} = 192\text{ KiB/block}$.
  - Per-layer single tensor (`K` or `V`) per block: $2 \times 16 \times 64 \times 2 = 4{,}096\text{ B} = 4\text{ KiB}$ — exact OS page alignment!

### 2. Contiguous vs paged vs prefix-shared fragmentation (measured in `p05_paged_kv_bench.json`)
Over `Qwen2.5-0.5B-Instruct` (`BF16`, `12 KiB/token`, `B = 16`, `max_seq_len = 2048`):

| Workload Profile | Useful Tokens | Contiguous VRAM (Util) | Paged VRAM (Util) | Paged + Prefix VRAM | Savings vs Contiguous |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `4` seqs (`[40, 85, 130, 310]`, `32` shared) | `565` | `96.00 MiB` (`6.90%`) | `7.13 MiB` (`92.93%`) | `6.00 MiB` (`32` blks) | **`13.47x`** paged / **`16.00x`** prefix |
| `16` seqs (`144..420` tok, `128` shared) | `4,304` | `384.00 MiB` (`13.13%`) | `51.94 MiB` (`97.11%`) | `29.44 MiB` (`157` blks) | **`7.39x`** paged / **`13.04x`** prefix |
| `64` seqs (`272..512` tok, `256` shared) | `24,896` | `1,536.00 MiB` (`18.99%`) | `297.38 MiB` (`98.11%`) | `108.38 MiB` (`578` blks) | **`5.17x`** paged / **`14.17x`** prefix |

Under a fixed **`512 MiB` KV VRAM budget** (`2,730` blocks = `43,680` token slots):
- **Contiguous (`max_seq = 2048`, `24 MiB/seq`)**: fits at most **`21`** concurrent sequences.
- **Paged (`mean 256 tok = 16 blocks/seq`)**: fits **`170`** concurrent sequences (**`8.10x`** capacity).
- **Paged + Prefix Sharing (`128` shared + `128` unique tokens)**: fits **`340`** concurrent sequences (**`16.19x`** capacity).

### 3. External fragmentation worked example (`ContiguousSlabSimulator`)
Start with a `1,024`-slot contiguous slab and allocate four `256`-slot sequences (`A`, `B`, `C`, `D`). Free `A` (`0..256`) and `C` (`512..768`). Now `512` slots (`50%`) are free, split into two non-adjacent `256`-slot holes (`external_fragmentation_ratio = 1 - 256 / 512 = 0.50`). Requesting one `384`-slot sequence **fails OOM** despite `512 > 384` free slots! In a paged pool (`B = 16`), every physical block is identically sized, so `external_fragmentation == 0` permanently.

## Architecture and data flow

```mermaid
flowchart LR
  Core["ferrum-core<br/>(DType, FerrumError, Result)"] --> KV["ferrum-kv (P05)<br/>#![forbid(unsafe_code)]"]
  subgraph KV_T01["crates/ferrum-kv/src/memory.rs"]
    Geom["KvCacheGeometry<br/>checked bytes_per_token / bytes_per_block"]
    Budget["KvMemoryBudget<br/>budget_bytes -> max_blocks"]
    Frag["FragmentationComparison<br/>contiguous vs paged vs prefix-shared"]
    Sim["ContiguousSlabSimulator<br/>first-fit external fragmentation proof"]
  end
```

## Implementation steps and code walkthrough

All P05-T01 code lives in `#![forbid(unsafe_code)]` crate [`crates/ferrum-kv/src/memory.rs`](../../crates/ferrum-kv/src/memory.rs) (`572` lines), wired into workspace [`Cargo.toml`](../../Cargo.toml) and exported by [`crates/ferrum-kv/src/lib.rs`](../../crates/ferrum-kv/src/lib.rs).

### 1. `KvCacheGeometry` (`memory.rs:14-147`)
- Stores `(num_layers, num_kv_heads, head_dim, dtype, block_size)` and validates all positive dimensions, float-only KV dtypes (`F32`/`F16`/`Bf16`), and non-overflowing byte formulas inside `KvCacheGeometry::validate()` (`memory.rs:48-70`).
- Checked sizing helpers:
  - `elems_per_layer_block_single_kv()` (`memory.rs:74`): `num_kv_heads * block_size * head_dim`.
  - `bytes_per_layer_block_single_kv()` (`memory.rs:84`): `dtype.checked_byte_len(elems)`.
  - `bytes_per_token()` (`memory.rs:91`): `2 * num_layers * num_kv_heads * head_dim * sizeof(dtype)`.
  - `bytes_per_block()` (`memory.rs:112`): `bytes_per_token() * block_size`.
  - `blocks_needed_for_tokens(tokens)` (`memory.rs:131`): `tokens.div_ceil(block_size)`.
  - `paged_internal_waste_tokens(tokens)` (`memory.rs:141`): strictly in `0..block_size`.

### 2. `KvMemoryBudget` (`memory.rs:151-190`)
Converts a hard byte cap (`budget_bytes`) into exact pool sizing:
```rust
let bytes_per_block = geom.bytes_per_block()?;
let max_blocks = budget_bytes / bytes_per_block;
let allocated_pool_bytes = geom.bytes_for_blocks(max_blocks)?;
let remainder_bytes = budget_bytes - allocated_pool_bytes;
```
Guarantees `allocated_pool_bytes + remainder_bytes == budget_bytes` and never over-allocates VRAM beyond the configured budget.

### 3. `FragmentationComparison` (`memory.rs:195-341`)
Evaluates exact useful bytes, contiguous reservation bytes (`num_sequences * contiguous_max_seq_len`), paged allocated bytes (`sum(ceil(len_i / B)) * bytes_per_block`), and prefix-deduplicated physical blocks across arbitrary sequence length vectors. All sums use `checked_add` / `checked_mul`.

### 4. `ContiguousSlabSimulator` (`memory.rs:345-483`)
A first-fit contiguous slab simulator with segment coalescing on `free(id)` (`memory.rs:427-452`). Exposes `total_free_slots()`, `largest_free_segment()`, and `external_fragmentation_ratio() = 1.0 - largest / total_free` to prove external fragmentation quantitatively in unit tests.

## Why this design? Alternatives and trade-offs

- **Dedicated `#![forbid(unsafe_code)]` crate (`ferrum-kv`)**: Keeps KV sizing, block allocation, and prefix caching completely decoupled from CUDA FFI (`ferrum-cuda`) and model forward passes (`ferrum-engine`), matching `IMPLEMENTATION.md` Section 3 so Phase P06 (`ferrum-scheduler`) can depend on `ferrum-kv` cleanly.
- **Block size $B = 16$ default trade-off**:
  - Smaller $B$ (e.g., `8`) cuts worst-case tail waste to `<= 7` tokens/sequence and matches finer prefixes, but doubles block-table size and creates shorter contiguous key runs per physical block.
  - Larger $B$ (e.g., `32` or `64`) improves spatial locality inside each block, but raises tail waste (`<= 63` tokens/sequence) and misses shorter prefixes.
  - `B = 16` aligns each `Qwen2.5-0.5B` BF16 per-layer K/V block to exactly `4 KiB` while bounding internal waste under `7.1%` even on short sequences.

## Safety, complexity and memory costs

- **Safety**: Zero `unsafe` code; rejects `0` dimensions, integer dtypes (`U32`, `I32`, `U8`), out-of-range lengths (`len > contiguous_max_seq_len`), and `usize::MAX` overflows via typed `FerrumError`.
- **Complexity**: All geometry & budget methods are **$O(1)$**; `FragmentationComparison::evaluate` is **$O(N_{\text{seqs}})$**; `ContiguousSlabSimulator::free` is **$O(H \log H)$** in free-hole count $H$.
- **Common bugs prevented**:
  1. Forgetting the `factor = 2` (Keys **and** Values) -> underestimates KV VRAM by `2x`.
  2. Confusing `num_attention_heads` ($H_q = 14$) with `num_key_value_heads` ($H_{\text{kv}} = 2$) under GQA -> overestimates Qwen2.5-0.5B KV size by `7x`!
  3. Unchecked integer multiplication overflowing 32-bit or 64-bit byte counts on malicious or huge configs.

## Commands and actual test results

Environment: Windows 11 Build 26300, `rustc 1.101.0`, `cargo 1.101.0`, RTX 5070 Laptop GPU (`sm_120`).

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo test -p ferrum-kv --locked -- memory::tests
cargo run --release --locked -p ferrum-engine --features cuda --example p05_bench -- --model models/qwen2.5-0.5b-instruct --warmup 10 --iters 30 --output benchmarks/results/p05_paged_kv_bench.json
```

Actual output (recorded 2026-12-26):
```text
running 4 tests
test memory::tests::demonstrates_external_fragmentation_in_contiguous_slab ... ok
test memory::tests::derives_exact_kv_bytes_for_spec_example_and_qwen2_5_0_5b ... ok
test memory::tests::evaluates_contiguous_vs_paged_and_prefix_fragmentation ... ok
test memory::tests::rejects_zero_dims_non_float_dtype_and_overflow ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out; finished in 0.00s
```
Raw fragmentation & 512 MiB capacity results saved in [`benchmarks/results/p05_paged_kv_bench.json`](../../benchmarks/results/p05_paged_kv_bench.json).

## Failures and debugging notes

No failures occurred in P05-T01; all checked-arithmetic, GQA geometry, and external fragmentation tests passed on the first run.

## Interview questions and answers

### Questions
1. Derive the exact KV cache bytes per token for a 32-layer Llama-style model with `8` KV heads, `head_dim = 128`, in `FP16`.
2. Why does Grouped Query Attention (`H_kv = 2` vs `H_q = 14` in Qwen2.5-0.5B) shrink KV cache size by `7x`?
3. What is the mathematical difference between internal fragmentation and external fragmentation in KV caches, and which one does paging eliminate completely?
4. How does increasing block size $B$ from `16` to `64` affect internal fragmentation, block-table memory, and prefix-cache hit granularity?
5. With a `512 MiB` KV VRAM budget on `Qwen2.5-0.5B-Instruct` (`BF16`), how many `max_seq = 2048` contiguous sequences fit versus average `256`-token paged sequences?

### Answers
1. $2 \times 32 \times 8 \times 128 \times 2\text{ B} = 131{,}072\text{ B} = 128\text{ KiB/token}$.
2. Because only Keys and Values are stored in the KV cache; queries are computed fresh at each step and discarded. Sharing each KV head across $H_q / H_{\text{kv}} = 7$ query heads cuts stored K/V tensors by $7\times$.
3. Internal fragmentation is unused space *inside* an allocated region (unused `max_seq_len` tail or `< B` empty slots in the final block). External fragmentation is unusable free VRAM split into non-contiguous holes *between* allocations. Paging eliminates external fragmentation completely (`0%`) because all physical blocks have identical size, and bounds internal fragmentation to at most $B - 1$ tokens per sequence.
4. Raising $B$ from `16` to `64` increases worst-case internal waste by $4\times$ (`63` vs `15` tokens/sequence) and requires prefixes to align on `64`-token boundaries for hits, while shrinking block-table length by $4\times$ and lengthening contiguous key runs inside each block.
5. Contiguous reserves $2048 \times 12\text{ KiB} = 24\text{ MiB/seq}$, fitting $\lfloor 512 / 24 \rfloor = 21$ sequences. Paged allocates `16` blocks ($3\text{ MiB/seq}$) out of `2,730` pool blocks, fitting $\lfloor 2730 / 16 \rfloor = 170$ sequences (`8.10x` higher concurrency!).

## Hands-on exercise

1. Inspect [`benchmarks/results/p05_paged_kv_bench.json`](../../benchmarks/results/p05_paged_kv_bench.json) under `"memory_profiles"` and `"capacity_512mib"`.
2. By hand, compute `bytes_per_token`, `bytes_per_block` (`B = 16`), and `max_blocks` inside a `1 GiB` VRAM budget for `Qwen2.5-1.5B-Instruct` (`num_layers = 28, num_kv_heads = 2, head_dim = 128, dtype = BF16`), then verify your answer by adding a temporary assertion in `crates/ferrum-kv/src/memory.rs` and running `cargo test -p ferrum-kv`.

## Sources and next step

- PagedAttention paper (Kwon et al., SOSP 2023): https://arxiv.org/abs/2309.06180
- `IMPLEMENTATION.md` Sections 4 and 5 (P05-T01)
- Next step: [P05-T02](P05-T02-block-allocator-tables-cow-and-event-reclaim.md) — Block allocator, block tables, generational handles, reference counts, Copy-on-Write, and event-safe reclamation.
