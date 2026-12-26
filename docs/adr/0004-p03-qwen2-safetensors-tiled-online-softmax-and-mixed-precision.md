# ADR 0004: Zero-Unsafe Safetensors Model Loading, Tiled Online-Softmax Causal GQA Attention, and Mixed-Precision `cublasGemmEx`

- **Status**: Accepted (Phase P03, verified 2026-12-26)
- **Date**: 2026-12-26
- **Deciders**: FERRUM engineering & learning contract (`AGENTS.md`, `IMPLEMENTATION.md`)

## Context

Phase P03 transitions FERRUM from isolated tensor/CUDA operators into end-to-end local inference for `Qwen/Qwen2.5-0.5B-Instruct` (`rev 7ae557604adf67be50417f59c2c2f167def9a775`, Apache-2.0, `494,032,768` parameters, `290` `BF16` tensors). Four architectural decisions determine safety, VRAM footprint, speed, and numerical correctness:

1. How to read and validate Safetensors weights without `unsafe` memory mapping or arbitrary code execution.
2. How to tokenize Qwen2.5 text and ChatML prompts natively in Rust on Windows MSVC without C regex build friction.
3. How to execute `FP32`, `BF16`, and `FP16` linear projections on PyTorch `[N, K]` weight matrices without transposing weights in VRAM.
4. How to implement causal Grouped Query Attention (GQA) on GPU without $O(S^2)$ VRAM score-matrix blowup or shared-memory race hazards.

## Decision

1. **Zero-`unsafe` Safetensors loader (`ferrum-model`, `#![forbid(unsafe_code)]`)**:
   - Read single-file `model.safetensors` or sharded `model.safetensors.index.json` (with path-traversal rejection) via `std::fs::read` + `safetensors 0.8.0` (`SafeTensors::deserialize`), decoding little-endian bytes via `slice::as_chunks`.
   - Enforce a **strict exact-set schema validator** against `config.json`: reject any missing tensor, unexpected extra tensor, shape mismatch, unsupported dtype, unsupported `hidden_act`, or `use_sliding_window = true`.
   - Share tied `lm_head.weight` with `model.embed_tokens.weight` via `Arc<Storage>` on CPU and `Arc<GpuFloatBuffer>` on GPU (`0` extra bytes).
2. **Pure-Rust `tokenizers 1.0.1` (`convert` + `regex` features) + explicit Qwen2.5 ChatML formatter**:
   - Avoids C `onig` build failures on Windows MSVC while automatically canonicalizing HuggingFace v1.0 `tokenizer.json` files in memory.
   - Implements Qwen2.5's exact ChatML template in Rust and verifies 100% token-ID parity against HuggingFace `AutoTokenizer.apply_chat_template`.
3. **Zero-transpose mixed-precision `cublasGemmEx` (`CUBLAS_COMPUTE_32F`)**:
   - Load `cublasGemmEx` dynamically in `ferrum-cuda` using enum constants verified directly from `CUDA\v13.5\include\library_types.h` and `cublas_api.h` (`CUDA_R_32F = 0`, `CUDA_R_16F = 2`, `CUDA_R_16BF = 14`, `CUBLAS_OP_T = 1`, `CUBLAS_COMPUTE_32F = 68`).
   - Compute row-major `Y[M, N] = X[M, K] @ W[N, K]^T` in place with `transa = CUBLAS_OP_T, transb = CUBLAS_OP_N`, keeping weights in native PyTorch `[N, K]` layout and accumulating every GEMM in FP32.
4. **Tiled online-softmax causal GQA attention CUBIN (`kernels/cuda/transformer.cu`)**:
   - Process KV cache keys in `TILE_K = 256` shared-memory tiles with running max $m$ and rescaled denominator $l$ in FP32 registers + `2 * head_dim * 4 B` dynamic shared memory (`O(1)` extra VRAM for any sequence length).
   - Map `hkv = hq / (H_q / H_kv)` natively without duplicating KV heads, write `[S_q, H_q * D]` directly for `o_proj`, and place uniform `__syncthreads()` barriers around every shared-memory write/read boundary.
   - Keep `ferrum-engine` strictly `#![forbid(unsafe_code)]` even under `--features cuda`, confining all FFI inside `ferrum-cuda`.

## Consequences

### Positive
- **Safety**: `ferrum-core`, `ferrum-tensor`, `ferrum-model`, `ferrum-engine`, and `ferrum-cli` compile with `#![forbid(unsafe_code)]`. All new P03 CUDA kernels and end-to-end `CudaQwen2Engine` pass `compute-sanitizer` (`memcheck --leak-check full` & `racecheck`) with **0 bytes leaked, 0 errors, and 0 shared-memory hazards**.
- **Accuracy**: Against HuggingFace `transformers 5.27.1` FP32 on `Qwen/Qwen2.5-0.5B-Instruct`, `cuda-f32` reaches `3.86e-5` max logit diff (`cosine = 1.0000000`), `cpu-f32` reaches `1.03e-4` (`1.0000000`), `cuda-f16` reaches `5.03e-2` (`0.9999963`), and `cuda-bf16` reaches `2.61e-1` (`0.9999243`) with 100% greedy match on all non-tie fixtures.
- **Performance & VRAM**: `Qwen2.5-0.5B-Instruct` fits in `942.3 MiB` weight VRAM + `6.0 MiB` KV cache (`max_seq = 512`) in `BF16` and reaches up to **`111.78 tok/s`** (`8.95 ms/tok`) on RTX 5070 with zero PyTorch in the runtime.

### Negative / Trade-offs
- Reading `model.safetensors` via `std::fs::read` temporarily spikes host RAM to `~2x` file size (`~1.9 GiB` for 0.5B) during load; for multi-10 GB checkpoints, chunked streaming reads or audited `mmap` can be evaluated later.
- Hardcoding Qwen2.5's ChatML formatter is clean and auditable for one model family, but onboarding additional model families later will warrant a template registry or Jinja subset.
- Contiguous per-request KV cache (`[H_kv, max_seq_len, D]`) suffers internal fragmentation for short prompts — intentionally serving as the baseline that Phase P05 PagedAttention will measure and replace.
