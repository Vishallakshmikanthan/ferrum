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
| Byte-Pair Encoding | BPE | P03 | Subword tokenizer merging frequent byte pairs into vocabulary IDs (`Qwen2.5` uses byte-level BPE with 151,936 vocab entries). |
| Chat Template (ChatML) | — | P03 | Deterministic multi-turn prompt wrapper (`<\|im_start\|>role\ncontent<\|im_end\|>\n`) matching instruction fine-tuning. |
| Contiguous KV Cache | — | P03 | Fixed-capacity per-layer `[num_kv_heads, max_seq_len, head_dim]` buffer holding past attention Keys and Values in linear memory. |
| Cosine Similarity | — | P03 | Directional agreement $\frac{a \cdot b}{\|a\|\|b\|}$ between two activation or logit vectors (`1.0` = identical direction). |
| Decode Phase | — | P03 | Single-token autoregressive generation loop (`S = 1`, memory-bandwidth-bound) reading cached Keys/Values and appending one slot per step. |
| Decoder-Only Transformer | — | P03 | Autoregressive stack of `L` blocks (Pre-RMSNorm -> Causal Self-Attention + Residual -> Pre-RMSNorm -> SwiGLU MLP + Residual) + final RMSNorm + LM head. |
| End-of-Sequence Token | EOS | P03 | Special stop token ID (`151645` `<\|im_end\|>` or `151643` `<\|endoftext\|>` in Qwen2.5-Instruct) terminating generation. |
| Greedy Decoding | — | P03 | Deterministic selection of $\arg\max_v z_v$, breaking exact ties by lowest vocabulary ID. |
| Language Model Head | LM Head | P03 | Output linear layer projecting `[1, hidden_size]` to `[vocab_size]` next-token logits. |
| Logit Margin | — | P03 | Gap $z_{(1)} - z_{(2)}$ between top-1 and top-2 logits; determines whether 16-bit rounding can flip greedy argmax. |
| Mixed-Precision Accumulation | — | P03 | Storing weights/activations in 16-bit (`BF16`/`FP16`) while accumulating GEMMs (`CUBLAS_COMPUTE_32F`), norms, and attention in `FP32`. |
| Nucleus Sampling (Top-p) | — | P03 | Keeping the smallest set of highest-probability tokens whose cumulative probability reaches `top_p`, renormalizing, and sampling. |
| Online Softmax | — | P03 | Streaming tiled softmax maintaining running row max $m$ and rescaled sum $l$ so attention runs in $O(1)$ extra VRAM. |
| Pinned Revision | — | P03 | Immutable 40-character Git commit SHA (`7ae557604adf67be50417f59c2c2f167def9a775`) identifying exact checkpoint bytes and license. |
| Prefill Phase | — | P03 | Initial parallel forward pass over all prompt tokens (`S = P`, compute-bound) filling the KV cache and emitting the first output token. |
| Safetensors | — | P03 | Code-free binary tensor container (8-byte header length + UTF-8 JSON tensor table + raw contiguous tensor bytes). |
| Tied Word Embeddings | — | P03 | Sharing one `[vocab_size, hidden_size]` weight matrix between `embed_tokens` and `lm_head` at zero extra memory cost. |
| Time Per Output Token | TPOT | P03 | Average latency per decode token generated after the first output token. |
| Time To First Token | TTFT | P03 | End-to-end latency from prompt submission through prefill and first token sample. |
| Unit in the Last Place | ULP | P03 | Spacing between adjacent floating-point values at magnitude $|x|$ ($\approx 2^{-7}|x|$ for BF16, $2^{-10}|x|$ for FP16, $2^{-23}|x|$ for FP32). |
| Byte-Pair Encoding | BPE | P03 | Subword tokenization algorithm merging frequent byte pairs into integer vocabulary IDs (`151,936` entries in Qwen2.5). |
| Chat Template (ChatML) | — | P03 | Deterministic multi-turn text wrapper (`<\|im_start\|>role\ncontent<\|im_end\|>\n`) matching instruction fine-tuning. |
| Contiguous KV Cache | — | P03 | Pre-allocated per-layer `[num_kv_heads, max_seq_len, head_dim]` buffer holding past attention Keys and Values (`12 KiB/token` in BF16 for Qwen2.5-0.5B). |
| Cosine Similarity | — | P03 | Directional vector agreement $\frac{a \cdot b}{\|a\|\|b\|}$ used to compare activations and full-vocabulary logits against HuggingFace Transformers. |
| Decode Phase | — | P03 | Memory-bandwidth-bound autoregressive loop processing one newly generated token (`S = 1`) per step against the KV cache. |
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
