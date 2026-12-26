# P03-T01: Loading Pinned Safetensors Weights, Tokenizer, and Strict Qwen2 Schema Validation
Status: verified

## What problem does this solve?

Phases P00–P02 gave FERRUM a verified tensor model and CUDA execution layer, but it could not yet load real neural network weights or convert text into token IDs. Real open-weight checkpoints introduce three critical systems hazards:
1. **Untrusted code execution**: Legacy PyTorch `.bin`/`.pt` checkpoints rely on Python `pickle`, which can run arbitrary code on deserialization, and HuggingFace `trust_remote_code=True` downloads untrusted Python modules.
2. **Silent architecture or tensor mismatch**: Model families differ in GQA ratio, RoPE base (`rope_theta`), attention projection biases (Qwen2 has `q/k/v` biases and no `o_proj` bias, unlike Llama), and tied embeddings (`tie_word_embeddings`). Guessing missing fields or ignoring unknown weight keys produces subtle numerical corruption.
3. **Floating checkpoint revisions**: Pulling from an unpinned `main` branch can silently change weights, chat templates, or tokenizer metadata.

In P03-T01, we created the zero-`unsafe` (`#![forbid(unsafe_code)]`) `ferrum-model` crate to load the pinned `Qwen/Qwen2.5-0.5B-Instruct` revision (`7ae557604adf67be50417f59c2c2f167def9a775`, **Apache-2.0** license, `988,097,824` bytes / `942.32 MiB` `model.safetensors`, SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`), validate every tensor name, exact shape, and dtype up front, and run native Rust BPE tokenization and ChatML prompt formatting with zero Python or remote code execution.

## Prerequisites and glossary

Read [P01-T01](P01-T01-tensor-metadata-and-cpu-buffers.md), [P01-T03](P01-T03-backend-trait-and-typed-dispatch.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Byte-Pair Encoding | BPE | Subword tokenization algorithm merging frequent byte pairs into vocabulary IDs (`Qwen2.5` uses byte-level BPE with `151,936` vocab slots). |
| Chat Template (ChatML) | — | Deterministic wrapper (`<\|im_start\|>role\ncontent<\|im_end\|>\n`) structuring system/user/assistant turns to match instruction fine-tuning. |
| Pinned Revision | — | Immutable 40-character Git commit SHA (`7ae557604adf67be50417f59c2c2f167def9a775`) identifying exact checkpoint bytes and license terms. |
| Safetensors | — | Code-free binary tensor container: 8-byte little-endian header length + UTF-8 JSON tensor table (`dtype`, `shape`, `data_offsets`) + raw contiguous bytes. |
| Tied Word Embeddings | — | Sharing one `[vocab_size, hidden_size]` weight matrix between `model.embed_tokens.weight` and `lm_head.weight` (`Arc<Storage>` zero-copy clone). |

## Worked example (small numbers)

For our tiny 2-layer synthetic Qwen2 test config (`tiny_test_qwen2_config` in `fixture.rs`):
- `vocab_size = 32`, `hidden_size = 16`, `intermediate_size = 24`, `num_hidden_layers = 2`, `num_attention_heads = 4`, `num_key_value_heads = 2`, `tie_word_embeddings = true`.
- Derived sizes: `head_dim = 16 / 4 = 4` (positive and even for RoPE), `q_dim = 16`, `kv_dim = 8`, `gqa_group_size = 4 / 2 = 2`.
- Exact expected tensor count = `2 + 12 * 2 = 26` tensors (`embed_tokens`, `model.norm`, and 12 per layer). Because `tie_word_embeddings == true`, `lm_head` clones `embed_tokens`'s `Arc<Storage>` (`storage_ref_count() == 2`, 0 extra bytes).

Scaling to real pinned **`Qwen/Qwen2.5-0.5B-Instruct`**:
- `vocab_size = 151,936`, `hidden_size = 896`, `intermediate_size = 4,864`, `num_hidden_layers = 24`, `num_attention_heads = 14`, `num_key_value_heads = 2`, `head_dim = 64`, `gqa_group_size = 7`, `rms_norm_eps = 1e-6`, `rope_theta = 1,000,000.0`, `tie_word_embeddings = true`.
- Exact expected tensor count = `2 + 12 * 24 = 290` tensors, all `BF16`, totaling `494,032,768` parameters (`988,065,536` weight bytes + `32,288` Safetensors header bytes = `988,097,824` bytes on disk).
- Total downloaded local directory size (`8` files including `LICENSE`, `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `model.safetensors`): `999,597,690` bytes (`953.29 MiB`).

## Architecture and data flow

```mermaid
flowchart LR
  Dir["Local Model Directory<br/>(config.json, generation_config.json,<br/>tokenizer.json, model.safetensors)"] --> Cfg["Qwen2Config::from_dir<br/>(strict field & invariant checks)"]
  Dir --> Tok["FerrumTokenizer::from_dir<br/>(tokenizers 1.0.1 + Qwen2 ChatML)"]
  Cfg --> Schema["expected_qwen2_tensors<br/>(290 exact keys + shapes)"]
  Dir --> Safe["SafeTensors::deserialize<br/>(single or sharded, zero pickle)"]
  Schema --> Validate["Strict Exact-Set Validator<br/>(no missing, no unknown, exact dims & dtype)"]
  Safe --> Validate
  Validate --> Weights["Qwen2Weights<br/>(Native Bf16/F16/F32 or F32 CPU Tensors +<br/>ModelInventory metadata)"]
```

## Implementation steps and code walkthrough

- [Cargo.toml](../../Cargo.toml): added `crates/ferrum-model` to workspace members; pinned `safetensors = "0.8.0"` and `tokenizers = { version = "1.0.1", default-features = false, features = ["bpe", "convert", "normalizers", "serialize", "unicode-scripts", "regex", "wordlevel"] }`.
- [crates/ferrum-model/src/lib.rs](../../crates/ferrum-model/src/lib.rs): enforces `#![forbid(unsafe_code)]` across the entire model-loading crate.
- [crates/ferrum-model/src/config.rs](../../crates/ferrum-model/src/config.rs):
  - `EosTokenId` (`L15`): untagged Serde enum parsing both single integer (`151645` in `config.json`) and list (`[151645, 151643]` in `generation_config.json`).
  - `GenerationDefaults` (`L34`) and `Qwen2Config` (`L54`): `from_dir` parses `config.json` + optional `generation_config.json`, merges EOS IDs, and runs `validate()` enforcing `model_type == "qwen2"`, `"Qwen2ForCausalLM"`, `hidden_act == "silu"`, `!use_sliding_window`, GQA divisibility, positive even `head_dim`, finite positive `rms_norm_eps` & `rope_theta`, and EOS bounds `< vocab_size`.
- [crates/ferrum-model/src/weights.rs](../../crates/ferrum-model/src/weights.rs):
  - `WeightLoadDType` (`L22`), `ExpectedTensorSpec` (`L31`), `ModelInventory` (`L40`), `Qwen2LayerWeights` (`L61`), `Qwen2Weights` (`L90`).
  - `expected_qwen2_tensors` (`L114`): enumerates every required Qwen2 tensor name and exact shape (including Qwen2-specific `q_proj.bias`, `k_proj.bias`, `v_proj.bias`, and conditional `lm_head.weight` when `!tie_word_embeddings`).
  - `load_qwen2_weights` (`L199`): supports single `model.safetensors` or sharded `model.safetensors.index.json` (with path-traversal rejection via `validate_shard_filename`), rejects unknown/duplicate/missing/wrong-shape/wrong-dtype tensors, and decodes little-endian bytes cleanly in safe Rust via `bytes.as_chunks::<2>()` / `bytes.as_chunks::<4>()`.
- [crates/ferrum-model/src/tokenizer.rs](../../crates/ferrum-model/src/tokenizer.rs):
  - `ChatRole` (`L19`), `ChatMessage` (`L41`), `format_qwen2_chat_prompt` (`L81`), and `FerrumTokenizer` (`L120`) wrapping `tokenizers::from_file` (with `convert` feature upgrading HF v1.0 `tokenizer.json` cleanly in memory).
- [crates/ferrum-model/src/fixture.rs](../../crates/ferrum-model/src/fixture.rs): `tiny_test_qwen2_config` (`L21`) and `write_synthetic_qwen2_checkpoint` (`L39`) generate small deterministic Qwen2 checkpoints in temp directories for fast offline CI tests without committing model weights.

#### Annotated excerpt — exact-set Safetensors validation and zero-copy tied embeddings (`crates/ferrum-model/src/weights.rs:235-260`)
```rust
for (name, view) in st.tensors() {
    let Some(&expected_shape) = expected_map.get(name.as_str()) else {
        return Err(FerrumError::InvalidInput {
            message: format!(
                "unexpected tensor {name:?} in {} (strict Qwen2 schema forbids unknown weights)",
                shard_path.display()
            ),
        });
    };
    if view.shape() != expected_shape {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "tensor {name:?} has shape {:?}, expected {expected_shape:?}",
                view.shape()
            ),
        });
    }
    let tensor_native_dtype = map_safe_dtype(view.dtype(), &name)?;
    // ...decode little-endian bytes safely using slice::as_chunks()...
}
```

## Why this design? Alternatives and trade-offs

| Decision | Chosen approach | Alternative considered | Trade-off |
| :--- | :--- | :--- | :--- |
| Safetensors I/O | `std::fs::read` + `SafeTensors::deserialize` (`#![forbid(unsafe_code)]`) | `memmap2::Mmap::map` (`unsafe`) | Keeps `ferrum-model` 100% `unsafe`-free and immune to SIGBUS UB if a mapped file is truncated externally; reading 942 MiB into 31.4 GiB RAM takes < 0.6 s. Revisit `mmap` only for multi-10 GB checkpoints. |
| Schema checking | Strict exact-set validator (reject missing AND unexpected tensors) | Ignore unknown keys | Immediately catches mismatched model families (for example, QK-norm or MoE weights) instead of silently dropping parameters. |
| Tokenizer crate | Pure-Rust `tokenizers 1.0.1` (`convert` + `regex` features) | `tokenizers 0.21` with C `onig` | Zero C regex build failures on Windows MSVC while automatically canonicalizing legacy `1.0` HuggingFace `tokenizer.json` files. |

## Safety, complexity and memory costs

- **Safety**: `#![forbid(unsafe_code)]` across all of `ferrum-model`. Zero remote code execution; shard filenames validated against directory traversal (`../`, subdirectories, non-`.safetensors` extensions). Checked arithmetic on total byte and parameter counts.
- **Complexity**: $O(P)$ linear pass over checkpoint bytes ($P = 494\text{M}$ parameters for Qwen2.5-0.5B).
- **Memory cost**: Peak host RAM during `Native` load is `~2 * 942 MiB` (`raw_bytes` + `Qwen2Weights` BF16 tensors; `raw_bytes` drops immediately at function return, leaving `942 MiB` live). For `WeightLoadDType::F32`, live CPU tensors occupy `1.88 GiB` (`494M * 4 B`). Tied `lm_head` adds **0 bytes** via `Arc<Storage>` sharing.

## Commands and actual test results

Ran on `2026-12-26`, Windows 11 (`x86_64`), `rustc 1.101.0`:

```text
# 1. Download and SHA-256 verify pinned Qwen/Qwen2.5-0.5B-Instruct (gitignored models/)
model.safetensors: 988097824 bytes
total bytes (8 files): 999597690 bytes
model.safetensors sha256: fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe
SHA256 VERIFIED OK

# 2. Unit & live model schema tests
> cargo test --locked -p ferrum-model
running 7 tests
test config::tests::rejects_unsupported_arch_activation_sliding_window_and_bad_gqa ... ok
test config::tests::validates_qwen2_0_5b_config_and_derives_exact_dimensions ... ok
test tokenizer::tests::formats_qwen2_chat_prompt_with_default_and_custom_system ... ok
test tokenizer::tests::rejects_empty_chat_messages ... ok
test weights::tests::loads_and_validates_synthetic_qwen2_checkpoint_native_and_f32 ... ok
test weights::tests::rejects_missing_tensor_extra_tensor_and_wrong_shape ... ok
test weights::tests::rejects_shard_path_traversal ... ok
test result: ok. 7 passed; 0 failed

> cargo test --locked -p ferrum-engine --test qwen2_inference real_qwen2_5
test real_qwen2_5_schema_tokenizer_and_chat_template_when_local_model_present ... ok
(validated all 290 BF16 tensors, 494,032,768 params, Apache-2.0 LICENSE present,
 special tokens <|im_start|>=151644, <|im_end|>=151645, <|endoftext|>=151643)
```

## Failures and debugging notes

1. **Rust Edition 2024 reserved keyword `gen`**: Binding `if let Some(gen) = gen_defaults` failed compilation in Edition 2024 because `gen` is reserved for generator blocks; renamed cleanly to `gen_cfg`.
2. **`tokenizers 1.0.1` breaking API change & v1.0 `tokenizer.json` upgrade**: `tokenizers 1.0.1` moved loading from `Tokenizer::from_file` to top-level `tokenizers::from_file`, changed `encode`/`decode` to take `&EncodeOptions`/`&DecodeOptions` returning an `EncodeHandle::wait()`, and requires the `convert` feature to read legacy `1.0` HuggingFace `tokenizer.json` files (like Qwen2.5). Enabling `convert` + `regex` resolved all issues with zero C dependencies.
3. **Clippy `1.101.0` `chunks_exact_to_as_chunks`**: Clippy flagged `bytes.chunks_exact(2)` / `chunks_exact(4)` with constant chunk size; replaced with modern `bytes.as_chunks::<2>().0` / `bytes.as_chunks::<4>().0` for cleaner bounds elimination.

## Interview questions and answers

### Questions
1. Why is Safetensors strictly safer than PyTorch `.bin` / `.pt` checkpoints for local inference runtimes?
2. Why does `Qwen/Qwen2.5-0.5B-Instruct` have 290 tensors instead of 291, and how does FERRUM represent `lm_head` without doubling embedding memory?
3. What Qwen2-specific attention tensors differ from standard Llama-2/3 checkpoints, and what happens if you forget them?
4. Why does `ferrum-model` reject unexpected/extra tensors in `model.safetensors` rather than ignoring them?
5. Why must a sharded `model.safetensors.index.json` loader validate shard filenames before joining them with `model_dir`?

### Answers
1. PyTorch `.bin`/`.pt` files use Python `pickle`, which executes arbitrary opcodes during load. Safetensors stores only an 8-byte header length, JSON metadata (`dtype`, `shape`, `data_offsets`), and contiguous raw bytes — pure data with zero code execution.
2. `Qwen2.5-0.5B-Instruct` sets `tie_word_embeddings: true`, so `lm_head.weight` is tied to `model.embed_tokens.weight` (`[151936, 896]`, ~272 MiB in BF16). FERRUM clones the `Tensor` handle (`Arc<Storage>` on CPU, `Arc<GpuFloatBuffer>` on GPU), sharing storage at zero extra memory cost.
3. Qwen2 includes biases on `q_proj`, `k_proj`, and `v_proj` (`q_proj.bias`, `k_proj.bias`, `v_proj.bias`) while omitting bias on `o_proj` and MLP projections. Dropping those biases corrupts attention scores at Layer 0 and destroys logit accuracy.
4. Unknown tensors usually indicate an unimplemented architectural extension (such as QK-norm, MoE routers, or vision adapters). Failing fast prevents running a half-implemented model that outputs subtle garbage.
5. `Path::join` on an untrusted shard name like `../../etc/passwd` or an absolute path would escape `model_dir` (path traversal). Enforcing a single `Component::Normal` ending in `.safetensors` blocks directory escape cleanly.

## Hands-on exercise

1. Inspect [crates/ferrum-model/src/weights.rs](../../crates/ferrum-model/src/weights.rs#L114-L195) and compute by hand how many tensors `expected_qwen2_tensors` returns for `Qwen2.5-1.5B` (`num_hidden_layers = 28`, `tie_word_embeddings = true`) vs `Qwen2.5-7B` (`num_hidden_layers = 28`, `tie_word_embeddings = false`).
2. Run `cargo test --locked -p ferrum-model` and observe how missing, extra, and wrong-shape Safetensors files are rejected.

## Sources and next step

- HuggingFace Safetensors format: https://github.com/huggingface/safetensors
- `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0, pinned rev `7ae557604adf67be50417f59c2c2f167def9a775`): https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- Next step: [P03-T02: Qwen2 Decoder-Only Forward Pass (CPU FP32 and GPU FP16/BF16)](P03-T02-qwen2-forward-pass-cpu-fp32-and-gpu-fp16-bf16.md).
