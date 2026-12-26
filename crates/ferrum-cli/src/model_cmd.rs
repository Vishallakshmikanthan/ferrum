//! Implementation of `ferrum model fetch` and offline `ferrum model inspect`.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use ferrum_core::{DType, FerrumError, Result, bytes_to_mib};
use ferrum_engine::kv_cache::checked_kv_cache_bytes;
use ferrum_model::{FerrumTokenizer, Qwen2Config, WeightLoadDType, load_qwen2_weights};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const FETCH_ALLOWLIST: &[&str] = &[
    "LICENSE",
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
];

/// Machine-readable offline model inspection report.
#[derive(Debug, Serialize)]
pub struct ModelInspectReport {
    /// Local directory inspected.
    pub model_dir: String,
    /// Model architecture family (`"qwen2"`).
    pub model_type: String,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Hidden width.
    pub hidden_size: usize,
    /// Intermediate MLP width.
    pub intermediate_size: usize,
    /// Number of decoder layers.
    pub num_hidden_layers: usize,
    /// Query heads and KV heads (`gqa_group_size = num_attention_heads / num_key_value_heads`).
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub gqa_group_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub eos_token_ids: Vec<u32>,
    pub tokenizer_vocab_size: usize,
    pub tensor_count: usize,
    pub total_parameters: u64,
    pub safetensors_files: Vec<String>,
    pub safetensors_total_bytes: u64,
    pub safetensors_total_mib: f64,
    pub native_dtype: String,
    pub kv_bytes_per_token_native: usize,
    pub kv_bytes_per_token_f32: usize,
    pub license_file_present: bool,
}

/// Summary of one downloaded file in `ferrum model fetch`.
#[derive(Debug, Serialize)]
pub struct FetchedFileRecord {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    pub verified_against_lfs: bool,
}

/// Machine-readable report emitted by `ferrum model fetch --json`.
#[derive(Debug, Serialize)]
pub struct ModelFetchReport {
    pub repo_id: String,
    pub revision: String,
    pub output_dir: String,
    pub total_bytes: u64,
    pub files: Vec<FetchedFileRecord>,
}

#[derive(Debug, Deserialize)]
struct HfTreeEntry {
    path: String,
    #[serde(default)]
    lfs: Option<HfLfsInfo>,
}

#[derive(Debug, Deserialize)]
struct HfLfsInfo {
    oid: String,
}

/// Inspects and strictly validates a local offline model directory with zero network access.
pub fn inspect_local_model(model_dir: &Path) -> Result<ModelInspectReport> {
    let config = Qwen2Config::from_dir(model_dir)?;
    let tokenizer = FerrumTokenizer::from_dir(model_dir)?;
    let weights = load_qwen2_weights(model_dir, &config, WeightLoadDType::Native)?;
    let inv = &weights.inventory;

    let kv_native = checked_kv_cache_bytes(&config, 1, inv.native_dtype)?;
    let kv_f32 = checked_kv_cache_bytes(&config, 1, DType::F32)?;

    Ok(ModelInspectReport {
        model_dir: model_dir.display().to_string(),
        model_type: config.model_type.clone(),
        vocab_size: config.vocab_size,
        hidden_size: config.hidden_size,
        intermediate_size: config.intermediate_size,
        num_hidden_layers: config.num_hidden_layers,
        num_attention_heads: config.num_attention_heads,
        num_key_value_heads: config.num_key_value_heads,
        head_dim: config.head_dim(),
        gqa_group_size: config.gqa_group_size(),
        rms_norm_eps: config.rms_norm_eps,
        rope_theta: config.rope_theta,
        tie_word_embeddings: config.tie_word_embeddings,
        eos_token_ids: config.eos_token_ids(),
        tokenizer_vocab_size: tokenizer.vocab_size(),
        tensor_count: inv.tensor_count,
        total_parameters: inv.total_parameters,
        safetensors_files: inv.safetensors_files.clone(),
        safetensors_total_bytes: inv.safetensors_total_bytes,
        safetensors_total_mib: bytes_to_mib(inv.safetensors_total_bytes),
        native_dtype: inv.native_dtype.name().to_string(),
        kv_bytes_per_token_native: kv_native,
        kv_bytes_per_token_f32: kv_f32,
        license_file_present: inv.license_file_present,
    })
}

/// Formats a human-readable summary of [`ModelInspectReport`].
pub fn format_inspect_report(r: &ModelInspectReport) -> String {
    format!(
        concat!(
            "=== FERRUM Model Inspection (Offline) ===\n",
            "  Directory     : {}\n",
            "  Architecture  : {} ({} layers, hidden={}, intermediate={}, vocab={})\n",
            "  Attention     : {} Q heads, {} KV heads (GQA group={}, head_dim={})\n",
            "  Norm / RoPE   : rms_norm_eps={:.1e}, rope_theta={}, tied_lm_head={}\n",
            "  EOS Token IDs : {:?} (tokenizer vocab={})\n",
            "  Weights       : {} tensors, {} params, native dtype={}, {:.2} MiB ({} B)\n",
            "  KV Cost / Tok : {} B (native {}) | {} B (f32)\n",
            "  LICENSE file  : {}\n",
        ),
        r.model_dir,
        r.model_type,
        r.num_hidden_layers,
        r.hidden_size,
        r.intermediate_size,
        r.vocab_size,
        r.num_attention_heads,
        r.num_key_value_heads,
        r.gqa_group_size,
        r.head_dim,
        r.rms_norm_eps,
        r.rope_theta,
        r.tie_word_embeddings,
        r.eos_token_ids,
        r.tokenizer_vocab_size,
        r.tensor_count,
        r.total_parameters,
        r.native_dtype,
        r.safetensors_total_mib,
        r.safetensors_total_bytes,
        r.kv_bytes_per_token_native,
        r.native_dtype,
        r.kv_bytes_per_token_f32,
        if r.license_file_present {
            "present"
        } else {
            "MISSING"
        }
    )
}

/// Validates that `revision` is a pinned 40-character hexadecimal Git commit SHA.
pub fn is_pinned_commit_sha(revision: &str) -> bool {
    revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Downloads a pinned HuggingFace model revision atomically with SHA-256 verification.
pub async fn fetch_pinned_model(
    repo_id: &str,
    revision: &str,
    output_dir: Option<PathBuf>,
    allow_unpinned: bool,
) -> Result<ModelFetchReport> {
    if !repo_id.contains('/') || repo_id.contains("..") {
        return Err(FerrumError::invalid_input(format!(
            "invalid HuggingFace repo_id {repo_id:?} (expected \"org/model-name\")"
        )));
    }
    if !allow_unpinned && !is_pinned_commit_sha(revision) {
        return Err(FerrumError::invalid_input(format!(
            "revision {revision:?} is not a 40-character pinned commit SHA (pass a verified commit SHA for reproducibility, or --allow-unpinned to override)"
        )));
    }

    let dest_dir = output_dir.unwrap_or_else(|| {
        let slug = repo_id
            .rsplit('/')
            .next()
            .unwrap_or("model")
            .to_ascii_lowercase();
        PathBuf::from("models").join(slug)
    });
    fs::create_dir_all(&dest_dir)
        .map_err(|err| FerrumError::io_with_path(dest_dir.display().to_string(), err))?;

    let client = reqwest::Client::builder()
        .user_agent(format!("ferrum/{}", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|err| FerrumError::Internal {
            message: format!("failed to construct HTTP client: {err}"),
        })?;

    let tree_url = format!("https://huggingface.co/api/models/{repo_id}/tree/{revision}");
    let tree_resp =
        client.get(&tree_url).send().await.map_err(|err| {
            FerrumError::invalid_input(format!("failed querying {tree_url}: {err}"))
        })?;
    if !tree_resp.status().is_success() {
        return Err(FerrumError::invalid_input(format!(
            "HuggingFace Hub returned HTTP {} for {tree_url}",
            tree_resp.status()
        )));
    }
    let entries: Vec<HfTreeEntry> = tree_resp
        .json()
        .await
        .map_err(|err| FerrumError::invalid_input(format!("invalid HF tree JSON: {err}")))?;

    let selected: Vec<&HfTreeEntry> = entries
        .iter()
        .filter(|e| {
            !e.path.contains('/')
                && (FETCH_ALLOWLIST.contains(&e.path.as_str()) || e.path.ends_with(".safetensors"))
        })
        .collect();

    if selected.is_empty() {
        return Err(FerrumError::invalid_input(format!(
            "no recognized Safetensors or tokenizer files found in {repo_id}@{revision}"
        )));
    }

    let mut fetched = Vec::with_capacity(selected.len());
    let mut total_bytes = 0u64;

    for entry in selected {
        let target_path = dest_dir.join(&entry.path);
        let expected_sha = entry.lfs.as_ref().map(|l| l.oid.as_str());

        // Skip re-download if file already exists and matches verified LFS SHA-256.
        if target_path.is_file()
            && let Some(exp_sha) = expected_sha
        {
            let existing_sha = hash_file_sha256(&target_path)?;
            if existing_sha == exp_sha {
                let sz = fs::metadata(&target_path)
                    .map_err(|err| {
                        FerrumError::io_with_path(target_path.display().to_string(), err)
                    })?
                    .len();
                total_bytes += sz;
                fetched.push(FetchedFileRecord {
                    path: entry.path.clone(),
                    bytes: sz,
                    sha256: existing_sha,
                    verified_against_lfs: true,
                });
                continue;
            }
        }

        let file_url = format!(
            "https://huggingface.co/{repo_id}/resolve/{revision}/{}",
            entry.path
        );
        let resp = client.get(&file_url).send().await.map_err(|err| {
            FerrumError::invalid_input(format!("download failed for {file_url}: {err}"))
        })?;
        if !resp.status().is_success() {
            return Err(FerrumError::invalid_input(format!(
                "HTTP {} downloading {file_url}",
                resp.status()
            )));
        }

        let part_path = dest_dir.join(format!("{}.part", entry.path));
        let mut file = File::create(&part_path)
            .map_err(|err| FerrumError::io_with_path(part_path.display().to_string(), err))?;
        let mut hasher = Sha256::new();
        let mut written = 0u64;

        let mut stream = resp.bytes_stream();
        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res.map_err(|err| {
                FerrumError::invalid_input(format!("stream read error for {}: {err}", entry.path))
            })?;
            hasher.update(&chunk);
            file.write_all(&chunk)
                .map_err(|err| FerrumError::io_with_path(part_path.display().to_string(), err))?;
            written += chunk.len() as u64;
        }
        file.flush()
            .map_err(|err| FerrumError::io_with_path(part_path.display().to_string(), err))?;
        drop(file);

        let actual_sha = bytes_to_lower_hex(&hasher.finalize());
        if let Some(exp_sha) = expected_sha
            && actual_sha != exp_sha
        {
            let _ = fs::remove_file(&part_path);
            return Err(FerrumError::InvalidInput {
                message: format!(
                    "SHA-256 checksum mismatch for {}: expected {exp_sha}, got {actual_sha}",
                    entry.path
                ),
            });
        }

        if target_path.exists() {
            let _ = fs::remove_file(&target_path);
        }
        fs::rename(&part_path, &target_path)
            .map_err(|err| FerrumError::io_with_path(target_path.display().to_string(), err))?;

        total_bytes += written;
        fetched.push(FetchedFileRecord {
            path: entry.path.clone(),
            bytes: written,
            sha256: actual_sha,
            verified_against_lfs: expected_sha.is_some(),
        });
    }

    // Verify downloaded config parses cleanly as a supported Qwen2 model.
    let _ = Qwen2Config::from_dir(&dest_dir)?;

    Ok(ModelFetchReport {
        repo_id: repo_id.to_string(),
        revision: revision.to_string(),
        output_dir: dest_dir.display().to_string(),
        total_bytes,
        files: fetched,
    })
}

fn hash_file_sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path)
        .map_err(|err| FerrumError::io_with_path(path.display().to_string(), err))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|err| FerrumError::io_with_path(path.display().to_string(), err))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(bytes_to_lower_hex(&hasher.finalize()))
}

fn bytes_to_lower_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_pinned_40_hex_commit_sha() {
        assert!(is_pinned_commit_sha(
            "7ae557604adf67be50417f59c2c2f167def9a775"
        ));
        assert!(!is_pinned_commit_sha("main"));
        assert!(!is_pinned_commit_sha("7ae5576"));
        assert!(!is_pinned_commit_sha(
            "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"
        ));
    }
}
