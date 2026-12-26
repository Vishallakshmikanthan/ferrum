#![forbid(unsafe_code)]
//! Phase P05 Paged KV Cache & Prefix Reuse Benchmark Suite.
//!
//! Measures four reproducible dimensions on local hardware (`IMPLEMENTATION.md` Sections 5 & 7):
//! 1. Exact KV VRAM utilization & capacity comparison (contiguous vs paged vs prefix-shared).
//! 2. Paged vs contiguous decode GQA attention kernel latency (`GpuTimer`, 10 warmup + 30 iters).
//! 3. Real `Qwen/Qwen2.5-0.5B-Instruct` (`BF16`) cold vs warm prefix-cached TTFT, exact greedy
//!    token parity vs contiguous baseline, and strict cross-tenant isolation.
//! 4. Pinned host RAM (`PinnedHostBuffer`) D2H/H2D transfer cost vs GPU prefill recompute cost
//!    for `1..=32` KV blocks to make a measured decision on optional CPU KV offload.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use ferrum_core::DType;
use ferrum_kv::{FragmentationComparison, KvCacheGeometry, KvMemoryBudget};
use serde::Serialize;

#[cfg(feature = "cuda")]
use std::sync::Arc;
#[cfg(feature = "cuda")]
use std::time::Instant;

#[cfg(feature = "cuda")]
use ferrum_cuda::{
    CudaContext, CudaKernels, DeviceBuffer, GpuFloatBuffer, GpuTimer, PinnedHostBuffer,
};
#[cfg(feature = "cuda")]
use ferrum_engine::{
    CudaQwen2Engine, SamplingParams, StreamControl, generate_tokens,
    generate_tokens_paged_streaming,
};
#[cfg(feature = "cuda")]
use ferrum_kv::{PagedKvManager, PrefixNamespace};
#[cfg(feature = "cuda")]
use ferrum_model::{
    ChatMessage, FerrumTokenizer, Qwen2Config, WeightLoadDType, load_qwen2_weights,
};

#[derive(Debug, Serialize)]
struct CapacityProfile {
    budget_mib: usize,
    max_blocks_in_budget: usize,
    total_token_capacity: usize,
    contiguous_max_seq_len: usize,
    contiguous_max_concurrent_seqs: usize,
    paged_mean_tokens_per_seq: usize,
    paged_max_concurrent_seqs: usize,
    paged_capacity_gain_x: f64,
    prefix_shared_tokens: usize,
    prefix_unique_tokens_per_seq: usize,
    prefix_max_concurrent_seqs: usize,
    prefix_capacity_gain_x: f64,
}

#[derive(Debug, Serialize)]
struct MemoryProfileReport {
    name: String,
    comparison: FragmentationComparison,
}

#[derive(Debug, Serialize)]
struct AttentionKernelPoint {
    context_len: usize,
    block_size: usize,
    num_logical_blocks: usize,
    warmup_iters: usize,
    measured_iters: usize,
    contiguous_device_ms_mean: f64,
    contiguous_device_ms_p50: f64,
    contiguous_device_ms_p95: f64,
    paged_device_ms_mean: f64,
    paged_device_ms_p50: f64,
    paged_device_ms_p95: f64,
    paged_vs_contiguous_ratio: f64,
    max_abs_diff: f32,
    kv_bytes_read: usize,
    contiguous_effective_gb_s: f64,
    paged_effective_gb_s: f64,
}

#[derive(Debug, Serialize)]
struct EndToEndPrefixReport {
    model_dir: String,
    dtype: String,
    block_size: usize,
    pool_blocks: usize,
    pool_vram_bytes: usize,
    prompt_tokens: usize,
    shared_prefix_tokens_reused: usize,
    prefix_blocks_reused: usize,
    prefix_reuse_fraction: f64,
    generated_tokens_count: usize,
    measured_runs_per_mode: usize,
    greedy_parity_cold_vs_contiguous: bool,
    greedy_parity_warm_vs_contiguous: bool,
    greedy_parity_other_tenant_vs_contiguous: bool,
    other_tenant_prefix_hits: usize,
    zero_block_leaks_verified: bool,
    cold_prefill_ms_mean: f64,
    cold_prefill_ms_p50: f64,
    warm_prefill_ms_mean: f64,
    warm_prefill_ms_p50: f64,
    prefill_speedup_x: f64,
    cold_ttft_ms_mean: f64,
    cold_ttft_ms_p50: f64,
    warm_ttft_ms_mean: f64,
    warm_ttft_ms_p50: f64,
    ttft_speedup_x: f64,
    cold_tpot_ms_mean: f64,
    warm_tpot_ms_mean: f64,
}

#[derive(Debug, Serialize)]
struct OffloadVsRecomputePoint {
    num_blocks: usize,
    num_tokens: usize,
    kv_bytes: usize,
    dma_iters: usize,
    d2h_device_ms_mean: f64,
    d2h_device_ms_p50: f64,
    d2h_bandwidth_gb_s: f64,
    h2d_device_ms_mean: f64,
    h2d_device_ms_p50: f64,
    h2d_bandwidth_gb_s: f64,
    recompute_prefill_iters: usize,
    gpu_prefill_recompute_ms_mean: f64,
    gpu_prefill_recompute_ms_p50: f64,
    h2d_vs_recompute_speedup_x: f64,
    roundtrip_vs_recompute_speedup_x: f64,
}

#[derive(Debug, Serialize)]
struct P05BenchReport {
    phase: String,
    backend_status: String,
    device_name: Option<String>,
    qwen_geometry_bytes_per_token_bf16: usize,
    qwen_geometry_bytes_per_block_bf16: usize,
    spec_example_bytes_per_token_bf16: usize,
    memory_profiles: Vec<MemoryProfileReport>,
    capacity_512mib: CapacityProfile,
    attention_kernel_sweep: Vec<AttentionKernelPoint>,
    e2e_prefix_reuse: Option<EndToEndPrefixReport>,
    offload_vs_recompute: Vec<OffloadVsRecomputePoint>,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("p05_bench error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let get_arg = |flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let model_dir = PathBuf::from(
        get_arg("--model").unwrap_or_else(|| "models/qwen2.5-0.5b-instruct".to_string()),
    );
    let output_path = get_arg("--output").map(PathBuf::from);
    let warmup_iters: usize = get_arg("--warmup")
        .as_deref()
        .unwrap_or("10")
        .parse()
        .map_err(|e| format!("invalid --warmup: {e}"))?;
    let measured_iters: usize = get_arg("--iters")
        .as_deref()
        .unwrap_or("30")
        .parse()
        .map_err(|e| format!("invalid --iters: {e}"))?;

    // Section 1: Exact checked KV memory math and fragmentation modeling (CPU & CUDA).
    let spec_geom = KvCacheGeometry::new(24, 4, 64, DType::Bf16, 16).map_err(|e| e.to_string())?;
    let qwen_geom = KvCacheGeometry::new(24, 2, 64, DType::Bf16, 16).map_err(|e| e.to_string())?;

    let p1_lengths = vec![40usize, 85, 130, 310];
    let p2_lengths: Vec<usize> = (0..16).map(|i| 144 + (i * 19) % 280).collect();
    let p3_lengths: Vec<usize> = (0..64).map(|i| 272 + (i * 23) % 240).collect();

    let memory_profiles = vec![
        MemoryProfileReport {
            name: "4_seqs_max2048_prefix32".to_string(),
            comparison: FragmentationComparison::evaluate(&qwen_geom, 2048, &p1_lengths, 32)
                .map_err(|e| e.to_string())?,
        },
        MemoryProfileReport {
            name: "16_seqs_max2048_prefix128".to_string(),
            comparison: FragmentationComparison::evaluate(&qwen_geom, 2048, &p2_lengths, 128)
                .map_err(|e| e.to_string())?,
        },
        MemoryProfileReport {
            name: "64_seqs_max2048_prefix256".to_string(),
            comparison: FragmentationComparison::evaluate(&qwen_geom, 2048, &p3_lengths, 256)
                .map_err(|e| e.to_string())?,
        },
    ];

    let budget_bytes = 512 * 1024 * 1024;
    let budget =
        KvMemoryBudget::from_budget_bytes(&qwen_geom, budget_bytes).map_err(|e| e.to_string())?;
    let contig_per_seq_bytes = qwen_geom
        .bytes_for_tokens(2048)
        .map_err(|e| e.to_string())?;
    let contig_max_seqs = budget_bytes / contig_per_seq_bytes;
    let paged_blocks_per_seq = qwen_geom.blocks_needed_for_tokens(256); // 16 blocks = 3 MiB/seq
    let paged_max_seqs = budget.max_blocks / paged_blocks_per_seq;
    let shared_blocks = 128 / 16; // 8 shared blocks once across tenant
    let unique_blocks_per_seq = 128 / 16; // 8 unique blocks per seq
    let prefix_max_seqs = (budget.max_blocks - shared_blocks) / unique_blocks_per_seq;

    let capacity_512mib = CapacityProfile {
        budget_mib: 512,
        max_blocks_in_budget: budget.max_blocks,
        total_token_capacity: budget.total_token_capacity,
        contiguous_max_seq_len: 2048,
        contiguous_max_concurrent_seqs: contig_max_seqs,
        paged_mean_tokens_per_seq: 256,
        paged_max_concurrent_seqs: paged_max_seqs,
        paged_capacity_gain_x: (paged_max_seqs as f64) / (contig_max_seqs as f64),
        prefix_shared_tokens: 128,
        prefix_unique_tokens_per_seq: 128,
        prefix_max_concurrent_seqs: prefix_max_seqs,
        prefix_capacity_gain_x: (prefix_max_seqs as f64) / (contig_max_seqs as f64),
    };

    #[cfg(not(feature = "cuda"))]
    let gpu = {
        let _ = (&model_dir, warmup_iters, measured_iters);
        GpuBenchResults {
            backend_status: "BLOCKED: compiled without --features cuda; GPU benchmarks skipped"
                .to_string(),
            device_name: None,
            attention_kernel_sweep: Vec::new(),
            e2e_prefix_reuse: None,
            offload_vs_recompute: Vec::new(),
        }
    };

    #[cfg(feature = "cuda")]
    let gpu = run_gpu_benchmarks(&model_dir, warmup_iters, measured_iters)?;

    let report = P05BenchReport {
        phase: "P05".to_string(),
        backend_status: gpu.backend_status,
        device_name: gpu.device_name,
        qwen_geometry_bytes_per_token_bf16: qwen_geom
            .bytes_per_token()
            .map_err(|e| e.to_string())?,
        qwen_geometry_bytes_per_block_bf16: qwen_geom
            .bytes_per_block()
            .map_err(|e| e.to_string())?,
        spec_example_bytes_per_token_bf16: spec_geom
            .bytes_per_token()
            .map_err(|e| e.to_string())?,
        memory_profiles,
        capacity_512mib,
        attention_kernel_sweep: gpu.attention_kernel_sweep,
        e2e_prefix_reuse: gpu.e2e_prefix_reuse,
        offload_vs_recompute: gpu.offload_vs_recompute,
    };

    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    if let Some(ref path) = output_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create output dir: {e}"))?;
        }
        fs::write(path, &json).map_err(|e| format!("write {}: {e}", path.display()))?;
    }
    println!("{json}");
    Ok(())
}

struct GpuBenchResults {
    backend_status: String,
    device_name: Option<String>,
    attention_kernel_sweep: Vec<AttentionKernelPoint>,
    e2e_prefix_reuse: Option<EndToEndPrefixReport>,
    offload_vs_recompute: Vec<OffloadVsRecomputePoint>,
}

#[cfg(feature = "cuda")]
fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[cfg(feature = "cuda")]
fn stats_ms(samples: &[f64]) -> (f64, f64, f64) {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mean = samples.iter().sum::<f64>() / (samples.len().max(1) as f64);
    (
        mean,
        percentile_sorted(&sorted, 0.50),
        percentile_sorted(&sorted, 0.95),
    )
}

#[cfg(feature = "cuda")]
fn run_gpu_benchmarks(
    model_dir: &std::path::Path,
    warmup_iters: usize,
    measured_iters: usize,
) -> Result<GpuBenchResults, String> {
    let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
    let device_name = ctx.device_name().to_string();
    let stream = ctx.create_stream().map_err(|e| e.to_string())?;
    let kernels = CudaKernels::load(Arc::clone(&ctx)).map_err(|e| e.to_string())?;
    let timer = GpuTimer::new(&ctx).map_err(|e| e.to_string())?;

    // Section 2: Paged vs Contiguous Decode GQA Attention microbenchmark (Qwen2.5-0.5B BF16).
    let h_q = 14usize;
    let h_kv = 2usize;
    let head_dim = 64usize;
    let block_size = 16usize;
    let dtype = DType::Bf16;

    let mut seed: u64 = 0x5055_BE4C_0001;
    let mut next_u64 = || -> u64 {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    let mut attention_points = Vec::new();
    for &ctx_len in &[64usize, 256, 512, 1024, 2048] {
        let start_pos = ctx_len - 1;
        let num_logical_blocks = ctx_len.div_ceil(block_size);
        let num_pool_blocks = num_logical_blocks + 32;

        let mut perm: Vec<u32> = (0..num_pool_blocks as u32).collect();
        for i in (1..perm.len()).rev() {
            let j = (next_u64() as usize) % (i + 1);
            perm.swap(i, j);
        }
        let bt_host: Vec<u32> = perm[..num_logical_blocks].to_vec();

        let q_host: Vec<f32> = (0..h_q * head_dim)
            .map(|i| ((i as f32) * 0.031).sin() * 0.4)
            .collect();
        let k_host: Vec<f32> = (0..h_kv * ctx_len * head_dim)
            .map(|i| ((i as f32) * 0.017).cos() * 0.4)
            .collect();
        let v_host: Vec<f32> = (0..h_kv * ctx_len * head_dim)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();

        let d_q = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &q_host, &stream)
            .map_err(|e| e.to_string())?;
        let d_k_all = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &k_host, &stream)
            .map_err(|e| e.to_string())?;
        let d_v_all = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &v_host, &stream)
            .map_err(|e| e.to_string())?;

        // Contiguous KV slab
        let mut d_k_contig = GpuFloatBuffer::alloc_zeros(
            Arc::clone(&ctx),
            dtype,
            h_kv * ctx_len * head_dim,
            &stream,
        )
        .map_err(|e| e.to_string())?;
        let mut d_v_contig = GpuFloatBuffer::alloc_zeros(
            Arc::clone(&ctx),
            dtype,
            h_kv * ctx_len * head_dim,
            &stream,
        )
        .map_err(|e| e.to_string())?;
        kernels
            .kv_cache_append(
                &d_k_all,
                &d_v_all,
                &mut d_k_contig,
                &mut d_v_contig,
                h_kv,
                ctx_len,
                head_dim,
                ctx_len,
                0,
                &stream,
            )
            .map_err(|e| e.to_string())?;

        // Paged KV pool
        let pool_elems = num_pool_blocks * h_kv * block_size * head_dim;
        let mut d_k_pool =
            GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, pool_elems, &stream)
                .map_err(|e| e.to_string())?;
        let mut d_v_pool =
            GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, pool_elems, &stream)
                .map_err(|e| e.to_string())?;
        let d_bt = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &bt_host, &stream)
            .map_err(|e| e.to_string())?;
        kernels
            .paged_kv_write(
                &d_k_all,
                &d_v_all,
                &mut d_k_pool,
                &mut d_v_pool,
                &d_bt,
                h_kv,
                ctx_len,
                head_dim,
                block_size,
                num_pool_blocks,
                0,
                &stream,
            )
            .map_err(|e| e.to_string())?;

        let mut d_out_contig =
            GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, h_q * head_dim, &stream)
                .map_err(|e| e.to_string())?;
        let mut d_out_paged =
            GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, h_q * head_dim, &stream)
                .map_err(|e| e.to_string())?;

        // Warmup + measure contiguous attention
        for _ in 0..warmup_iters {
            kernels
                .causal_gqa_attention(
                    &d_q,
                    &d_k_contig,
                    &d_v_contig,
                    &mut d_out_contig,
                    h_q,
                    h_kv,
                    1,
                    head_dim,
                    ctx_len,
                    start_pos,
                    &stream,
                )
                .map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())?;

        let mut contig_ms = Vec::with_capacity(measured_iters);
        for _ in 0..measured_iters {
            let rep = timer
                .measure(&stream, |s| {
                    kernels.causal_gqa_attention(
                        &d_q,
                        &d_k_contig,
                        &d_v_contig,
                        &mut d_out_contig,
                        h_q,
                        h_kv,
                        1,
                        head_dim,
                        ctx_len,
                        start_pos,
                        s,
                    )
                })
                .map_err(|e| e.to_string())?;
            contig_ms.push(f64::from(rep.device_elapsed_ms));
        }

        // Warmup + measure paged attention
        for _ in 0..warmup_iters {
            kernels
                .paged_gqa_attention(
                    &d_q,
                    &d_k_pool,
                    &d_v_pool,
                    &d_bt,
                    &mut d_out_paged,
                    h_q,
                    h_kv,
                    1,
                    head_dim,
                    block_size,
                    num_pool_blocks,
                    start_pos,
                    &stream,
                )
                .map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())?;

        let mut paged_ms = Vec::with_capacity(measured_iters);
        for _ in 0..measured_iters {
            let rep = timer
                .measure(&stream, |s| {
                    kernels.paged_gqa_attention(
                        &d_q,
                        &d_k_pool,
                        &d_v_pool,
                        &d_bt,
                        &mut d_out_paged,
                        h_q,
                        h_kv,
                        1,
                        head_dim,
                        block_size,
                        num_pool_blocks,
                        start_pos,
                        s,
                    )
                })
                .map_err(|e| e.to_string())?;
            paged_ms.push(f64::from(rep.device_elapsed_ms));
        }

        let got_c = d_out_contig
            .copy_to_host_f32(&stream)
            .map_err(|e| e.to_string())?;
        let got_p = d_out_paged
            .copy_to_host_f32(&stream)
            .map_err(|e| e.to_string())?;
        let max_abs_diff = got_c
            .iter()
            .zip(got_p.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);

        let (c_mean, c_p50, c_p95) = stats_ms(&contig_ms);
        let (p_mean, p_p50, p_p95) = stats_ms(&paged_ms);
        // Single-layer K + V bytes read across H_kv heads for `ctx_len` positions (plus Q + Out)
        let kv_bytes_read = 2 * h_kv * ctx_len * head_dim * dtype.size_bytes();
        let c_gb_s = (kv_bytes_read as f64) / (c_mean * 1e6);
        let p_gb_s = (kv_bytes_read as f64) / (p_mean * 1e6);

        attention_points.push(AttentionKernelPoint {
            context_len: ctx_len,
            block_size,
            num_logical_blocks,
            warmup_iters,
            measured_iters,
            contiguous_device_ms_mean: c_mean,
            contiguous_device_ms_p50: c_p50,
            contiguous_device_ms_p95: c_p95,
            paged_device_ms_mean: p_mean,
            paged_device_ms_p50: p_p50,
            paged_device_ms_p95: p_p95,
            paged_vs_contiguous_ratio: p_mean / c_mean,
            max_abs_diff,
            kv_bytes_read,
            contiguous_effective_gb_s: c_gb_s,
            paged_effective_gb_s: p_gb_s,
        });
    }

    // Load pinned Qwen2.5-0.5B-Instruct if present locally for Sections 3 & 4!
    let mut e2e_report = None;
    let mut offload_points = Vec::new();

    if model_dir.join("model.safetensors").exists() {
        let config = Qwen2Config::from_dir(model_dir).map_err(|e| e.to_string())?;
        let tokenizer = FerrumTokenizer::from_dir(model_dir).map_err(|e| e.to_string())?;
        let weights = load_qwen2_weights(model_dir, &config, WeightLoadDType::Native)
            .map_err(|e| e.to_string())?;
        let engine =
            CudaQwen2Engine::from_weights(&weights, 0, DType::Bf16).map_err(|e| e.to_string())?;

        // Section 3: Real Qwen2.5-0.5B-Instruct (BF16) Cold vs Warm Prefix Cache TTFT & Parity.
        let system_prompt = concat!(
            "You are FERRUM, a concise GPU systems engineering assistant specializing in Rust, ",
            "CUDA kernels, memory hierarchies, virtual memory paging, warp scheduling, shared memory ",
            "bank conflicts, coalesced global memory transactions, Tensor Core matrix multiplication, ",
            "Grouped Query Attention, online softmax tiling, KV cache fragmentation, copy-on-write ",
            "block tables, reference counting, asynchronous CUDA event fences, prefix caching, ",
            "continuous batching, chunked prefill, and quantitative systems benchmarking. ",
            "Always follow these output rules strictly: answer in plain technical English, ",
            "keep sentences short and direct, define acronyms on first use, avoid speculation, ",
            "cite concrete byte sizes when discussing GPU memory, distinguish internal from external ",
            "fragmentation clearly, explain asynchronous GPU lifetime invariants accurately, ",
            "and never fabricate benchmark results or unsupported hardware capabilities."
        );
        let q1_msgs = vec![
            ChatMessage::system(system_prompt),
            ChatMessage::user("What is internal fragmentation in a contiguous KV cache?"),
        ];
        let q2_msgs = vec![
            ChatMessage::system(system_prompt),
            ChatMessage::user("Why does a paged KV cache use reference counts and copy-on-write?"),
        ];
        let p1_tokens = tokenizer
            .encode_chat(&q1_msgs, true)
            .map_err(|e| e.to_string())?;
        let p2_tokens = tokenizer
            .encode_chat(&q2_msgs, true)
            .map_err(|e| e.to_string())?;

        let params = SamplingParams::greedy(32, config.eos_token_ids());

        // Contiguous reference baselines (exact token IDs)
        let contig_q1 =
            generate_tokens(&engine, &p1_tokens, &params, 512).map_err(|e| e.to_string())?;
        let contig_q2 =
            generate_tokens(&engine, &p2_tokens, &params, 512).map_err(|e| e.to_string())?;

        let pool_blocks = 256usize;
        let mut pool = engine
            .create_paged_kv_pool(pool_blocks, block_size)
            .map_err(|e| e.to_string())?;
        let mut mgr = PagedKvManager::new(pool_blocks, block_size).map_err(|e| e.to_string())?;

        let ns_alice = PrefixNamespace::new(
            "7ae557604adf67be50417f59c2c2f167def9a775",
            "base",
            DType::Bf16,
            "qwen2.5-0.5b-bench",
            "tenant-alice",
        )
        .map_err(|e| e.to_string())?;
        let ns_bob = ns_alice
            .with_tenant("tenant-bob")
            .map_err(|e| e.to_string())?;

        // Populate Alice's shared system prefix with Q1 (also acts as warmup for paged pool).
        let alice_q1 = generate_tokens_paged_streaming(
            &engine,
            &mut mgr,
            &mut pool,
            &ns_alice,
            &p1_tokens,
            &params,
            |_| StreamControl::Continue,
        )
        .map_err(|e| e.to_string())?;
        let parity_cold = alice_q1.generation.generated_tokens == contig_q1.generated_tokens;

        // Warmup 2 runs of Q2
        for _ in 0..2 {
            let _ = generate_tokens_paged_streaming(
                &engine,
                &mut mgr,
                &mut pool,
                &ns_alice,
                &p2_tokens,
                &params,
                |_| StreamControl::Continue,
            )
            .map_err(|e| e.to_string())?;
        }

        // Measure 10 warm prefix-cached runs of Q2 (Alice, reusing system prompt prefix blocks)
        // vs 10 cold runs of Q2 (fresh isolated tenants, 0 prefix reuse).
        let e2e_runs = 10usize;
        let mut warm_prefill = Vec::with_capacity(e2e_runs);
        let mut warm_ttft = Vec::with_capacity(e2e_runs);
        let mut warm_tpot = Vec::with_capacity(e2e_runs);
        let mut parity_warm = true;
        let mut matched_blocks_obs = 0usize;
        let mut matched_tokens_obs = 0usize;

        for _ in 0..e2e_runs {
            // Re-seed Alice with Q1's prefix if needed; Q2 shares Q1's system prefix (plus Q2's own
            // full blocks after the first run — to isolate ONLY system-prompt sharing accurately,
            // create fresh tenant per iteration pair: seed Q1 then time Q2!).
            let pair_ns = ns_alice
                .with_tenant(format!("alice-warm-pair-{}", warm_prefill.len()))
                .map_err(|e| e.to_string())?;
            let _ = generate_tokens_paged_streaming(
                &engine,
                &mut mgr,
                &mut pool,
                &pair_ns,
                &p1_tokens,
                &params,
                |_| StreamControl::Continue,
            )
            .map_err(|e| e.to_string())?;

            let res = generate_tokens_paged_streaming(
                &engine,
                &mut mgr,
                &mut pool,
                &pair_ns,
                &p2_tokens,
                &params,
                |_| StreamControl::Continue,
            )
            .map_err(|e| e.to_string())?;
            if res.generation.generated_tokens != contig_q2.generated_tokens {
                parity_warm = false;
            }
            matched_blocks_obs = res.prefix_matched_blocks;
            matched_tokens_obs = res.prefix_matched_tokens;
            warm_prefill.push(res.generation.timings.prefill_ms);
            warm_ttft.push(res.generation.timings.ttft_ms);
            warm_tpot.push(res.generation.timings.tpot_ms);
        }

        let mut cold_prefill = Vec::with_capacity(e2e_runs);
        let mut cold_ttft = Vec::with_capacity(e2e_runs);
        let mut cold_tpot = Vec::with_capacity(e2e_runs);
        for i in 0..e2e_runs {
            let cold_ns = ns_alice
                .with_tenant(format!("cold-tenant-{i}"))
                .map_err(|e| e.to_string())?;
            let res = generate_tokens_paged_streaming(
                &engine,
                &mut mgr,
                &mut pool,
                &cold_ns,
                &p2_tokens,
                &params,
                |_| StreamControl::Continue,
            )
            .map_err(|e| e.to_string())?;
            if res.generation.generated_tokens != contig_q2.generated_tokens {
                parity_warm = false;
            }
            cold_prefill.push(res.generation.timings.prefill_ms);
            cold_ttft.push(res.generation.timings.ttft_ms);
            cold_tpot.push(res.generation.timings.tpot_ms);
        }

        // Cross-tenant isolation verification: Bob sends exact Q2 prompt -> MUST get 0 hits!
        let bob_res = generate_tokens_paged_streaming(
            &engine,
            &mut mgr,
            &mut pool,
            &ns_bob,
            &p2_tokens,
            &params,
            |_| StreamControl::Continue,
        )
        .map_err(|e| e.to_string())?;
        let parity_bob = bob_res.generation.generated_tokens == contig_q2.generated_tokens;

        let _ = mgr.wait_and_reclaim_all().map_err(|e| e.to_string())?;
        let inv_ok = mgr.assert_invariants().is_ok() && mgr.allocator_stats().allocated_blocks == 0;

        let (cp_mean, cp_p50, _) = stats_ms(&cold_prefill);
        let (wp_mean, wp_p50, _) = stats_ms(&warm_prefill);
        let (ct_mean, ct_p50, _) = stats_ms(&cold_ttft);
        let (wt_mean, wt_p50, _) = stats_ms(&warm_ttft);
        let (ctpot_mean, _, _) = stats_ms(&cold_tpot);
        let (wtpot_mean, _, _) = stats_ms(&warm_tpot);

        e2e_report = Some(EndToEndPrefixReport {
            model_dir: model_dir.display().to_string(),
            dtype: "bf16".to_string(),
            block_size,
            pool_blocks,
            pool_vram_bytes: pool.memory_bytes(),
            prompt_tokens: p2_tokens.len(),
            shared_prefix_tokens_reused: matched_tokens_obs,
            prefix_blocks_reused: matched_blocks_obs,
            prefix_reuse_fraction: (matched_tokens_obs as f64) / (p2_tokens.len() as f64),
            generated_tokens_count: contig_q2.generated_tokens.len(),
            measured_runs_per_mode: e2e_runs,
            greedy_parity_cold_vs_contiguous: parity_cold,
            greedy_parity_warm_vs_contiguous: parity_warm,
            greedy_parity_other_tenant_vs_contiguous: parity_bob,
            other_tenant_prefix_hits: bob_res.prefix_matched_blocks,
            zero_block_leaks_verified: inv_ok,
            cold_prefill_ms_mean: cp_mean,
            cold_prefill_ms_p50: cp_p50,
            warm_prefill_ms_mean: wp_mean,
            warm_prefill_ms_p50: wp_p50,
            prefill_speedup_x: cp_mean / wp_mean,
            cold_ttft_ms_mean: ct_mean,
            cold_ttft_ms_p50: ct_p50,
            warm_ttft_ms_mean: wt_mean,
            warm_ttft_ms_p50: wt_p50,
            ttft_speedup_x: ct_mean / wt_mean,
            cold_tpot_ms_mean: ctpot_mean,
            warm_tpot_ms_mean: wtpot_mean,
        });

        // Section 4: Measured Pinned Host CPU Offload (D2H & H2D DMA) vs GPU Prefill Recompute!
        let qwen_geom =
            KvCacheGeometry::new(24, 2, 64, DType::Bf16, block_size).map_err(|e| e.to_string())?;
        let recompute_iters = 10usize;

        for &num_blocks in &[1usize, 4, 8, 16, 32] {
            let num_tokens = num_blocks * block_size;
            let kv_bytes = qwen_geom
                .bytes_for_blocks(num_blocks)
                .map_err(|e| e.to_string())?;
            let u16_elems = kv_bytes / 2;

            let mut d_buf = DeviceBuffer::<u16>::alloc_zeros(Arc::clone(&ctx), u16_elems, &stream)
                .map_err(|e| e.to_string())?;
            let mut h_pinned = PinnedHostBuffer::<u16>::alloc_zeros(Arc::clone(&ctx), u16_elems)
                .map_err(|e| e.to_string())?;

            // Warmup + measure D2H (VRAM -> Pinned Host RAM offload)
            for _ in 0..warmup_iters {
                d_buf
                    .copy_to_pinned_async(&mut h_pinned, &stream)
                    .map_err(|e| e.to_string())?;
                h_pinned.wait_in_flight().map_err(|e| e.to_string())?;
            }
            let mut d2h_samples = Vec::with_capacity(measured_iters);
            for _ in 0..measured_iters {
                let rep = timer
                    .measure(&stream, |s| d_buf.copy_to_pinned_async(&mut h_pinned, s))
                    .map_err(|e| e.to_string())?;
                h_pinned.wait_in_flight().map_err(|e| e.to_string())?;
                d2h_samples.push(f64::from(rep.device_elapsed_ms));
            }

            // Warmup + measure H2D (Pinned Host RAM -> VRAM reload)
            for _ in 0..warmup_iters {
                d_buf
                    .copy_from_pinned_async(&mut h_pinned, &stream)
                    .map_err(|e| e.to_string())?;
                h_pinned.wait_in_flight().map_err(|e| e.to_string())?;
            }
            let mut h2d_samples = Vec::with_capacity(measured_iters);
            for _ in 0..measured_iters {
                let rep = timer
                    .measure(&stream, |s| d_buf.copy_from_pinned_async(&mut h_pinned, s))
                    .map_err(|e| e.to_string())?;
                h_pinned.wait_in_flight().map_err(|e| e.to_string())?;
                h2d_samples.push(f64::from(rep.device_elapsed_ms));
            }

            // Measure real GPU prefill recompute time for exact `num_tokens` tokens on Qwen2.5-0.5B!
            let synth_prompt: Vec<u32> = (0..num_tokens)
                .map(|i| p2_tokens[i % p2_tokens.len()])
                .collect();
            let mut tmp_cache = engine
                .create_kv_cache(num_tokens + 8)
                .map_err(|e| e.to_string())?;
            for _ in 0..3 {
                tmp_cache.reset();
                let _ = engine
                    .forward_prefill(&synth_prompt, &mut tmp_cache)
                    .map_err(|e| e.to_string())?;
            }
            let mut recompute_samples = Vec::with_capacity(recompute_iters);
            for _ in 0..recompute_iters {
                tmp_cache.reset();
                let t0 = Instant::now();
                let _ = engine
                    .forward_prefill(&synth_prompt, &mut tmp_cache)
                    .map_err(|e| e.to_string())?;
                recompute_samples.push(t0.elapsed().as_secs_f64() * 1_000.0);
            }

            let (d2h_mean, d2h_p50, _) = stats_ms(&d2h_samples);
            let (h2d_mean, h2d_p50, _) = stats_ms(&h2d_samples);
            let (rec_mean, rec_p50, _) = stats_ms(&recompute_samples);

            offload_points.push(OffloadVsRecomputePoint {
                num_blocks,
                num_tokens,
                kv_bytes,
                dma_iters: measured_iters,
                d2h_device_ms_mean: d2h_mean,
                d2h_device_ms_p50: d2h_p50,
                d2h_bandwidth_gb_s: (kv_bytes as f64) / (d2h_mean * 1e6),
                h2d_device_ms_mean: h2d_mean,
                h2d_device_ms_p50: h2d_p50,
                h2d_bandwidth_gb_s: (kv_bytes as f64) / (h2d_mean * 1e6),
                recompute_prefill_iters: recompute_iters,
                gpu_prefill_recompute_ms_mean: rec_mean,
                gpu_prefill_recompute_ms_p50: rec_p50,
                h2d_vs_recompute_speedup_x: rec_mean / h2d_mean,
                roundtrip_vs_recompute_speedup_x: rec_mean / (d2h_mean + h2d_mean),
            });
        }
    }

    Ok(GpuBenchResults {
        backend_status: "CUDA_VERIFIED".to_string(),
        device_name: Some(device_name),
        attention_kernel_sweep: attention_points,
        e2e_prefix_reuse: e2e_report,
        offload_vs_recompute: offload_points,
    })
}
