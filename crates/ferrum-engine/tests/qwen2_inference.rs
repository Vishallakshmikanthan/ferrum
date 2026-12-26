//! Integration tests for `ferrum-engine`:
//! - Synthetic Qwen2 prefill vs step-by-step KV-cached decode equivalence
//! - CPU FP32 vs GPU (F32, Bf16, F16) layer-by-layer & logit parity
//! - Greedy & seeded top-k/top-p generation, EOS/MaxTokens stopping, and bounds errors
//! - Optional live verification on pinned local `models/qwen2.5-0.5b-instruct` if present

use std::fs;
use std::path::PathBuf;

use ferrum_core::{DType, FerrumError};
use ferrum_engine::{CpuQwen2Engine, SamplingParams, StopReason, generate_tokens};
use ferrum_model::fixture::{tiny_test_qwen2_config, write_synthetic_qwen2_checkpoint};
use ferrum_model::{
    ChatMessage, FerrumTokenizer, Qwen2Config, WeightLoadDType, load_qwen2_weights,
};

#[cfg(feature = "cuda")]
use ferrum_engine::CudaQwen2Engine;

fn temp_model_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ferrum_engine_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn cpu_prefill_matches_incremental_kv_cached_decode_and_handles_stopping() {
    let dir = temp_model_dir("cpu_kv");
    let cfg = tiny_test_qwen2_config();
    write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 2026).expect("write fixture");

    let loaded_cfg = Qwen2Config::from_dir(&dir).expect("config");
    let weights = load_qwen2_weights(&dir, &loaded_cfg, WeightLoadDType::F32).expect("weights");
    let tok = FerrumTokenizer::from_dir(&dir).expect("tokenizer");
    assert_eq!(tok.vocab_size(), 32);

    let engine = CpuQwen2Engine::from_weights(&weights).expect("cpu engine");

    // Full-sequence single-shot prefill on 5 tokens.
    let tokens = [4u32, 5, 6, 7, 8];
    let mut full_cache = engine.create_kv_cache(16).expect("full cache");
    let full_logits = engine
        .forward_prefill(&tokens, &mut full_cache)
        .expect("full prefill");
    assert_eq!(full_cache.seq_len(), 5);

    // Split into prefill(3 tokens) + decode(1) + decode(1).
    let mut split_cache = engine.create_kv_cache(16).expect("split cache");
    let _ = engine
        .forward_prefill(&tokens[..3], &mut split_cache)
        .expect("prefill 3");
    let _ = engine
        .forward_decode(tokens[3], &mut split_cache)
        .expect("decode 4th");
    let split_logits = engine
        .forward_decode(tokens[4], &mut split_cache)
        .expect("decode 5th");
    assert_eq!(split_cache.seq_len(), 5);

    let diff = max_abs_diff(&full_logits, &split_logits);
    assert!(
        diff <= 1e-5,
        "prefill vs KV-cached decode mismatch: max_abs_diff={diff}"
    );

    // Generation with MaxTokens stop + seeded sampling reproducibility.
    let greedy = SamplingParams::greedy(4, vec![999]); // unreachable EOS -> MaxTokens
    let gen_greedy_1 = generate_tokens(&engine, &tokens[..3], &greedy, 16).expect("gen1");
    let gen_greedy_2 = generate_tokens(&engine, &tokens[..3], &greedy, 16).expect("gen2");
    assert_eq!(gen_greedy_1.generated_tokens, gen_greedy_2.generated_tokens);
    assert_eq!(gen_greedy_1.generated_tokens.len(), 4);
    assert_eq!(gen_greedy_1.stop_reason, StopReason::MaxTokens);

    // EOS stop: mark the very first greedy token as EOS and verify immediate termination.
    let first_tok = gen_greedy_1.generated_tokens[0];
    let eos_params = SamplingParams::greedy(8, vec![first_tok]);
    let gen_eos = generate_tokens(&engine, &tokens[..3], &eos_params, 16).expect("gen eos");
    assert_eq!(gen_eos.generated_tokens, vec![first_tok]);
    assert_eq!(gen_eos.stop_reason, StopReason::EosToken(first_tok));

    // Seeded stochastic sampling reproducibility.
    let stoch = SamplingParams {
        temperature: 0.8,
        top_k: 8,
        top_p: 0.9,
        seed: 777,
        max_new_tokens: 5,
        eos_token_ids: vec![],
    };
    let s1 = generate_tokens(&engine, &tokens[..2], &stoch, 16).expect("s1");
    let s2 = generate_tokens(&engine, &tokens[..2], &stoch, 16).expect("s2");
    assert_eq!(s1.generated_tokens, s2.generated_tokens);

    // Bounds checks: KV cache overflow & out-of-vocab token ID.
    let mut tiny_cache = engine.create_kv_cache(3).expect("tiny cache");
    assert!(matches!(
        engine.forward_prefill(&tokens, &mut tiny_cache),
        Err(FerrumError::OutOfBounds { .. })
    ));
    let mut ok_cache = engine.create_kv_cache(8).expect("ok cache");
    assert!(matches!(
        engine.forward_prefill(&[loaded_cfg.vocab_size as u32], &mut ok_cache),
        Err(FerrumError::OutOfBounds { .. })
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_f32_bf16_and_f16_match_cpu_reference_and_kv_decode_equivalence() {
    let dir = temp_model_dir("cuda_parity");
    let cfg = tiny_test_qwen2_config();
    write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 99).expect("write fixture");

    let loaded_cfg = Qwen2Config::from_dir(&dir).expect("config");
    let weights = load_qwen2_weights(&dir, &loaded_cfg, WeightLoadDType::F32).expect("weights");
    let cpu = CpuQwen2Engine::from_weights(&weights).expect("cpu engine");

    let prompt = [4u32, 5, 6, 7, 8, 9];
    let mut cpu_cache = cpu.create_kv_cache(16).expect("cpu cache");
    let cpu_trace = cpu
        .forward_with_trace(&prompt, &mut cpu_cache)
        .expect("cpu trace");

    for (dtype, layer_tol, logit_tol) in [
        (DType::F32, 1e-4_f32, 1e-4_f32),
        (DType::F16, 2e-2_f32, 2e-2_f32),
        (DType::Bf16, 6e-2_f32, 6e-2_f32),
    ] {
        let gpu = CudaQwen2Engine::from_weights(&weights, 0, dtype).expect("cuda engine");
        let mut gpu_cache = gpu.create_kv_cache(16).expect("gpu cache");
        let gpu_trace = gpu
            .forward_with_trace(&prompt, &mut gpu_cache)
            .expect("gpu trace");

        assert_eq!(gpu_trace.layer_outputs.len(), cpu_trace.layer_outputs.len());
        for (layer_idx, (c_h, g_h)) in cpu_trace
            .layer_outputs
            .iter()
            .zip(gpu_trace.layer_outputs.iter())
            .enumerate()
        {
            let diff = max_abs_diff(c_h, g_h);
            assert!(
                diff <= layer_tol,
                "GPU {dtype} layer {layer_idx} diff {diff} > tol {layer_tol}"
            );
        }

        let logit_diff = max_abs_diff(&cpu_trace.last_token_logits, &gpu_trace.last_token_logits);
        assert!(
            logit_diff <= logit_tol,
            "GPU {dtype} final logits diff {logit_diff} > tol {logit_tol}"
        );

        // Verify GPU prefill vs incremental KV-cached decode equivalence!
        let mut split_cache = gpu.create_kv_cache(16).expect("gpu split cache");
        let _ = gpu
            .forward_prefill(&prompt[..4], &mut split_cache)
            .expect("gpu prefill 4");
        let _ = gpu
            .forward_decode(prompt[4], &mut split_cache)
            .expect("gpu decode 5");
        let split_logits = gpu
            .forward_decode(prompt[5], &mut split_cache)
            .expect("gpu decode 6");

        let kv_diff = max_abs_diff(&gpu_trace.last_token_logits, &split_logits);
        let kv_tol = if dtype == DType::F32 { 1e-4 } else { 2e-2 };
        assert!(
            kv_diff <= kv_tol,
            "GPU {dtype} prefill vs KV-cached decode diff {kv_diff} > tol {kv_tol}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn real_qwen2_5_schema_tokenizer_and_chat_template_when_local_model_present() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("models")
        .join("qwen2.5-0.5b-instruct");
    if !model_dir.join("model.safetensors").is_file() {
        eprintln!(
            "skipping live Qwen2.5-0.5B-Instruct test: {} not present (offline CI)",
            model_dir.display()
        );
        return;
    }

    let cfg = Qwen2Config::from_dir(&model_dir).expect("load real Qwen2.5 config");
    assert_eq!(cfg.num_hidden_layers, 24);
    assert_eq!(cfg.hidden_size, 896);
    assert_eq!(cfg.num_attention_heads, 14);
    assert_eq!(cfg.num_key_value_heads, 2);
    assert_eq!(cfg.head_dim(), 64);
    assert_eq!(cfg.vocab_size, 151_936);
    assert!(cfg.tie_word_embeddings);
    assert_eq!(cfg.eos_token_ids(), vec![151_645, 151_643]);

    let tok = FerrumTokenizer::from_dir(&model_dir).expect("load real Qwen2.5 tokenizer");
    assert_eq!(tok.token_to_id("<|im_start|>"), Some(151_644));
    assert_eq!(tok.token_to_id("<|im_end|>"), Some(151_645));
    assert_eq!(tok.token_to_id("<|endoftext|>"), Some(151_643));

    let chat_ids = tok
        .encode_chat(&[ChatMessage::user("What is 2 + 2?")], true)
        .expect("encode chat");
    assert_eq!(chat_ids.first().copied(), Some(151_644));
    assert!(chat_ids.contains(&151_645));

    let weights = load_qwen2_weights(&model_dir, &cfg, WeightLoadDType::Native)
        .expect("validate all 290 BF16 tensors");
    assert_eq!(weights.inventory.tensor_count, 290);
    assert_eq!(weights.inventory.total_parameters, 494_032_768);
    assert_eq!(weights.inventory.native_dtype, DType::Bf16);
    assert!(weights.inventory.license_file_present);
}

#[test]
fn cpu_paged_prefill_decode_and_cow_fork_match_contiguous_reference() {
    use ferrum_kv::{BlockAllocator, BlockTable};

    let dir = temp_model_dir("cpu_paged");
    let cfg = tiny_test_qwen2_config();
    write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 31415).expect("write fixture");

    let loaded_cfg = Qwen2Config::from_dir(&dir).expect("config");
    let weights = load_qwen2_weights(&dir, &loaded_cfg, WeightLoadDType::F32).expect("weights");
    let engine = CpuQwen2Engine::from_weights(&weights).expect("cpu engine");

    // 7-token prompt with block_size = 3 -> 2 full blocks + 1 partial block (1 token)!
    let prompt_a = [4u32, 5, 6, 7, 8, 9, 10];
    let mut contig_a = engine.create_kv_cache(16).expect("contig_a");
    let exp_logits_a = engine
        .forward_prefill(&prompt_a, &mut contig_a)
        .expect("contig prefill a");
    let exp_decode_a1 = engine
        .forward_decode(11, &mut contig_a)
        .expect("contig decode a1");

    // Contiguous branch B sharing first 7 tokens then diverging with token 15.
    let mut contig_b = engine.create_kv_cache(16).expect("contig_b");
    let _ = engine
        .forward_prefill(&prompt_a, &mut contig_b)
        .expect("contig prefill b");
    let exp_decode_b1 = engine
        .forward_decode(15, &mut contig_b)
        .expect("contig decode b1");

    // Paged pool: allocate & free a couple dummy blocks first so sequence blocks sit at non-zero IDs.
    let mut alloc = BlockAllocator::new(12, 3).expect("alloc");
    let dummy0 = alloc.allocate_block().expect("d0");
    let dummy1 = alloc.allocate_block().expect("d1");
    let mut pool = engine.create_paged_kv_pool(12, 3).expect("cpu paged pool");

    let mut table_a = BlockTable::new(3).expect("table_a");
    let plan_p = alloc
        .append_tokens_plan(&mut table_a, prompt_a.len())
        .expect("plan prefill");
    assert!(plan_p.cow_copy.is_none());
    let got_logits_a = engine
        .forward_paged(&prompt_a, plan_p.start_pos, &table_a, &mut pool)
        .expect("paged prefill a");
    assert!(max_abs_diff(&exp_logits_a, &got_logits_a) <= 1e-5);

    // Fork sequence B before decoding (shares full blocks 0,1 AND partial tail block 2!).
    let mut table_b = alloc.fork_table(&table_a).expect("fork b");

    // Sequence A decodes token 11 -> MUST trigger CoW on partial tail block 2!
    let plan_a1 = alloc.append_tokens_plan(&mut table_a, 1).expect("plan a1");
    let cow = plan_a1
        .cow_copy
        .expect("CoW required on shared partial block");
    assert_eq!(cow.valid_tokens, 1);
    pool.apply_cow_copy(cow).expect("cpu CoW copy");
    let got_decode_a1 = engine
        .forward_paged(&[11], plan_a1.start_pos, &table_a, &mut pool)
        .expect("paged decode a1");
    assert!(max_abs_diff(&exp_decode_a1, &got_decode_a1) <= 1e-5);

    // Sequence B decodes divergent token 15 -> proves A's CoW did NOT corrupt B's block!
    let plan_b1 = alloc.append_tokens_plan(&mut table_b, 1).expect("plan b1");
    assert!(
        plan_b1.cow_copy.is_none(),
        "B now exclusively owns old tail"
    );
    let got_decode_b1 = engine
        .forward_paged(&[15], plan_b1.start_pos, &table_b, &mut pool)
        .expect("paged decode b1");
    assert!(max_abs_diff(&exp_decode_b1, &got_decode_b1) <= 1e-5);

    alloc.free_table(&mut table_a, None).expect("free a");
    alloc.free_table(&mut table_b, None).expect("free b");
    alloc.release_block(dummy0, None).expect("free d0");
    alloc.release_block(dummy1, None).expect("free d1");
    alloc.assert_invariants().expect("invariants");
    assert_eq!(alloc.free_blocks(), 12);

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_paged_prefill_decode_cow_and_event_fence_match_contiguous() {
    use ferrum_kv::{BlockAllocator, BlockTable};

    let dir = temp_model_dir("cuda_paged");
    let cfg = tiny_test_qwen2_config();
    write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 27182).expect("write fixture");

    let loaded_cfg = Qwen2Config::from_dir(&dir).expect("config");
    let weights = load_qwen2_weights(&dir, &loaded_cfg, WeightLoadDType::F32).expect("weights");
    let prompt = [4u32, 5, 6, 7, 8, 9, 10];

    for (dtype, tol) in [
        (DType::F32, 1e-5_f32),
        (DType::F16, 2e-2_f32),
        (DType::Bf16, 4e-2_f32),
    ] {
        let gpu = CudaQwen2Engine::from_weights(&weights, 0, dtype).expect("cuda engine");

        // Contiguous reference branches A (append 11) and B (append 15).
        let mut contig_a = gpu.create_kv_cache(16).expect("contig_a");
        let exp_p = gpu
            .forward_prefill(&prompt, &mut contig_a)
            .expect("contig prefill");
        let exp_a1 = gpu
            .forward_decode(11, &mut contig_a)
            .expect("contig decode a1");

        let mut contig_b = gpu.create_kv_cache(16).expect("contig_b");
        let _ = gpu
            .forward_prefill(&prompt, &mut contig_b)
            .expect("contig prefill b");
        let exp_b1 = gpu
            .forward_decode(15, &mut contig_b)
            .expect("contig decode b1");

        // GPU Paged pool + real CudaEventFence event-safe reclamation!
        let mut alloc = BlockAllocator::new(12, 3).expect("alloc");
        let mut pool = gpu.create_paged_kv_pool(12, 3).expect("gpu paged pool");
        let mut table_a = BlockTable::new(3).expect("table_a");
        let plan_p = alloc
            .append_tokens_plan(&mut table_a, prompt.len())
            .expect("plan prefill");
        let got_p = gpu
            .forward_paged(&prompt, plan_p.start_pos, &table_a, &mut pool)
            .expect("gpu paged prefill");
        assert!(
            max_abs_diff(&exp_p, &got_p) <= tol,
            "GPU {dtype} paged prefill diff {} > {tol}",
            max_abs_diff(&exp_p, &got_p)
        );

        let mut table_b = alloc.fork_table(&table_a).expect("fork b");

        let plan_a1 = alloc.append_tokens_plan(&mut table_a, 1).expect("plan a1");
        let cow = plan_a1.cow_copy.expect("CoW on GPU partial tail");
        gpu.apply_paged_cow_copy(&mut pool, cow)
            .expect("GPU CoW kernel");
        let got_a1 = gpu
            .forward_paged(&[11], plan_a1.start_pos, &table_a, &mut pool)
            .expect("gpu paged decode a1");
        assert!(
            max_abs_diff(&exp_a1, &got_a1) <= tol,
            "GPU {dtype} paged decode A diff {} > {tol}",
            max_abs_diff(&exp_a1, &got_a1)
        );

        let plan_b1 = alloc.append_tokens_plan(&mut table_b, 1).expect("plan b1");
        let got_b1 = gpu
            .forward_paged(&[15], plan_b1.start_pos, &table_b, &mut pool)
            .expect("gpu paged decode b1");
        assert!(
            max_abs_diff(&exp_b1, &got_b1) <= tol,
            "GPU {dtype} paged decode B diff {} > {tol}",
            max_abs_diff(&exp_b1, &got_b1)
        );

        // Release both tables guarded by a real CUDA event recorded on the GPU stream!
        let fence = gpu.record_kv_fence(&pool).expect("record CUDA event fence");
        alloc
            .free_table(&mut table_a, Some(fence.clone()))
            .expect("free a");
        alloc.free_table(&mut table_b, Some(fence)).expect("free b");
        let _ = alloc
            .wait_and_reclaim_all()
            .expect("wait & reclaim CUDA fence");
        alloc.assert_invariants().expect("invariants");
        assert_eq!(alloc.free_blocks(), 12);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn paged_prefix_cached_generation_matches_contiguous_isolates_tenants_and_cleans_up_on_cancel() {
    use ferrum_engine::{StreamControl, generate_tokens_paged_streaming};
    use ferrum_kv::{PagedKvManager, PrefixNamespace};

    let dir = temp_model_dir("paged_prefix_gen");
    let cfg = tiny_test_qwen2_config();
    write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 4242).expect("write fixture");

    let loaded_cfg = Qwen2Config::from_dir(&dir).expect("config");
    let weights = load_qwen2_weights(&dir, &loaded_cfg, WeightLoadDType::F32).expect("weights");
    let cpu = CpuQwen2Engine::from_weights(&weights).expect("cpu engine");

    let shared_prefix = [4u32, 5, 6, 7, 8, 9]; // 6 tokens = 2 full blocks at block_size=3
    let prompt_a1 = [4u32, 5, 6, 7, 8, 9, 10, 11];
    let prompt_a2 = [4u32, 5, 6, 7, 8, 9, 14, 15];
    assert_eq!(&prompt_a1[..6], &shared_prefix);
    let params = SamplingParams::greedy(5, vec![999]);

    // Ground truth from P03 contiguous generation.
    let exp_a1 = generate_tokens(&cpu, &prompt_a1, &params, 32).expect("contig a1");
    let exp_a2 = generate_tokens(&cpu, &prompt_a2, &params, 32).expect("contig a2");

    let ns_alice =
        PrefixNamespace::new("synth-rev-1", "base", DType::F32, "synth-tok-hash", "alice")
            .expect("alice");
    let ns_bob = ns_alice.with_tenant("bob").expect("bob");

    let mut mgr = PagedKvManager::new(16, 3).expect("mgr");
    let mut pool = cpu.create_paged_kv_pool(16, 3).expect("pool");

    // 1. Cold run for Alice -> 0 prefix hits, caches 2 full prefix blocks.
    let r1 = generate_tokens_paged_streaming(
        &cpu,
        &mut mgr,
        &mut pool,
        &ns_alice,
        &prompt_a1,
        &params,
        |_| StreamControl::Continue,
    )
    .expect("cold a1");
    assert_eq!(r1.prefix_matched_blocks, 0);
    assert_eq!(r1.generation.generated_tokens, exp_a1.generated_tokens);
    assert_eq!(mgr.allocator_stats().allocated_blocks, 0);
    assert_eq!(mgr.allocator_stats().cached_evictable_blocks, 2);

    // 2. Warm run for Alice with shared 6-token prefix + different suffix -> 2 blocks reused!
    let r2 = generate_tokens_paged_streaming(
        &cpu,
        &mut mgr,
        &mut pool,
        &ns_alice,
        &prompt_a2,
        &params,
        |_| StreamControl::Continue,
    )
    .expect("warm a2");
    assert_eq!(r2.prefix_matched_blocks, 2);
    assert_eq!(r2.prefix_matched_tokens, 6);
    assert_eq!(
        r2.generation.generated_tokens, exp_a2.generated_tokens,
        "warm prefix-cached paged generation must match contiguous generation token-for-token!"
    );

    // 3. Bob sends identical prompt -> strict tenant isolation MUST yield 0 prefix hits!
    let r_bob = generate_tokens_paged_streaming(
        &cpu,
        &mut mgr,
        &mut pool,
        &ns_bob,
        &prompt_a2,
        &params,
        |_| StreamControl::Continue,
    )
    .expect("bob");
    assert_eq!(r_bob.prefix_matched_blocks, 0);
    assert_eq!(r_bob.generation.generated_tokens, exp_a2.generated_tokens);

    // 4. Mid-decode cancellation MUST release all active blocks cleanly with zero leaks!
    let r_cancel = generate_tokens_paged_streaming(
        &cpu,
        &mut mgr,
        &mut pool,
        &ns_alice,
        &prompt_a1,
        &params,
        |ev| {
            if ev.step >= 1 {
                StreamControl::Cancel
            } else {
                StreamControl::Continue
            }
        },
    )
    .expect("cancel");
    assert_eq!(r_cancel.generation.stop_reason, StopReason::Cancelled);
    assert_eq!(mgr.allocator_stats().allocated_blocks, 0);
    mgr.assert_invariants().expect("manager invariants");

    // 5. Repeat identical warm prefix parity & tenant isolation check on CUDA if enabled!
    #[cfg(feature = "cuda")]
    {
        let gpu = CudaQwen2Engine::from_weights(&weights, 0, DType::F32).expect("gpu engine");
        let exp_gpu = generate_tokens(&gpu, &prompt_a2, &params, 32).expect("gpu contig");
        let mut gpu_mgr = PagedKvManager::new(16, 3).expect("gpu mgr");
        let mut gpu_pool = gpu.create_paged_kv_pool(16, 3).expect("gpu pool");

        let _ = generate_tokens_paged_streaming(
            &gpu,
            &mut gpu_mgr,
            &mut gpu_pool,
            &ns_alice,
            &prompt_a1,
            &params,
            |_| StreamControl::Continue,
        )
        .expect("gpu cold");
        let warm_gpu = generate_tokens_paged_streaming(
            &gpu,
            &mut gpu_mgr,
            &mut gpu_pool,
            &ns_alice,
            &prompt_a2,
            &params,
            |_| StreamControl::Continue,
        )
        .expect("gpu warm");
        assert_eq!(warm_gpu.prefix_matched_blocks, 2);
        assert_eq!(
            warm_gpu.generation.generated_tokens,
            exp_gpu.generated_tokens
        );

        let bob_gpu = generate_tokens_paged_streaming(
            &gpu,
            &mut gpu_mgr,
            &mut gpu_pool,
            &ns_bob,
            &prompt_a2,
            &params,
            |_| StreamControl::Continue,
        )
        .expect("gpu bob");
        assert_eq!(bob_gpu.prefix_matched_blocks, 0);
        let _ = gpu_mgr.wait_and_reclaim_all().expect("reclaim gpu fences");
        assert_eq!(gpu_mgr.allocator_stats().allocated_blocks, 0);
        gpu_mgr.assert_invariants().expect("gpu mgr invariants");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ragged_batched_paged_forward_matches_single_seq_on_cpu_and_cuda() {
    use ferrum_engine::PagedBatchEntry;
    use ferrum_kv::{BlockAllocator, BlockTable};

    let dir = temp_model_dir("qwen2_p06_ragged_batch");
    let cfg = tiny_test_qwen2_config();
    write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 6061).expect("write fixture");

    let weights = load_qwen2_weights(&dir, &cfg, WeightLoadDType::F32).expect("load weights");
    let cpu = CpuQwen2Engine::from_weights(&weights).expect("cpu engine");

    // 3 sequences running simultaneously in mixed chunked-prefill + decode steps:
    //   Seq 0: prompt [1,2,3,4,5,6,7] split into chunk1=[1,2,3,4] (no logits) + chunk2=[5,6,7] (logits!)
    //   Seq 1: prompt [8,9,10,11,12] prefilled beforehand, then 1-token decode [13] (logits!)
    //   Seq 2: prompt [14,15,16] single-chunk prefill (logits!)
    let s0_full = [1u32, 2, 3, 4, 5, 6, 7];
    let s1_pre = [8u32, 9, 10, 11, 12];
    let s1_dec = [13u32];
    let s2_full = [14u32, 15, 16];

    // Single-sequence contiguous references
    let mut c0 = cpu.create_kv_cache(32).expect("c0");
    let exp_s0 = cpu.forward_prefill(&s0_full, &mut c0).expect("ref s0");
    let mut c1 = cpu.create_kv_cache(32).expect("c1");
    let _ = cpu.forward_prefill(&s1_pre, &mut c1).expect("ref s1 pre");
    let exp_s1 = cpu.forward_decode(s1_dec[0], &mut c1).expect("ref s1 dec");
    let mut c2 = cpu.create_kv_cache(32).expect("c2");
    let exp_s2 = cpu.forward_prefill(&s2_full, &mut c2).expect("ref s2");

    // CPU ragged batched execution across shared paged pool (block_size = 3)
    let mut alloc = BlockAllocator::new(24, 3).expect("alloc");
    let mut pool = cpu.create_paged_kv_pool(24, 3).expect("pool");
    let mut t0 = BlockTable::new(3).expect("t0");
    let mut t1 = BlockTable::new(3).expect("t1");
    let mut t2 = BlockTable::new(3).expect("t2");

    // Step 1: Prefill Seq 1 [8..12] + Chunk 1 of Seq 0 [1..4] (compute_logits = false!)
    alloc.append_tokens_plan(&mut t0, 4).expect("t0 c1");
    alloc
        .append_tokens_plan(&mut t1, s1_pre.len())
        .expect("t1 pre");
    let out1 = cpu
        .forward_paged_batch(
            &[
                PagedBatchEntry {
                    token_ids: &s0_full[..4],
                    start_pos: 0,
                    block_table: &t0,
                    compute_logits: false,
                },
                PagedBatchEntry {
                    token_ids: &s1_pre,
                    start_pos: 0,
                    block_table: &t1,
                    compute_logits: true,
                },
            ],
            &mut pool,
        )
        .expect("cpu batch step 1");
    assert!(out1[0].is_none(), "intermediate chunk must skip LM head");
    assert!(out1[1].is_some());

    // Step 2: Mixed batch -> Seq 0 Chunk 2 [5,6,7] + Seq 1 decode [13] + Seq 2 full prefill [14,15,16]!
    alloc.append_tokens_plan(&mut t0, 3).expect("t0 c2");
    alloc.append_tokens_plan(&mut t1, 1).expect("t1 dec");
    alloc
        .append_tokens_plan(&mut t2, s2_full.len())
        .expect("t2 full");
    let out2 = cpu
        .forward_paged_batch(
            &[
                PagedBatchEntry {
                    token_ids: &s0_full[4..],
                    start_pos: 4,
                    block_table: &t0,
                    compute_logits: true,
                },
                PagedBatchEntry {
                    token_ids: &s1_dec,
                    start_pos: s1_pre.len(),
                    block_table: &t1,
                    compute_logits: true,
                },
                PagedBatchEntry {
                    token_ids: &s2_full,
                    start_pos: 0,
                    block_table: &t2,
                    compute_logits: true,
                },
            ],
            &mut pool,
        )
        .expect("cpu batch step 2");

    for (name, got, exp) in [
        ("cpu_s0_chunked", out2[0].as_ref().expect("s0"), &exp_s0),
        ("cpu_s1_decode", out2[1].as_ref().expect("s1"), &exp_s1),
        ("cpu_s2_prefill", out2[2].as_ref().expect("s2"), &exp_s2),
    ] {
        let diff = max_abs_diff(got, exp);
        assert!(diff < 1e-5, "{name} max diff {diff} exceeded 1e-5");
    }

    // Repeat identical mixed ragged batch verification on CUDA across F32 & BF16!
    #[cfg(feature = "cuda")]
    {
        for (dtype, tol) in [(DType::F32, 1e-4_f32), (DType::Bf16, 2.5e-2_f32)] {
            let gpu = CudaQwen2Engine::from_weights(&weights, 0, dtype).expect("gpu engine");
            let mut g_alloc = BlockAllocator::new(24, 3).expect("g_alloc");
            let mut g_pool = gpu.create_paged_kv_pool(24, 3).expect("g_pool");
            let mut gt0 = BlockTable::new(3).expect("gt0");
            let mut gt1 = BlockTable::new(3).expect("gt1");
            let mut gt2 = BlockTable::new(3).expect("gt2");

            // Step 1: pure intermediate chunk test (`compute_logits = false` for ALL entries -> skips LM head!)
            g_alloc.append_tokens_plan(&mut gt0, 4).expect("gt0 c1");
            let g_out0 = gpu
                .forward_paged_batch(
                    &[PagedBatchEntry {
                        token_ids: &s0_full[..4],
                        start_pos: 0,
                        block_table: &gt0,
                        compute_logits: false,
                    }],
                    &mut g_pool,
                )
                .expect("gpu chunk-only step");
            assert!(g_out0[0].is_none());

            // Step 1b: prefill Seq 1
            g_alloc
                .append_tokens_plan(&mut gt1, s1_pre.len())
                .expect("gt1 pre");
            let _ = gpu
                .forward_paged_batch(
                    &[PagedBatchEntry {
                        token_ids: &s1_pre,
                        start_pos: 0,
                        block_table: &gt1,
                        compute_logits: false,
                    }],
                    &mut g_pool,
                )
                .expect("gpu s1 pre");

            // Step 2: Mixed chunk2 + decode + fresh prefill in ONE ragged GPU pass!
            g_alloc.append_tokens_plan(&mut gt0, 3).expect("gt0 c2");
            g_alloc.append_tokens_plan(&mut gt1, 1).expect("gt1 dec");
            g_alloc
                .append_tokens_plan(&mut gt2, s2_full.len())
                .expect("gt2 full");
            let g_out2 = gpu
                .forward_paged_batch(
                    &[
                        PagedBatchEntry {
                            token_ids: &s0_full[4..],
                            start_pos: 4,
                            block_table: &gt0,
                            compute_logits: true,
                        },
                        PagedBatchEntry {
                            token_ids: &s1_dec,
                            start_pos: s1_pre.len(),
                            block_table: &gt1,
                            compute_logits: true,
                        },
                        PagedBatchEntry {
                            token_ids: &s2_full,
                            start_pos: 0,
                            block_table: &gt2,
                            compute_logits: true,
                        },
                    ],
                    &mut g_pool,
                )
                .expect("gpu mixed ragged step");

            for (name, got, exp) in [
                ("gpu_s0_chunked", g_out2[0].as_ref().expect("s0"), &exp_s0),
                ("gpu_s1_decode", g_out2[1].as_ref().expect("s1"), &exp_s1),
                ("gpu_s2_prefill", g_out2[2].as_ref().expect("s2"), &exp_s2),
            ] {
                let diff = max_abs_diff(got, exp);
                assert!(
                    diff < tol,
                    "{name} ({dtype}) max diff {diff} exceeded {tol}"
                );
            }
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "cuda")]
#[test]
fn p07_t03_cuda_graph_decode_buckets_eager_fallback_cancellation_and_pool_swap() {
    use ferrum_engine::{CudaOptimizationConfig, PagedBatchEntry};
    use ferrum_kv::{BlockAllocator, BlockTable};

    let dir = temp_model_dir("p07_t03_cuda_graphs");
    let cfg = tiny_test_qwen2_config();
    write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 7073).expect("write fixture");
    let weights = load_qwen2_weights(&dir, &cfg, WeightLoadDType::F32).expect("load weights");

    let eager_engine = CudaQwen2Engine::from_weights(&weights, 0, DType::F32).expect("eager gpu");
    eager_engine.set_optimization_config(CudaOptimizationConfig {
        enable_kernel_fusion: true,
        enable_splitk_attention: true,
        splitk_partitions: 4,
        enable_persistent_metadata: true,
        enable_cuda_graphs: false,
        decode_graph_buckets: Vec::new(),
    });

    let graph_engine = CudaQwen2Engine::from_weights(&weights, 0, DType::F32).expect("graph gpu");
    graph_engine.set_optimization_config(CudaOptimizationConfig {
        enable_kernel_fusion: true,
        enable_splitk_attention: true,
        splitk_partitions: 4,
        enable_persistent_metadata: true,
        enable_cuda_graphs: true,
        decode_graph_buckets: vec![1, 2, 4],
    });

    let block_size = 4usize;
    let num_blocks = 32usize;
    let mut e_alloc = BlockAllocator::new(num_blocks, block_size).expect("e_alloc");
    let mut g_alloc = BlockAllocator::new(num_blocks, block_size).expect("g_alloc");
    let mut e_pool = eager_engine
        .create_paged_kv_pool(num_blocks, block_size)
        .expect("e_pool");
    let mut g_pool = graph_engine
        .create_paged_kv_pool(num_blocks, block_size)
        .expect("g_pool");

    // 1. Prefill 3 sequences -> MUST fall back to eager (`len > 1`), never capture graph!
    let prompts: [&[u32]; 3] = [&[1, 5, 9, 12, 3], &[2, 6, 10], &[4, 8, 11, 7, 13, 14]];
    let mut e_tables = Vec::new();
    let mut g_tables = Vec::new();
    for p in &prompts {
        let mut et = BlockTable::new(block_size).expect("et");
        let mut gt = BlockTable::new(block_size).expect("gt");
        e_alloc.append_tokens_plan(&mut et, p.len()).expect("e pre");
        g_alloc.append_tokens_plan(&mut gt, p.len()).expect("g pre");
        e_tables.push(et);
        g_tables.push(gt);
    }
    let e_pre_entries: Vec<PagedBatchEntry<'_>> = prompts
        .iter()
        .zip(&e_tables)
        .map(|(p, bt)| PagedBatchEntry {
            token_ids: p,
            start_pos: 0,
            block_table: bt,
            compute_logits: true,
        })
        .collect();
    let g_pre_entries: Vec<PagedBatchEntry<'_>> = prompts
        .iter()
        .zip(&g_tables)
        .map(|(p, bt)| PagedBatchEntry {
            token_ids: p,
            start_pos: 0,
            block_table: bt,
            compute_logits: true,
        })
        .collect();
    let e_pre = eager_engine
        .forward_paged_batch(&e_pre_entries, &mut e_pool)
        .expect("eager prefill");
    let g_pre = graph_engine
        .forward_paged_batch(&g_pre_entries, &mut g_pool)
        .expect("graph prefill fallback");
    assert_eq!(graph_engine.graph_stats().captures, 0);
    assert_eq!(graph_engine.graph_stats().eager_fallbacks, 1);
    for i in 0..3 {
        let diff = max_abs_diff(e_pre[i].as_ref().unwrap(), g_pre[i].as_ref().unwrap());
        assert!(diff < 1e-4, "prefill seq {i} diff {diff}");
    }

    // 2. Pure decode batch of 3 sequences -> pads cleanly into bucket B = 4 (`slot 3 = u32::MAX`)!
    //    Run 2 consecutive decode steps to verify both initial capture AND subsequent replay!
    let mut seq_lens = [prompts[0].len(), prompts[1].len(), prompts[2].len()];
    for step in 0..2usize {
        let toks = [(20 + step) as u32, (25 + step) as u32, (30 + step) as u32];
        for i in 0..3 {
            e_alloc
                .append_tokens_plan(&mut e_tables[i], 1)
                .expect("e dec");
            g_alloc
                .append_tokens_plan(&mut g_tables[i], 1)
                .expect("g dec");
        }
        let e_entries: Vec<PagedBatchEntry<'_>> = (0..3)
            .map(|i| PagedBatchEntry {
                token_ids: &toks[i..i + 1],
                start_pos: seq_lens[i],
                block_table: &e_tables[i],
                compute_logits: true,
            })
            .collect();
        let g_entries: Vec<PagedBatchEntry<'_>> = (0..3)
            .map(|i| PagedBatchEntry {
                token_ids: &toks[i..i + 1],
                start_pos: seq_lens[i],
                block_table: &g_tables[i],
                compute_logits: true,
            })
            .collect();
        let e_out = eager_engine
            .forward_paged_batch(&e_entries, &mut e_pool)
            .expect("eager dec 3");
        let g_out = graph_engine
            .forward_paged_batch(&g_entries, &mut g_pool)
            .expect("graph dec 3->bucket4");
        for i in 0..3 {
            let diff = max_abs_diff(e_out[i].as_ref().unwrap(), g_out[i].as_ref().unwrap());
            assert!(diff < 1e-4, "step {step} seq {i} diff {diff}");
            seq_lens[i] += 1;
        }
    }
    let st_after_3 = graph_engine.graph_stats();
    assert_eq!(st_after_3.captures, 1, "bucket 4 captured once");
    assert_eq!(st_after_3.replays, 2, "bucket 4 replayed twice");
    assert!(st_after_3.last_captured_nodes >= 20);

    // 3. Mid-decode CANCELLATION of sequence 1! Release its blocks with a real CUDA event fence,
    //    then continue decoding remaining 2 sequences -> switches cleanly to bucket B = 2!
    let e_fence = eager_engine.record_kv_fence(&e_pool).expect("e fence");
    let g_fence = graph_engine.record_kv_fence(&g_pool).expect("g fence");
    e_alloc
        .free_table(&mut e_tables[1], Some(e_fence))
        .expect("e cancel seq1");
    g_alloc
        .free_table(&mut g_tables[1], Some(g_fence))
        .expect("g cancel seq1");

    let active_idx = [0usize, 2usize];
    let toks_after_cancel = [18u32, 19u32];
    for &idx in &active_idx {
        e_alloc
            .append_tokens_plan(&mut e_tables[idx], 1)
            .expect("e post-cancel");
        g_alloc
            .append_tokens_plan(&mut g_tables[idx], 1)
            .expect("g post-cancel");
    }
    let e_post = eager_engine
        .forward_paged_batch(
            &[
                PagedBatchEntry {
                    token_ids: &toks_after_cancel[0..1],
                    start_pos: seq_lens[0],
                    block_table: &e_tables[0],
                    compute_logits: true,
                },
                PagedBatchEntry {
                    token_ids: &toks_after_cancel[1..2],
                    start_pos: seq_lens[2],
                    block_table: &e_tables[2],
                    compute_logits: true,
                },
            ],
            &mut e_pool,
        )
        .expect("eager post-cancel");
    let g_post = graph_engine
        .forward_paged_batch(
            &[
                PagedBatchEntry {
                    token_ids: &toks_after_cancel[0..1],
                    start_pos: seq_lens[0],
                    block_table: &g_tables[0],
                    compute_logits: true,
                },
                PagedBatchEntry {
                    token_ids: &toks_after_cancel[1..2],
                    start_pos: seq_lens[2],
                    block_table: &g_tables[2],
                    compute_logits: true,
                },
            ],
            &mut g_pool,
        )
        .expect("graph post-cancel bucket 2");
    for slot in 0..2 {
        let diff = max_abs_diff(
            e_post[slot].as_ref().unwrap(),
            g_post[slot].as_ref().unwrap(),
        );
        assert!(diff < 1e-4, "post-cancel slot {slot} diff {diff}");
    }
    assert_eq!(graph_engine.graph_stats().captures, 2, "bucket 2 captured");
    assert_eq!(graph_engine.graph_stats().replays, 3);

    // 4. Pool replacement safety: create a brand new GpuPagedKvPool (`pool_id` increments!).
    //    Running bucket B = 1 on the new pool MUST capture a new graph instead of replaying old pool pointers!
    let mut fresh_alloc = BlockAllocator::new(num_blocks, block_size).expect("fresh_alloc");
    let mut fresh_pool = graph_engine
        .create_paged_kv_pool(num_blocks, block_size)
        .expect("fresh_pool");
    assert_ne!(fresh_pool.pool_id(), g_pool.pool_id());
    let mut ft = BlockTable::new(block_size).expect("ft");
    fresh_alloc.append_tokens_plan(&mut ft, 1).expect("ft tok");
    let _ = graph_engine
        .forward_paged_batch(
            &[PagedBatchEntry {
                token_ids: &[7u32],
                start_pos: 0,
                block_table: &ft,
                compute_logits: true,
            }],
            &mut fresh_pool,
        )
        .expect("graph on fresh pool");
    assert_eq!(
        graph_engine.graph_stats().captures,
        3,
        "fresh pool triggered clean capture"
    );
    assert_eq!(graph_engine.graph_stats().replays, 4);

    // Verify zero KV leaks after freeing remaining tables!
    let final_fence = graph_engine.record_kv_fence(&g_pool).expect("final fence");
    g_alloc
        .free_table(&mut g_tables[0], Some(final_fence.clone()))
        .expect("free 0");
    g_alloc
        .free_table(&mut g_tables[2], Some(final_fence))
        .expect("free 2");
    graph_engine.cuda_stream().synchronize().expect("sync");
    let _ = g_alloc
        .wait_and_reclaim_all()
        .expect("wait and reclaim all fences");
    assert_eq!(g_alloc.stats().allocated_blocks, 0);
    assert_eq!(g_alloc.stats().pending_reclaim_blocks, 0);

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "cuda")]
#[test]
fn p08_t02_quantized_cuda_matches_quantized_cpu_and_runs_decode_graph() {
    use ferrum_engine::{QuantizedCpuQwen2Engine, QuantizedCudaQwen2Engine, QuantizedWeightConfig};
    use ferrum_kv::{BlockAllocator, BlockTable};
    use ferrum_tensor::QuantScheme;

    let dir = std::env::temp_dir().join("ferrum_p08_t02_quant_cuda");
    let cfg = tiny_test_qwen2_config(); // hidden=16, inter=24, vocab=32
    write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 77).expect("write synth");
    let weights = load_qwen2_weights(&dir, &cfg, WeightLoadDType::F32).expect("load");

    for scheme in [
        QuantScheme::Int8PerRow,
        QuantScheme::Int4Groupwise { group_size: 8 },
    ] {
        let qcfg = QuantizedWeightConfig {
            scheme,
            quantize_lm_head: true,
        };
        let cpu_eng = QuantizedCpuQwen2Engine::from_weights(&weights, qcfg).expect("cpu q");
        let gpu_eng =
            QuantizedCudaQwen2Engine::from_weights(&weights, 0, DType::F32, qcfg).expect("gpu q");

        // 1. Contiguous prefill + decode parity vs CPU quantized reference.
        let prompt = [1u32, 5, 9, 12];
        let mut c_cpu = cpu_eng.create_kv_cache(16).expect("c_cpu");
        let mut c_gpu = gpu_eng.create_kv_cache(16).expect("c_gpu");
        let l_cpu0 = cpu_eng
            .forward_prefill(&prompt, &mut c_cpu)
            .expect("cpu pre");
        let l_gpu0 = gpu_eng
            .forward_prefill(&prompt, &mut c_gpu)
            .expect("gpu pre");
        let tol = if matches!(scheme, QuantScheme::Int4Groupwise { .. }) {
            5e-3_f32 // GPU stores W4 scales in FP16 while CPU stores FP32
        } else {
            1e-4_f32
        };
        assert!(
            max_abs_diff(&l_cpu0, &l_gpu0) < tol,
            "{:?} prefill diff {}",
            scheme,
            max_abs_diff(&l_cpu0, &l_gpu0)
        );

        let l_cpu1 = cpu_eng.forward_decode(7, &mut c_cpu).expect("cpu dec");
        let l_gpu1 = gpu_eng.forward_decode(7, &mut c_gpu).expect("gpu dec");
        assert!(
            max_abs_diff(&l_cpu1, &l_gpu1) < tol,
            "{:?} decode diff {}",
            scheme,
            max_abs_diff(&l_cpu1, &l_gpu1)
        );

        // 2. Paged prefill (eager) + paged decode (CUDA Graph bucket 1!) parity.
        let mut alloc = BlockAllocator::new(16, 4).expect("alloc");
        let mut pool = gpu_eng.create_paged_kv_pool(16, 4).expect("pool");
        let mut bt = BlockTable::new(4).expect("bt");
        alloc
            .append_tokens_plan(&mut bt, prompt.len())
            .expect("app");
        let l_p0 = gpu_eng
            .forward_paged_single(&prompt, 0, &bt, &mut pool)
            .expect("paged pre");
        assert!(max_abs_diff(&l_gpu0, &l_p0) < 2e-4);

        alloc.append_tokens_plan(&mut bt, 1).expect("app1");
        let l_p1 = gpu_eng
            .forward_paged_single(&[7], prompt.len(), &bt, &mut pool)
            .expect("paged dec graph");
        assert!(max_abs_diff(&l_gpu1, &l_p1) < 2e-4);
        let st = gpu_eng.graph_stats();
        assert_eq!(st.captures, 1, "quantized decode bucket 1 captured");
        assert_eq!(st.replays, 1, "quantized decode bucket 1 replayed");

        let fence = gpu_eng.record_kv_fence().expect("fence");
        alloc.free_table(&mut bt, Some(fence)).expect("free");
        gpu_eng.synchronize().expect("sync");
        let _ = alloc.poll_reclaim().expect("reclaim");
        assert_eq!(alloc.stats().allocated_blocks, 0);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "cuda")]
#[test]
fn p08_t03_cuda_paged_speculative_greedy_rejection_and_rollback_zero_leaks() {
    use ferrum_engine::{
        AdaptiveDraftConfig, DraftLengthPolicy, PagedCudaSpecBackend, QuantizedCudaQwen2Engine,
        QuantizedPagedCudaSpecBackend, QuantizedWeightConfig, SamplingParams, SpeculativeConfig,
        SpeculativeMode, generate_speculative, generate_tokens,
    };
    use ferrum_kv::BlockAllocator;
    use ferrum_tensor::QuantScheme;

    let dir_t = std::env::temp_dir().join("ferrum_p08_t03_cuda_spec_t");
    let dir_d = std::env::temp_dir().join("ferrum_p08_t03_cuda_spec_d");
    let cfg_t = tiny_test_qwen2_config(); // 2 layers, vocab=32
    let mut cfg_d = tiny_test_qwen2_config();
    cfg_d.num_hidden_layers = 1; // 1-layer mismatched draft forces rollbacks across block_size=4!

    write_synthetic_qwen2_checkpoint(&dir_t, &cfg_t, DType::F32, 303).expect("wt");
    write_synthetic_qwen2_checkpoint(&dir_d, &cfg_d, DType::F32, 404).expect("wd");
    let w_t = load_qwen2_weights(&dir_t, &cfg_t, WeightLoadDType::F32).expect("lt");
    let w_d = load_qwen2_weights(&dir_d, &cfg_d, WeightLoadDType::F32).expect("ld");

    let target_eng = CudaQwen2Engine::from_weights(&w_t, 0, DType::F32).expect("target");
    let draft_eng = CudaQwen2Engine::from_weights(&w_d, 0, DType::F32).expect("draft");
    let q_draft_eng = QuantizedCudaQwen2Engine::from_weights(
        &w_t,
        0,
        DType::F32,
        QuantizedWeightConfig {
            scheme: QuantScheme::Int4Groupwise { group_size: 8 },
            quantize_lm_head: true,
        },
    )
    .expect("q_draft");

    let prompt = [2u32, 6, 10, 14, 18];
    let max_new = 22usize;

    // Non-speculative GPU baseline greedy tokens.
    let base = generate_tokens(
        &target_eng,
        &prompt,
        &SamplingParams::greedy(max_new, vec![]),
        64,
    )
    .expect("base");

    // 1. Paged CUDA mismatched draft with `block_size = 4` (forces cross-block KV rollbacks!).
    let mut t_alloc = BlockAllocator::new(32, 4).expect("ta");
    let mut d_alloc = BlockAllocator::new(32, 4).expect("da");
    let mut t_pool = target_eng.create_paged_kv_pool(32, 4).expect("tp");
    let mut d_pool = draft_eng.create_paged_kv_pool(32, 4).expect("dp");
    {
        let mut t_be =
            PagedCudaSpecBackend::new(&target_eng, &mut t_alloc, &mut t_pool).expect("tbe");
        let mut d_be =
            PagedCudaSpecBackend::new(&draft_eng, &mut d_alloc, &mut d_pool).expect("dbe");
        let res = generate_speculative(
            &mut d_be,
            &mut t_be,
            &prompt,
            &SpeculativeConfig {
                mode: SpeculativeMode::Greedy,
                draft_policy: DraftLengthPolicy::Fixed(5),
                max_new_tokens: max_new,
                seed: 0,
                eos_token_ids: vec![],
            },
        )
        .expect("spec paged");
        assert_eq!(
            res.generated_tokens, base.generated_tokens,
            "CUDA paged speculative greedy MUST match baseline 100%"
        );
        assert!(res.stats.kv_rollback_events > 0);
        assert!(
            res.stats.paged_blocks_freed_on_rollback > 0,
            "expected cross-block rollback to free physical KV blocks!"
        );
        t_be.release_all().expect("rel t");
        d_be.release_all().expect("rel d");
    }
    assert_eq!(t_alloc.stats().allocated_blocks, 0, "0 target KV leaks");
    assert_eq!(d_alloc.stats().allocated_blocks, 0, "0 draft KV leaks");

    // 2. Paged CUDA W4A16 quantized draft + Adaptive K + Stochastic Rejection Sampling smoke check!
    let mut qd_alloc = BlockAllocator::new(32, 4).expect("qda");
    let mut qd_pool = q_draft_eng.create_paged_kv_pool(32, 4).expect("qdp");
    {
        let mut t_be =
            PagedCudaSpecBackend::new(&target_eng, &mut t_alloc, &mut t_pool).expect("tbe2");
        let mut d_be =
            QuantizedPagedCudaSpecBackend::new(&q_draft_eng, &mut qd_alloc, &mut qd_pool)
                .expect("qdbe");
        let res_g = generate_speculative(
            &mut d_be,
            &mut t_be,
            &prompt,
            &SpeculativeConfig {
                mode: SpeculativeMode::Greedy,
                draft_policy: DraftLengthPolicy::Adaptive(AdaptiveDraftConfig::default()),
                max_new_tokens: max_new,
                seed: 0,
                eos_token_ids: vec![],
            },
        )
        .expect("spec adaptive");
        assert_eq!(res_g.generated_tokens, base.generated_tokens);
        t_be.release_all().expect("rel t2");
        d_be.release_all().expect("rel qd");
    }
    assert_eq!(t_alloc.stats().allocated_blocks, 0);
    assert_eq!(qd_alloc.stats().allocated_blocks, 0);

    // 3. Stochastic rejection sampling end-to-end deterministic seed check on GPU paged KV.
    {
        let mut t1 = PagedCudaSpecBackend::new(&target_eng, &mut t_alloc, &mut t_pool).expect("t1");
        let mut d1 = QuantizedPagedCudaSpecBackend::new(&q_draft_eng, &mut qd_alloc, &mut qd_pool)
            .expect("d1");
        let stoch_cfg = SpeculativeConfig {
            mode: SpeculativeMode::StochasticRejection {
                temperature: 0.8,
                top_k: 12,
                top_p: 0.9,
            },
            draft_policy: DraftLengthPolicy::Fixed(4),
            max_new_tokens: 16,
            seed: 42,
            eos_token_ids: vec![],
        };
        let r1 = generate_speculative(&mut d1, &mut t1, &prompt, &stoch_cfg).expect("s1");
        t1.release_all().expect("r1t");
        d1.release_all().expect("r1d");

        let mut t2 = PagedCudaSpecBackend::new(&target_eng, &mut t_alloc, &mut t_pool).expect("t2");
        let mut d2 = QuantizedPagedCudaSpecBackend::new(&q_draft_eng, &mut qd_alloc, &mut qd_pool)
            .expect("d2");
        let r2 = generate_speculative(&mut d2, &mut t2, &prompt, &stoch_cfg).expect("s2");
        t2.release_all().expect("r2t");
        d2.release_all().expect("r2d");

        assert_eq!(
            r1.generated_tokens, r2.generated_tokens,
            "seeded stochastic rejection reproducible"
        );
        assert_eq!(r1.generated_tokens.len(), 16);
    }
    assert_eq!(t_alloc.stats().allocated_blocks, 0);
    assert_eq!(qd_alloc.stats().allocated_blocks, 0);

    let _ = fs::remove_dir_all(&dir_t);
    let _ = fs::remove_dir_all(&dir_d);
}
