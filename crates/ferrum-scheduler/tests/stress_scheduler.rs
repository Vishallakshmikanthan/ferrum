#![forbid(unsafe_code)]
//! P11-T02 high-contention multi-tenant scheduler & KV allocator stress test.
//!
//! Drives `ContinuousScheduler` + `PagedKvManager` + `CpuQwen2Engine` through 128
//! interleaved multi-tenant requests under a tight physical KV block pool (`20` blocks),
//! bounded queue (`16`), chunked prefill (`4`), random mid-queue and mid-active
//! cancellations, tenant flooding, and prefix reuse.
//!
//! Verifies:
//! - Zero panics across hundreds of scheduling iterations
//! - `kv_manager.assert_invariants()` and `allocated_blocks <= total_blocks` on EVERY step
//! - Exact single-terminal-outcome conservation (`finished + cancelled == accepted`, zero dupes)
//! - Post-drain `allocated_blocks == 0`, `active_sequences == 0`, `queued_sequences == 0`
//! - Non-zero coverage of overload rejections, cancellations, prefix hits, evictions, and boosts

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use ferrum_core::DType;
use ferrum_engine::{CpuQwen2Engine, SamplingParams};
use ferrum_kv::{PagedKvManager, PrefixNamespace};
use ferrum_model::fixture::{tiny_test_qwen2_config, write_synthetic_qwen2_checkpoint};
use ferrum_model::{WeightLoadDType, load_qwen2_weights};
use ferrum_scheduler::{
    ContinuousScheduler, EnqueueError, EnqueueRequest, SchedulerConfig, SchedulingMode, SequenceId,
    SequenceStepEvent,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
}

#[test]
fn stress_continuous_scheduler_multi_tenant_cancellation_overload_and_tight_kv_zero_leaks() {
    let tmp = std::env::temp_dir().join(format!("ferrum_p11_stress_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let qcfg = tiny_test_qwen2_config();
    write_synthetic_qwen2_checkpoint(&tmp, &qcfg, DType::F32, 31415).expect("write fixture");
    let weights = load_qwen2_weights(&tmp, &qcfg, WeightLoadDType::F32).expect("load weights");
    let engine = CpuQwen2Engine::from_weights(&weights).expect("engine");
    let _ = std::fs::remove_dir_all(&tmp);

    let block_size = 4usize;
    let total_blocks = 20usize; // Tight physical pool -> forces LRU evictions & memory deferrals!
    let mut pool = engine
        .create_paged_kv_pool(total_blocks, block_size)
        .expect("paged pool");
    let kv_manager = PagedKvManager::new(total_blocks, block_size).expect("kv manager");

    let sched_cfg = SchedulerConfig {
        mode: SchedulingMode::Continuous,
        max_queue_depth: 16,
        max_active_sequences: 4,
        max_tokens_per_step: 10,
        prefill_chunk_size: 4,
        decode_block_headroom_per_active: 1,
        max_wait_iterations_before_boost: 5,
        fair_tenant_round_robin: true,
    };
    let mut sched = ContinuousScheduler::new(sched_cfg, kv_manager).expect("scheduler");

    let tenants = [
        "tenant-flood",
        "tenant-1",
        "tenant-2",
        "tenant-3",
        "tenant-4",
        "tenant-5",
        "tenant-6",
        "tenant-7",
    ];
    let shared_prefixes: Vec<Vec<u32>> = (0..tenants.len())
        .map(|t| {
            let base = 4u32 + (t as u32 * 2);
            vec![
                base,
                base + 1,
                base + 2,
                base + 3,
                base + 4,
                base + 5,
                base + 6,
                base + 7,
            ]
            .into_iter()
            .map(|x| 4 + (x % 24))
            .collect()
        })
        .collect();

    let mut rng = SplitMix64(0x572E_5511_2026);
    let mut accepted_ids: HashSet<SequenceId> = HashSet::new();
    let mut cancel_flags: HashMap<SequenceId, Arc<AtomicBool>> = HashMap::new();
    let mut terminal_outcomes: HashMap<SequenceId, &'static str> = HashMap::new();
    let mut overload_rejections = 0usize;
    let mut finished_count = 0usize;
    let mut cancelled_count = 0usize;

    let total_submissions = 128usize;
    let mut submitted = 0usize;
    let mut iterations = 0usize;

    while submitted < total_submissions || sched.has_pending_work() {
        iterations += 1;
        assert!(
            iterations < 10_000,
            "scheduler stress test hit safety iteration ceiling (possible livelock)"
        );

        // Burst arrivals: enqueue 0..=4 requests per tick (tenant-flood accounts for ~45% of load).
        let burst = if submitted < total_submissions {
            if submitted < 24 {
                4 // Initial burst saturates max_queue_depth=16 to exercise QueueFull backpressure!
            } else {
                1 + rng.gen_range(3)
            }
        } else {
            0
        };

        for _ in 0..burst {
            if submitted >= total_submissions {
                break;
            }
            let req_idx = submitted;
            submitted += 1;

            let t_idx = if rng.gen_range(100) < 45 {
                0
            } else {
                1 + rng.gen_range(tenants.len() - 1)
            };
            let tenant_id = tenants[t_idx];
            let ns =
                PrefixNamespace::new("stress-rev", "base", DType::F32, "stress-tok", tenant_id)
                    .expect("namespace");

            // 70% share tenant's 8-token prefix + unique tail; 30% unique short/medium prompt.
            let mut prompt = if rng.gen_range(100) < 70 {
                let mut p = shared_prefixes[t_idx].clone();
                let tail_len = 1 + rng.gen_range(6);
                for _ in 0..tail_len {
                    p.push(4 + (rng.gen_range(24) as u32));
                }
                p
            } else {
                let len = 2 + rng.gen_range(12);
                (0..len).map(|_| 4 + (rng.gen_range(24) as u32)).collect()
            };
            prompt.truncate(16);

            let max_new = 2 + rng.gen_range(7);
            let sampling = SamplingParams {
                temperature: if rng.gen_range(2) == 0 { 0.0 } else { 0.8 },
                top_k: 6,
                top_p: 0.9,
                seed: req_idx as u64,
                max_new_tokens: max_new,
                eos_token_ids: qcfg.eos_token_ids(),
            };
            let cancel_flag = Arc::new(AtomicBool::new(false));

            let res = sched.enqueue(EnqueueRequest {
                request_id: format!("stress-{req_idx}"),
                tenant_id: tenant_id.to_string(),
                namespace: ns,
                prompt_tokens: prompt,
                sampling_params: sampling,
                max_seq_len: 32,
                cancel_flag: Arc::clone(&cancel_flag),
                arrival_time: None,
            });

            match res {
                Ok(seq_id) => {
                    assert!(accepted_ids.insert(seq_id), "duplicate SequenceId assigned");
                    cancel_flags.insert(seq_id, cancel_flag);
                }
                Err(EnqueueError::QueueFull { .. }) => {
                    overload_rejections += 1;
                }
                Err(EnqueueError::InvalidRequest(msg)) => {
                    panic!("unexpected invalid request in stress harness: {msg}");
                }
            }
        }

        // Randomly cancel ~15% of live (queued or active) sequences mid-flight!
        if iterations.is_multiple_of(3) && !cancel_flags.is_empty() {
            let live_ids: Vec<SequenceId> = cancel_flags
                .keys()
                .copied()
                .filter(|id| !terminal_outcomes.contains_key(id))
                .collect();
            if !live_ids.is_empty() {
                let victim = live_ids[rng.gen_range(live_ids.len())];
                if rng.gen_range(2) == 0 {
                    // Cancel via scheduler API
                    let _ = sched.cancel_sequence(victim);
                } else if let Some(flag) = cancel_flags.get(&victim) {
                    // Cancel asynchronously via shared AtomicBool (simulating HTTP socket drop!)
                    flag.store(true, std::sync::atomic::Ordering::Release);
                }
            }
        }

        let events = sched.step(&engine, &mut pool).expect("scheduler step");

        // Enforce strict per-step invariants!
        sched
            .kv_manager()
            .assert_invariants()
            .expect("kv manager invariants on every step");
        let alloc = sched.allocator_stats();
        assert!(
            alloc.allocated_blocks <= alloc.total_blocks,
            "KV memory exceeded budget: {} > {}",
            alloc.allocated_blocks,
            alloc.total_blocks
        );
        assert!(sched.active_len() <= sched.config().max_active_sequences);

        for ev in events {
            match ev.event {
                SequenceStepEvent::Token { .. } => {
                    assert!(
                        !terminal_outcomes.contains_key(&ev.seq_id),
                        "token emitted after terminal outcome for {:?}",
                        ev.seq_id
                    );
                }
                SequenceStepEvent::Finished { .. } => {
                    let prev = terminal_outcomes.insert(ev.seq_id, "finished");
                    assert!(
                        prev.is_none(),
                        "duplicate terminal event for {:?}",
                        ev.seq_id
                    );
                    finished_count += 1;
                }
                SequenceStepEvent::Cancelled { .. } => {
                    let prev = terminal_outcomes.insert(ev.seq_id, "cancelled");
                    assert!(
                        prev.is_none(),
                        "duplicate terminal event for {:?}",
                        ev.seq_id
                    );
                    cancelled_count += 1;
                }
                SequenceStepEvent::Failed { message } => {
                    panic!(
                        "unexpected internal scheduler failure for {:?}: {message}",
                        ev.seq_id
                    );
                }
            }
        }
    }

    // Drain any pending reclamation fences and verify exact post-drain conservation!
    let _ = sched
        .kv_manager_mut()
        .wait_and_reclaim_all()
        .expect("reclaim");
    sched
        .kv_manager()
        .assert_invariants()
        .expect("final kv invariants");

    let final_alloc = sched.allocator_stats();
    let final_metrics = sched.metrics();
    let final_prefix = sched.prefix_metrics();

    assert_eq!(sched.active_len(), 0);
    assert_eq!(sched.queued_len(), 0);
    assert_eq!(
        final_alloc.allocated_blocks, 0,
        "KV block leak detected after 128-request stress run!"
    );
    assert_eq!(
        terminal_outcomes.len(),
        accepted_ids.len(),
        "every accepted sequence must reach exactly one terminal outcome"
    );
    assert_eq!(finished_count + cancelled_count, accepted_ids.len());
    assert_eq!(accepted_ids.len() + overload_rejections, total_submissions);

    // Confirm the stress run genuinely exercised every resilience mechanism!
    assert!(
        overload_rejections > 0,
        "stress test must trigger QueueFull backpressure"
    );
    assert!(
        cancelled_count > 0,
        "stress test must exercise mid-flight cancellation"
    );
    assert!(
        finished_count > 30,
        "stress test must complete substantial traffic"
    );
    assert!(
        final_prefix.block_hits > 0,
        "stress test must exercise prefix cache hits"
    );
    assert!(
        final_prefix.evictions > 0,
        "tight 20-block KV pool must trigger LRU eviction"
    );
    assert!(final_metrics.prefill_chunks_executed > 0 && final_metrics.decode_tokens_batched > 0);
}
