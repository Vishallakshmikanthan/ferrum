//! P10-T02 integration and unit tests: live loopback TCP failover with bounded retries,
//! idempotent deduplication and conflict detection, non-retryable fail-fast semantics,
//! tenant-isolated cache-aware routing, hotspot load shedding, circuit breaker lifecycle,
//! and labeled multi-worker discrete-event simulation.

use std::collections::BTreeSet;
use std::sync::Arc;

use ferrum_core::DType;
use ferrum_distributed::{
    CacheAwareRouter, CancellationFlag, CpuDecodeWorker, CpuPrefillWorker, DecodeEndpoint,
    DecodeWorker, DisaggregatedCoordinator, DistributedError, HealthConfig, HealthState,
    InjectedFault, ModelIdentity, PrefillRequest, PrefillWorker, RetryPolicy, RoutingPolicy,
    SIMULATION_DISCLAIMER, SimulationConfig, SimulationModelParams, TcpDecodeServer,
    TcpDecodeServerConfig, TransferRejectCode, WorkerHealthTracker, WorkerRole,
    build_default_multi_tenant_trace, run_disaggregated_simulation,
};
use ferrum_engine::{CpuQwen2Engine, SamplingParams, generate_tokens};
use ferrum_kv::{KvCacheGeometry, PrefixNamespace};
use ferrum_model::fixture::{tiny_test_qwen2_config, write_synthetic_qwen2_checkpoint};
use ferrum_model::{WeightLoadDType, load_qwen2_weights};

struct FixtureBundle {
    engine: Arc<CpuQwen2Engine>,
    identity: ModelIdentity,
    eos_ids: Vec<u32>,
}

fn build_fixture(tag: &str) -> FixtureBundle {
    let tmp = std::env::temp_dir().join(format!("ferrum_p10_t02_{}_{}", tag, std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let cfg = tiny_test_qwen2_config();
    write_synthetic_qwen2_checkpoint(&tmp, &cfg, DType::F32, 9001).expect("write fixture");
    let weights = load_qwen2_weights(&tmp, &cfg, WeightLoadDType::F32).expect("load weights");
    let engine = Arc::new(CpuQwen2Engine::from_weights(&weights).expect("engine"));
    let _ = std::fs::remove_dir_all(&tmp);

    let geom = KvCacheGeometry::new(
        cfg.num_hidden_layers,
        cfg.num_key_value_heads,
        cfg.head_dim(),
        DType::F32,
        4,
    )
    .expect("geom");
    let identity = ModelIdentity::new(
        "synthetic/qwen2-tiny",
        "0123456789abcdef0123456789abcdef01234567",
        "base",
        PrefixNamespace::fingerprint_bytes(&[b"p10-t02-fixture"]),
        geom,
    )
    .expect("identity");

    FixtureBundle {
        engine,
        identity,
        eos_ids: cfg.eos_token_ids(),
    }
}

#[tokio::test]
async fn live_loopback_tcp_failover_bounded_retry_and_idempotency() {
    let fx = build_fixture("failover");
    let p0 = Arc::new(
        CpuPrefillWorker::new(
            "prefill-0",
            fx.identity.clone(),
            Arc::clone(&fx.engine),
            24,
            true,
        )
        .expect("p0"),
    );
    let p1 = Arc::new(
        CpuPrefillWorker::new(
            "prefill-1",
            fx.identity.clone(),
            Arc::clone(&fx.engine),
            24,
            true,
        )
        .expect("p1"),
    );

    let d0_worker = Arc::new(
        CpuDecodeWorker::new(
            "decode-0",
            fx.identity.clone(),
            Arc::clone(&fx.engine),
            24,
            4,
        )
        .expect("d0"),
    );
    let d1_worker = Arc::new(
        CpuDecodeWorker::new(
            "decode-1",
            fx.identity.clone(),
            Arc::clone(&fx.engine),
            24,
            4,
        )
        .expect("d1"),
    );

    let s0 = TcpDecodeServer::start(
        TcpDecodeServerConfig::loopback_ephemeral(),
        Arc::clone(&d0_worker),
    )
    .await
    .expect("s0");
    let d0_dead_addr = s0.local_addr();
    // Deliberately kill D0 before routing so attempt 1 fails with ConnectionRefused!
    s0.shutdown().await;

    let s1 = TcpDecodeServer::start(
        TcpDecodeServerConfig::loopback_ephemeral(),
        Arc::clone(&d1_worker),
    )
    .await
    .expect("s1");

    let health_cfg = HealthConfig {
        failure_threshold: 1,
        cooldown_ms: 5_000,
        ..Default::default()
    };
    let retry_policy = RetryPolicy {
        max_attempts: 3,
        base_backoff_ms: 5,
        max_backoff_ms: 50,
    };

    let coord = DisaggregatedCoordinator::new(
        fx.identity.clone(),
        RoutingPolicy::default_cache_aware(),
        health_cfg,
        retry_policy,
        vec![Arc::clone(&p0), Arc::clone(&p1)],
        vec![
            DecodeEndpoint {
                worker_id: "decode-0".to_string(),
                tcp_addr: d0_dead_addr,
                worker: Arc::clone(&d0_worker),
            },
            DecodeEndpoint {
                worker_id: "decode-1".to_string(),
                tcp_addr: s1.local_addr(),
                worker: Arc::clone(&d1_worker),
            },
        ],
    );

    let prompt = vec![4u32, 5, 6, 7, 8, 9, 10, 11, 12, 13];
    let sampling = SamplingParams::greedy(8, fx.eos_ids.clone());
    let mono = generate_tokens(fx.engine.as_ref(), &prompt, &sampling, 64).expect("mono");

    // 1. Live failover: attempt 1 hits dead decode-0 -> trips circuit -> attempt 2 succeeds on decode-1!
    let req = PrefillRequest::new(
        "req-failover-1",
        "idem-key-42",
        "tenant-alpha",
        prompt.clone(),
        sampling.clone(),
    );
    let resp = coord
        .execute(req.clone(), &CancellationFlag::new())
        .await
        .expect("failover to decode-1 must succeed");
    assert_eq!(resp.decode_worker_id, "decode-1");
    assert_eq!(resp.decode_attempts, 2);
    assert!(!resp.served_from_idempotency_cache);
    assert_eq!(resp.generated_tokens, mono.generated_tokens);

    // decode-0's circuit breaker must now be OPEN after hitting failure_threshold=1!
    let d0_snap = coord.worker_snapshot("decode-0").expect("d0 snap");
    assert!(matches!(d0_snap.state, HealthState::OpenCircuit { .. }));
    assert_eq!(d0_snap.total_failures, 1);

    // Zero leaked blocks across every worker!
    assert_eq!(p0.kv_stats().allocated_blocks, 0);
    assert_eq!(p1.kv_stats().allocated_blocks, 0);
    assert_eq!(d0_worker.kv_stats().allocated_blocks, 0);
    assert_eq!(d1_worker.kv_stats().allocated_blocks, 0);

    // 2. Duplicate retry with identical (tenant, idempotency_key, prompt, sampling) -> cached dedup!
    let dup = coord
        .execute(req, &CancellationFlag::new())
        .await
        .expect("idempotent duplicate must return cached output");
    assert!(dup.served_from_idempotency_cache);
    assert_eq!(dup.generated_tokens, mono.generated_tokens);
    assert_eq!(coord.idempotency_stats(), (1, 0));

    // 3. Reusing the SAME idempotency_key with a DIFFERENT prompt -> fail-closed IdempotencyConflict!
    let conflict_req = PrefillRequest::new(
        "req-conflict",
        "idem-key-42",
        "tenant-alpha",
        vec![20, 21, 22, 23, 24, 25],
        sampling.clone(),
    );
    let err = coord
        .execute(conflict_req, &CancellationFlag::new())
        .await
        .expect_err("conflicting idempotency key must fail closed");
    assert!(matches!(err, DistributedError::IdempotencyConflict { .. }));
    assert_eq!(coord.idempotency_stats(), (1, 1));

    // 4. Subsequent request for tenant-alpha shares the 8-token prefix -> routes straight to warm prefill
    //    AND skips OpenCircuit decode-0 on attempt 1 (decode_attempts == 1)!
    let warm_req = PrefillRequest::new(
        "req-warm-2",
        "idem-key-43",
        "tenant-alpha",
        vec![4, 5, 6, 7, 8, 9, 10, 11, 25, 26],
        sampling,
    );
    let warm_resp = coord
        .execute(warm_req, &CancellationFlag::new())
        .await
        .expect("warm request succeeds");
    assert_eq!(warm_resp.prefill_worker_id, resp.prefill_worker_id);
    assert_eq!(warm_resp.prefix_matched_tokens, 8);
    assert_eq!(warm_resp.decode_worker_id, "decode-1");
    assert_eq!(warm_resp.decode_attempts, 1);

    s1.shutdown().await;
}

#[tokio::test]
async fn non_retryable_model_mismatch_stops_immediately_on_attempt_one() {
    let fx = build_fixture("nonretry");
    let p0 = Arc::new(
        CpuPrefillWorker::new(
            "prefill-0",
            fx.identity.clone(),
            Arc::clone(&fx.engine),
            16,
            false,
        )
        .expect("p0"),
    );

    let mut wrong_id = fx.identity.clone();
    wrong_id.adapter_id = "lora-mismatched".to_string();
    let d0_wrong = Arc::new(
        CpuDecodeWorker::new("decode-0", wrong_id, Arc::clone(&fx.engine), 16, 4).expect("d0"),
    );
    let d1_good = Arc::new(
        CpuDecodeWorker::new(
            "decode-1",
            fx.identity.clone(),
            Arc::clone(&fx.engine),
            16,
            4,
        )
        .expect("d1"),
    );

    let s0 = TcpDecodeServer::start(
        TcpDecodeServerConfig::loopback_ephemeral(),
        Arc::clone(&d0_wrong),
    )
    .await
    .expect("s0");
    let s1 = TcpDecodeServer::start(
        TcpDecodeServerConfig::loopback_ephemeral(),
        Arc::clone(&d1_good),
    )
    .await
    .expect("s1");

    let coord = DisaggregatedCoordinator::new(
        fx.identity.clone(),
        RoutingPolicy::RoundRobin, // deterministically picks decode-0 first
        HealthConfig::default(),
        RetryPolicy {
            max_attempts: 3,
            base_backoff_ms: 1,
            max_backoff_ms: 10,
        },
        vec![p0],
        vec![
            DecodeEndpoint {
                worker_id: "decode-0".to_string(),
                tcp_addr: s0.local_addr(),
                worker: Arc::clone(&d0_wrong),
            },
            DecodeEndpoint {
                worker_id: "decode-1".to_string(),
                tcp_addr: s1.local_addr(),
                worker: Arc::clone(&d1_good),
            },
        ],
    );

    let req = PrefillRequest::new(
        "req-mismatch",
        "idem-mismatch",
        "tenant-a",
        vec![4, 5, 6, 7, 8, 9],
        SamplingParams::greedy(4, fx.eos_ids.clone()),
    );
    let err = coord
        .execute(req, &CancellationFlag::new())
        .await
        .expect_err("non-retryable ModelIdentityMismatch must fail immediately");
    assert!(matches!(
        err,
        DistributedError::Rejected {
            code: TransferRejectCode::ModelIdentityMismatch,
            ..
        }
    ));
    // Must NOT have retried onto decode-1!
    assert_eq!(
        coord
            .worker_snapshot("decode-1")
            .expect("d1")
            .total_successes,
        0
    );

    s0.shutdown().await;
    s1.shutdown().await;
}

#[test]
fn cache_aware_router_isolates_tenants_and_sheds_hotspots() {
    let mut router = CacheAwareRouter::new(
        RoutingPolicy::default_cache_aware(),
        HealthConfig {
            max_kv_utilization: 0.90,
            ..Default::default()
        },
    );
    router
        .health_mut()
        .register_worker("prefill-0", WorkerRole::Prefill, 4, 100, 0);
    router
        .health_mut()
        .register_worker("prefill-1", WorkerRole::Prefill, 4, 100, 0);

    let ns_alpha = PrefixNamespace::new("rev-1", "base", DType::Bf16, "tok-1", "tenant-alpha")
        .expect("ns alpha");
    let ns_beta = ns_alpha.with_tenant("tenant-beta").expect("ns beta");
    let prompt: Vec<u32> = (1..=80).collect(); // 4 full blocks at B=16 (+16 trailing)

    router
        .prefix_index_mut()
        .record_prefill_blocks("prefill-0", &ns_alpha, 16, &prompt)
        .expect("record blocks");

    // 1. Tenant alpha routes to warm prefill-0 even if prefill-0 has light load (1/4 active).
    router.health_mut().update_load("prefill-0", 1, 20);
    router.health_mut().update_load("prefill-1", 0, 0);
    let d_alpha = router
        .select_prefill_worker(&ns_alpha, 16, &prompt, &BTreeSet::new(), 10)
        .expect("alpha route");
    assert_eq!(d_alpha.worker_id, "prefill-0");
    assert_eq!(d_alpha.estimated_matched_blocks, 4);

    // 2. Tenant beta with IDENTICAL prompt tokens gets 0 prefix match (strict tenant isolation!)
    //    and routes to idle prefill-1 instead!
    let d_beta = router
        .select_prefill_worker(&ns_beta, 16, &prompt, &BTreeSet::new(), 10)
        .expect("beta route");
    assert_eq!(d_beta.worker_id, "prefill-1");
    assert_eq!(d_beta.estimated_matched_blocks, 0);

    // 3. Hotspot load shedding: push prefill-0 KV utilization to 95% (> 90% cap) -> alpha spills to prefill-1!
    router.health_mut().update_load("prefill-0", 2, 95);
    let d_shed = router
        .select_prefill_worker(&ns_alpha, 16, &prompt, &BTreeSet::new(), 10)
        .expect("hotspot shed");
    assert_eq!(d_shed.worker_id, "prefill-1");
}

#[test]
fn circuit_breaker_lifecycle_and_stale_heartbeat_exclusion() {
    let cfg = HealthConfig {
        failure_threshold: 2,
        cooldown_ms: 500,
        heartbeat_timeout_ms: 2_000,
        ..Default::default()
    };
    let mut tracker = WorkerHealthTracker::new(cfg);
    tracker.register_worker("decode-0", WorkerRole::Decode, 4, 100, 0);

    // 1st failure -> Degraded(1), still eligible.
    tracker.record_failure("decode-0", 100);
    assert_eq!(
        tracker.snapshot("decode-0").unwrap().state,
        HealthState::Degraded {
            consecutive_failures: 1
        }
    );
    assert!(tracker.is_eligible("decode-0", 100));

    // 2nd failure -> OpenCircuit until t = 650, excluded.
    tracker.record_failure("decode-0", 150);
    assert_eq!(
        tracker.snapshot("decode-0").unwrap().state,
        HealthState::OpenCircuit { reopen_at_ms: 650 }
    );
    assert!(!tracker.is_eligible("decode-0", 600));

    // At t = 650 -> transitions to HalfOpen (probe allowed).
    assert!(tracker.is_eligible("decode-0", 650));
    assert_eq!(
        tracker.snapshot("decode-0").unwrap().state,
        HealthState::HalfOpen
    );

    // Failed probe immediately re-opens circuit until t = 1150.
    tracker.record_failure("decode-0", 650);
    assert_eq!(
        tracker.snapshot("decode-0").unwrap().state,
        HealthState::OpenCircuit { reopen_at_ms: 1150 }
    );

    // Successful probe at t = 1200 restores Healthy!
    assert!(tracker.is_eligible("decode-0", 1200));
    tracker.record_success("decode-0", 12.5, 1200);
    assert_eq!(
        tracker.snapshot("decode-0").unwrap().state,
        HealthState::Healthy
    );

    // Heartbeat expiry (> 2000 ms since last heartbeat at 1200 -> stale at 3201).
    assert!(tracker.is_eligible("decode-0", 3200));
    assert!(!tracker.is_eligible("decode-0", 3201));
}

#[test]
fn labeled_multi_worker_simulation_is_deterministic_and_improves_prefix_hits() {
    let trace = build_default_multi_tenant_trace(64, 2026);
    assert_eq!(trace.len(), 68); // 64 unique + 4 deliberate idempotent retries

    let faults = vec![
        InjectedFault {
            worker_id: "decode-0".to_string(),
            start_ms: 300,
            end_ms: 900,
        },
        InjectedFault {
            worker_id: "prefill-0".to_string(),
            start_ms: 1000,
            end_ms: 1500,
        },
    ];

    let make_cfg = |policy| SimulationConfig {
        num_prefill_workers: 3,
        num_decode_workers: 3,
        routing_policy: policy,
        health_config: HealthConfig {
            failure_threshold: 2,
            cooldown_ms: 150,
            heartbeat_timeout_ms: 10_000,
            max_kv_utilization: 0.90,
            ewma_alpha: 0.25,
        },
        retry_policy: RetryPolicy {
            max_attempts: 3,
            base_backoff_ms: 5,
            max_backoff_ms: 50,
        },
        model: SimulationModelParams::qwen25_05b_p07_calibrated(10.0),
        slo_max_ttft_ms: 50.0,
        slo_max_tpot_ms: 15.0,
        faults: faults.clone(),
    };

    let rr = run_disaggregated_simulation(&make_cfg(RoutingPolicy::RoundRobin), &trace);
    let ll = run_disaggregated_simulation(&make_cfg(RoutingPolicy::LeastLoaded), &trace);
    let ca_1 =
        run_disaggregated_simulation(&make_cfg(RoutingPolicy::default_cache_aware()), &trace);
    let ca_2 =
        run_disaggregated_simulation(&make_cfg(RoutingPolicy::default_cache_aware()), &trace);

    // 1. Mandatory simulation disclaimer present on every report.
    assert_eq!(rr.simulation_disclaimer, SIMULATION_DISCLAIMER);
    assert_eq!(ll.simulation_disclaimer, SIMULATION_DISCLAIMER);
    assert_eq!(ca_1.simulation_disclaimer, SIMULATION_DISCLAIMER);

    // 2. 100% deterministic across repeated runs.
    assert_eq!(ca_1, ca_2);

    // 3. Bounded failover recovered every faulted request and deduplicated all 4 retries.
    assert_eq!(ca_1.succeeded_requests, trace.len());
    assert_eq!(ca_1.failed_requests, 0);
    assert_eq!(ca_1.idempotent_dedup_hits, 4);
    assert!(ca_1.failovers_recovered > 0);
    assert!(ca_1.total_circuit_opens > 0);

    // 4. CacheAware strictly beats BOTH RoundRobin and LeastLoaded on simulated prefix hit rate and TTFT!
    assert!(
        ca_1.simulated_prefix_block_hit_rate > rr.simulated_prefix_block_hit_rate
            && ca_1.simulated_prefix_block_hit_rate > ll.simulated_prefix_block_hit_rate,
        "CacheAware hit rate ({}) should beat RoundRobin ({}) and LeastLoaded ({})",
        ca_1.simulated_prefix_block_hit_rate,
        rr.simulated_prefix_block_hit_rate,
        ll.simulated_prefix_block_hit_rate
    );
    assert!(
        ca_1.simulated_ttft_p50_ms < rr.simulated_ttft_p50_ms
            && ca_1.simulated_ttft_p50_ms < ll.simulated_ttft_p50_ms,
        "CacheAware simulated TTFT p50 ({} ms) should beat RoundRobin ({} ms) and LeastLoaded ({} ms)",
        ca_1.simulated_ttft_p50_ms,
        rr.simulated_ttft_p50_ms,
        ll.simulated_ttft_p50_ms
    );
}
