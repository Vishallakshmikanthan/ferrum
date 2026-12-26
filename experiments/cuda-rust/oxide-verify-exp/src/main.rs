//! FERRUM Phase P09-T03 — Compile-Time Lean 4 Kernel Verification Preview (`#[verify]`).
//!
//! Demonstrates:
//! 1. Positive proof 1 (`vecadd_verified`): Lean 4 proves `no_oob_idx(a, b, c)`,
//!    `disjoint_writes(c)`, and `writes_all_elems(c)` with 0 `sorryAx`, **erasing**
//!    the runtime slice bounds-check `trap;` blocks from emitted PTX!
//! 2. Positive proof 2 (`block_sq_sum_verified`): 2-phase warp + shared-memory
//!    squared-sum block reduction (the reduction core of RMSNorm) with **ZERO `unsafe`
//!    blocks inside the kernel**: Lean 4 proves `no_oob_idx(WARP_SUMS)`,
//!    `no_data_race(WARP_SUMS)`, and `uniform_barriers`.
//! 3. Negative compile-fail demos (`--features buggy_race` and
//!    `--features buggy_divergent_barrier`): proves Lean 4 rejects real GPU data races
//!    and divergent barriers at compile time BEFORE emitting PTX!

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, verify, warp,
};
use cuda_host::cuda_module;

const BLOCK_SIZE: u32 = 256;
const WARPS_PER_BLOCK: usize = (BLOCK_SIZE as usize) / 32;

#[cuda_module]
mod kernels {
    use super::*;

    /// Provably safe 1-D vector addition: Lean 4 proves `a[i]` and `b[i]` are always
    /// in bounds under the host launch contract and erases both `trap;` checks from PTX.
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (a.len() >= c.len(), b.len() >= c.len()),
    )]
    #[verify(no_oob_idx(a, b, c), disjoint_writes(c), writes_all_elems(c))]
    #[kernel]
    pub fn vecadd_verified(a: &[f32], b: &[f32], mut c: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(slot) = c.get_mut(idx) {
            *slot = a[i] + b[i];
        }
    }

    /// Provably safe 2-phase shared-memory squared-sum block reduction (RMSNorm core).
    /// Notice: ZERO `unsafe` blocks inside the kernel! Lean 4 proves `WARP_SUMS` indexing
    /// is in-bounds, race-free across phases, and separated by a uniform barrier.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (data.len() >= out.len()),
    )]
    #[verify(no_oob_idx(WARP_SUMS), no_data_race(WARP_SUMS), uniform_barriers)]
    pub fn block_sq_sum_verified(data: &[f32], mut out: DisjointSlice<f32>) {
        static mut WARP_SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let gid = idx.get();
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id();

        let v = if gid < data.len() { data[gid] } else { 0.0_f32 };
        let warp_sq_sum = warp::reduce_sum_f32(v * v);

        // Phase 0: only lane 0 of each warp writes WARP_SUMS[tid / 32].
        #[cfg(not(feature = "buggy_race"))]
        if lane == 0 {
            WARP_SUMS[tid / 32] = warp_sq_sum;
        }
        // Deliberate bug (`--features buggy_race`): all 32 lanes race on the same slot!
        #[cfg(feature = "buggy_race")]
        {
            WARP_SUMS[tid / 32] = warp_sq_sum;
        }

        // Uniform barrier separating Phase 0 writes from Phase 1 reads.
        #[cfg(not(feature = "buggy_divergent_barrier"))]
        thread::sync_threads();
        // Deliberate bug (`--features buggy_divergent_barrier`): divergent barrier deadlock!
        #[cfg(feature = "buggy_divergent_barrier")]
        if lane == 0 {
            thread::sync_threads();
        }

        // Phase 1: read-only scan of all 8 warp sums.
        let mut block_sq_sum = 0.0_f32;
        let mut w = 0usize;
        while w < WARPS_PER_BLOCK {
            block_sq_sum += WARP_SUMS[w];
            w += 1;
        }

        if let Some(slot) = out.get_mut(idx) {
            *slot = block_sq_sum;
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== FERRUM P09-T03: Lean 4 Verified GPU Kernels (`#[verify]`) ===");
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    // SAFETY: this binary embeds the device artifact generated for `mod kernels`.
    let module = unsafe { kernels::load(&ctx)? };

    const NUM_BLOCKS: u32 = 4;
    const N: usize = (BLOCK_SIZE * NUM_BLOCKS) as usize;
    let a_host: Vec<f32> = (0..N).map(|i| ((i % 31) as f32) * 0.25 - 3.0).collect();
    let b_host: Vec<f32> = (0..N).map(|i| ((i % 17) as f32) * 0.5 + 1.0).collect();

    let a_dev = DeviceBuffer::from_host(&stream, &a_host)?;
    let b_dev = DeviceBuffer::from_host(&stream, &b_host)?;
    let mut c_dev = DeviceBuffer::<f32>::zeroed(&stream, N)?;
    let mut sq_out_dev = DeviceBuffer::<f32>::zeroed(&stream, N)?;

    let cfg = LaunchConfig1D::new(NUM_BLOCKS, BLOCK_SIZE, 0);
    let prep_vec = module.prepare_vecadd_verified(cfg)?;
    let prep_sq = module.prepare_block_sq_sum_verified(cfg)?;

    // Zero `unsafe` at both launch sites!
    module.vecadd_verified(&stream, &prep_vec, &a_dev, &b_dev, &mut c_dev)?;
    module.block_sq_sum_verified(&stream, &prep_sq, &a_dev, &mut sq_out_dev)?;

    let c_host = c_dev.to_host_vec(&stream)?;
    let sq_host = sq_out_dev.to_host_vec(&stream)?;

    let mut max_vec_err = 0.0_f32;
    for i in 0..N {
        let diff = (c_host[i] - (a_host[i] + b_host[i])).abs();
        if diff > max_vec_err {
            max_vec_err = diff;
        }
    }
    assert!(max_vec_err <= 1e-6, "vecadd_verified err={max_vec_err}");

    let mut max_sq_err = 0.0_f32;
    for blk in 0..(NUM_BLOCKS as usize) {
        let start = blk * (BLOCK_SIZE as usize);
        let end = start + (BLOCK_SIZE as usize);
        let expected_sq: f64 = a_host[start..end]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        for i in start..end {
            let diff = (sq_host[i] - (expected_sq as f32)).abs();
            if diff > max_sq_err {
                max_sq_err = diff;
            }
        }
    }
    assert!(max_sq_err <= 1e-3, "block_sq_sum_verified err={max_sq_err}");

    println!(
        "[PASS] vecadd_verified: N={N}, max_abs_err={max_vec_err:.2e} (Lean 4 proved no_oob_idx, disjoint_writes, writes_all_elems)"
    );
    println!(
        "[PASS] block_sq_sum_verified: N={N} ({NUM_BLOCKS} blocks x {BLOCK_SIZE} threads), max_abs_err={max_sq_err:.2e} (Lean 4 proved no_oob_idx, no_data_race, uniform_barriers; 0 unsafe in kernel!)"
    );
    Ok(())
}
