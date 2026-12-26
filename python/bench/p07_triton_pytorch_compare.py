"""Phase P07-T04 External Triton & PyTorch CUDA Benchmark Comparison.

Strictly an EXTERNAL benchmark script (never imported or invoked by FERRUM's
Rust runtime). Probes optional OpenAI Triton support honestly (running real
`@triton.jit` kernels when installed, or marking Triton `BLOCKED` on Windows
when unavailable), and measures PyTorch CUDA microbenchmarks + HuggingFace
Transformers BF16 decode on the exact pinned `Qwen/Qwen2.5-0.5B-Instruct`
shapes and hardware for honest comparison against FERRUM P07-T02/T03.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def cuda_event_p50_ms(fn, warmup: int = 10, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
    samples.sort()
    return samples[len(samples) // 2]


def run_triton_benchmarks() -> dict:
    try:
        import triton  # type: ignore
        import triton.language as tl  # type: ignore
    except Exception as exc:
        return {
            "status": "BLOCKED",
            "version": None,
            "reason": f"{type(exc).__name__}: {exc}",
            "remediation": (
                "Upstream OpenAI Triton targets Linux x86_64 CUDA. On Windows, either run "
                "this script inside WSL2/Linux with `pip install triton` or install a "
                "matching `triton-windows` wheel for your Python/PyTorch version."
            ),
            "benchmarks": [],
        }

    @triton.jit
    def _triton_add_rmsnorm_kernel(
        h_ptr, res_ptr, w_ptr, out_ptr, stride, n_cols, eps, BLOCK_SIZE: tl.constexpr
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        off = row * stride + cols
        h = tl.load(h_ptr + off, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(res_ptr + off, mask=mask, other=0.0).to(tl.float32)
        upd = h + r
        tl.store(h_ptr + off, upd.to(tl.bfloat16), mask=mask)
        var = tl.sum(upd * upd, axis=0) / n_cols
        inv_rms = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + off, (upd * inv_rms * w).to(tl.bfloat16), mask=mask)

    rows_results = []
    hidden = 896
    for rows in (1, 8, 128):
        h = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16)
        r = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16)
        w = torch.ones((hidden,), device="cuda", dtype=torch.bfloat16)
        out = torch.empty_like(h)
        ms = cuda_event_p50_ms(
            lambda: _triton_add_rmsnorm_kernel[(rows,)](
                h, r, w, out, hidden, hidden, 1e-6, BLOCK_SIZE=1024
            )
        )
        rows_results.append(
            {
                "label": f"triton_fused_add_rmsnorm_rows{rows}_h{hidden}",
                "rows": rows,
                "hidden": hidden,
                "p50_ms": ms,
            }
        )

    return {
        "status": "AVAILABLE",
        "version": getattr(triton, "__version__", "unknown"),
        "reason": None,
        "remediation": None,
        "benchmarks": rows_results,
    }


def run_pytorch_microbenchmarks() -> dict:
    dtype = torch.bfloat16
    device = torch.device("cuda")
    hidden = 896

    # 1. PyTorch add + rms_norm (eager 2-op baseline vs FERRUM fused_add_rms_norm)
    add_rmsnorm = []
    for rows in (1, 8, 128):
        h = torch.randn((rows, hidden), device=device, dtype=dtype)
        res = torch.randn((rows, hidden), device=device, dtype=dtype)
        w = torch.ones((hidden,), device=device, dtype=dtype)

        def _op():
            upd = h + res
            return F.rms_norm(upd, (hidden,), w, 1e-6)

        ms = cuda_event_p50_ms(_op)
        add_rmsnorm.append(
            {
                "label": f"pytorch_add_plus_rmsnorm_rows{rows}_h{hidden}",
                "rows": rows,
                "hidden": hidden,
                "p50_ms": ms,
            }
        )

    # 2. PyTorch F.linear on exact Qwen2.5-0.5B shapes
    gemm_rows = []
    shapes = [
        (1, 896, 896, True),
        (8, 896, 896, True),
        (1, 896, 4864, False),
        (8, 896, 4864, False),
        (128, 896, 4864, False),
        (128, 4864, 896, False),
        (1, 896, 151936, False),
    ]
    for m, k, n, has_bias in shapes:
        x = torch.randn((m, k), device=device, dtype=dtype)
        w = torch.randn((n, k), device=device, dtype=dtype)
        b = torch.randn((n,), device=device, dtype=dtype) if has_bias else None
        ms = cuda_event_p50_ms(lambda: F.linear(x, w, b))
        flops = 2.0 * m * n * k
        bytes_moved = (m * k + n * k + m * n) * 2.0
        secs = max(ms / 1_000.0, 1e-12)
        gemm_rows.append(
            {
                "shape": f"{m}x{k}x{n}",
                "has_bias": has_bias,
                "p50_ms": ms,
                "achieved_tflops": (flops / secs) / 1e12,
                "achieved_bw_gbps": (bytes_moved / secs) / 1e9,
            }
        )

    # 3. PyTorch contiguous SDPA (`enable_gqa=True`) vs FERRUM non-contiguous paged Split-K
    sdpa_rows = []
    h_q, h_kv, head_dim = 14, 2, 64
    for batch_b, ctx_len in [(1, 64), (1, 256), (1, 1024), (1, 2048), (8, 256), (8, 1024)]:
        q = torch.randn((batch_b, h_q, 1, head_dim), device=device, dtype=dtype)
        k = torch.randn((batch_b, h_kv, ctx_len, head_dim), device=device, dtype=dtype)
        v = torch.randn((batch_b, h_kv, ctx_len, head_dim), device=device, dtype=dtype)
        ms = cuda_event_p50_ms(
            lambda: F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
        )
        kv_bytes = (batch_b * 2 * h_kv * ctx_len * head_dim + batch_b * 2 * h_q * head_dim) * 2.0
        sdpa_rows.append(
            {
                "batch_b": batch_b,
                "ctx_len": ctx_len,
                "layout_note": "contiguous [B, H, T, D] (no block-table indirection)",
                "p50_ms": ms,
                "achieved_bw_gbps": (kv_bytes / max(ms / 1_000.0, 1e-12)) / 1e9,
            }
        )

    return {
        "add_rmsnorm": add_rmsnorm,
        "gemm_linear": gemm_rows,
        "sdpa_contiguous": sdpa_rows,
    }


def run_hf_decode_reference(model_dir: Path) -> dict:
    try:
        from transformers import AutoModelForCausalLM, DynamicCache  # type: ignore
    except Exception as exc:
        return {"status": "BLOCKED", "reason": str(exc), "workloads": []}

    if not model_dir.is_dir():
        return {"status": "BLOCKED", "reason": f"model dir missing: {model_dir}", "workloads": []}

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    model.eval()

    workloads = []
    with torch.inference_mode():
        for batch_b, ctx_len in [(1, 128), (8, 128)]:
            prompt = torch.full((batch_b, ctx_len), 142, dtype=torch.long, device="cuda")
            cache = DynamicCache()
            # Prefill context
            out = model(input_ids=prompt, past_key_values=cache, use_cache=True)
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()

            # Warmup 5 decode steps
            for _ in range(5):
                out = model(input_ids=next_tok, past_key_values=cache, use_cache=True)
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()

            # Measure 30 steady-state decode steps (wall clock including Python/HF dispatch)
            step_ms = []
            for _ in range(30):
                t0 = time.perf_counter()
                out = model(input_ids=next_tok, past_key_values=cache, use_cache=True)
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                _ = next_tok.cpu()
                step_ms.append((time.perf_counter() - t0) * 1_000.0)
            p50_ms = statistics.median(step_ms)
            workloads.append(
                {
                    "workload": f"hf_transformers_eager_decode_b{batch_b}_ctx{ctx_len}",
                    "batch_b": batch_b,
                    "ctx_len": ctx_len,
                    "p50_ms": p50_ms,
                    "tok_per_sec": batch_b / (p50_ms / 1_000.0),
                    "notes": "PyTorch eager + HuggingFace DynamicCache (no CUDA Graphs, Python host dispatch)",
                }
            )
            del cache
            torch.cuda.empty_cache()

    return {"status": "AVAILABLE", "workloads": workloads}


def main() -> int:
    parser = argparse.ArgumentParser(description="FERRUM P07-T04 External Triton/PyTorch Comparison")
    parser.add_argument("--model", type=Path, default=Path("models/qwen2.5-0.5b-instruct"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA unavailable in PyTorch", file=sys.stderr)
        return 1

    report = {
        "phase": "P07-T04",
        "role": "external_benchmark_only_not_runtime_dependency",
        "os": f"{platform.system()} {platform.release()}",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
        "dtype": "bf16",
        "triton": run_triton_benchmarks(),
        "pytorch_cuda": run_pytorch_microbenchmarks(),
        "huggingface_transformers_decode": run_hf_decode_reference(args.model),
    }

    text = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
