#!/usr/bin/env python3
"""PyTorch reference oracle and randomized differential test runner for FERRUM P01.

Python/PyTorch is strictly a test oracle, NEVER part of FERRUM's production runtime.
Modes:
  1. --generate-fixtures <path>  Generate tiny deterministic PyTorch ground-truth JSON
                                 fixtures consumed by `cargo test --workspace`.
  2. --diff                      Run live randomized differential tests comparing
                                 PyTorch CPU against FERRUM's `op_eval` binary.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

DECLARED_TOLERANCES: dict[str, dict[str, float]] = {
    "add": {"atol": 1e-6, "rtol": 1e-6},
    "matmul": {"atol": 1e-4, "rtol": 1e-4},
    "softmax": {"atol": 1e-5, "rtol": 1e-5},
    "rms_norm": {"atol": 1e-5, "rtol": 1e-5},
    "silu": {"atol": 1e-6, "rtol": 1e-5},
    "silu_mul": {"atol": 1e-5, "rtol": 1e-5},
    "rope": {"atol": 1e-5, "rtol": 1e-5},
    "attention": {"atol": 1e-5, "rtol": 1e-5},
}


def torch_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    variance = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    normed = x.to(torch.float32) * torch.rsqrt(variance + eps)
    return (normed * weight.to(torch.float32)).to(x.dtype)


def torch_rope_half_split(
    x: torch.Tensor, positions: list[int], rope_theta: float
) -> torch.Tensor:
    # x: [B, H, S, D], half-split rotate_half matching Qwen2/Qwen2.5/Llama
    _, _, _, d = x.shape
    half = d // 2
    inv_freq = torch.tensor(
        [rope_theta ** (-2.0 * i / d) for i in range(half)], dtype=torch.float64
    )
    pos = torch.tensor(positions, dtype=torch.float64)
    angles = torch.outer(pos, inv_freq)  # [S, D/2]
    cos = angles.cos().to(torch.float32)[None, None, :, :]
    sin = angles.sin().to(torch.float32)[None, None, :, :]
    x0 = x[..., :half]
    x1 = x[..., half:]
    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    return torch.cat([y0, y1], dim=-1)


def torch_attention_gqa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool
) -> torch.Tensor:
    _, h_q, s_q, d = q.shape
    _, h_kv, s_kv, _ = k.shape
    group_size = h_q // h_kv
    if group_size > 1:
        k_exp = k.repeat_interleave(group_size, dim=1)
        v_exp = v.repeat_interleave(group_size, dim=1)
    else:
        k_exp = k
        v_exp = v

    scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(d)
    if causal:
        offset = s_kv - s_q
        q_idx = torch.arange(s_q).unsqueeze(1) + offset
        k_idx = torch.arange(s_kv).unsqueeze(0)
        mask = k_idx > q_idx
        scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v_exp)


def evaluate_torch_case(case: dict[str, Any]) -> tuple[list[int], list[float]]:
    op = case["op"]
    if op == "add":
        a = torch.tensor(case["a"]["data"], dtype=torch.float32).reshape(case["a"]["shape"])
        b = torch.tensor(case["b"]["data"], dtype=torch.float32).reshape(case["b"]["shape"])
        out = a + b
    elif op == "matmul":
        a = torch.tensor(case["a"]["data"], dtype=torch.float32).reshape(case["a"]["shape"])
        b = torch.tensor(case["b"]["data"], dtype=torch.float32).reshape(case["b"]["shape"])
        out = torch.matmul(a, b)
    elif op == "softmax":
        x = torch.tensor(case["x"]["data"], dtype=torch.float32).reshape(case["x"]["shape"])
        out = torch.softmax(x, dim=-1)
    elif op == "rms_norm":
        x = torch.tensor(case["x"]["data"], dtype=torch.float32).reshape(case["x"]["shape"])
        w = torch.tensor(case["weight"]["data"], dtype=torch.float32).reshape(
            case["weight"]["shape"]
        )
        out = torch_rms_norm(x, w, float(case["eps"]))
    elif op == "silu":
        x = torch.tensor(case["x"]["data"], dtype=torch.float32).reshape(case["x"]["shape"])
        out = F.silu(x)
    elif op == "silu_mul":
        g = torch.tensor(case["gate"]["data"], dtype=torch.float32).reshape(
            case["gate"]["shape"]
        )
        u = torch.tensor(case["up"]["data"], dtype=torch.float32).reshape(case["up"]["shape"])
        out = F.silu(g) * u
    elif op == "rope":
        x = torch.tensor(case["x"]["data"], dtype=torch.float32).reshape(case["x"]["shape"])
        out = torch_rope_half_split(x, case["positions"], float(case["rope_theta"]))
    elif op == "attention":
        q = torch.tensor(case["q"]["data"], dtype=torch.float32).reshape(case["q"]["shape"])
        k = torch.tensor(case["k"]["data"], dtype=torch.float32).reshape(case["k"]["shape"])
        v = torch.tensor(case["v"]["data"], dtype=torch.float32).reshape(case["v"]["shape"])
        out = torch_attention_gqa(q, k, v, bool(case["causal"]))
    else:
        raise ValueError(f"Unsupported op: {op}")

    return list(out.shape), out.contiguous().reshape(-1).tolist()


def build_cases(seed: int, per_op: int) -> list[dict[str, Any]]:
    gen = torch.Generator().manual_seed(seed)
    cases: list[dict[str, Any]] = []

    def rand_list(shape: list[int], scale: float = 2.0) -> list[float]:
        t = (torch.rand(shape, generator=gen, dtype=torch.float32) * 2.0 - 1.0) * scale
        return t.reshape(-1).tolist()

    def rand_int(lo: int, hi: int) -> int:
        return int(torch.randint(lo, hi + 1, (1,), generator=gen).item())

    for idx in range(per_op):
        # 1. add
        shape = [rand_int(1, 4), rand_int(1, 7), rand_int(1, 9)]
        cases.append(
            {
                "name": f"add_{idx}",
                "op": "add",
                "a": {"shape": shape, "data": rand_list(shape, 5.0)},
                "b": {"shape": shape, "data": rand_list(shape, 5.0)},
            }
        )

        # 2. matmul (mix 2-D and batched 3-D)
        m, k, n = rand_int(1, 7), rand_int(1, 11), rand_int(1, 7)
        if idx % 2 == 0:
            a_shape, b_shape = [m, k], [k, n]
        else:
            b = rand_int(1, 3)
            a_shape, b_shape = [b, m, k], [b, k, n]
        cases.append(
            {
                "name": f"matmul_{idx}",
                "op": "matmul",
                "a": {"shape": a_shape, "data": rand_list(a_shape, 2.0)},
                "b": {"shape": b_shape, "data": rand_list(b_shape, 2.0)},
            }
        )

        # 3. softmax (include extreme logit offsets on half the cases)
        s_shape = [rand_int(1, 4), rand_int(2, 13)]
        scale = 80.0 if idx % 2 == 1 else 3.0
        cases.append(
            {
                "name": f"softmax_{idx}",
                "op": "softmax",
                "x": {"shape": s_shape, "data": rand_list(s_shape, scale)},
            }
        )

        # 4. rms_norm
        d = rand_int(2, 16)
        r_shape = [rand_int(1, 3), rand_int(1, 5), d]
        cases.append(
            {
                "name": f"rms_norm_{idx}",
                "op": "rms_norm",
                "x": {"shape": r_shape, "data": rand_list(r_shape, 3.0)},
                "weight": {"shape": [d], "data": rand_list([d], 1.5)},
                "eps": 1e-6 if idx % 2 == 0 else 1e-5,
            }
        )

        # 5. silu
        u_shape = [rand_int(1, 4), rand_int(1, 11)]
        cases.append(
            {
                "name": f"silu_{idx}",
                "op": "silu",
                "x": {"shape": u_shape, "data": rand_list(u_shape, 6.0)},
            }
        )

        # 6. silu_mul
        cases.append(
            {
                "name": f"silu_mul_{idx}",
                "op": "silu_mul",
                "gate": {"shape": u_shape, "data": rand_list(u_shape, 4.0)},
                "up": {"shape": u_shape, "data": rand_list(u_shape, 4.0)},
            }
        )

        # 7. rope (Qwen2.5 default theta=1_000_000.0 and classic theta=10_000.0)
        b = rand_int(1, 2)
        h = rand_int(1, 4)
        s = rand_int(1, 6)
        hd = rand_int(1, 8) * 2
        start_pos = rand_int(0, 64)
        positions = [start_pos + step for step in range(s)]
        theta = 1_000_000.0 if idx % 2 == 0 else 10_000.0
        cases.append(
            {
                "name": f"rope_{idx}",
                "op": "rope",
                "x": {"shape": [b, h, s, hd], "data": rand_list([b, h, s, hd], 2.0)},
                "positions": positions,
                "rope_theta": theta,
            }
        )

        # 8. attention (mix causal prefill, causal decode s_q=1, and non-causal GQA)
        b = rand_int(1, 2)
        h_kv = rand_int(1, 2)
        group = rand_int(1, 3)
        h_q = h_kv * group
        hd = rand_int(2, 8)
        if idx % 3 == 0:
            s_q = rand_int(1, 5)
            s_kv = s_q
            causal = True
        elif idx % 3 == 1:
            s_q = 1
            s_kv = rand_int(2, 6)
            causal = True
        else:
            s_q = rand_int(1, 4)
            s_kv = rand_int(1, 5)
            causal = False
        cases.append(
            {
                "name": f"attention_{idx}",
                "op": "attention",
                "q": {"shape": [b, h_q, s_q, hd], "data": rand_list([b, h_q, s_q, hd], 1.5)},
                "k": {"shape": [b, h_kv, s_kv, hd], "data": rand_list([b, h_kv, s_kv, hd], 1.5)},
                "v": {"shape": [b, h_kv, s_kv, hd], "data": rand_list([b, h_kv, s_kv, hd], 1.5)},
                "causal": causal,
            }
        )

    return cases


def generate_fixtures(out_path: Path, seed: int, per_op: int) -> None:
    cases = build_cases(seed=seed, per_op=per_op)
    fixture_cases = []
    for case in cases:
        exp_shape, exp_data = evaluate_torch_case(case)
        entry = dict(case)
        entry["expected"] = {"shape": exp_shape, "data": exp_data}
        entry["atol"] = DECLARED_TOLERANCES[case["op"]]["atol"]
        entry["rtol"] = DECLARED_TOLERANCES[case["op"]]["rtol"]
        fixture_cases.append(entry)

    payload = {
        "schema_version": 1,
        "torch_version": torch.__version__,
        "seed": seed,
        "cases": fixture_cases,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Generated {len(fixture_cases)} deterministic PyTorch fixtures (torch {torch.__version__}, seed={seed}) -> {out_path}"
    )


def run_differential(op_eval_bin: Path, seed: int, per_op: int) -> int:
    cases = build_cases(seed=seed, per_op=per_op)
    proc = subprocess.run(
        [str(op_eval_bin)],
        input=json.dumps({"cases": cases}),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        print(f"ERROR: {op_eval_bin} exited with {proc.returncode}", file=sys.stderr)
        print(proc.stderr, file=sys.stderr)
        return 1

    rust_results = json.loads(proc.stdout)["results"]
    if len(rust_results) != len(cases):
        print("ERROR: result count mismatch", file=sys.stderr)
        return 1

    per_op_stats: dict[str, dict[str, float]] = {}
    failures = 0

    for case, rust_res in zip(cases, rust_results):
        op = case["op"]
        exp_shape, exp_data = evaluate_torch_case(case)
        got_shape = rust_res["shape"]
        got_data = rust_res["data"]
        tol = DECLARED_TOLERANCES[op]

        if got_shape != exp_shape or len(got_data) != len(exp_data):
            print(f"FAIL {case['name']}: shape got {got_shape} vs expected {exp_shape}")
            failures += 1
            continue

        max_abs = 0.0
        max_rel = 0.0
        case_failed = False
        for g, e in zip(got_data, exp_data):
            abs_err = abs(g - e)
            rel_err = abs_err / max(abs(e), 1e-12)
            max_abs = max(max_abs, abs_err)
            max_rel = max(max_rel, rel_err)
            if abs_err > tol["atol"] + tol["rtol"] * abs(e):
                case_failed = True

        stats = per_op_stats.setdefault(op, {"count": 0, "max_abs": 0.0, "max_rel": 0.0})
        stats["count"] += 1
        stats["max_abs"] = max(stats["max_abs"], max_abs)
        stats["max_rel"] = max(stats["max_rel"], max_rel)

        if case_failed:
            print(
                f"FAIL {case['name']} ({op}): max_abs={max_abs:.3e}, max_rel={max_rel:.3e}, tol={tol}"
            )
            failures += 1

    print(f"=== P01 PyTorch Differential Test Report (torch {torch.__version__}, seed={seed}) ===")
    print(f"{'Operator':<12} {'Cases':>6} {'Max Abs Err':>14} {'Max Rel Err':>14} {'Declared Tol':>22} {'Status':>8}")
    for op, stats in per_op_stats.items():
        tol = DECLARED_TOLERANCES[op]
        tol_str = f"atol={tol['atol']:.0e}, rtol={tol['rtol']:.0e}"
        status = "PASS" if failures == 0 else "CHECK"
        print(
            f"{op:<12} {int(stats['count']):>6} {stats['max_abs']:>14.3e} {stats['max_rel']:>14.3e} {tol_str:>22} {status:>8}"
        )

    print(f"Total cases: {len(cases)}, Failures: {failures}")
    return 0 if failures == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="FERRUM P01 PyTorch reference oracle.")
    parser.add_argument("--generate-fixtures", type=Path, help="Output path for deterministic JSON fixtures.")
    parser.add_argument("--diff", action="store_true", help="Run live randomized differential test against op_eval.")
    parser.add_argument(
        "--op-eval-bin",
        type=Path,
        default=Path("target/debug/examples/op_eval.exe" if sys.platform == "win32" else "target/debug/examples/op_eval"),
        help="Path to compiled Rust `op_eval` example binary.",
    )
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed.")
    parser.add_argument("--cases", type=int, default=3, help="Number of cases per operator.")
    args = parser.parse_args()

    if args.generate_fixtures:
        generate_fixtures(args.generate_fixtures, seed=args.seed, per_op=args.cases)
        return 0
    if args.diff:
        return run_differential(args.op_eval_bin, seed=args.seed, per_op=args.cases)

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
