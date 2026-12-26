"""Phase P03 differential verification oracle against HuggingFace Transformers.

Compares FERRUM (CPU FP32, CUDA FP32, CUDA BF16, CUDA FP16) against HuggingFace
`transformers` (`Qwen2ForCausalLM` + `AutoTokenizer`) on the exact pinned
`Qwen/Qwen2.5-0.5B-Instruct` revision (`7ae557604adf67be50417f59c2c2f167def9a775`):
  1. ChatML prompt formatting and tokenization parity (short, custom system, multi-length).
  2. Embedding + all 24 Transformer layer hidden states + final RMSNorm + full 151,936 logits.
  3. Multi-token greedy generation exact token-ID match on non-tie prompts.

Python / PyTorch / Transformers are strictly the differential test oracle, NEVER
part of FERRUM's runtime execution path.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PINNED_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 1.0 if np.allclose(a, b) else 0.0
    return float(np.dot(a, b) / denom)


def diff_stats(actual: np.ndarray, expected: np.ndarray) -> dict[str, float]:
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    return {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "cosine_sim": cosine_similarity(actual.astype(np.float64), expected.astype(np.float64)),
    }


def run_qwen_eval(exe: Path, args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        [str(exe), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"qwen_eval failed (exit {proc.returncode}):\nargs={args}\nstderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        )
    return json.loads(proc.stdout)


def run_hf_trace(
    model: AutoModelForCausalLM,
    token_ids: list[int],
    device: str,
) -> dict[str, Any]:
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        outputs = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    # hidden_states has len = num_layers + 1:
    #   [0] = embedding output
    #   [1..L-1] = post-layer hidden states BEFORE final norm
    #   [L] = hidden state AFTER final norm (`model.norm`) in HF Qwen2Model!
    # Also hook the last decoder layer directly so layer[23] is strictly pre-final-norm,
    # matching FERRUM's `layer_outputs[23]`.
    captured_last_layer: list[torch.Tensor] = []

    def _hook(_mod: Any, _inp: Any, out: Any) -> None:
        tensor = out[0] if isinstance(out, tuple) else out
        captured_last_layer.append(tensor.detach().float().cpu())

    handle = model.model.layers[-1].register_forward_hook(_hook)
    try:
        with torch.no_grad():
            outputs = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    finally:
        handle.remove()

    hs = outputs.hidden_states
    emb_last = hs[0][0, -1].detach().float().cpu().numpy()
    layers_last = [hs[i + 1][0, -1].detach().float().cpu().numpy() for i in range(len(hs) - 2)]
    layers_last.append(captured_last_layer[0][0, -1].numpy())
    final_norm_last = hs[-1][0, -1].detach().float().cpu().numpy()
    logits_last = outputs.logits[0, -1].detach().float().cpu().numpy()

    return {
        "embedding_last": emb_last,
        "layers_last": layers_last,
        "final_norm_last": final_norm_last,
        "logits_last": logits_last,
    }


def run_hf_greedy(
    model: AutoModelForCausalLM,
    token_ids: list[int],
    max_new_tokens: int,
    eos_ids: list[int],
    device: str,
) -> dict[str, Any]:
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    generated: list[int] = []
    min_margin = float("inf")
    step_margins: list[float] = []

    with torch.no_grad():
        cur = input_ids
        past_key_values = None
        for _ in range(max_new_tokens):
            out = model(input_ids=cur, past_key_values=past_key_values, use_cache=True)
            past_key_values = out.past_key_values
            logits = out.logits[0, -1].detach().float().cpu().numpy()
            top2 = np.argpartition(logits, -2)[-2:]
            top2_sorted = top2[np.argsort(-logits[top2])]
            margin = float(logits[top2_sorted[0]] - logits[top2_sorted[1]])
            step_margins.append(margin)
            if margin < min_margin:
                min_margin = margin
            next_tok = int(top2_sorted[0])
            generated.append(next_tok)
            if next_tok in eos_ids:
                break
            cur = torch.tensor([[next_tok]], dtype=torch.long, device=device)

    return {
        "generated_tokens": generated,
        "min_logit_margin": min_margin,
        "step_margins": step_margins,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FERRUM P03 Transformers Differential Oracle")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/qwen2.5-0.5b-instruct"),
        help="Path to local pinned Qwen2.5-0.5B-Instruct directory",
    )
    parser.add_argument(
        "--qwen-eval",
        type=Path,
        default=Path("target/release/examples/qwen_eval.exe"),
        help="Path to compiled FERRUM qwen_eval executable",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("tests/fixtures/p03_qwen2_verification_summary.json"),
        help="Where to write the compact JSON verification summary",
    )
    parser.add_argument("--skip-cpu-f32", action="store_true")
    parser.add_argument("--skip-cuda", action="store_true")
    args = parser.parse_args()

    model_dir = args.model.resolve()
    exe = args.qwen_eval.resolve()
    assert model_dir.is_dir(), f"Model directory not found: {model_dir}"
    assert exe.is_file(), f"qwen_eval binary not found: {exe}"

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    eos_ids = [151645, 151643]

    # ------------------------------------------------------------------
    # 1. Tokenization & Chat Template Parity
    # ------------------------------------------------------------------
    print("=== 1. Chat Template & Tokenization Parity ===")
    chat_cases = [
        {"name": "default_system_short", "system": None, "prompt": "What is the capital of France?"},
        {"name": "custom_system_math", "system": "Answer with a single number.", "prompt": "What is 17 + 25?"},
        {"name": "raw_short", "raw": True, "prompt": "The capital of France is"},
        {
            "name": "raw_longer_technical",
            "raw": True,
            "prompt": "In CUDA programming, a warp consists of 32 threads executing in lockstep on a Streaming Multiprocessor. The main purpose of shared memory is",
        },
    ]
    tok_results = []
    for case in chat_cases:
        if case.get("raw"):
            hf_ids = tokenizer.encode(case["prompt"], add_special_tokens=False)
            fe = run_qwen_eval(exe, ["--mode", "tokenize", "--model", str(model_dir), "--prompt", case["prompt"]])
        else:
            msgs = []
            if case["system"] is not None:
                msgs.append({"role": "system", "content": case["system"]})
            msgs.append({"role": "user", "content": case["prompt"]})
            hf_prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            hf_ids = tokenizer.encode(hf_prompt, add_special_tokens=True)
            cmd = ["--mode", "tokenize", "--model", str(model_dir), "--chat", "--prompt", case["prompt"]]
            if case["system"] is not None:
                cmd += ["--system", case["system"]]
            fe = run_qwen_eval(exe, cmd)

        exact_match = fe["token_ids"] == hf_ids
        print(f"  {case['name']}: len={len(hf_ids)} exact_token_match={exact_match}")
        if not exact_match:
            raise AssertionError(f"Token mismatch on {case['name']}: ferrum={fe['token_ids']} vs hf={hf_ids}")
        tok_results.append({"name": case["name"], "token_count": len(hf_ids), "exact_match": exact_match, "token_ids": hf_ids})

    # ------------------------------------------------------------------
    # 2. Layer-by-Layer & Full-Vocab Logits Comparison (HF FP32 & HF BF16)
    # ------------------------------------------------------------------
    print("\n=== 2. Layer-by-Layer & Logits Differential Verification ===")
    trace_prompt = "The capital of France is"
    trace_tokens = tokenizer.encode(trace_prompt, add_special_tokens=False)
    tokens_csv = ",".join(str(t) for t in trace_tokens)

    print("  Loading HF Transformers Qwen2ForCausalLM (FP32 CPU reference)...")
    hf_model_f32 = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, dtype=torch.float32
    ).eval()
    hf_trace_f32 = run_hf_trace(hf_model_f32, trace_tokens, "cpu")
    hf_top5_f32 = [int(i) for i in np.argsort(-hf_trace_f32["logits_last"])[:5]]
    hf_margin_f32 = float(
        hf_trace_f32["logits_last"][hf_top5_f32[0]] - hf_trace_f32["logits_last"][hf_top5_f32[1]]
    )
    print(f"  HF FP32 top-5 tokens: {hf_top5_f32} (top1='{tokenizer.decode([hf_top5_f32[0]])}', margin={hf_margin_f32:.4f})")

    hf_trace_bf16 = None
    if torch.cuda.is_available() and not args.skip_cuda:
        print("  Loading HF Transformers Qwen2ForCausalLM (BF16 CUDA peer)...")
        hf_model_bf16 = AutoModelForCausalLM.from_pretrained(
            str(model_dir), local_files_only=True, dtype=torch.bfloat16
        ).to("cuda").eval()
        hf_trace_bf16 = run_hf_trace(hf_model_bf16, trace_tokens, "cuda")
        hf_top5_bf16 = [int(i) for i in np.argsort(-hf_trace_bf16["logits_last"])[:5]]
        print(f"  HF BF16 top-5 tokens: {hf_top5_bf16}")
        del hf_model_bf16
        torch.cuda.empty_cache()

    backends_to_test: list[tuple[str, str]] = []
    if not args.skip_cpu_f32:
        backends_to_test.append(("cpu", "f32"))
    if not args.skip_cuda:
        backends_to_test.extend([("cuda", "f32"), ("cuda", "bf16"), ("cuda", "f16")])

    trace_summary: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        for backend, dtype in backends_to_test:
            label = f"{backend}-{dtype}"
            logits_file = Path(tmpdir) / f"logits_{label}.bin"
            fe_tr = run_qwen_eval(
                exe,
                [
                    "--mode",
                    "trace",
                    "--model",
                    str(model_dir),
                    "--backend",
                    backend,
                    "--dtype",
                    dtype,
                    "--tokens",
                    tokens_csv,
                    "--dump-logits-f32",
                    str(logits_file),
                ],
            )
            fe_logits = np.fromfile(logits_file, dtype=np.float32)
            emb_diff = diff_stats(np.array(fe_tr["embedding_last_token"]), hf_trace_f32["embedding_last"])
            layer0_diff = diff_stats(np.array(fe_tr["layer_last_token"][0]), hf_trace_f32["layers_last"][0])
            layer11_diff = diff_stats(np.array(fe_tr["layer_last_token"][11]), hf_trace_f32["layers_last"][11])
            layer23_diff = diff_stats(np.array(fe_tr["layer_last_token"][23]), hf_trace_f32["layers_last"][23])
            fnorm_diff = diff_stats(np.array(fe_tr["final_norm_last_token"]), hf_trace_f32["final_norm_last"])
            logits_vs_f32 = diff_stats(fe_logits, hf_trace_f32["logits_last"])

            fe_top5 = [int(pair[0]) for pair in fe_tr["top10_logits"][:5]]
            entry: dict[str, Any] = {
                "device": fe_tr["device"],
                "weight_vram_bytes": fe_tr["weight_vram_bytes"],
                "top5_tokens": fe_top5,
                "top1_matches_hf_f32": fe_top5[0] == hf_top5_f32[0],
                "top5_matches_hf_f32": fe_top5 == hf_top5_f32,
                "embedding_vs_hf_f32": emb_diff,
                "layer0_vs_hf_f32": layer0_diff,
                "layer11_vs_hf_f32": layer11_diff,
                "layer23_vs_hf_f32": layer23_diff,
                "final_norm_vs_hf_f32": fnorm_diff,
                "logits_vs_hf_f32": logits_vs_f32,
            }
            if dtype == "bf16" and hf_trace_bf16 is not None:
                entry["layer23_vs_hf_bf16"] = diff_stats(
                    np.array(fe_tr["layer_last_token"][23]), hf_trace_bf16["layers_last"][23]
                )
                entry["logits_vs_hf_bf16"] = diff_stats(fe_logits, hf_trace_bf16["logits_last"])

            trace_summary[label] = entry
            print(
                f"  [{label}] top1_match={entry['top1_matches_hf_f32']} "
                f"top5_match={entry['top5_matches_hf_f32']} "
                f"layer0_max={layer0_diff['max_abs_diff']:.3e} "
                f"layer23_max={layer23_diff['max_abs_diff']:.3e} "
                f"logits_max={logits_vs_f32['max_abs_diff']:.3e} "
                f"logits_cos={logits_vs_f32['cosine_sim']:.7f}"
            )
            if "logits_vs_hf_bf16" in entry:
                print(
                    f"           vs HF BF16: layer23_max={entry['layer23_vs_hf_bf16']['max_abs_diff']:.3e} "
                    f"logits_max={entry['logits_vs_hf_bf16']['max_abs_diff']:.3e} "
                    f"logits_cos={entry['logits_vs_hf_bf16']['cosine_sim']:.7f}"
                )

    # ------------------------------------------------------------------
    # 3. Multi-Step Greedy Generation Agreement (Short, Longer, Chat Template)
    # ------------------------------------------------------------------
    print("\n=== 3. Multi-Step Greedy Generation Agreement ===")
    gen_prompts = [
        {"name": "short_capital", "raw": True, "prompt": "The capital of France is", "max_tokens": 12},
        {
            "name": "medium_cuda",
            "raw": True,
            "prompt": "In CUDA programming, a warp consists of 32 threads executing in lockstep on a Streaming Multiprocessor. The main purpose of shared memory is",
            "max_tokens": 16,
        },
        {
            "name": "chat_math",
            "raw": False,
            "system": "You are a concise assistant.",
            "prompt": "What is 2 + 2?",
            "max_tokens": 16,
        },
    ]

    gen_summary: list[dict[str, Any]] = []
    for gp in gen_prompts:
        if gp["raw"]:
            prompt_ids = tokenizer.encode(gp["prompt"], add_special_tokens=False)
        else:
            msgs = [
                {"role": "system", "content": gp["system"]},
                {"role": "user", "content": gp["prompt"]},
            ]
            hf_fmt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            prompt_ids = tokenizer.encode(hf_fmt, add_special_tokens=True)

        hf_gen = run_hf_greedy(hf_model_f32, prompt_ids, gp["max_tokens"], eos_ids, "cpu")
        hf_text = tokenizer.decode(hf_gen["generated_tokens"], skip_special_tokens=True)

        p_csv = ",".join(str(t) for t in prompt_ids)
        per_backend: dict[str, Any] = {}
        # Verify on CUDA F32, CUDA BF16, CUDA F16 (plus CPU F32 on short prompt so oracle stays fast).
        eval_list = [("cuda", "f32"), ("cuda", "bf16"), ("cuda", "f16")] if not args.skip_cuda else []
        if not args.skip_cpu_f32 and gp["name"] == "short_capital":
            eval_list.insert(0, ("cpu", "f32"))

        for backend, dtype in eval_list:
            label = f"{backend}-{dtype}"
            fe_gen = run_qwen_eval(
                exe,
                [
                    "--mode",
                    "generate",
                    "--model",
                    str(model_dir),
                    "--backend",
                    backend,
                    "--dtype",
                    dtype,
                    "--tokens",
                    p_csv,
                    "--max-tokens",
                    str(gp["max_tokens"]),
                    "--temperature",
                    "0.0",
                ],
            )
            exact = fe_gen["generated_tokens"] == hf_gen["generated_tokens"]
            first_diff = next(
                (i for i, (a, b) in enumerate(zip(fe_gen["generated_tokens"], hf_gen["generated_tokens"])) if a != b),
                None,
            )
            per_backend[label] = {
                "exact_token_match": exact,
                "first_diff_step": first_diff,
                "generated_tokens": fe_gen["generated_tokens"],
                "decoded_text": fe_gen["decoded_text"],
                "stop_reason": fe_gen["stop_reason"],
                "prefill_ms": round(fe_gen["prefill_ms"], 3),
                "ttft_ms": round(fe_gen["ttft_ms"], 3),
                "tpot_ms": round(fe_gen["tpot_ms"], 3),
                "decode_tokens_per_sec": round(fe_gen["decode_tokens_per_sec"], 2),
                "weight_vram_bytes": fe_gen["weight_vram_bytes"],
                "kv_cache_bytes": fe_gen["kv_cache_bytes"],
            }
            print(
                f"  [{gp['name']}] {label}: exact_match={exact} first_diff={first_diff} "
                f"ttft={fe_gen['ttft_ms']:.2f}ms tpot={fe_gen['tpot_ms']:.2f}ms "
                f"({fe_gen['decode_tokens_per_sec']:.1f} tok/s) text={fe_gen['decoded_text']!r}"
            )

        gen_summary.append(
            {
                "name": gp["name"],
                "prompt_token_count": len(prompt_ids),
                "hf_f32_generated_tokens": hf_gen["generated_tokens"],
                "hf_f32_decoded_text": hf_text,
                "hf_f32_min_logit_margin": round(hf_gen["min_logit_margin"], 4),
                "backends": per_backend,
            }
        )

    summary = {
        "model_repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "pinned_revision": PINNED_REVISION,
        "license": "Apache-2.0",
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__,
        "tokenization_parity": tok_results,
        "trace_prompt": trace_prompt,
        "trace_tokens": trace_tokens,
        "hf_f32_top5_tokens": hf_top5_f32,
        "hf_f32_top1_margin": round(hf_margin_f32, 6),
        "trace_comparison": trace_summary,
        "greedy_generation": gen_summary,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved verification summary to: {args.output_json}")

    # Hard assertions for the P03 Gate:
    for label in ["cpu-f32", "cuda-f32"]:
        if label in trace_summary:
            tr = trace_summary[label]
            assert tr["top1_matches_hf_f32"], f"{label} top-1 token disagreed with HF FP32!"
            assert tr["logits_vs_hf_f32"]["max_abs_diff"] < 1e-2, (
                f"{label} logits max_abs_diff too high: {tr['logits_vs_hf_f32']}"
            )
            assert tr["logits_vs_hf_f32"]["cosine_sim"] > 0.99999, (
                f"{label} logits cosine sim too low: {tr['logits_vs_hf_f32']}"
            )
    for g in gen_summary:
        for label in ["cpu-f32", "cuda-f32"]:
            if label in g["backends"]:
                assert g["backends"][label]["exact_token_match"], (
                    f"{label} greedy generation disagreed on {g['name']}: "
                    f"ferrum={g['backends'][label]['generated_tokens']} vs hf={g['hf_f32_generated_tokens']}"
                )
    print("ALL P03 DIFFERENTIAL ORACLE GATES PASSED!")


if __name__ == "__main__":
    main()
