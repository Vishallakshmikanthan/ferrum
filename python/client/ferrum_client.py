"""FERRUM OpenAI-compatible Python client example and automated smoke test.

Demonstrates calling a local `ferrum serve` instance using the official `openai`
Python SDK (`non-stream` and `stream=True`) plus `/health`, `/ready`, `/v1/models`,
`/metrics`, and unsupported-parameter validation checks.

Note: Python is strictly an optional HTTP client / test oracle, never part of
FERRUM's inference runtime path.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

from openai import BadRequestError, OpenAI


def http_get(url: str) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, resp.read().decode("utf-8")


def run_smoke_test(base_url: str, api_key: str, model: str) -> None:
    root = base_url.rstrip("/")
    v1_url = f"{root}/v1"

    print(f"=== FERRUM OpenAI-Compatible Client Smoke Test ({root}) ===")

    # 1. /health and /ready
    st, health_body = http_get(f"{root}/health")
    assert st == 200, f"/health returned {st}"
    print(f"[PASS] GET /health -> {health_body}")

    st, ready_body = http_get(f"{root}/ready")
    assert st == 200, f"/ready returned {st}: {ready_body}"
    print(f"[PASS] GET /ready  -> {ready_body}")

    # 2. Official OpenAI Python SDK client
    client = OpenAI(base_url=v1_url, api_key=api_key)

    models = client.models.list()
    model_ids = [m.id for m in models.data]
    assert model in model_ids, f"expected model {model!r} in {model_ids}"
    print(f"[PASS] GET /v1/models -> {model_ids}")

    # 3. Non-streaming chat completion
    non_stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Answer concisely."},
            {"role": "user", "content": "What is 2 + 2?"},
        ],
        max_tokens=24,
        temperature=0.0,
        stream=False,
    )
    msg = non_stream.choices[0].message.content or ""
    finish = non_stream.choices[0].finish_reason
    assert len(msg.strip()) > 0, "empty non-stream completion"
    assert finish in ("stop", "length"), f"unexpected finish_reason: {finish}"
    print(
        f"[PASS] POST /v1/chat/completions (non-stream) finish_reason={finish} "
        f"usage=({non_stream.usage.prompt_tokens}p/{non_stream.usage.completion_tokens}c) "
        f"text={msg!r}"
    )

    # 4. Streaming SSE chat completion
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": "Explain what a CUDA warp is in one short sentence."}
        ],
        max_tokens=48,
        temperature=0.0,
        stream=True,
    )
    pieces: list[str] = []
    stream_finish: str | None = None
    chunk_count = 0
    for chunk in stream:
        chunk_count += 1
        choice = chunk.choices[0]
        if choice.delta.content:
            pieces.append(choice.delta.content)
        if choice.finish_reason is not None:
            stream_finish = choice.finish_reason

    streamed_text = "".join(pieces)
    assert chunk_count >= 2, f"expected >=2 SSE chunks, got {chunk_count}"
    assert len(streamed_text.strip()) > 0, "empty streamed completion"
    assert stream_finish in ("stop", "length"), f"missing terminal finish_reason: {stream_finish}"
    print(
        f"[PASS] POST /v1/chat/completions (stream=True) chunks={chunk_count} "
        f"finish_reason={stream_finish} text={streamed_text!r}"
    )

    # 5. Unsupported OpenAI parameter (`tools`) must return HTTP 400 cleanly
    try:
        client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "noop", "parameters": {}}}],
        )
        raise AssertionError("expected 400 BadRequestError for unsupported `tools` parameter")
    except BadRequestError as exc:
        assert exc.status_code == 400
        print(f"[PASS] Unsupported `tools` rejected with HTTP 400: {exc.message}")

    # 6. /metrics Prometheus check & active_requests == 0
    st, metrics_body = http_get(f"{root}/metrics")
    assert st == 200
    assert "ferrum_active_requests 0" in metrics_body, (
        f"expected ferrum_active_requests 0 in /metrics:\n{metrics_body}"
    )
    print("[PASS] GET /metrics verified Prometheus format and ferrum_active_requests == 0")
    print("=== ALL OPENAI-COMPATIBLE CLIENT SMOKE CHECKS PASSED ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="FERRUM OpenAI-compatible Python client")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="Server base URL")
    parser.add_argument("--api-key", default="local", help="API key (if server enabled auth)")
    parser.add_argument("--model", default="ferrum-local", help="Model ID or alias")
    parser.add_argument("--prompt", default="Hello! Introduce yourself in one sentence.")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Run full P04 API smoke test")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test(args.url, args.api_key, args.model)
        return

    client = OpenAI(base_url=f"{args.url.rstrip('/')}/v1", api_key=args.api_key)
    if args.no_stream:
        resp = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": args.prompt}],
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            stream=False,
        )
        print(resp.choices[0].message.content or "")
    else:
        stream = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": args.prompt}],
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            stream=True,
        )
        for chunk in stream:
            print(chunk.choices[0].delta.content or "", end="", flush=True)
        print()


if __name__ == "__main__":
    main()
