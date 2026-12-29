"""Tests for OpenAI server endpoints (/health, /v1/models, /props, /v1/chat/completions) & --preflight-json."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

from minicpm5.server import MiniCPM5ServerState, MockBackend, preflight, start_server


def _get_json(url: str) -> tuple[int, dict]:
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def _post_json(url: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def test_server_endpoints_and_sse_streaming():
    state = MiniCPM5ServerState(backend=MockBackend("minicpm5-test"))
    srv = start_server("127.0.0.1", 0, state)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"

    try:
        code, health = _get_json(f"{base}/health")
        assert code == 200
        assert health["status"] == "ok"
        assert health["engine"] == "minicpm5-fast"

        code, models = _get_json(f"{base}/v1/models")
        assert code == 200
        assert models["data"][0]["id"] == "minicpm5-test"

        code, props = _get_json(f"{base}/props")
        assert code == 200
        assert props["spec"] == "dspark"

        # Non-streaming chat with thinking enabled
        code, resp = _post_json(
            f"{base}/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": True, "stream": False},
        )
        assert code == 200
        msg = resp["choices"][0]["message"]
        assert msg["reasoning_content"] == "step 1."
        assert msg["content"] == "Hello from MiniCPM5!"
        assert resp["timings"]["predicted_n"] > 0
        assert resp["usage"]["total_tokens"] > 0

        # SSE streaming chat with stream_options.include_usage
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "enable_thinking": False,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        events = []
        saw_done = False
        with urllib.request.urlopen(req, timeout=5) as r:
            for raw in r:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                body = line[6:]
                if body == "[DONE]":
                    saw_done = True
                    break
                events.append(json.loads(body))
        assert saw_done
        text = "".join((e["choices"][0]["delta"].get("content") or "") for e in events)
        assert text == "Hello from MiniCPM5!"
        assert "usage" in events[-1]
        assert "timings" in events[-1]
    finally:
        srv.shutdown()
        srv.server_close()


def test_preflight_json_contract_and_cli():
    # Pure function tests
    ok = preflight(
        ctx=16384,
        cap_mib=8192,
        expert_budget_mb=5500,
        ssd_embed=True,
        ram_b=16 * 2**30,
        wired_b=4 * 2**30,
    )
    assert ok["ok"] is True
    assert ok["engine"] == "minicpm5-fast"
    assert ok["ssd_embed"] is True

    refused = preflight(
        ctx=16384,
        cap_mib=8192,
        expert_budget_mb="full",
        ssd_embed=False,
        ram_b=16 * 2**30,
        wired_b=9 * 2**30,
    )
    assert refused["ok"] is False

    # CLI --preflight-json invocation (python -I direct script execution)
    root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            str(root / "minicpm5" / "server.py"),
            "--preflight-json",
            "--mock",
            "--expert-budget-mb",
            "5500",
        ],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    assert proc.returncode in (0, 3)
    parsed = json.loads(proc.stdout.strip())
    assert parsed["engine"] == "minicpm5-fast"
    assert "need_mib" in parsed and "budget_mib" in parsed
