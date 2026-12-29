"""OpenAI-compatible server for MiniCPM5-15B-A2.5B (`minicpm5-fast`), matching Qwenara Studio's
`mlx-python` contract.

    ~/.local/bonsai-venv/bin/python -I -m minicpm5.server \
        --model ~/models/MiniCPM5-15B-A2.5B-Unbound-MLX \
        --dspark ~/models/MiniCPM5-15B-A2.5B-DSpark-4bit \
        --port 8115 --ctx 16384 --expert-budget-mb 5500

    ... --preflight-json     memory check only: one JSON line, exit 0 if fits else 3

Endpoints:
  - GET  /health               (503 while loading, 200 JSON when ready)
  - GET  /v1/models            (OpenAI model listing)
  - GET  /props                (ctx, kv_mode, spec_mode, LES stats, memory telemetry)
  - POST /v1/chat/completions  (SSE streaming & JSON; temperature, top_p, top_k, max_tokens,
                                stop, seed, stream_options.include_usage, enable_thinking,
                                <think> splitting into reasoning_content + content, usage + timings)
"""
from __future__ import annotations

import argparse
import json
import queue
import secrets
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

if __package__ in (None, ""):
    _ROOT = Path(__file__).resolve().parent.parent
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    __package__ = "minicpm5"

from .guard import (
    DEFAULT_CACHE_MB,
    RESERVE_GIB,
    cap_cache,
    phys_footprint_mb,
    pressure,
    ram_bytes,
    red_only_watchdog,
    start_watchdog,
    wired_bytes,
)

ENGINE_ID = "minicpm5-fast"
DEFAULT_MODEL = "~/models/MiniCPM5-15B-A2.5B-MLX"
DEFAULT_DSPARK = "~/models/MiniCPM5-15B-A2.5B-DSpark-4bit"
_PKG_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HOT_PLAN = _PKG_ROOT / "hot_experts_stock.json"
DEFAULT_DRAFT_VOCAB = _PKG_ROOT / "draft_vocab_96k.json"
DEFAULT_CTX = 16384
DEFAULT_CAP_MIB = 6400
# Footprint breakdown for MiniCPM5-15B-A2.5B-MLX (4-bit g128 + Q8 lm_head + SSDEmbedding):
#   Non-expert weights (Q8 lm_head 284 MB + dense L0 + attn + shared + routers) ≈ 850 MB
#   embed_tokens streamed via SSDEmbedding ≈ 16 MB LRU (saves 535 MB!)
#   4,320 routed experts total ≈ 6,885 MB (or capped by --expert-budget-mb, e.g. 4450 MB on 16 GB)
NON_EXPERT_BYTES_FALLBACK = 900 * 2**20
EMBED_BYTES_FALLBACK = 535 * 2**20
EXPERTS_BYTES_FALLBACK = 6_885 * 2**20
DSPARK_4BIT_BYTES_FALLBACK = 340 * 2**20
KV_BYTES_PER_TOK_FP16 = 28 * 2 * 128 * 2 * 2   # 28,672 B/tok (28 KiB/tok)
KV_BYTES_PER_TOK_Q8 = 28 * 2 * (128 + 8) * 2   # ~15,232 B/tok
WORK_BYTES = 384 * 2**20
RESERVE_MIB = int(RESERVE_GIB * 1024)


def _mib(b: int) -> int:
    return (int(b) + 2**20 - 1) // 2**20


def estimate_weights_bytes(
    model_dir: Path | None,
    dspark_dir: Path | None,
    *,
    ssd_embed: bool = True,
    expert_budget_mb: int | str = "auto",
) -> tuple[int, int]:
    """Return `(target_ram_bytes, draft_ram_bytes)` accounting for SSDEmbedding and LES cap."""
    if expert_budget_mb not in ("auto", "full", None):
        exp_b = min(EXPERTS_BYTES_FALLBACK, int(expert_budget_mb) * 2**20)
    else:
        exp_b = EXPERTS_BYTES_FALLBACK
    emb_b = 16 * 2**20 if ssd_embed else EMBED_BYTES_FALLBACK
    w_b = NON_EXPERT_BYTES_FALLBACK + emb_b + exp_b

    # If model dir exists and total disk weight is smaller (e.g. tiny test model), use actual size
    if model_dir is not None and model_dir.exists():
        disk_b = sum(p.stat().st_size for p in model_dir.glob("*.safetensors"))
        if 0 < disk_b < w_b:
            w_b = disk_b

    d_b = 0
    if dspark_dir is not None:
        if dspark_dir.exists():
            d_disk = sum(p.stat().st_size for p in dspark_dir.glob("*.safetensors"))
            d_b = d_disk if d_disk > 0 else DSPARK_4BIT_BYTES_FALLBACK
        else:
            d_b = DSPARK_4BIT_BYTES_FALLBACK
    return w_b, d_b


def preflight(
    *,
    ctx: int = DEFAULT_CTX,
    cap_mib: int = DEFAULT_CAP_MIB,
    model_dir: Path | None = None,
    dspark_dir: Path | None = None,
    ssd_embed: bool = True,
    expert_budget_mb: int | str = "auto",
    kv_bits: int = 16,
    ram_b: int | None = None,
    wired_b: int | None = None,
) -> dict[str, Any]:
    """Studio-compatible memory preflight check."""
    ram_b = ram_bytes() if ram_b is None else int(ram_b)
    wired_b = wired_bytes() if wired_b is None else int(wired_b)
    room_b = ram_b - wired_b - RESERVE_MIB * 2**20

    kv_per_tok = KV_BYTES_PER_TOK_Q8 if kv_bits == 8 else KV_BYTES_PER_TOK_FP16
    kv_b = int(ctx) * kv_per_tok

    eff_budget = expert_budget_mb
    if eff_budget == "auto":
        # Pick LES budget automatically if full resident exceeds cap_mib or room_b
        w_full, d_b = estimate_weights_bytes(model_dir, dspark_dir, ssd_embed=ssd_embed, expert_budget_mb="full")
        if w_full + d_b + kv_b + WORK_BYTES > min(room_b, cap_mib * 2**20):
            avail_exp_b = min(room_b, cap_mib * 2**20) - (NON_EXPERT_BYTES_FALLBACK + (16 * 2**20 if ssd_embed else EMBED_BYTES_FALLBACK) + d_b + kv_b + WORK_BYTES)
            if avail_exp_b >= 2048 * 2**20:
                eff_budget = int(avail_exp_b // 2**20)

    w_b, d_b = estimate_weights_bytes(model_dir, dspark_dir, ssd_embed=ssd_embed, expert_budget_mb=eff_budget)
    need_b = w_b + d_b + kv_b + WORK_BYTES
    mlx_b = w_b + d_b + kv_b

    reason = ""
    if need_b > room_b:
        reason = f"needs ~{_mib(need_b)} MiB but only {_mib(room_b)} MiB is safe to use. Lower --expert-budget-mb or --ctx."
    elif mlx_b > cap_mib * 2**20:
        reason = f"weights + draft + KV (~{_mib(mlx_b)} MiB) exceed --mlx-cap-mb {cap_mib} MiB."

    return {
        "ok": not reason,
        "engine": ENGINE_ID,
        "ram_mib": _mib(ram_b),
        "wired_mib": _mib(wired_b),
        "budget_mib": _mib(room_b),
        "need_mib": _mib(need_b),
        "w_mib": _mib(w_b),
        "draft_mib": _mib(d_b),
        "kv_mib": _mib(kv_b),
        "work_mib": _mib(WORK_BYTES),
        "ctx": int(ctx),
        "kv_bits": int(kv_bits),
        "ssd_embed": bool(ssd_embed),
        "expert_budget_mb": eff_budget,
        "spec": "dspark" if dspark_dir is not None else "none",
        "mlx_cap_mib": int(cap_mib),
        "fit": "ok" if not reason else "refused",
        "reason": reason,
    }


def wants_thinking(req: dict[str, Any]) -> bool:
    if isinstance(req.get("enable_thinking"), bool):
        return req["enable_thinking"]
    kw = req.get("chat_template_kwargs")
    if isinstance(kw, dict) and isinstance(kw.get("enable_thinking"), bool):
        return kw["enable_thinking"]
    if isinstance(req.get("think"), bool):
        return req["think"]
    effort = req.get("reasoning_effort")
    if isinstance(effort, str) and effort.strip():
        return effort.strip().lower() not in ("none", "off", "minimal")
    return True


class ThinkSplitter:
    """Split streamed text into `reasoning` and `content` segments across `<think>...</think>`."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self, thinking: bool):
        self.in_think = bool(thinking)
        self.buf = ""

    def feed(self, text: str) -> list[tuple[str, str]]:
        self.buf += text
        out: list[tuple[str, str]] = []
        while self.buf:
            tag = self.CLOSE if self.in_think else self.OPEN
            i = self.buf.find(tag)
            if i >= 0:
                if i:
                    out.append(("reasoning" if self.in_think else "content", self.buf[:i]))
                self.buf = self.buf[i + len(tag) :]
                self.in_think = (not self.in_think) if tag == self.CLOSE else True
                if tag == self.CLOSE:
                    self.buf = self.buf.lstrip("\n")
                continue
            keep = next(
                (k for k in range(min(len(tag) - 1, len(self.buf)), 0, -1) if tag.startswith(self.buf[-k:])),
                0,
            )
            emit, self.buf = self.buf[: len(self.buf) - keep], self.buf[len(self.buf) - keep :]
            if emit:
                out.append(("reasoning" if self.in_think else "content", emit))
            break
        return [(k, t) for k, t in out if t]

    def flush(self) -> list[tuple[str, str]]:
        rest, self.buf = self.buf, ""
        return [("reasoning" if self.in_think else "content", rest)] if rest else []


@dataclass
class StreamChunk:
    text: str = ""
    prompt_tokens: int = 0
    gen_tokens: int = 0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    accept_len: float = 1.0
    finish_reason: str | None = None


class MockBackend:
    """Zero-RAM deterministic backend for fast HTTP/SSE contract tests."""

    def __init__(self, model_id: str = "minicpm5-15b-a2.5b-mock"):
        self.model_id = model_id
        self.ctx = DEFAULT_CTX
        self.kv_bits = 16
        self.spec_mode = "dspark"
        self.load_info = {"mock": True, "ssd_embed": True, "les": {"fully_resident": False, "slots_per_layer": 120}}

    def stream_chat(self, req: dict[str, Any]) -> Iterator[StreamChunk]:
        messages = req.get("messages") or []
        thinking = wants_thinking(req)
        max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 64)
        pieces = (
            ["step ", "1.", "</think>\n", "Hello ", "from ", "MiniCPM5!"]
            if thinking
            else ["Hello ", "from ", "MiniCPM5!"]
        )
        pieces = pieces[: max(1, max_tokens)]
        t0 = time.perf_counter()
        prompt_toks = max(1, sum(len(str(m.get("content", "")).split()) for m in messages))
        for i, p in enumerate(pieces, 1):
            yield StreamChunk(
                text=p,
                prompt_tokens=prompt_toks,
                gen_tokens=i,
                prefill_ms=2.0,
                decode_ms=max((time.perf_counter() - t0) * 1000.0, 0.1),
                accept_len=3.5,
                finish_reason="stop" if i == len(pieces) else None,
            )


class RealBackend:
    """Live MLX MiniCPM5-15B-A2.5B (+ optional DSpark drafter) backend."""

    def __init__(
        self,
        model_dir: Path,
        dspark_dir: Path | None,
        *,
        ctx: int = DEFAULT_CTX,
        kv_bits: int = 16,
        ssd_embed: bool = True,
        expert_budget_mb: int | str = "auto",
        confidence_threshold: float = 0.20,
        kl_mu: float | None = 0.9,
        model_id: str | None = None,
        lora_paths: list[str] | None = None,
        lm_head_bits: int = 8,
        draft_lm_head_bits: int | None = 4,
        draft_vocab: str | Path | None = None,
        hot_plan: str | Path | None = None,
        front_loaded: bool = True,
        expert_tau: float = 1.0,
        renorm_dropped: bool = True,
    ):
        from transformers import AutoTokenizer
        from .model import load_fast
        from .spec.dspark import load_dspark

        self.model_dir = model_dir
        self.dspark_dir = dspark_dir
        self.ctx = int(ctx)
        self.kv_bits = int(kv_bits)
        self.confidence_threshold = float(confidence_threshold)
        self.kl_mu = kl_mu
        self.model_id = model_id or model_dir.name
        self.spec_mode = "dspark" if dspark_dir is not None else "none"

        eff_hot = hot_plan if hot_plan is not None else (DEFAULT_HOT_PLAN if DEFAULT_HOT_PLAN.exists() else None)
        eff_dv = draft_vocab if draft_vocab is not None else (DEFAULT_DRAFT_VOCAB if DEFAULT_DRAFT_VOCAB.exists() else None)

        self.model, self.tokenizer = load_fast(
            model_dir,
            ssd_embed=ssd_embed,
            expert_budget_mb=expert_budget_mb,
            fuse=True,
            lm_head_bits=lm_head_bits,
            lora_paths=lora_paths or None,
            hot_plan=eff_hot,
            front_loaded=front_loaded,
            expert_tau=expert_tau,
            renorm_dropped=renorm_dropped,
        )
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        self.load_info = getattr(self.model, "load_info", {})
        self.drafter = (
            load_dspark(
                dspark_dir,
                target_model=self.model,
                draft_lm_head_bits=draft_lm_head_bits,
                draft_vocab=eff_dv,
            )
            if dspark_dir is not None
            else None
        )

    def _encode_messages(self, messages: list[dict[str, Any]], enable_thinking: bool) -> list[int]:
        if getattr(self.tokenizer, "chat_template", None):
            try:
                ids = self.tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                    tokenize=True,
                )
            except TypeError:
                ids = self.tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                )
            if isinstance(ids, dict) and "input_ids" in ids:
                ids = ids["input_ids"]
            elif hasattr(ids, "input_ids"):
                ids = ids.input_ids
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            return [int(x) for x in ids]
        joined = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant:"
        return [int(x) for x in self.tokenizer.encode(joined)]

    def stream_chat(self, req: dict[str, Any]) -> Iterator[StreamChunk]:
        from .spec.dspark import generate_dspark, generate_plain

        messages = req.get("messages") or []
        thinking = wants_thinking(req)
        prompt_ids = self._encode_messages(messages, enable_thinking=thinking)
        max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 1024)
        temperature = float(req.get("temperature") if req.get("temperature") is not None else 0.7)
        top_p = float(req.get("top_p") if req.get("top_p") is not None else 0.95)
        top_k = int(req.get("top_k") if req.get("top_k") is not None else 20)
        seed = int(req.get("seed") if req.get("seed") is not None else 42)
        stops = req.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]

        eos = set(self.model.config.eos_token_ids)
        for tok_str in ("<|im_end|>", "<|endoftext|>", "</s>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                eos.add(tid)

        out_q: queue.Queue[StreamChunk | None] = queue.Queue()
        emitted_ids: list[int] = []
        emitted_text = ""

        def _on_token(tid: int) -> None:
            nonlocal emitted_text
            if tid in eos:
                return
            emitted_ids.append(tid)
            full = self.tokenizer.decode(emitted_ids, skip_special_tokens=False)
            delta = full[len(emitted_text) :]
            emitted_text = full
            if delta:
                out_q.put(
                    StreamChunk(
                        text=delta,
                        prompt_tokens=len(prompt_ids),
                        gen_tokens=len(emitted_ids),
                    )
                )

        if self.drafter is not None:
            stats = generate_dspark(
                self.model,
                self.drafter,
                prompt_ids,
                max_new_tokens=max_tokens,
                confidence_threshold=self.confidence_threshold,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                kl_mu=self.kl_mu,
                eos_ids=eos,
                seed=seed,
                kv_bits=self.kv_bits,
                on_token=_on_token,
            )
        else:
            stats = generate_plain(
                self.model,
                prompt_ids,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_ids=eos,
                seed=seed,
                kv_bits=self.kv_bits,
                on_token=_on_token,
            )

        while not out_q.empty():
            yield out_q.get_nowait()

        yield StreamChunk(
            text="",
            prompt_tokens=stats.prompt_tokens,
            gen_tokens=stats.gen_tokens,
            prefill_ms=stats.prefill_s * 1000.0,
            decode_ms=stats.decode_s * 1000.0,
            accept_len=stats.mean_accept_len,
            finish_reason=stats.finish_reason,
        )


class MiniCPM5ServerState:
    def __init__(self, backend: Any | None = None):
        self.backend = backend
        self.ready = backend is not None
        self.error: str | None = None
        self.lock = threading.Lock()


def make_handler(state: MiniCPM5ServerState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path == "/health":
                if not state.ready or state.backend is None:
                    self._send_json(503, {"status": "loading", "error": state.error})
                    return
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "engine": ENGINE_ID,
                        "model": state.backend.model_id,
                        "phys_footprint_mb": round(phys_footprint_mb(), 1),
                        "pressure": pressure(),
                    },
                )
                return

            if path == "/v1/models":
                mid = state.backend.model_id if state.backend is not None else "loading"
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": mid, "object": "model", "owned_by": ENGINE_ID}],
                    },
                )
                return

            if path == "/props":
                b = state.backend
                if b is None:
                    self._send_json(503, {"status": "loading"})
                    return
                self._send_json(
                    200,
                    {
                        "engine": ENGINE_ID,
                        "model": b.model_id,
                        "n_ctx": b.ctx,
                        "kv_bits": b.kv_bits,
                        "spec": b.spec_mode,
                        "phys_footprint_mb": round(phys_footprint_mb(), 1),
                        "pressure": pressure(),
                        "load_info": b.load_info,
                    },
                )
                return

            self._send_json(404, {"error": f"not found: {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?")[0]
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": f"not found: {path}"})
                return
            if not state.ready or state.backend is None:
                self._send_json(503, {"error": "model still loading"})
                return

            length = int(self.headers.get("Content-Length", "0") or 0)
            try:
                req = json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as e:
                self._send_json(400, {"error": f"invalid json: {e}"})
                return

            if not isinstance(req.get("messages"), list) or not req["messages"]:
                self._send_json(400, {"error": "messages must be a non-empty list"})
                return

            stream = bool(req.get("stream", False))
            include_usage = bool((req.get("stream_options") or {}).get("include_usage", False))
            thinking = wants_thinking(req)
            cid = f"chatcmpl-{secrets.token_hex(8)}"
            created = int(time.time())
            model_id = state.backend.model_id

            if not stream:
                splitter = ThinkSplitter(thinking)
                reasoning_parts: list[str] = []
                content_parts: list[str] = []
                last = StreamChunk()
                with state.lock:
                    for ch in state.backend.stream_chat(req):
                        if ch.text:
                            for kind, txt in splitter.feed(ch.text):
                                (reasoning_parts if kind == "reasoning" else content_parts).append(txt)
                        last = ch
                for kind, txt in splitter.flush():
                    (reasoning_parts if kind == "reasoning" else content_parts).append(txt)

                msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
                if reasoning_parts:
                    msg["reasoning_content"] = "".join(reasoning_parts)

                resp = {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "message": msg, "finish_reason": last.finish_reason or "stop"}],
                    "usage": {
                        "prompt_tokens": last.prompt_tokens,
                        "completion_tokens": last.gen_tokens,
                        "total_tokens": last.prompt_tokens + last.gen_tokens,
                    },
                    "timings": {
                        "prompt_n": last.prompt_tokens,
                        "prompt_ms": round(last.prefill_ms, 2),
                        "prompt_per_second": round(last.prompt_tokens / max(last.prefill_ms / 1000.0, 1e-6), 2),
                        "predicted_n": last.gen_tokens,
                        "predicted_ms": round(last.decode_ms, 2),
                        "predicted_per_second": round(last.gen_tokens / max(last.decode_ms / 1000.0, 1e-6), 2),
                        "mean_accept_len": round(last.accept_len, 3),
                    },
                }
                self._send_json(200, resp)
                return

            # SSE streaming
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def _send_sse(payload: Any) -> None:
                data = payload if isinstance(payload, str) else json.dumps(payload)
                self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                self.wfile.flush()

            splitter = ThinkSplitter(thinking)
            last = StreamChunk()
            with state.lock:
                for ch in state.backend.stream_chat(req):
                    last = ch
                    if ch.text:
                        for kind, txt in splitter.feed(ch.text):
                            delta = {"reasoning_content": txt} if kind == "reasoning" else {"content": txt}
                            _send_sse(
                                {
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                }
                            )
            for kind, txt in splitter.flush():
                delta = {"reasoning_content": txt} if kind == "reasoning" else {"content": txt}
                _send_sse(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                )

            final_ev: dict[str, Any] = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": last.finish_reason or "stop"}],
                "timings": {
                    "prompt_n": last.prompt_tokens,
                    "prompt_ms": round(last.prefill_ms, 2),
                    "predicted_n": last.gen_tokens,
                    "predicted_ms": round(last.decode_ms, 2),
                    "predicted_per_second": round(last.gen_tokens / max(last.decode_ms / 1000.0, 1e-6), 2),
                    "mean_accept_len": round(last.accept_len, 3),
                },
            }
            if include_usage:
                final_ev["usage"] = {
                    "prompt_tokens": last.prompt_tokens,
                    "completion_tokens": last.gen_tokens,
                    "total_tokens": last.prompt_tokens + last.gen_tokens,
                }
            _send_sse(final_ev)
            _send_sse("[DONE]")

    return Handler


def start_server(
    host: str,
    port: int,
    state: MiniCPM5ServerState,
) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), make_handler(state))
    return srv


def parse_expert_budget(val: str) -> int | str:
    v = val.strip().lower()
    if v in ("auto", "full"):
        return v
    return int(v)


def main() -> None:
    ap = argparse.ArgumentParser(description="MiniCPM5-15B-A2.5B fast MLX + Metal 4 OpenAI server")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Model directory (base or merged Unbound MLX)")
    ap.add_argument("--dspark", default="", help="Optional DSpark drafter directory (4-bit or BF16)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8115)
    ap.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    ap.add_argument("--mlx-cap-mb", type=int, default=DEFAULT_CAP_MIB)
    ap.add_argument("--cache-mb", type=int, default=DEFAULT_CACHE_MB)
    ap.add_argument("--kv-bits", type=int, choices=[8, 16], default=16)
    ap.add_argument("--expert-budget-mb", default="auto", help="'auto', 'full', or integer MiB (e.g. 5500)")
    ap.add_argument("--ssd-embed", action="store_true", default=True)
    ap.add_argument("--no-ssd-embed", dest="ssd_embed", action="store_false")
    ap.add_argument("--confidence-threshold", type=float, default=0.20)
    ap.add_argument("--kl-mu", type=float, default=0.9)
    ap.add_argument("--lora", action="append", default=[], help="Runtime in-RAM merged LoRA dir or .safetensors (repeatable, 0 extra disk/RAM)")
    ap.add_argument("--lm-head-bits", type=int, choices=[4, 8, 16], default=8)
    ap.add_argument("--draft-lm-head-bits", type=int, choices=[4, 8, 16], default=4)
    ap.add_argument("--draft-vocab", default="", help="Optional restricted draft vocab JSON (defaults to draft_vocab_96k.json)")
    ap.add_argument("--hot-plan", default="", help="Optional calibrated hot-experts JSON (defaults to hot_experts_stock.json)")
    ap.add_argument("--front-loaded", action="store_true", default=True)
    ap.add_argument("--no-front-loaded", dest="front_loaded", action="store_false")
    ap.add_argument("--expert-tau", type=float, default=1.0, help="LES cold-miss threshold (1.0 = Zero-Sync GPU LUT, 0.0 = exact SSD stream)")
    ap.add_argument("--renorm-dropped", action="store_true", default=True)
    ap.add_argument("--no-renorm-dropped", dest="renorm_dropped", action="store_false")
    ap.add_argument("--model-id", default="")
    ap.add_argument("--preflight-json", action="store_true", help="Print memory preflight JSON and exit")
    ap.add_argument("--mock", action="store_true", help="Run lightweight mock backend (no GPU weights)")
    args = ap.parse_args()

    model_dir = Path(args.model).expanduser()
    if args.dspark:
        dspark_dir = Path(args.dspark).expanduser()
    else:
        cand_dp = Path(DEFAULT_DSPARK).expanduser()
        dspark_dir = cand_dp if (not args.mock and cand_dp.exists()) else None
    budget = parse_expert_budget(args.expert_budget_mb)

    pf = preflight(
        ctx=args.ctx,
        cap_mib=args.mlx_cap_mb,
        model_dir=model_dir if not args.mock else None,
        dspark_dir=dspark_dir if not args.mock else None,
        ssd_embed=args.ssd_embed,
        expert_budget_mb=budget,
        kv_bits=args.kv_bits,
    )
    if args.preflight_json:
        print(json.dumps(pf), flush=True)
        sys.exit(0 if pf["ok"] else 3)

    if not args.mock:
        if not pf["ok"]:
            sys.exit(f"PREFLIGHT REFUSED: {pf['reason']}")
        cap_cache(mb=min(args.cache_mb, 64), limit_gb=args.mlx_cap_mb * 2**20 / 1e9)
        start_watchdog(warn_s=1.5, max_phys_gb=6.8)

    state = MiniCPM5ServerState(backend=MockBackend(args.model_id or "minicpm5-15b-a2.5b-mock") if args.mock else None)
    if not args.mock:
        t0 = time.perf_counter()
        backend = RealBackend(
            model_dir,
            dspark_dir,
            ctx=args.ctx,
            kv_bits=args.kv_bits,
            ssd_embed=args.ssd_embed,
            expert_budget_mb=budget,
            confidence_threshold=args.confidence_threshold,
            kl_mu=args.kl_mu if (args.kl_mu is not None and args.kl_mu > 0) else None,
            model_id=args.model_id or None,
            lora_paths=args.lora or None,
            lm_head_bits=args.lm_head_bits,
            draft_lm_head_bits=args.draft_lm_head_bits,
            draft_vocab=args.draft_vocab or None,
            hot_plan=args.hot_plan or None,
            front_loaded=args.front_loaded,
            expert_tau=args.expert_tau,
            renorm_dropped=args.renorm_dropped,
        )
        state.backend = backend
        state.ready = True
        print(
            f"MiniCPM5 server ready on http://{args.host}:{args.port} "
            f"in {time.perf_counter() - t0:.1f}s · phys {phys_footprint_mb():.0f} MB · "
            f"spec={backend.spec_mode}",
            flush=True,
        )
    else:
        print(f"MiniCPM5 mock server ready on http://{args.host}:{args.port}", flush=True)

    srv = start_server(args.host, args.port, state)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
