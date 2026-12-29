"""Interactive terminal chat client for a running `minicpm5-fast` server.

Usage:
    ~/.local/bonsai-venv/bin/python -I -m minicpm5.chat --url http://127.0.0.1:8115
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request


def _post_stream(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    answer: list[str] = []
    timings: dict = {}
    usage: dict = {}
    in_think = False

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            ev = json.loads(body)
            if "timings" in ev:
                timings = ev["timings"]
            if "usage" in ev:
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content")
            if rc:
                if not in_think:
                    sys.stdout.write("\033[2m<think>\n")
                    in_think = True
                sys.stdout.write(rc)
                sys.stdout.flush()
            c = delta.get("content")
            if c:
                if in_think:
                    sys.stdout.write("\n</think>\033[0m\n")
                    in_think = False
                sys.stdout.write(c)
                sys.stdout.flush()
                answer.append(c)

    if in_think:
        sys.stdout.write("\n</think>\033[0m\n")
    sys.stdout.write("\n")
    sys.stdout.flush()
    return {"content": "".join(answer), "timings": timings, "usage": usage}


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive chat REPL for minicpm5-fast server")
    ap.add_argument("--url", default="http://127.0.0.1:8115")
    ap.add_argument("--system", default="You are a concise, helpful assistant.")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--fast", action="store_true", help="Disable thinking (<think>) for direct answers")
    ap.add_argument("--verbose", action="store_true", default=True)
    args = ap.parse_args()

    thinking = not args.fast
    messages: list[dict[str, str]] = [{"role": "system", "content": args.system}] if args.system else []
    print(
        f"Connected to {args.url} (thinking={'on' if thinking else 'off'}). "
        f"Commands: /bye /reset /think /fast /stats",
        flush=True,
    )

    last_stats: dict = {}
    while True:
        try:
            prompt = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            continue
        if prompt == "/bye":
            break
        if prompt == "/reset":
            messages = [{"role": "system", "content": args.system}] if args.system else []
            print("[context cleared]")
            continue
        if prompt == "/fast":
            thinking = False
            print("[thinking off]")
            continue
        if prompt == "/think":
            thinking = True
            print("[thinking on]")
            continue
        if prompt == "/stats":
            print(json.dumps(last_stats, indent=2))
            continue

        messages.append({"role": "user", "content": prompt})
        payload = {
            "messages": messages,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "enable_thinking": thinking,
        }
        res = _post_stream(args.url, payload)
        messages.append({"role": "assistant", "content": res["content"]})
        last_stats = {"timings": res["timings"], "usage": res["usage"]}
        if args.verbose and res["timings"]:
            t = res["timings"]
            print(
                f"  [{t.get('predicted_n', 0)} tok · {t.get('predicted_per_second', 0):.1f} tok/s · "
                f"accept {t.get('mean_accept_len', 1.0):.2f}/rnd · "
                f"prefill {t.get('prompt_ms', 0):.0f} ms]",
                flush=True,
            )


if __name__ == "__main__":
    main()
