"""Download helper for MiniCPM5-15B-A2.5B artifacts via `huggingface_hub`.

Usage:
    ~/.local/bonsai-venv/bin/python -I -m minicpm5.download --list
    ~/.local/bonsai-venv/bin/python -I -m minicpm5.download --all --dest ~/models
"""
from __future__ import annotations

import argparse
from pathlib import Path

REPOS = {
    "base": ("openbmb/MiniCPM5-15B-A2.5B-MLX", "MiniCPM5-15B-A2.5B-MLX", "9.23 GB 4-bit g128 MLX base"),
    "lora": ("nokeepai/MiniCPM5-15B-A2.5B-Unbound-LoRA", "MiniCPM5-15B-A2.5B-Unbound-LoRA", "3.18 GB Stage 3+4 Unbound LoRA"),
    "dspark": ("openbmb/MiniCPM5-15B-A2.5B-DSpark", "MiniCPM5-15B-A2.5B-DSpark", "857 MB BF16 5-layer DSpark drafter"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Download MiniCPM5-15B-A2.5B artifacts from Hugging Face")
    ap.add_argument("--list", action="store_true", help="List artifact repositories and exit")
    ap.add_argument("--only", choices=list(REPOS.keys()), action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dest", default="~/models")
    args = ap.parse_args()

    if args.list or (not args.all and not args.only):
        for k, (repo, folder, desc) in REPOS.items():
            print(f"  {k:8s}  {repo:45s}  -> ~/models/{folder}  ({desc})")
        return

    from huggingface_hub import snapshot_download

    targets = list(REPOS.keys()) if args.all else args.only
    dest_root = Path(args.dest).expanduser()
    dest_root.mkdir(parents=True, exist_ok=True)
    for k in targets:
        repo, folder, desc = REPOS[k]
        out = dest_root / folder
        print(f"Downloading {repo} ({desc}) -> {out}", flush=True)
        snapshot_download(repo_id=repo, local_dir=str(out))
        print(f"Done: {out}", flush=True)


if __name__ == "__main__":
    main()
