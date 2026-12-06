"""Fetch the pinned Hugging Face models GRAFT needs, so runs work offline.

Reads deploy/models.lock.json (model -> exact commit sha), downloads each
snapshot at that revision, and writes refs/main so offline resolution
(HF_HUB_OFFLINE=1) finds the pinned snapshot. Idempotent.

Usage:  python scripts/fetch_models.py [--check]
  --check  only verify that every pinned model loads offline; download nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1] / "deploy" / "models.lock.json"
IGNORE = ["*.onnx", "onnx/*", "openvino/*", "*.h5", "*.msgpack", "*.ot",
          "rust_model*", "tf_model*", "flax_model*", "*.bin"]
CROSS_ENCODERS = {"cross-encoder/nli-deberta-v3-base", "cross-encoder/ms-marco-MiniLM-L-6-v2"}


def _hub_dir() -> Path:
    return Path(os.environ.get("HF_HUB_CACHE") or
                Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")


def fetch(models: dict[str, str]) -> None:
    from huggingface_hub import snapshot_download
    for name, rev in models.items():
        snapshot_download(name, revision=rev, ignore_patterns=IGNORE)
        refs = _hub_dir() / f"models--{name.replace('/', '--')}" / "refs"
        refs.mkdir(parents=True, exist_ok=True)
        (refs / "main").write_text(rev)
        print(f"fetched {name}@{rev[:10]}")


def check(models: dict[str, str]) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import CrossEncoder, SentenceTransformer
    bad = 0
    for name in models:
        try:
            (CrossEncoder if name in CROSS_ENCODERS else SentenceTransformer)(name, device="cpu")
            print(f"ok      {name}")
        except Exception as e:  # report every failure, not just the first
            bad += 1
            print(f"MISSING {name}: {type(e).__name__}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    models = json.loads(LOCK.read_text())["models"]
    if not args.check:
        fetch(models)
    return 1 if check(models) else 0


if __name__ == "__main__":
    sys.exit(main())
