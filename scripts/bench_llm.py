#!/usr/bin/env python3
"""Benchmark an OpenAI-compatible LLM endpoint with GRAFT's real prompt mix.

Why not only `vllm bench serve`: its random prompts do not match our traffic.
GRAFT sends four kinds of calls (chunk segmentation, canonical rewrite,
self-containment score, edge classification) with very different input and
output sizes. This script builds each request from the pipeline's own prompt
templates filled with real PDF text, replays them at several concurrency
levels, and reports throughput and latency per level and per call kind.

Examples
    # offline: show the prompt mix and token estimates, no network
    python scripts/bench_llm.py --dry-run

    # vLLM on the A100 (inside the cluster)
    python scripts/bench_llm.py --base-url http://vllm:8000/v1 \
        --model cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit \
        --concurrency 16 32 64 128 --requests 256

    # hosted API from the laptop (small and cheap; key read from env/.env)
    python scripts/bench_llm.py --env-file ../../RAG_GT/.env \
        --model Qwen/Qwen3.8-27B --extra-body '{"chat_template_kwargs":{"enable_thinking":false}}' \
        --concurrency 2 4 --requests 16

The API key is read from API_KEY (or --env-file) and is never printed.
Results go to docs/results/raw/bench_<timestamp>.json (gitignored).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_PDFS = sorted((ROOT / "data" / "test_corpus_allpdf").glob("*.pdf"))

# (kind, share of traffic, max_tokens) — shares follow the per-page call mix in
# docs/IMPLEMENTATION_PLAN.md (extraction-side calls dominate); max_tokens are
# the values the pipeline passes for each call.
MIX = [
    ("segment", 0.25, 4096),
    ("canonical", 0.30, 512),
    ("selfcont", 0.30, 256),
    ("edge", 0.15, 1536),
]


@dataclass
class Req:
    kind: str
    prompt: str
    max_tokens: int


def _chunks_from_pdfs(pdfs: list[Path], size: int = 1500) -> list[str]:
    import fitz  # PyMuPDF

    out: list[str] = []
    for p in pdfs:
        with fitz.open(p) as doc:
            text = "\n".join(page.get_text() for page in doc)
        text = " ".join(text.split())
        out += [text[i : i + size] for i in range(0, len(text), size) if len(text[i : i + size]) > 200]
    if not out:
        raise SystemExit(f"no text extracted from {pdfs}")
    return out


def _sentences(chunk: str) -> list[str]:
    parts = [s.strip() for s in chunk.replace("\n", " ").split(". ") if len(s.strip()) > 40]
    return parts or [chunk[:300]]


def build_requests(n: int, pdfs: list[Path], seed: int = 0) -> list[Req]:
    from rag_gt.facts import semantic_extraction as se
    from rag_gt.graph import edge_classifier as ec

    rng = random.Random(seed)
    chunks = _chunks_from_pdfs(pdfs)
    kinds = [k for k, _, _ in MIX]
    weights = [w for _, w, _ in MIX]
    caps = {k: m for k, _, m in MIX}
    reqs: list[Req] = []
    for _ in range(n):
        kind = rng.choices(kinds, weights)[0]
        chunk = rng.choice(chunks)
        sents = _sentences(chunk)
        if kind == "segment":
            prompt = se._SEGMENT_CHUNK_PROMPT.format(passage=chunk)
        elif kind == "canonical":
            prompt = se._CANONICAL_REWRITE_PROMPT.format(passage=rng.choice(sents), context=chunk[:800])
        elif kind == "selfcont":
            prompt = se._SELF_CONTAINMENT_PROMPT.format(passage=rng.choice(sents))
        else:
            a, b = rng.choice(sents), rng.choice(_sentences(rng.choice(chunks)))
            prompt = ec._EDGE_CLASSIFY_PROMPT.format(
                fact_a_id="F001", fact_a_text=a[:450], fact_b_id="F002",
                fact_b_text=b[:450], relation_types=ec._RELATION_TYPES_STR,
            )
        reqs.append(Req(kind, prompt, caps[kind]))
    return reqs


def _load_env_file(path: str) -> None:
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _call(session, url: str, headers: dict, model: str, req: Req, extra: dict, timeout: float) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": req.prompt}],
        "temperature": 0.0,
        "max_tokens": req.max_tokens,
        **extra,
    }
    t0 = time.perf_counter()
    try:
        r = session.post(url, headers=headers, json=body, timeout=timeout)
        dt = time.perf_counter() - t0
        if r.status_code != 200:
            return {"kind": req.kind, "ok": False, "latency": dt, "error": f"HTTP {r.status_code}"}
        d = r.json()
        usage = d.get("usage") or {}
        text = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        return {
            "kind": req.kind, "ok": True, "latency": dt, "empty": not text.strip(),
            "prompt_tokens": usage.get("prompt_tokens", len(req.prompt) // 4),
            "completion_tokens": usage.get("completion_tokens", len(text) // 4),
        }
    except Exception as e:  # noqa: BLE001 — a benchmark records failures, it does not stop
        return {"kind": req.kind, "ok": False, "latency": time.perf_counter() - t0,
                "error": type(e).__name__}


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def summarise(results: list[dict], wall: float) -> dict:
    ok = [r for r in results if r["ok"]]
    lat = [r["latency"] for r in ok]
    out_tok = sum(r.get("completion_tokens", 0) for r in ok)
    in_tok = sum(r.get("prompt_tokens", 0) for r in ok)
    by_kind = {}
    for k in sorted({r["kind"] for r in results}):
        sub = [r for r in ok if r["kind"] == k]
        by_kind[k] = {
            "n": sum(1 for r in results if r["kind"] == k), "ok": len(sub),
            "p50_s": round(_pct([r["latency"] for r in sub], 0.5), 3),
            "p95_s": round(_pct([r["latency"] for r in sub], 0.95), 3),
            "mean_out_tok": round(statistics.mean([r.get("completion_tokens", 0) for r in sub]), 1) if sub else 0,
        }
    errors: dict[str, int] = {}
    for r in results:
        if not r["ok"]:
            errors[r["error"]] = errors.get(r["error"], 0) + 1
    return {
        "requests": len(results), "ok": len(ok), "errors": errors,
        "empty_outputs": sum(1 for r in ok if r.get("empty")),
        "wall_s": round(wall, 2),
        "req_per_s": round(len(ok) / wall, 3) if wall else 0.0,
        "out_tok_per_s": round(out_tok / wall, 1) if wall else 0.0,
        "in_tok_per_s": round(in_tok / wall, 1) if wall else 0.0,
        "p50_s": round(_pct(lat, 0.5), 3), "p95_s": round(_pct(lat, 0.95), 3),
        "by_kind": by_kind,
    }


def run_level(reqs: list[Req], concurrency: int, base_url: str, model: str,
              api_key: str, extra: dict, timeout: float) -> dict:
    import requests

    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=concurrency, pool_maxsize=concurrency)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_call, session, url, headers, model, r, extra, timeout) for r in reqs]
        results = [f.result() for f in as_completed(futs)]
    return summarise(results, time.perf_counter() - t0)


def prompt_stats(reqs: list[Req]) -> dict:
    stats = {}
    for k in sorted({r.kind for r in reqs}):
        sub = [len(r.prompt) // 4 for r in reqs if r.kind == k]
        stats[k] = {"n": len(sub), "mean_prompt_tok_est": round(statistics.mean(sub), 1),
                    "max_prompt_tok_est": max(sub)}
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=None, help="default: API_BASE_URL from env")
    ap.add_argument("--model", default=None, help="default: API_GT_MODEL from env")
    ap.add_argument("--env-file", default=None, help="read API_* settings from this file (not printed)")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[8, 32, 64, 128])
    ap.add_argument("--requests", type=int, default=128, help="requests per concurrency level")
    ap.add_argument("--extra-body", default="{}", help="JSON merged into every request body")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--pdf", nargs="*", type=Path, default=DEFAULT_PDFS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="build the prompt mix only; no network")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    reqs = build_requests(args.requests, list(args.pdf), seed=args.seed)
    report: dict = {"prompt_mix": prompt_stats(reqs), "mix": MIX, "requests_per_level": args.requests}
    if args.dry_run:
        print(json.dumps(report, indent=1))
        return 0

    if args.env_file:
        _load_env_file(args.env_file)
    base_url = args.base_url or os.getenv("API_BASE_URL", "")
    model = args.model or os.getenv("API_GT_MODEL", "")
    if not base_url or not model:
        raise SystemExit("need --base-url and --model (or API_BASE_URL / API_GT_MODEL)")
    extra = json.loads(args.extra_body)
    report.update({"base_url": base_url, "model": model, "extra_body": extra, "levels": {}})
    for c in args.concurrency:
        print(f"concurrency {c}: {args.requests} requests ...", flush=True)
        s = run_level(reqs, c, base_url, model, os.getenv("API_KEY", ""), extra, args.timeout)
        report["levels"][str(c)] = s
        print(f"  ok={s['ok']}/{s['requests']} req/s={s['req_per_s']} out_tok/s={s['out_tok_per_s']} "
              f"p50={s['p50_s']}s p95={s['p95_s']}s errors={s['errors']} empty={s['empty_outputs']}", flush=True)

    out = args.out or ROOT / "docs" / "results" / "raw" / f"bench_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
