#!/usr/bin/env python3
"""Score a finished GRAFT run's retrieval configs against an EXTERNAL benchmark
(Open RAG Bench, Vectara: arXiv PDFs, 3,045 queries with gold doc + section).

Why: GRAFT selects the best retrieval config with its own generated GT. If
that selection is sound, an independent, human/LLM-written benchmark on the
same PDFs should rank the configs the same way. This script computes, per
config, hit@k / recall-style metrics on the external queries and the rank
agreement (Kendall tau) with GRAFT's own leaderboard.

Relevance of a retrieved chunk: it comes from the gold paper AND >= 50% of its
tokens occur in the gold section text (chunker-agnostic, no LLM judge).

    python scripts/external_eval.py --run-dir <data>/runs/<run_id> \
        --bench-dir ../data_bench/open_ragbench --out docs/results/night/ext_50.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "production" / "backend"), str(ROOT / "src")]

_TOK = re.compile(r"[a-z0-9]+")
CORPUS_URL = "https://huggingface.co/datasets/vectara/open_ragbench/resolve/main/pdf/arxiv/corpus/{}.json"


def toks(s: str) -> list[str]:
    return _TOK.findall((s or "").lower())


def _fetch_json(url: str, timeout: float = 60.0):
    """GET JSON over IPv4: on this network IPv6 connects hang without error."""
    import socket

    orig = socket.getaddrinfo

    def v4(*a, **k):
        res = orig(*a, **k)
        return [r for r in res if r[0] == socket.AF_INET] or res

    socket.getaddrinfo = v4
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    finally:
        socket.getaddrinfo = orig


def section_text(bench: Path, doc: str, sec: int) -> str:
    """Gold section text; cached slim copy. A paper whose corpus file cannot be
    fetched yields "" (its queries are skipped) instead of stopping the run."""
    cdir = bench / "corpus"
    cdir.mkdir(exist_ok=True)
    f = cdir / f"{doc}.json"
    if not f.exists():
        try:
            data = _fetch_json(CORPUS_URL.format(doc))
        except Exception as e:  # noqa: BLE001
            print(f"  corpus fetch failed for {doc}: {type(e).__name__}: {e}", flush=True)
            data = {"sections": [], "fetch_error": type(e).__name__}
        # keep only section texts (drop base64 images) to save disk
        slim = {"id": doc, "sections": [{"text": s.get("text", "")} for s in data.get("sections", [])]}
        if "fetch_error" in data:
            slim["fetch_error"] = data["fetch_error"]
        f.write_text(json.dumps(slim), encoding="utf-8")
        time.sleep(0.5)
    secs = json.loads(f.read_text(encoding="utf-8"))["sections"]
    return secs[sec]["text"] if 0 <= sec < len(secs) else ""


def shingles(tokens: list[str], n: int = 5) -> set[tuple]:
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def doc_sections(bench: Path, doc: str) -> list[str]:
    f = bench / "corpus" / f"{doc}.json"
    if not f.exists():
        return []
    return [s.get("text", "") for s in json.loads(f.read_text())["sections"]]


def assign_section(chunk_text: str, sec_shingles: list[set], min_share: float = 0.3):
    """Exact-location label for a chunk: the benchmark section holding most of its
    5-word phrases, or None if no section holds at least `min_share` of them.
    Shared vocabulary alone never counts (a passage from another section with no
    common 5-gram gets share 0)."""
    sh = shingles(toks(chunk_text))
    if not sh or not sec_shingles:
        return None, 0.0
    shares = [len(sh & ss) / len(sh) for ss in sec_shingles]
    best = max(range(len(shares)), key=shares.__getitem__)
    return (best, shares[best]) if shares[best] >= min_share else (None, shares[best])


def tau_b(a: list[float], b: list[float]) -> float:
    from scipy.stats import kendalltau
    t = kendalltau(a, b).statistic
    return 0.0 if t != t else float(t)


def doc_of(chunk_id: str) -> str:
    return chunk_id.rsplit("_c", 1)[0]


def kendall_tau(a: list[float], b: list[float]) -> float:
    n, s = len(a), 0
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            x, y = a[i] - a[j], b[i] - b[j]
            if x == 0 or y == 0:
                continue
            pairs += 1
            s += 1 if (x > 0) == (y > 0) else -1
    return s / pairs if pairs else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--bench-dir", type=Path, required=True)
    ap.add_argument("--modes", nargs="+", default=["bm25", "vector", "hybrid", "hybrid+rerank"])
    ap.add_argument("--top-ks", nargs="+", type=int, default=[3, 5, 10])
    ap.add_argument("--containment", type=float, default=0.5)
    ap.add_argument("--match", choices=["section_id", "containment"], default="section_id",
                    help="section_id: chunk's best-matching benchmark section (5-gram share) must equal the gold "
                         "section; containment: legacy vocabulary test (lenient, kept for comparison)")
    ap.add_argument("--min-share", type=float, default=0.3)
    ap.add_argument("--budgets", nargs="+", type=int, default=[150, 300, 600])
    ap.add_argument("--rankings-out", type=Path, default=None)
    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from app.stages import graft
    from app.ragengine.rerank import Reranker
    from rag_gt.rag.retriever import BM25Retriever, DenseRetriever, HybridRetriever

    state = pickle.loads((args.run_dir / "state.pkl").read_bytes())
    chunks = graft._corpus_chunks(state)
    text_by_id = {c["chunk_id"]: c["text"] for c in chunks}
    docs = {doc_of(c["chunk_id"]) for c in chunks}

    queries = json.loads((args.bench_dir / "queries.json").read_text())
    qrels = json.loads((args.bench_dir / "qrels.json").read_text())
    items = []
    for qid, rel in qrels.items():
        if rel["doc_id"] in docs:
            q = queries[qid]
            items.append({"qid": qid, "query": q["query"], "type": q.get("type"),
                          "source": q.get("source"), "doc": rel["doc_id"], "sec": int(rel["section_id"]),
                          "sec_tokens": set(toks(section_text(args.bench_dir, rel["doc_id"], int(rel["section_id"]))))})
    items = [it for it in items if it["sec_tokens"]]
    sec_id_of, share_of, assigned = {}, {}, 0
    if args.match == "section_id":
        cache = {}
        for c in chunks:
            d = doc_of(c["chunk_id"])
            if d not in cache:
                cache[d] = [shingles(toks(t)) for t in doc_sections(args.bench_dir, d)]
            if cache[d]:
                sec, share = assign_section(c["text"], cache[d], args.min_share)
                sec_id_of[c["chunk_id"]], share_of[c["chunk_id"]] = sec, share
                assigned += sec is not None
        n_lab = len(sec_id_of)
        print(f"section labels: {assigned}/{n_lab} chunks of benchmark docs assigned "
              f"({assigned / max(1, n_lab):.1%}) at min_share={args.min_share}", flush=True)
    print(f"corpus: {len(docs)} docs, {len(chunks)} chunks; external queries on these docs: {len(items)}", flush=True)

    t0 = time.time()
    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever(chunks, model=args.embed_model)
    hybrid = HybridRetriever(chunks, dense_retriever=dense)
    rerank = Reranker("cross-encoder/ms-marco-MiniLM-L-6-v2") if "hybrid+rerank" in args.modes else None
    mem = {"bm25": bm25, "dense": dense, "hybrid": hybrid, "reranker": rerank}
    dense.prime_queries([it["query"] for it in items])
    build_s = time.time() - t0

    def relevant(cid: str, it: dict) -> bool:
        if doc_of(cid) != it["doc"]:
            return False
        if args.match == "section_id":
            return sec_id_of.get(cid) == it["sec"]
        ct = toks(text_by_id.get(cid, ""))
        return bool(ct) and sum(t in it["sec_tokens"] for t in ct) / len(ct) >= args.containment

    kmax = max(max(args.top_ks), 30)
    rows, budget_rows, saved = [], [], {}
    words = {cid: len(toks(t)) for cid, t in text_by_id.items()}
    for mode in args.modes:
        t1 = time.time()
        ranked_all = [graft._retrieve(mem, mode, it["query"], kmax) for it in items]
        lat = (time.time() - t1) / max(1, len(items))
        saved[mode] = {it["qid"]: [[cid, round(float(sc), 5)] for cid, sc in r] for it, r in zip(items, ranked_all)}
        for B in args.budgets:  # same context size for every method
            hits = ctx = 0
            for it, ranked in zip(items, ranked_all):
                used, take = 0, []
                for cid, _ in ranked:
                    if take and used + words.get(cid, 0) > B:
                        break
                    take.append(cid)
                    used += words.get(cid, 0)
                hits += any(relevant(c, it) for c in take)
                ctx += len(take)
            budget_rows.append({"retrieval": mode, "budget_words": B, "sec_hit": round(hits / len(items), 4),
                                "mean_chunks": round(ctx / len(items), 2)})
        for k in args.top_ks:
            agg = defaultdict(float)
            by_type = defaultdict(lambda: [0, 0])
            for it, ranked in zip(items, ranked_all):
                ids = [cid for cid, _ in ranked[:k]]
                rel = [relevant(c, it) for c in ids]
                hit = any(rel)
                agg["sec_hit"] += hit
                agg["doc_hit"] += any(doc_of(c) == it["doc"] for c in ids)
                agg["mrr"] += next((1.0 / (i + 1) for i, r in enumerate(rel) if r), 0.0)
                agg["precision"] += sum(rel) / max(1, len(ids))
                for key in (f"type:{it['type']}", f"source:{it['source']}"):
                    by_type[key][0] += hit
                    by_type[key][1] += 1
            n = len(items)
            rows.append({"config": f"{mode}@{k}", "retrieval": mode, "top_k": k, "n": n,
                         **{m: round(v / n, 4) for m, v in agg.items()},
                         "sec_hit_by": {t: round(h / c, 4) for t, (h, c) in sorted(by_type.items())},
                         "query_latency_ms": round(lat * 1000, 1)})
        print(f"  {mode}: done ({lat * 1000:.0f} ms/query)", flush=True)

    # agreement with GRAFT's own leaderboard (same configs)
    agreement = {}
    lb_path = args.run_dir / "artifacts" / "leaderboard.json"
    if lb_path.exists():
        lb = {r["config"]: r for r in json.loads(lb_path.read_text())["rows"]}
        common = [r for r in rows if r["config"] in lb]
        if len(common) >= 3:
            for ours in ("f1_rw", "recall", "hit_rate"):
                for theirs in ("sec_hit", "mrr"):
                    xs, ys = [lb[r["config"]][ours] for r in common], [r[theirs] for r in common]
                    agreement[f"{ours}~{theirs}"] = round(kendall_tau(xs, ys), 3)
                    agreement[f"{ours}~{theirs}_tau_b"] = round(tau_b(xs, ys), 3)
            agreement["graft_winner"] = next((c for c, r in lb.items() if r.get("winner")), None)
            agreement["external_best_by_sec_hit"] = max(common, key=lambda r: (r["sec_hit"], -r["top_k"]))["config"]
            agreement["external_best_by_mrr"] = max(common, key=lambda r: (r["mrr"], -r["top_k"]))["config"]
            agreement["n_configs"] = len(common)
            # how the GRAFT winner ranks on the external benchmark
            order = sorted(common, key=lambda r: -r["sec_hit"])
            w = agreement["graft_winner"]
            agreement["graft_winner_external_rank"] = next((i + 1 for i, r in enumerate(order) if r["config"] == w), None)
            wr = next((r for r in common if r["config"] == w), None)
            if wr:  # what deploying GRAFT's pick costs on the external metric
                for m in ("sec_hit", "mrr"):
                    agreement[f"regret_{m}"] = round(max(r[m] for r in common) - wr[m], 4)

    out = {"run_dir": str(args.run_dir), "n_docs": len(docs), "n_chunks": len(chunks),
           "n_queries": len(items), "containment": args.containment, "match": args.match,
           "min_share": args.min_share, "chunks_assigned": assigned, "chunks_labelled": len(sec_id_of),
           "budget_rows": budget_rows, "index_build_s": round(build_s, 1),
           "rows": rows, "agreement": agreement}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    if args.rankings_out:
        args.rankings_out.parent.mkdir(parents=True, exist_ok=True)
        args.rankings_out.write_text(json.dumps(saved), encoding="utf-8")
    best = max(rows, key=lambda r: r["sec_hit"])
    print(json.dumps({"n_queries": len(items), "best_external": best["config"], "best_sec_hit": best["sec_hit"],
                      "agreement": agreement}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
