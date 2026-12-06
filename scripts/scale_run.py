#!/usr/bin/env python3
"""Live GRAFT run on N PDFs through the API, for scale validation.

Writes a run directory, a summary JSON (status per stage, failures, metrics,
stage-profile totals, per-doc stats) and records every LLM exchange (record
backend) so the run can be replayed. The API key is read from --env-file and
never printed. Costs use ASSUMED upper-bound prices (labelled as such).

    python scripts/scale_run.py --env-file ../../RAG_GT/.env --pdf-dir ../data_bench/open_ragbench/pdfs \
        --docs-json ../data_bench/open_ragbench/set50.json --label s50 \
        [--reuse-extract-from docs/results/raw/night/s50/runs/<run_id>]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "production" / "backend"), str(ROOT / "src")]

MODEL = "Qwen/Qwen3.8-27B"
SCALE_CONFIG = {
    "llm_mode": "live",
    "llm_chunk_cap": 8,
    "target_chains": 8,
    "multihop_chains": 3,
    "max_pairs": 60,
    "seed": 42,
    "max_cost_usd": 25.0,
    "price_in_per_mtok": 1.0,   # ASSUMED upper bound, not the endpoint's tariff
    "price_out_per_mtok": 3.0,
    "sweep_modes": ["bm25", "vector", "hybrid", "hybrid+rerank"],
    "sweep_top_ks": [3, 5, 10],
    "sweep_sample": 0,
    "eval_span_cap": 20,
}


def _load_env_file(path: str) -> None:
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ[k.strip()] = v.strip().strip('"').strip("'")


def _require_rwth() -> None:
    """Only the free RWTH endpoint may be used (the Nebius key is paid)."""
    host = os.getenv("API_BASE_URL", "")
    if "rwth-aachen.de" not in host:
        raise SystemExit("refusing to run: API_BASE_URL is not the RWTH endpoint (paid keys are not allowed)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-file", required=True)
    ap.add_argument("--pdf-dir", type=Path, required=True)
    ap.add_argument("--docs-json", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--reuse-extract-from", type=Path, default=None,
                    help="copy per-doc extraction LLM caches from an earlier run (corpus reuse)")
    ap.add_argument("--config", default="{}", help="JSON overrides for SCALE_CONFIG")
    args = ap.parse_args()

    _load_env_file(args.env_file)
    _require_rwth()
    work = ROOT / "docs" / "results" / "raw" / "night" / args.label
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    os.environ.update({
        "RAG_LLM_CHAT_MODEL": MODEL,
        "API_EXTRA_BODY": json.dumps({"chat_template_kwargs": {"enable_thinking": False}}),
        "LLM_BACKEND": "record",
        "GRAFT_LLM_FIXTURES": str(work / "llm_exchanges.jsonl"),
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    })
    cfg = {**SCALE_CONFIG, **json.loads(args.config)}
    docs = json.loads(args.docs_json.read_text())["docs"]

    from app.db.store import Store
    from app.doc_identity import save_upload
    from app.orchestrator.events import EventBus
    from app.orchestrator.manager import RunManager

    store = Store(work / "db.sqlite")
    mgr = RunManager(store, EventBus(), work / "runs", mode="thread")
    run_id = mgr.prepare_run(cfg, pipeline="graft")
    run_dir = mgr.data_dir / run_id
    for d in docs:
        save_upload(run_dir / "uploads", f"{d}.pdf", (args.pdf_dir / f"{d}.pdf").read_bytes())
    reused = 0
    if args.reuse_extract_from:
        src = args.reuse_extract_from / "llm_cache"
        for d in docs:
            s = src / f"extract_{d}"
            if s.is_dir():
                shutil.copytree(s, run_dir / "llm_cache" / f"extract_{d}", dirs_exist_ok=True)
                reused += 1
    (work / "run_id").write_text(run_id)
    print(f"run {run_id}: {len(docs)} PDFs, reused extraction cache for {reused}", flush=True)

    t0 = time.time()
    mgr.launch_run(run_id)
    last = None
    while mgr.is_active(run_id):
        time.sleep(30)
        run = store.get_run(run_id)
        cur = next((s["name"] for s in run["stages"] if s["status"] == "running"), None)
        if cur != last:
            print(f"[{time.time() - t0:7.0f}s] stage {cur}", flush=True)
            last = cur
    wall = time.time() - t0

    run = store.get_run(run_id)
    metrics = {m["name"]: m["value"] for m in store.list_metrics(run_id)}
    arts = {a["name"]: a["path"] for a in store.list_artifacts(run_id)}
    prof = json.loads(Path(arts["stage_profile.json"]).read_text()) if "stage_profile.json" in arts else {}
    pages = 0
    try:
        import pickle
        st = pickle.loads((run_dir / "state.pkl").read_bytes())
        pages = sum(p.page_count for p in st.get("profiles", {}).values())
        per_doc = {d: {"pages": st["profiles"][d].page_count,
                       "backend": getattr(st.get("ingests", {}).get(d), "backend_used", None),
                       "facts": len(st.get("kept_facts", {}).get(d, [])),
                       "pairs": len(st.get("pairs", {}).get(d, []))}
                   for d in st.get("profiles", {})}
    except Exception as e:  # noqa: BLE001
        per_doc = {"error": f"{type(e).__name__}: {e}"}
    totals = prof.get("totals", {})
    summary = {
        "label": args.label, "run_id": run_id, "status": run["status"], "wall_s": round(wall, 1),
        "model": MODEL, "n_pdfs": len(docs), "pages": pages, "reused_extract": reused, "config": cfg,
        "stages": {s["name"]: s["status"] for s in run["stages"]},
        "failed": {s["name"]: s.get("error") for s in run["stages"] if s["status"] == "failed"},
        "metrics": {k: v for k, v in metrics.items() if not k.startswith("profile.")},
        "profile_stages": {k: {kk: vv for kk, vv in v.items() if kk in ("wall_s", "llm_calls", "llm_errors", "nli_requests", "status")}
                           for k, v in prof.get("stages", {}).items()},
        "profile_totals": totals,
        "per_page": {"llm_calls": round(totals.get("llm_calls", 0) / max(1, pages), 2),
                     "wall_s": round(wall / max(1, pages), 2)},
        "per_doc": per_doc,
    }
    (work / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("status", "wall_s", "n_pdfs", "pages", "failed", "per_page")}, indent=1))
    print("pairs_kept", metrics.get("pairs_kept"), "llm_calls", totals.get("llm_calls"),
          "llm_errors", totals.get("llm_errors"), "cost_usd(assumed)", metrics.get("llm_cost_usd"))
    store.close()
    return 0 if run["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
