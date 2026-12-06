#!/usr/bin/env python3
"""Run the 19-stage GRAFT pipeline in LIVE mode on a small PDF and record every
LLM exchange as a replay fixture (item 5).

The API key is read from --env-file into the process environment and never
printed. Spend is capped by max_cost_usd using ASSUMED prices that are an
upper bound (the real endpoint may be free or cheaper), so the cap can only
trigger early, never late.

    python scripts/record_live_run.py --env-file ../../RAG_GT/.env

Afterwards the same run replays offline with LLM_BACKEND=replay (see
production/backend/tests/test_live_replay.py).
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

PDF = ROOT / "data" / "test_corpus_allpdf" / "ecma404_json.pdf"
FIXTURE = ROOT / "tests" / "fixtures" / "live" / "ecma404_qwen38.jsonl"
MODEL = "Qwen/Qwen3.8-27B"

# Shared by the recording and the replay test: replay only works if the
# pipeline sends exactly the same prompts.
LIVE_CONFIG = {
    "llm_mode": "live",
    "docling_page_cap": 4,
    "llm_chunk_cap": 12,
    "target_chains": 12,
    "multihop_chains": 4,
    "max_pairs": 60,
    "seed": 42,
    "max_cost_usd": 2.0,
    # assumed UPPER-BOUND prices (USD per 1M tokens), not the endpoint's tariff
    "price_in_per_mtok": 1.0,
    "price_out_per_mtok": 3.0,
    "sweep_modes": ["bm25", "vector", "hybrid"],
    "sweep_top_ks": [3, 5],
    "sweep_sample": 0,
    "eval_span_cap": 10,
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
    ap.add_argument("--fixture", type=Path, default=FIXTURE)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "live_run_summary.json")
    args = ap.parse_args()

    _load_env_file(args.env_file)
    _require_rwth()
    os.environ.update({
        "RAG_LLM_CHAT_MODEL": MODEL,
        "API_EXTRA_BODY": json.dumps({"chat_template_kwargs": {"enable_thinking": False}}),
        "LLM_BACKEND": "record",
        "GRAFT_LLM_FIXTURES": str(args.fixture),
        "RAG_GT_MAX_CONCURRENT_LLM_CALLS": "4",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    })
    if args.fixture.exists():
        args.fixture.unlink()  # one clean recording

    work = ROOT / "docs" / "results" / "raw" / "live_run"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    # Fresh edge cache: a warm persistent cache would answer some edge calls
    # without the LLM, those calls would not be recorded, and replay would miss.
    os.environ["TFSFG_CACHE_PATH"] = str(work / "tfsfg_cache.db")

    from app.db.store import Store
    from app.orchestrator.events import EventBus
    from app.orchestrator.manager import RunManager

    store = Store(work / "db.sqlite")
    mgr = RunManager(store, EventBus(), work / "runs", mode="thread")
    run_id = mgr.prepare_run(LIVE_CONFIG, pipeline="graft")
    shutil.copy(PDF, mgr.data_dir / run_id / "uploads" / PDF.name)
    t0 = time.time()
    mgr.launch_run(run_id)
    mgr.wait(run_id, timeout=4 * 3600)
    wall = time.time() - t0

    run = store.get_run(run_id)
    metrics = {m["name"]: m["value"] for m in store.list_metrics(run_id)}
    arts = {a["name"]: a["path"] for a in store.list_artifacts(run_id)}
    prof = json.loads(Path(arts["stage_profile.json"]).read_text()) if "stage_profile.json" in arts else {}
    summary = {
        "run_id": run_id, "status": run["status"], "wall_s": round(wall, 1),
        "model": MODEL, "pdf": PDF.name, "config": LIVE_CONFIG,
        "stages": {s["name"]: s["status"] for s in run["stages"]},
        "failed": {s["name"]: s.get("error") for s in run["stages"] if s["status"] == "failed"},
        "metrics": {k: v for k, v in metrics.items() if not k.startswith("profile.")},
        "profile_totals": prof.get("totals", {}),
        "fixture": str(args.fixture.relative_to(ROOT)),
        "fixture_calls": sum(1 for _ in open(args.fixture)) if args.fixture.exists() else 0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("status", "wall_s", "failed", "fixture_calls")}, indent=1))
    print("llm_cost_usd (assumed upper bound):", metrics.get("llm_cost_usd"))
    print("pairs_kept:", metrics.get("pairs_kept"), "final_recall:", metrics.get("final_recall"),
          "final_evidence_recall:", metrics.get("final_evidence_recall"))
    store.close()
    return 0 if run["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
