#!/usr/bin/env python3
"""Demo rehearsal over HTTP, fully offline (no API key, no network).

Starts the GRAFT web backend in production mode (one worker process per run)
on 127.0.0.1, then drives two runs through the same REST API the UI uses:

  A. imported GT  (llm_mode=import, the offline answer_first_v2 pairs)
  B. live GT      (llm_mode=live, answered from the recorded Qwen3.8-27B run)

and checks that each report states its GT route. Exit code 0 = demo ready.

    python scripts/demo_rehearsal.py
"""
from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "production" / "backend"), str(ROOT / "src"), str(ROOT / "scripts")]
PDF = ROOT / "data" / "test_corpus_allpdf" / "ecma404_json.pdf"
FIXTURE = ROOT / "tests" / "fixtures" / "live" / "ecma404_qwen38.jsonl"

IMPORT_CONFIG = {"llm_mode": "import", "docling_page_cap": 4,
                 "sweep_modes": ["bm25", "vector", "hybrid", "hybrid+rerank"], "sweep_sample": 0}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    for v in ("API_KEY", "API_BASE_URL", "API_GT_MODEL", "API_ANSWER_MODEL", "API_EXTRA_BODY"):
        os.environ.pop(v, None)
    data = Path(tempfile.mkdtemp(prefix="graft_demo_"))
    os.environ.update({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "LLM_BACKEND": "replay", "GRAFT_LLM_FIXTURES": str(FIXTURE),
        "RAG_LLM_CHAT_MODEL": "Qwen/Qwen3.8-27B", "RAG_GT_MAX_CONCURRENT_LLM_CALLS": "4",
        "TFSFG_CACHE_PATH": str(data / "tfsfg.db"),
    })
    import requests
    import uvicorn

    from app.main import create_app
    from record_live_run import LIVE_CONFIG

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(data_dir=data, mode="process"),
                                           host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    base = f"http://127.0.0.1:{port}/api"
    for _ in range(100):
        try:
            requests.get(f"{base}/topology", timeout=1).raise_for_status()
            break
        except Exception:
            time.sleep(0.2)

    ok = True
    for label, cfg, route in [("A imported", IMPORT_CONFIG, "imported"), ("B live (replayed)", LIVE_CONFIG, "live")]:
        t0 = time.time()
        r = requests.post(f"{base}/runs", data={"config": json.dumps(cfg), "pipeline": "graft"},
                          files=[("files", (PDF.name, PDF.read_bytes(), "application/pdf"))], timeout=60)
        r.raise_for_status()
        run_id = r.json()["run_id"]
        while True:
            run = requests.get(f"{base}/runs/{run_id}", timeout=10).json()
            if run["status"] not in ("running", "queued"):
                break
            time.sleep(1)
        metrics = {m["name"]: m["value"] for m in run.get("metrics", [])}
        rep = requests.get(f"{base}/runs/{run_id}/artifacts/report.html", timeout=30)
        banner = rep.status_code == 200 and f"{route} pairs" in rep.text and "Ground-truth source" in rep.text
        held = rep.status_code == 200 and "held-out pairs" in rep.text
        good = run["status"] == "completed" and banner and held
        ok &= good
        print(f"{label}: status={run['status']} wall={time.time() - t0:.0f}s "
              f"report_banner={'yes' if banner else 'NO'} holdout_note={'yes' if held else 'NO'} "
              f"report={'ok' if rep.status_code == 200 else rep.status_code}")
        if metrics:
            keys = ["pairs_kept", "pairs_holdout", "final_recall", "final_evidence_recall", "llm_cost_usd"]
            print("   ", {k: metrics.get(k) for k in keys if k in metrics})
    server.should_exit = True
    print("DEMO READY" if ok else "DEMO NOT READY")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
