"""Live route end to end, offline: replay the recorded Qwen3.8-27B run (item 5).

The fixture was recorded by scripts/record_live_run.py against the real API.
Replay is strict: any prompt the pipeline sends that was not recorded raises
ReplayMiss, which TracedLLM counts as llm_errors, so llm_errors == 0 proves
the replayed run sent exactly the recorded calls.
"""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

from app.db.store import Store
from app.orchestrator.events import EventBus
from app.orchestrator.manager import RunManager

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests" / "fixtures" / "live" / "ecma404_qwen38.jsonl"
SUMMARY = ROOT / "docs" / "results" / "live_run_summary.json"
PDF = ROOT / "data" / "test_corpus_allpdf" / "ecma404_json.pdf"

pytestmark = pytest.mark.skipif(not FIXTURE.exists(), reason="live fixture not recorded yet")


def _live_config() -> dict:
    spec = importlib.util.spec_from_file_location("graft_record_live", ROOT / "scripts" / "record_live_run.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["graft_record_live"] = mod
    spec.loader.exec_module(mod)
    return dict(mod.LIVE_CONFIG)


def test_live_route_replays_offline(tmp_path, monkeypatch):
    for v in ("API_KEY", "API_BASE_URL", "API_GT_MODEL", "API_ANSWER_MODEL", "API_EXTRA_BODY"):
        monkeypatch.delenv(v, raising=False)  # prove no network/key is needed
    monkeypatch.setenv("LLM_BACKEND", "replay")
    monkeypatch.setenv("GRAFT_LLM_FIXTURES", str(FIXTURE))
    monkeypatch.setenv("RAG_LLM_CHAT_MODEL", "Qwen/Qwen3.8-27B")
    monkeypatch.setenv("RAG_GT_MAX_CONCURRENT_LLM_CALLS", "4")
    # fresh caches, so every call really goes through the replay adapter
    monkeypatch.setenv("TFSFG_CACHE_PATH", str(tmp_path / "tfsfg.db"))

    store = Store(tmp_path / "db.sqlite")
    mgr = RunManager(store, EventBus(), tmp_path / "runs", mode="thread")
    run_id = mgr.prepare_run(_live_config(), pipeline="graft")
    shutil.copy(PDF, mgr.data_dir / run_id / "uploads" / PDF.name)
    mgr.launch_run(run_id)
    mgr.wait(run_id, timeout=1800)

    run = store.get_run(run_id)
    assert run["status"] == "completed", [(s["name"], s.get("error")) for s in run["stages"]
                                          if s["status"] != "completed"]
    arts = {a["name"]: a["path"] for a in store.list_artifacts(run_id)}
    prof = json.loads(Path(arts["stage_profile.json"]).read_text())
    assert prof["totals"].get("llm_errors", 0) == 0  # no ReplayMiss anywhere
    assert prof["totals"]["llm_calls"] > 0

    pairs = [json.loads(l) for l in Path(arts["gt.jsonl"]).read_text().splitlines()]
    assert pairs and all(p["gt_provenance"]["route"] == "live" for p in pairs)
    assert all(p["gt_provenance"]["generator"]["gt_model"] == "Qwen/Qwen3.8-27B" for p in pairs)
    assert all(p["answer_clauses"] and p["qa_id"].startswith("L-") for p in pairs)
    for p in pairs:
        if p["hop_type"] == "multi":
            nec = [c for c in p["gt_provenance"]["checks"] if c["check"] == "necessity_loo_nli"]
            assert nec and nec[0]["passed"] is not None  # necessity actually ran

    report = Path(arts["report.html"]).read_text()
    assert "live pairs" in report and "Qwen/Qwen3.8-27B" in report

    if SUMMARY.exists():  # same result as the recorded live run
        rec = json.loads(SUMMARY.read_text())
        metrics = {m["name"]: m["value"] for m in store.list_metrics(run_id)}
        assert metrics["pairs_kept"] == rec["metrics"]["pairs_kept"]
        assert prof["totals"]["llm_calls"] == rec["profile_totals"]["llm_calls"]
    store.close()
