"""Review F9: crash safety and resume.

- state.pkl is written atomically (a crash mid-write keeps the old state)
- one LLM budget per run, persisted, so retries cannot reset the spend
- a killed worker fails the run instead of leaving it 'running' forever,
  and retry resumes from the failed stage
- eval stages rebuild their retrievers after a restart
"""
import os
import pickle
import shutil
import signal
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.db.store import Store
from app.orchestrator.events import EventBus
from app.orchestrator.manager import RunManager
from app.stages import graft

WORKTREE = Path(__file__).resolve().parents[3]
PDF = WORKTREE / "data" / "test_corpus_allpdf" / "ecma404_json.pdf"


def _ctx(tmp_path, config=None, run_id="r1"):
    return SimpleNamespace(run_id=run_id, run_dir=tmp_path, config=config or {})


# -- atomic state -------------------------------------------------------------

def test_crash_during_state_write_keeps_previous_state(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    graft._save_state(ctx, {"stage": "chunk", "n": 1})

    real_dump = pickle.dump

    def torn_dump(obj, fh, *a, **k):
        fh.write(b"\x80\x04partial")  # half a pickle, then the process dies
        raise KeyboardInterrupt("killed mid-write")

    monkeypatch.setattr(graft.pickle, "dump", torn_dump)
    with pytest.raises(KeyboardInterrupt):
        graft._save_state(ctx, {"stage": "extract", "n": 2})
    monkeypatch.setattr(graft.pickle, "dump", real_dump)
    assert graft._load_state(ctx) == {"stage": "chunk", "n": 1}


def test_unreadable_state_gives_a_clear_error(tmp_path):
    ctx = _ctx(tmp_path)
    graft._state_path(ctx).write_bytes(b"\x80\x04garbage")
    with pytest.raises(RuntimeError, match="unreadable"):
        graft._load_state(ctx)


# -- budget -------------------------------------------------------------------

def test_one_budget_per_run_shared_and_persisted(tmp_path):
    ctx = _ctx(tmp_path, {"max_cost_usd": 1.0}, run_id="budget-run")
    graft._MEM.pop(ctx.run_id, None)
    state = {}
    b1 = graft._run_budget(ctx, state)
    b1.add(0.7)  # e.g. extract
    assert graft._run_budget(ctx, state) is b1  # graph/qagen reuse it
    graft._save_state(ctx, state)

    graft._MEM.pop(ctx.run_id)  # worker restart
    b2 = graft._run_budget(ctx, graft._load_state(ctx))
    assert b2.spent == pytest.approx(0.7)
    with pytest.raises(graft.BudgetExceeded):
        b2.add(0.4)  # 1.1 > 1.0: the cap holds across the restart
    graft._MEM.pop(ctx.run_id, None)


# -- killed worker ------------------------------------------------------------

@pytest.fixture()
def pmgr(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    yield RunManager(store, EventBus(), tmp_path / "runs", mode="process")
    store.close()


def _wait_for(pred, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.1)
    return False


def test_killed_worker_fails_run_then_retry_resumes(pmgr):
    run_id = pmgr.start_run({"sleep_scale": 0.4}, pipeline="dummy")
    store = pmgr.store
    assert _wait_for(lambda: sum(s["status"] == "completed"
                                 for s in store.get_run(run_id)["stages"]) >= 2)
    done_before = {s["name"]: s["finished_at"] for s in store.get_run(run_id)["stages"]
                   if s["status"] == "completed"}

    os.kill(pmgr._workers[run_id].pid, signal.SIGKILL)  # OOM-killer stand-in
    pmgr.wait(run_id, timeout=30)

    run = store.get_run(run_id)
    assert run["status"] == "failed"
    assert "worker died" in (run.get("error") or "")
    failed = [s for s in run["stages"] if s["status"] == "failed"]
    assert len(failed) == 1 and "worker died" in failed[0]["error"]
    assert not any(s["status"] in ("running", "queued") for s in run["stages"])

    pmgr.retry_stage(run_id, failed[0]["name"])
    pmgr.wait(run_id, timeout=60)
    run = store.get_run(run_id)
    assert run["status"] == "completed"
    after = {s["name"]: s["finished_at"] for s in run["stages"]}
    # stages that finished before the kill were not re-run
    assert all(after[n] == ts for n, ts in done_before.items())


# -- retrievers rebuilt after restart -----------------------------------------

@pytest.mark.skipif(not PDF.exists(), reason="test PDF missing")
def test_eval_retry_in_fresh_worker_rebuilds_retrievers(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    mgr = RunManager(store, EventBus(), tmp_path / "runs", mode="thread")
    cfg = {"docling_page_cap": 4, "llm_mode": "import", "sweep_modes": ["bm25", "hybrid"],
           "sweep_top_ks": [5], "sweep_sample": 20, "eval_span_cap": 5}
    run_id = mgr.prepare_run(cfg, pipeline="graft")
    shutil.copy(PDF, mgr.data_dir / run_id / "uploads" / PDF.name)
    mgr.launch_run(run_id)
    mgr.wait(run_id, timeout=600)
    assert store.get_run(run_id)["status"] == "completed"

    graft._MEM.pop(run_id, None)  # what a fresh worker process sees
    mgr.retry_stage(run_id, "final_eval")
    mgr.wait(run_id, timeout=600)
    run = store.get_run(run_id)
    assert run["status"] == "completed", run
    metrics = [m for m in store.list_metrics(run_id) if m["name"] == "profile.retrievers_rehydrated"]
    assert metrics and metrics[-1]["value"] == 4
    store.close()
