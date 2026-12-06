"""WP2a: every run writes per-stage call/time counters."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.db.store import Store
from app.orchestrator.events import EventBus
from app.orchestrator.manager import RunManager


@pytest.fixture()
def mgr(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    yield RunManager(store, EventBus(), tmp_path / "runs", mode="thread")
    store.close()


def test_dummy_run_writes_stage_profile(mgr):
    run_id = mgr.start_run({"sleep_scale": 0.0}, pipeline="dummy")
    mgr.wait(run_id, timeout=30)
    arts = {a["name"]: a for a in mgr.store.list_artifacts(run_id)}
    prof = json.loads(Path(arts["stage_profile.json"]["path"]).read_text())
    run = mgr.store.get_run(run_id)
    assert set(prof["stages"]) == {s["name"] for s in run["stages"]}
    assert all(p["status"] == "completed" and p["wall_s"] >= 0 for p in prof["stages"].values())
    assert prof["totals"]["wall_s"] >= 0


def test_traced_llm_counts_calls_tokens_and_errors():
    from app.orchestrator.context import StageContext
    from app.stages.graft import CostBudget, TracedLLM

    ctx = StageContext("r", "qagen", Path("."), {"llm_mode": "import"}, lambda m: None, SimpleNamespace(is_set=lambda: False))

    class Inner:
        model = "m"
        def __init__(self): self.fail = False
        def generate(self, prompt, temperature=0.0, max_tokens=512):
            if self.fail:
                raise RuntimeError("500")
            return "x" * 40

    inner = Inner()
    llm = TracedLLM(inner, ctx, "gt", CostBudget(1.0))
    llm.generate("p" * 400)
    llm.generate("p" * 400)
    inner.fail = True
    with pytest.raises(RuntimeError):
        llm.generate("p")
    c = ctx.counters
    assert c["llm_calls"] == 2 and c["llm_calls.gt"] == 2 and c["llm_errors"] == 1
    assert c["llm_tokens_in_est"] == 200 and c["llm_tokens_out_est"] == 20
    assert c["llm_sec"] >= 0


def test_engine_counters_are_diffed_per_stage(monkeypatch):
    import sys
    from types import ModuleType

    from app.orchestrator import runner

    fake = ModuleType("rag_gt.validation.nli_check")
    fake.NLI_STATS = {"requests": 10, "model_pairs": 4}
    monkeypatch.setitem(sys.modules, "rag_gt.validation.nli_check", fake)
    before = runner._engine_snapshot()
    fake.NLI_STATS["requests"] += 5
    ctx = SimpleNamespace(counters={"llm_calls": 3})
    prof = runner._stage_profile(ctx, before, 1.25, "completed")
    assert prof["nli_requests"] == 5 and "nli_model_pairs" not in prof  # unchanged -> omitted
    assert prof["llm_calls"] == 3 and prof["wall_s"] == 1.25
