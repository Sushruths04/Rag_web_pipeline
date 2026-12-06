"""Paper-level concurrency in graph / qagen (night scale run, 2026-12-06).

At 50 PDFs the graph stage took ~2.7 min per paper, almost all of it waiting
for sequential API calls. `doc_workers` runs papers concurrently; these tests
pin that results, order, progress, errors, counters and the budget stay exact.
"""
import random
import threading
import time
from types import SimpleNamespace

import pytest

from app.orchestrator.context import StageContext
from app.stages import graft
from app.stages.graft import BudgetExceeded, CostBudget, _doc_workers, _map_docs


class _Ctx:
    def __init__(self, workers=1):
        self.config = {"doc_workers": workers}
        self.stage = "graph"
        self.progress_calls = []
        self.cancelled = threading.Event()
        self._lock = threading.Lock()

    def progress(self, done, total, msg=""):
        with self._lock:
            self.progress_calls.append((done, total, msg))

    def check_cancel(self):
        if self.cancelled.is_set():
            raise RuntimeError("cancelled")


def _slow_square(d):
    time.sleep(random.Random(d).uniform(0.0, 0.03))
    return d * d


@pytest.mark.parametrize("workers", [1, 4])
def test_results_keep_input_order_and_values(workers):
    ctx = _Ctx(workers)
    docs = list(range(12))
    out = _map_docs(ctx, docs, _slow_square, workers)
    assert list(out) == docs
    assert out == {d: d * d for d in docs}
    assert sorted(c[0] for c in ctx.progress_calls) == list(range(1, 13))
    assert all(c[1] == 12 for c in ctx.progress_calls)


def test_runs_concurrently():
    ctx = _Ctx(6)
    active, peak = [0], [0]
    lock = threading.Lock()

    def fn(d):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        return d

    _map_docs(ctx, list(range(12)), fn, 6)
    assert peak[0] > 1


def test_first_error_is_raised():
    ctx = _Ctx(4)

    def fn(d):
        if d == 3:
            raise ValueError("paper 3 failed")
        time.sleep(0.01)
        return d

    with pytest.raises(ValueError, match="paper 3 failed"):
        _map_docs(ctx, list(range(10)), fn, 4)


def test_cancel_stops_new_papers():
    ctx = _Ctx(2)
    seen = []

    def fn(d):
        seen.append(d)
        ctx.cancelled.set()
        time.sleep(0.02)
        return d

    with pytest.raises(RuntimeError, match="cancelled"):
        _map_docs(ctx, list(range(20)), fn, 2)
    assert len(seen) < 20


@pytest.mark.parametrize("raw,expected", [(None, 1), (0, 1), (-3, 1), ("x", 1), (8, 8), ("4", 4)])
def test_doc_workers_config(raw, expected):
    ctx = SimpleNamespace(config={} if raw is None else {"doc_workers": raw})
    assert _doc_workers(ctx) == expected


def test_budget_is_exact_under_threads_and_still_aborts():
    b = CostBudget(0.0)  # no cap
    threads = [threading.Thread(target=lambda: [b.add(0.001) for _ in range(1000)]) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert b.spent == pytest.approx(8.0, abs=1e-9)
    capped = CostBudget(0.005)
    with pytest.raises(BudgetExceeded):
        for _ in range(10):
            capped.add(0.001)


def test_stage_counters_are_exact_under_threads(tmp_path):
    ctx = StageContext("r", "graph", tmp_path, {}, lambda e: None, threading.Event())
    threads = [threading.Thread(target=lambda: [ctx.count("llm_calls") for _ in range(5000)]) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert ctx.counters["llm_calls"] == 40000


def test_qagen_keeps_per_paper_observations_apart(monkeypatch, tmp_path):
    """_run_qgen.last_obs is shared; concurrent papers must not swap stats."""
    import rag_gt.allpdf.pipeline as pl

    def fake_qgen(chains, facts_by_id, llm, answer_llm, *, score_necessity=False, obs_out=None):
        time.sleep(random.uniform(0.0, 0.02))
        pairs = [{"q": c} for c in chains]
        pl._run_qgen.last_obs = {"n_pairs_produced": len(pairs)}
        time.sleep(random.uniform(0.0, 0.02))  # another paper may overwrite last_obs here
        if obs_out is not None:
            obs_out.update({"n_pairs_produced": len(pairs)})
        return pairs

    monkeypatch.setattr(pl, "_run_qgen", fake_qgen)
    chains = {f"doc{i}": list(range(i + 1)) for i in range(10)}
    state = {"kept_facts": {d: [] for d in chains}, "chains": chains}
    saved = {}
    monkeypatch.setattr(graft, "_bootstrap", lambda: None)
    monkeypatch.setattr(graft, "_skip_import", lambda ctx, what: False)
    monkeypatch.setattr(graft, "_load_state", lambda ctx: state)
    monkeypatch.setattr(graft, "_save_state", lambda ctx, st: saved.update(st))
    monkeypatch.setattr(graft, "_traced_llm", lambda ctx, role, budget: SimpleNamespace(model="m"))
    ctx = StageContext("r", "qagen", tmp_path, {"doc_workers": 5}, lambda e: None, threading.Event())
    graft.qagen_stage(ctx)
    assert list(saved["pairs"]) == list(chains)
    for d, c in chains.items():
        assert len(saved["pairs"][d]) == len(c)
        assert saved["qgen_obs"][d]["n_pairs_produced"] == len(c)


# --- candidate cap for single-fact questions (night run: 19,522 facts → 11 h of qagen) ---

from app.stages.graft import _cap_single_chains


def test_cap_keeps_multihop_and_spreads_singles():
    singles = [f"s{i}" for i in range(100)]
    multi = ["m0", "m1"]
    out, n = _cap_single_chains(singles + multi, 100, 10)
    assert n == 10
    assert out[-2:] == multi
    assert out[:10] == [f"s{i}" for i in range(0, 100, 10)]  # even spread, document order


@pytest.mark.parametrize("cap", [0, -1, 100, 500])
def test_cap_off_or_not_binding_is_identity(cap):
    chains = [f"s{i}" for i in range(100)] + ["m"]
    out, n = _cap_single_chains(chains, 100, cap)
    assert out == chains and n == 100


def test_cap_is_deterministic():
    chains = [f"s{i}" for i in range(397)]
    assert _cap_single_chains(chains, 397, 40) == _cap_single_chains(chains, 397, 40)
    assert len(set(_cap_single_chains(chains, 397, 40)[0])) == 40
