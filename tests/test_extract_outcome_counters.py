"""Review F7: every chunk's extraction outcome is counted, so fallbacks are
visible instead of hiding behind extraction_path='mixed'."""
from types import SimpleNamespace

import pytest

from rag_gt.allpdf import extract as ex
from rag_gt.core.types import Fact


def _fact(doc_id, i):
    t = f"The test load for chunk {i} is 98 N."
    return Fact(fact_id=f"{doc_id}_F{i * 1000 + 1:06d}", text=t, raw_text=t,
                canonical_form=t, self_containment_score=1.0, role="descriptive",
                weight=0.5, supporting_spans=[])


def _chunks(n):
    return SimpleNamespace(chunks=[
        {"text": f"Chunk {i}: the test load is 98 N and the dwell time is 15 s.",
         "char_start": 0, "char_end": 60, "chunk_id": f"d_c{i:06d}"} for i in range(n)])


@pytest.fixture()
def behaviour(monkeypatch):
    plan = {}  # chunk_idx -> "ok" | "empty" | "error"

    def stub(doc_id, chunk, idx, llm, nli_model):
        kind = plan.get(idx, "ok")
        if kind == "error":
            raise RuntimeError("upstream 500")
        return [] if kind == "empty" else [_fact(doc_id, idx)]

    monkeypatch.setattr(ex, "_llm_facts_for_chunk", stub)
    return plan


def _run(n, cap, **kw):
    return ex.extract_sfu_facts(SimpleNamespace(doc_id="d"), _chunks(n), llm=object(),
                                llm_chunk_cap=cap, workers=1, **kw)


def test_all_ok(behaviour):
    r = _run(5, 40)
    assert r.chunk_outcomes["llm_ok"] == 5 and r.extraction_path == "llm"
    assert sum(r.chunk_outcomes.values()) == 5


def test_within_cap_fallbacks_are_counted(behaviour):
    behaviour.update({1: "error", 3: "empty"})
    r = _run(5, 40)
    o = r.chunk_outcomes
    assert (o["llm_ok"], o["llm_error_fallback"], o["llm_empty_fallback"]) == (3, 1, 1)
    assert r.extraction_path == "mixed"
    assert r.summary()["chunk_outcomes"] == o


def test_81_chunks_with_cap_80_counts_the_tail(behaviour):
    r = _run(81, 80)
    o = r.chunk_outcomes
    assert o["llm_ok"] == 80 and o["rule_beyond_cap"] == 1
    assert sum(o.values()) == 81  # nothing unaccounted for


def test_cached_chunks_counted_on_rerun(behaviour, tmp_path):
    _run(4, 40, cache_dir=str(tmp_path))
    r = _run(4, 40, cache_dir=str(tmp_path))
    assert r.chunk_outcomes["cached"] == 4 and r.chunk_outcomes["llm_ok"] == 0


def test_rule_only_when_no_llm():
    r = ex.extract_sfu_facts(SimpleNamespace(doc_id="d"), _chunks(3), llm=None)
    assert r.chunk_outcomes["rule_only"] == 3
