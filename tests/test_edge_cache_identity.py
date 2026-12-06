"""Regression tests for review finding F4: edge-cache identity.

The persistent edge cache was keyed with getattr(llm, "model", "unknown"). The
web app's TracedLLM wrapper hid `.model`, so every model shared one key and an
A/B comparison reused the other model's edge decisions. Parse failures were
also cached as permanent negatives.
"""
import pytest

import rag_gt.graph.edge_classifier as ec
from rag_gt.core.types import Fact, Span

FACT_A = "TD learning leads to convergence in policy evaluation."
FACT_B = "Policy evaluation produces the value function under current policy."
GOOD_JSON = (
    '{"relation_type": "causal", "bridging_fact_id": "F001", '
    '"bridging_quote": "leads to convergence", '
    '"relation_claim": "F001 causes F002 to exhibit the described property.", '
    '"rationale": "A leads to B."}'
)


def _fact(fid, text):
    return Fact(fact_id=fid, text=text, role="definition",
                supporting_spans=[Span(doc_id="d", chunk_id="d_c000001", start_token=0, end_token=5)])


class _LLM:
    def __init__(self, model, reply=GOOD_JSON):
        if model is not None:
            self.model = model
        self.reply = reply
        self.calls = 0

    def generate(self, prompt, temperature=0.0, max_tokens=512):
        self.calls += 1
        return self.reply


@pytest.fixture()
def cache(monkeypatch):
    store: dict = {}
    monkeypatch.setattr(ec, "_get_cached", lambda conn, key: store.get(key))
    monkeypatch.setattr(ec, "_set_cached", lambda conn, key, result: store.__setitem__(key, result))
    monkeypatch.setattr(ec, "_get_conn", lambda: None)
    monkeypatch.setattr(ec, "nli_entailment", lambda premise, hypothesis: 0.9)
    ec.reset_edge_stats()
    return store


def _classify(llm):
    return ec.classify_edge(_fact("F001", FACT_A), _fact("F002", FACT_B), llm,
                            edge_counter=[0], nli_threshold=0.55)


def test_different_models_do_not_share_cache_entries(cache):
    a, b = _LLM("model-a"), _LLM("model-b")
    assert _classify(a) is not None
    assert _classify(b) is not None
    assert (a.calls, b.calls) == (1, 1)  # B was NOT served A's decision
    assert len(cache) == 2


def test_same_model_reuses_cache(cache):
    a = _LLM("model-a")
    _classify(a)
    _classify(a)
    assert a.calls == 1
    assert ec.EDGE_STATS["cache_hits"] == 1


@pytest.mark.parametrize("model", [None, "", "unknown"])
def test_unknown_model_bypasses_persistent_cache(cache, model):
    llm = _LLM(model)
    _classify(llm)
    _classify(llm)
    assert llm.calls == 2 and cache == {}
    assert ec.EDGE_STATS["uncached_unknown_model"] == 2


def test_parse_failure_is_not_cached_as_negative(cache):
    llm = _LLM("model-a", reply="this is not json at all {{{")
    assert _classify(llm) is None
    assert cache == {}
    assert ec.EDGE_STATS["parse_failures"] == 1
    llm.reply = GOOD_JSON  # the glitch is transient: a retry can succeed
    assert _classify(llm) is not None
    assert llm.calls == 2


def test_prompt_change_changes_cache_key(cache, monkeypatch):
    llm = _LLM("model-a")
    _classify(llm)
    monkeypatch.setattr(ec, "_EDGE_CLASSIFY_PROMPT", ec._EDGE_CLASSIFY_PROMPT + "\nNew rule.")
    _classify(llm)
    assert llm.calls == 2  # edited prompt => old decisions not reused


def test_rejections_are_still_cached(cache):
    llm = _LLM("model-a", reply='{"relation_type": "none"}')
    assert _classify(llm) is None
    assert _classify(llm) is None
    assert llm.calls == 1 and ec.EDGE_STATS["rejected"] == 1
