"""API_EXTRA_BODY reaches every request; record/replay round-trips and is strict."""
import json

import pytest

from rag_gt.core import llm as llm_mod
from rag_gt.core.replay import RecordingLLM, ReplayLLM, ReplayMiss


class _Resp:
    status_code = 200
    headers: dict = {}

    def __init__(self, text):
        self._text = text

    def json(self):
        return {"choices": [{"message": {"content": self._text}}]}


@pytest.fixture()
def api_env(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://fake/v1")
    monkeypatch.setenv("API_KEY", "secret-key-xyz")
    monkeypatch.setenv("RAG_LLM_CHAT_MODEL", "Qwen/Qwen3.8-27B")
    monkeypatch.delenv("LLM_BACKEND", raising=False)


def test_extra_body_merged_into_payload(api_env, monkeypatch):
    monkeypatch.setenv("API_EXTRA_BODY", '{"chat_template_kwargs": {"enable_thinking": false}}')
    seen = {}
    a = llm_mod.get_llm("gt")
    monkeypatch.setattr(a._session, "post", lambda url, headers, json, timeout: seen.update(json) or _Resp("hi"))
    assert a.generate("q", max_tokens=8) == "hi"
    assert seen["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen["max_tokens"] == 8 and seen["model"] == "Qwen/Qwen3.8-27B"


@pytest.mark.parametrize("raw", ["not json", "[1,2]", '{"max_tokens": 9}'])
def test_bad_extra_body_rejected(api_env, monkeypatch, raw):
    monkeypatch.setenv("API_EXTRA_BODY", raw)
    with pytest.raises(ValueError):
        llm_mod.get_llm("gt")


def test_record_then_replay_round_trip(api_env, monkeypatch, tmp_path):
    fx = tmp_path / "fx.jsonl"
    monkeypatch.setenv("GRAFT_LLM_FIXTURES", str(fx))
    monkeypatch.setenv("LLM_BACKEND", "record")
    rec = llm_mod.get_llm("gt")
    assert isinstance(rec, RecordingLLM)
    monkeypatch.setattr(rec._inner._session, "post",
                        lambda url, headers, json, timeout: _Resp("answer:" + json["messages"][0]["content"]))
    assert rec.generate("p1", max_tokens=16) == "answer:p1"
    assert rec.generate("p2", temperature=0.5, max_tokens=16) == "answer:p2"
    text = fx.read_text()
    assert "secret-key-xyz" not in text and '"p1"' not in text  # no key, no raw prompt

    monkeypatch.setenv("LLM_BACKEND", "replay")
    rep = llm_mod.get_llm("gt")
    assert isinstance(rep, ReplayLLM) and rep.model == "Qwen/Qwen3.8-27B"
    assert rep.generate("p1", max_tokens=16) == "answer:p1"
    assert rep.generate("p2", temperature=0.5, max_tokens=16) == "answer:p2"
    with pytest.raises(ReplayMiss):
        rep.generate("p2", temperature=0.0, max_tokens=16)  # different call -> strict miss
    assert (rep.hits, rep.misses) == (2, 1)


def test_replay_needs_no_network_or_key(monkeypatch, tmp_path):
    from rag_gt.core.replay import call_key
    fx = tmp_path / "fx.jsonl"
    fx.write_text(json.dumps({"key": call_key("m", "q", 0.0, 8), "model": "m", "response": "r"}) + "\n")
    for v in ("API_BASE_URL", "API_KEY", "RAG_LLM_CHAT_MODEL"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_BACKEND", "replay")
    monkeypatch.setenv("GRAFT_LLM_FIXTURES", str(fx))
    assert llm_mod.get_llm("gt").generate("q", max_tokens=8) == "r"
