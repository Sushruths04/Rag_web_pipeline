"""TracedLLM must expose the wrapped model id (review F4)."""
from types import SimpleNamespace

from app.stages.graft import CostBudget, TracedLLM


class _Inner:
    model = "Qwen/Qwen3.8-27B"
    _tracker = "tracker-sentinel"

    def generate(self, prompt, temperature=0.0, max_tokens=512):
        return "ok"


def _wrap(inner):
    ctx = SimpleNamespace(config={"llm_mode": "import"})
    return TracedLLM(inner, ctx, role="gt", budget=CostBudget(1.0))


def test_model_is_exposed_for_cache_keys():
    assert _wrap(_Inner()).model == "Qwen/Qwen3.8-27B"


def test_adapter_attributes_are_delegated():
    assert _wrap(_Inner())._tracker == "tracker-sentinel"


def test_missing_model_reads_as_none_not_unknown():
    class _NoModel:
        def generate(self, *a, **k):
            return ""
    assert _wrap(_NoModel()).model is None


def test_edge_classifier_resolves_traced_model():
    from rag_gt.graph.edge_classifier import _resolve_model
    assert _resolve_model(_wrap(_Inner())) == "Qwen/Qwen3.8-27B"
