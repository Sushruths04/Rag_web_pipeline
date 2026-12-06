"""Night validation scripts: external benchmark scoring, GT comparison, scale run guard."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    key = f"graft_night_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, ROOT / "scripts" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


def test_kendall_tau_extremes_and_ties():
    ev = _load("external_eval")
    assert ev.kendall_tau([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert ev.kendall_tau([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert ev.kendall_tau([1, 1, 1], [1, 2, 3]) == 0.0  # all tied: no evidence either way
    assert ev.kendall_tau([1, 2, 3], [1, 3, 2]) == pytest.approx(1 / 3)


def test_doc_of_strips_only_the_chunk_suffix():
    ev = _load("external_eval")
    assert ev.doc_of("2401.01234v2_c17") == "2401.01234v2"
    assert ev.doc_of("my_c_doc_c3") == "my_c_doc"


def test_section_text_reads_cached_slim_corpus(tmp_path):
    ev = _load("external_eval")
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "d1.json").write_text('{"id":"d1","sections":[{"text":"a"},{"text":"b"}]}')
    assert ev.section_text(tmp_path, "d1", 1) == "b"
    assert ev.section_text(tmp_path, "d1", 5) == ""  # out of range is empty, not an error


def test_compare_helpers():
    cg = _load("compare_gt")
    assert cg.jaccard(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3)
    assert cg.jaccard([], []) == 0.0
    assert cg.content("What is the accuracy of the proposed method?") == ["accuracy"]
    assert cg.qword("How does it scale?") == "how"
    assert cg.qword("Explain the loss.") == "other"
    assert cg.mean([]) is None


@pytest.mark.parametrize("url,ok", [
    ("https://llm.hpc.itc.rwth-aachen.de/v1", True),
    ("https://api.studio.nebius.ai/v1", False),
    ("", False),
])
def test_scale_run_refuses_non_rwth_endpoints(monkeypatch, url, ok):
    sr = _load("scale_run")
    monkeypatch.setenv("API_BASE_URL", url)
    if ok:
        sr._require_rwth()
    else:
        with pytest.raises(SystemExit):
            sr._require_rwth()


def test_section_text_failed_fetch_is_skipped_not_fatal(tmp_path, monkeypatch):
    ev = _load("external_eval")

    def boom(url, timeout=60.0):
        raise TimeoutError("connect hung")

    monkeypatch.setattr(ev, "_fetch_json", boom)
    monkeypatch.setattr(ev.time, "sleep", lambda s: None)
    assert ev.section_text(tmp_path, "missing", 0) == ""
    # the failure is cached: no second network attempt
    monkeypatch.setattr(ev, "_fetch_json", lambda *a, **k: pytest.fail("refetched"))
    assert ev.section_text(tmp_path, "missing", 0) == ""


# --- exact-section scoring (reviewer finding: vocabulary containment credits wrong sections) ---

def test_assign_section_needs_shared_phrases_not_shared_vocabulary():
    ev = _load("external_eval")
    secs = ["the model is trained on the dataset and the loss is reported for each epoch",
            "we report the dataset size and the model loss in the table for the epoch"]
    sh = [ev.shingles(ev.toks(t)) for t in secs]
    # same words as section 0, but no 5-word phrase in common with it
    other = "the dataset loss the model is reported epoch trained each"
    assert ev.assign_section(other, sh)[0] is None
    assert ev.assign_section("the model is trained on the dataset and the loss", sh) == (0, 1.0)
    assert ev.assign_section("report the dataset size and the model loss", sh)[0] == 1


def test_assign_section_handles_empty_inputs():
    ev = _load("external_eval")
    assert ev.assign_section("", [set()]) == (None, 0.0)
    assert ev.assign_section("one two three four five six", []) == (None, 0.0)


def test_tau_b_matches_tau_without_ties_and_handles_constant():
    ev = _load("external_eval")
    assert ev.tau_b([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(ev.kendall_tau([1, 2, 3, 4], [1, 3, 2, 4]))
    assert ev.tau_b([1, 1, 1], [1, 2, 3]) == 0.0
