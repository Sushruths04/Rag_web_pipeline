"""Review F2: every GT pair says which route made it and which checks it passed;
live pairs use the same schema as imported ones."""
from app.gt_provenance import (
    live_pair_to_gt, route_summary, stamp_imported,
)
from app.evaluation.matching import score_pair

LIVE = {
    "chain_fact_ids": ["d_F001", "d_F002"], "question": "What load and dwell time?",
    "answer": "98 N for 15 s.", "depth": 2, "pair_type": "multi_page",
    "necessity_score": 1.0,
    "facts": [{"fact_id": "d_F001", "text": "The test load is 98 N.", "page_start": 3},
              {"fact_id": "d_F002", "text": "The dwell time is 15 s.", "page_start": 4}],
}
GEN = {"gt_model": "Qwen/Qwen3.8-27B", "answer_model": "Qwen/Qwen3.8-27B"}


def test_live_pair_gets_imported_schema_and_stamp():
    g = live_pair_to_gt(LIVE, "din_iso_6507_1", 1, GEN, 0.85)
    assert g["qa_id"] == "L-din_iso_6507_1-00001" and g["doc"] == "din_iso_6507_1"
    assert g["hop_type"] == "multi" and g["gold_pages"] == [3, 4]
    assert [c["text"] for c in g["answer_clauses"]] == ["The test load is 98 N.",
                                                         "The dwell time is 15 s."]
    prov = g["gt_provenance"]
    assert prov["route"] == "live" and prov["generator"] == GEN
    assert {c["check"] for c in prov["checks"]} == {"answerability", "grounding_nli",
                                                     "necessity_loo_nli"}


def test_live_pair_scored_against_evidence_not_answer():
    g = live_pair_to_gt(LIVE, "d", 1, GEN, 0.85)
    # chunk holds the evidence but not the short answer string
    row = score_pair(g, ["Clause 5: the test load is 98 N. Clause 6: the dwell time is 15 s."])
    assert row["recall"] == 1.0


def test_missing_necessity_on_multihop_is_marked_not_run():
    g = live_pair_to_gt({**LIVE, "necessity_score": None}, "d", 1, GEN, 0.85)
    nec = [c for c in g["gt_provenance"]["checks"] if c["check"] == "necessity_loo_nli"][0]
    assert nec["passed"] is None and nec["note"] == "not run"


def test_imported_stamp_lists_recorded_checks():
    p = {"qa_id": "Q1", "necessity": "{'nli_joint': 0.998, 'necessity_passed': True}",
         "verify": "{'bridge_in_both': True, 'necessity_passed': True}",
         "gold_bboxes": "{'x': [1]}"}
    s = stamp_imported(p, "gt.json", "ab" * 32)
    prov = s["gt_provenance"]
    assert prov["route"] == "imported" and prov["generator"]["source_sha256"] == "ab" * 32
    names = {c["check"] for c in prov["checks"]}
    assert {"necessity_nli", "verify.bridge_in_both", "bbox_grounding"} <= names


def test_gate_version_differs_between_routes():
    live = live_pair_to_gt(LIVE, "d", 1, GEN, 0.85)
    imp = stamp_imported({"necessity": {"necessity_passed": True}}, "f", "0" * 64)
    summ = route_summary([live, imp])
    assert summ["by_route"] == {"live": 1, "imported": 1}
    assert len(summ["by_gate_version"]) == 2
