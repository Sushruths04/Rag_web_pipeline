"""Review F1: evidence scoring withdraws credit the lexical rule gives to
contradicting or number-changed chunks."""
from app.evaluation.matching import (
    aggregate_evidence, best_window, numbers_consistent, score_pair,
    score_pair_evidence, unit_hit,
)

UNIT = "The test force for HV 10 is 98.07 N."
PAIR = {"qa_id": "Q1", "answer_clauses": [{"text": UNIT}]}


def fake_nli(pairs):
    # entails only when the premise actually states the unit without negation
    return [0.95 if ("98.07 N" in p and " not " not in f" {p} ") else 0.02 for p, _ in pairs]


def test_lexical_rule_credits_a_contradiction_but_evidence_does_not():
    contra = "The test force for HV 10 is not 98.07 N."
    assert unit_hit(UNIT, [contra])  # the F1 bug: lexical says hit
    ev = score_pair_evidence(PAIR, [contra], fake_nli)
    assert ev["evidence_recall"] == 0.0 and not ev["evidence_hit"]


def test_changed_number_blocked_without_calling_nli():
    calls = []
    changed = "The test force for HV 10 is 49.03 N."
    assert unit_hit(UNIT, [changed])
    ev = score_pair_evidence(PAIR, [changed], lambda ps: calls.extend(ps) or [1.0] * len(ps))
    assert ev["evidence_recall"] == 0.0 and ev["numeric_blocked"] == 1 and not calls


def test_true_support_is_credited():
    ok = "Table 2 lists forces. The test force for HV 10 is 98.07 N. Dwell time is 15 s."
    ev = score_pair_evidence(PAIR, [ok], fake_nli)
    assert ev["evidence_recall"] == 1.0 and ev["evidence_hit"]


def test_numbers_consistent_handles_decimal_comma():
    assert numbers_consistent("98,07 N", "force 98.07 N")
    assert not numbers_consistent("98.07 N and 15 s", "force 98.07 N")


def test_best_window_picks_evidence_sentences_in_long_chunk():
    filler = " ".join(f"Unrelated sentence number {i}." for i in range(60))
    chunk = filler + " " + UNIT + " " + filler
    assert UNIT in best_window(UNIT, chunk)


def test_aggregate_reports_withdrawn_credit():
    contra = "The test force for HV 10 is not 98.07 N."
    row = score_pair(PAIR, [contra])
    row.update(score_pair_evidence(PAIR, [contra], fake_nli))
    agg = aggregate_evidence([row])
    assert agg["evidence_recall"] == 0.0
    assert agg["lexical_minus_evidence_recall"] == 1.0
