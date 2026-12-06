"""Review F3: the winner is selected on tune pairs and scored on holdout pairs."""
import random

import pytest

from app.evaluation.split import assign_splits, holdout_pairs, tune_pairs


def _pairs(n, shared_every=0):
    out = []
    for i in range(n):
        facts = [f"d_F{i:04d}a", f"d_F{i:04d}b"]
        if shared_every and i % shared_every == 1:
            facts.append(f"d_F{i - 1:04d}a")  # shares evidence with the previous pair
        out.append({"qa_id": f"Q{i:05d}", "doc": "d", "source_pair_id": f"BP{i}",
                    "question": f"q{i}", "gold_fact_ids": str(facts)})
    return out


def test_split_is_deterministic_and_order_independent():
    a, _ = assign_splits(_pairs(200))
    shuffled = _pairs(200)
    random.Random(7).shuffle(shuffled)
    b, _ = assign_splits(shuffled)
    assert {p["qa_id"]: p["split"] for p in a} == {p["qa_id"]: p["split"] for p in b}


def test_split_is_stable_when_corpus_grows():
    small, _ = assign_splits(_pairs(100))
    big, _ = assign_splits(_pairs(300))
    big_by = {p["qa_id"]: p["split"] for p in big}
    assert all(big_by[p["qa_id"]] == p["split"] for p in small)


def test_fraction_roughly_respected():
    _, info = assign_splits(_pairs(1000), holdout_frac=0.3)
    assert info["mode"] == "holdout"
    assert 0.25 < info["n_holdout"] / 1000 < 0.35


def test_pairs_sharing_a_gold_fact_stay_together():
    pairs, _ = assign_splits(_pairs(400, shared_every=2))
    by = {p["qa_id"]: p["split"] for p in pairs}
    for i in range(1, 400, 2):
        assert by[f"Q{i:05d}"] == by[f"Q{i - 1:05d}"]


def test_tune_and_holdout_are_disjoint():
    pairs, info = assign_splits(_pairs(300))
    t, h = tune_pairs(pairs), holdout_pairs(pairs)
    assert not {p["qa_id"] for p in t} & {p["qa_id"] for p in h}
    assert len(t) + len(h) == 300 == info["n_tune"] + info["n_holdout"]


def test_tiny_set_is_labelled_no_holdout():
    pairs, info = assign_splits(_pairs(5))
    assert info["mode"] == "no_holdout"
    assert len(holdout_pairs(pairs)) == len(tune_pairs(pairs)) == 5


def test_bad_fraction_rejected():
    with pytest.raises(ValueError):
        assign_splits(_pairs(20), holdout_frac=1.0)
