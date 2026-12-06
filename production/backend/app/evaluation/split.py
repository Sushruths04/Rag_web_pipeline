"""Frozen tune/holdout split of GT pairs (review F3).

The sweep used to pick the winning retrieval config on the GT pairs and the
final eval then scored the winner on the *same* pairs, so the reported score
was the best of N noisy measurements on the questions it was tuned on.

Here pairs are split once, deterministically:

- Pairs that share any gold fact are put in one group (union-find), so
  near-duplicate questions about the same evidence never sit on both sides.
- A group goes to ``holdout`` when sha256(salt + group key) falls below
  ``holdout_frac``. The assignment depends only on the pair content and the
  salt, not on order, run or sample size: the same pair always lands in the
  same split ("frozen").

The sweep selects on ``tune``; the final eval reports ``holdout``.
"""
from __future__ import annotations

import ast
import hashlib
from typing import Iterable

DEFAULT_HOLDOUT_FRAC = 0.3
DEFAULT_SALT = "graft-holdout-v1"
MIN_PAIRS_FOR_SPLIT = 10


def _as_list(v) -> list:
    if isinstance(v, (list, tuple)):
        return list(v)
    if isinstance(v, str) and v.strip().startswith("["):
        try:
            out = ast.literal_eval(v)  # literals only; never eval()
            return list(out) if isinstance(out, (list, tuple)) else []
        except (ValueError, SyntaxError):
            return []
    return []


def _pair_identity(p: dict) -> str:
    return "|".join(str(p.get(k, "")) for k in ("doc", "source_pair_id", "question"))


def _groups(pairs: list[dict]) -> list[str]:
    """Group key per pair: pairs sharing a gold fact share a key."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    nodes = []
    for p in pairs:
        facts = [f"fact:{f}" for f in _as_list(p.get("gold_fact_ids"))]
        node = facts[0] if facts else f"pair:{_pair_identity(p)}"
        for f in facts[1:]:
            union(node, f)
        find(node)
        nodes.append(node)
    return [find(n) for n in nodes]


def _bucket(key: str, salt: str) -> float:
    h = hashlib.sha256(f"{salt}\n{key}".encode("utf-8")).hexdigest()
    return int(h[:12], 16) / float(16**12)


def assign_splits(
    pairs: Iterable[dict],
    holdout_frac: float = DEFAULT_HOLDOUT_FRAC,
    salt: str = DEFAULT_SALT,
) -> tuple[list[dict], dict]:
    """Return (pairs with a ``split`` field, summary)."""
    pairs = [dict(p) for p in pairs]
    if not 0.0 < holdout_frac < 1.0:
        raise ValueError(f"holdout_frac must be in (0, 1), got {holdout_frac}")
    if len(pairs) < MIN_PAIRS_FOR_SPLIT:
        for p in pairs:
            p["split"] = "all"
        return pairs, {
            "mode": "no_holdout", "reason": f"fewer than {MIN_PAIRS_FOR_SPLIT} pairs",
            "n_tune": len(pairs), "n_holdout": 0, "n_groups": None,
            "holdout_frac": holdout_frac, "salt": salt,
        }
    keys = _groups(pairs)
    for p, k in zip(pairs, keys):
        p["split"] = "holdout" if _bucket(k, salt) < holdout_frac else "tune"
    n_hold = sum(p["split"] == "holdout" for p in pairs)
    # A degenerate draw (all one side) cannot evaluate anything honestly.
    if n_hold == 0 or n_hold == len(pairs):
        for p in pairs:
            p["split"] = "all"
        return pairs, {
            "mode": "no_holdout", "reason": "all groups fell on one side",
            "n_tune": len(pairs), "n_holdout": 0, "n_groups": len(set(keys)),
            "holdout_frac": holdout_frac, "salt": salt,
        }
    return pairs, {
        "mode": "holdout", "n_tune": len(pairs) - n_hold, "n_holdout": n_hold,
        "n_groups": len(set(keys)), "holdout_frac": holdout_frac, "salt": salt,
    }


def tune_pairs(pairs: list[dict]) -> list[dict]:
    return [p for p in pairs if p.get("split") in ("tune", "all", None)]


def holdout_pairs(pairs: list[dict]) -> list[dict]:
    hold = [p for p in pairs if p.get("split") == "holdout"]
    return hold if hold else [p for p in pairs if p.get("split") in ("all", None)]
