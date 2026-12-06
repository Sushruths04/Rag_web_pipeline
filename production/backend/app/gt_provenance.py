"""GT provenance stamps and live-pair normalisation (review F2).

Imported GT (offline answer_first_v2 run) and live GT (web qagen) pass
different checks. Without a stamp, a demo could show live pairs and quote the
imported pipeline's guarantees. Every pair now carries ``gt_provenance``:

    route        "imported" | "live"
    generator    model ids (live) or the source file + its sha256 (imported)
    checks       the checks this pair actually passed, with thresholds
    gate_version a short hash of the check list, so two runs can be compared

Live pairs are also converted to the same schema as imported pairs
(qa_id, doc, hop_type, gold_fact_ids, answer_clauses, gold_pages), so the eval
scores them against their evidence instead of the answer text.
"""
from __future__ import annotations

import ast
import hashlib
import json
from collections import Counter
from typing import Any, Optional


def _parse(v: Any) -> Any:
    if isinstance(v, str) and v[:1] in "[{":
        try:
            return ast.literal_eval(v)  # literals only
        except (ValueError, SyntaxError):
            return v
    return v


def _gate_version(checks: list[dict]) -> str:
    blob = json.dumps(checks, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# -- imported -----------------------------------------------------------------

def imported_checks(pair: dict) -> list[dict]:
    """Checks recorded in an imported pair (only those with evidence in it)."""
    checks: list[dict] = []
    nec = _parse(pair.get("necessity"))
    if isinstance(nec, dict):
        checks.append({
            "check": "necessity_nli",
            "passed": bool(nec.get("necessity_passed", nec.get("passed", False))),
            "nli_joint": nec.get("nli_joint"),
        })
    ver = _parse(pair.get("verify"))
    if isinstance(ver, dict):
        for k, v in sorted(ver.items()):
            if isinstance(v, bool):
                checks.append({"check": f"verify.{k}", "passed": v})
    if pair.get("gold_bboxes"):
        checks.append({"check": "bbox_grounding", "passed": True})
    return checks


def stamp_imported(pair: dict, source_name: str, source_sha: str) -> dict:
    checks = imported_checks(pair)
    return {
        **pair,
        "gt_provenance": {
            "route": "imported",
            "generator": {"source_file": source_name, "source_sha256": source_sha,
                          "pipeline": "answer_first_v2 (offline)"},
            "checks": checks,
            "gate_version": _gate_version([{k: v for k, v in c.items() if k == "check"}
                                           for c in checks]),
        },
    }


# -- live ---------------------------------------------------------------------

def live_checks(pair: dict, nli_threshold: Optional[float]) -> list[dict]:
    # these gates ran inline in _run_qgen; a pair that exists passed them
    checks = [
        {"check": "answerability", "passed": True},
        {"check": "grounding_nli", "passed": True, "threshold": nli_threshold},
    ]
    if pair.get("necessity_score") is not None:
        checks.append({"check": "necessity_loo_nli", "passed": pair["necessity_score"] > 0,
                       "necessity_score": pair["necessity_score"],
                       "threshold": nli_threshold})
    elif pair.get("depth", 1) > 1:
        checks.append({"check": "necessity_loo_nli", "passed": None, "note": "not run"})
    return checks


def live_pair_to_gt(pair: dict, doc_id: str, index: int, generator: dict,
                    nli_threshold: Optional[float]) -> dict:
    facts = pair.get("facts") or []
    pages = sorted({f.get("page_start") for f in facts if f.get("page_start") is not None})
    checks = live_checks(pair, nli_threshold)
    return {
        "qa_id": f"L-{doc_id}-{index:05d}",
        "doc": doc_id,
        "hop_type": "multi" if pair.get("depth", 1) > 1 else "single",
        "pair_type": pair.get("pair_type"),
        "question": pair.get("question", ""),
        "answer": pair.get("answer", ""),
        # each cited fact is one evidence unit (verbatim source text)
        "answer_clauses": [{"text": f.get("text", ""), "fact_id": f.get("fact_id")}
                           for f in facts if f.get("text")],
        "gold_fact_ids": [f.get("fact_id") for f in facts],
        "gold_pages": pages,
        "necessity_score": pair.get("necessity_score"),
        "gt_provenance": {
            "route": "live",
            "generator": generator,
            "checks": checks,
            "gate_version": _gate_version([{"check": c["check"]} for c in checks]),
        },
    }


def route_summary(pairs: list[dict]) -> dict:
    routes = Counter(p.get("gt_provenance", {}).get("route", "unstamped") for p in pairs)
    gates = Counter(p.get("gt_provenance", {}).get("gate_version", "-") for p in pairs)
    checks = Counter(c["check"] for p in pairs
                     for c in p.get("gt_provenance", {}).get("checks", []))
    return {"by_route": dict(routes), "by_gate_version": dict(gates),
            "check_counts": dict(checks)}
