#!/usr/bin/env python3
"""Rescore a finished run's held-out evaluation with the current evidence
metric, using the chunks the run retrieved (no retrieval, no LLM).

    python scripts/rescore_evidence.py --run-dir <runs>/<id> --out docs/results/night/evidence_50.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "production" / "backend"), str(ROOT / "src")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from app.evaluation import matching as m
    from app.stages import graft
    from rag_gt.validation.nli_check import nli_batch

    state = pickle.loads((args.run_dir / "state.pkl").read_bytes())
    text = {c["chunk_id"]: c["text"] for c in graft._corpus_chunks(state)}
    gt = {}
    for line in (args.run_dir / "artifacts" / "gt.jsonl").read_text().splitlines():
        if line.strip():
            p = json.loads(line)
            gt[p["qa_id"]] = p
    ev = json.loads((args.run_dir / "artifacts" / "eval_results.json").read_text())
    rows, by_hop = [], {}
    for r in ev["rows"]:
        pair = gt[r["qa_id"]]
        new = m.score_pair_evidence(pair, [text[c] for c in r["retrieved"]], nli_batch)
        row = {"qa_id": r["qa_id"], "hop_type": r.get("hop_type"), "recall": r["recall"],
               "evidence_recall_v1": r.get("evidence_recall"), **new}
        rows.append(row)
        by_hop.setdefault(r.get("hop_type"), []).append(row)
    agg = m.aggregate_evidence(rows)
    n = len(rows)
    out = {
        "run_dir": str(args.run_dir), "n": n, "winner": ev.get("winner", {}).get("config"),
        "lexical_recall": round(sum(r["recall"] for r in rows) / n, 4),
        "evidence_recall_v1": round(sum(r["evidence_recall_v1"] or 0 for r in rows) / n, 4),
        "evidence_v2": agg,
        "by_hop_v2": {h: round(sum(r["evidence_recall"] for r in rs) / len(rs), 4) for h, rs in by_hop.items()},
        "still_lexical_only": sum(1 for r in rows if r["recall"] == 1 and r["evidence_recall"] == 0),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
