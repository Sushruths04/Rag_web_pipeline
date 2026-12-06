"""Held-out provenance check: did the selected retriever return every source chunk
of a question's gold facts? Needs no LLM judge and no lexical threshold."""
import argparse, glob, json
from collections import Counter
from pathlib import Path


def check(art: Path) -> dict:
    chunk_of = {}
    for f in glob.glob(str(art / "facts_*.json")):
        for x in json.loads(Path(f).read_text()):
            chunk_of[x["fact_id"]] = x.get("chunk_id")
    gt = {}
    for line in (art / "gt.jsonl").read_text().splitlines():
        if line.strip():
            p = json.loads(line)
            gt[p["qa_id"]] = p
    ev = json.loads((art / "eval_results.json").read_text())
    tot, ok, missing = Counter(), Counter(), 0
    for r in ev["rows"]:
        p = gt[r["qa_id"]]
        src = {chunk_of.get(f) for f in p["gold_fact_ids"]}
        if None in src:
            missing += 1
            continue
        hop = "multi" if p.get("hop_type") != "single" else "single"
        tot[hop] += 1
        ok[hop] += src <= set(r["retrieved"])
    n, k = sum(tot.values()), sum(ok.values())
    return {"winner": ev["winner"], "split": ev["split"], "n": n, "all_source_chunks_retrieved": k,
            "rate": round(k / max(1, n), 4), "no_chunk_id": missing,
            "by_hop": {h: {"n": tot[h], "ok": ok[h], "rate": round(ok[h] / max(1, tot[h]), 4)} for h in tot}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = check(a.artifacts)
    print(json.dumps(res, indent=1))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
