#!/usr/bin/env python3
"""Compare GRAFT-generated GT with an external benchmark's QA on the SAME papers.

Both sets go through the same deterministic checks (no LLM unless --judge):

  grounding      answer entailed by its own cited evidence (local NLI, best
                 3-sentence window), and every number in the answer present
                 in the evidence
  evidence       how precise the evidence pointer is: chars of evidence,
                 page numbers, bounding boxes
  coverage       pages of each paper touched by GRAFT evidence; share of the
                 benchmark's gold sections that contain GRAFT evidence
  shortcut       share of question content words that appear verbatim in the
                 evidence (high = a keyword search answers it trivially)
  diversity      near-duplicate questions within a paper (token Jaccard >=
                 0.7), question length, question-word mix
  retrieval      hit@5 of the same retrievers on each question set
  judge          optional blind LLM judge via the API on a sample of each set
                 (a different model from the generator)

    python scripts/compare_gt.py --run-dir <runs>/<id> --bench-dir ../data_bench/open_ragbench \
        --out docs/results/night/compare_50.json [--judge-model mistralai/Mistral-Small-3.2-24B-Instruct-2506 --env-file ../../RAG_GT/.env]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "production" / "backend"), str(ROOT / "src"), str(ROOT / "scripts")]

STOP = set("""a an the of in on for to and or is are was were be been by with from at as that this these those
what which who whom whose when where why how does do did can could would should will shall may might must
it its their there than then into about between over under such any all each other more most some no not
paper study authors proposed propose method approach use used using based""".split())
_TOK = re.compile(r"[a-z0-9]+")


def toks(s):
    return _TOK.findall((s or "").lower())


def content(s):
    return [t for t in toks(s) if t not in STOP and len(t) > 2]


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def mean(xs):
    return round(statistics.mean(xs), 4) if xs else None


def qword(q):
    w = (toks(q) or ["?"])[0]
    return w if w in {"what", "how", "why", "which", "who", "when", "where", "does", "is", "are", "can"} else "other"


def load_env(path):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


JUDGE_PROMPT = """You are grading one question-answer pair for a retrieval benchmark.
Use ONLY the evidence text. Reply with JSON only:
{{"answerable": true|false, "correct": true|false, "self_contained": true|false, "quality": 1-5}}
- answerable: the evidence contains what is needed to answer the question
- correct: the answer is fully supported by the evidence (no contradiction, nothing invented)
- self_contained: the question makes sense without seeing the paper (no "this method", "the table above")
- quality: overall usefulness as a test question (5 = specific, unambiguous, non-trivial)

EVIDENCE:
{evidence}

QUESTION: {question}
ANSWER: {answer}
"""


def judge(items, model, extra, seed=0, n=60):
    from json_repair import repair_json

    from rag_gt.core.llm import APILLM, _extract_json

    llm = APILLM(os.environ["API_BASE_URL"], os.environ["API_KEY"], model)
    llm.extra_body = extra
    rng = random.Random(seed)
    sample = rng.sample(items, min(n, len(items)))
    out = []
    for it in sample:
        raw = llm.generate(JUDGE_PROMPT.format(evidence=it["evidence"][:3000], question=it["question"],
                                               answer=it["answer"]), temperature=0.0, max_tokens=120)
        try:
            d = json.loads(repair_json(_extract_json(raw)))
            if isinstance(d, dict):
                out.append(d)
        except Exception:
            pass
    def rate(k):
        v = [bool(d.get(k)) for d in out if k in d]
        return round(sum(v) / len(v), 4) if v else None
    q = [float(d["quality"]) for d in out if isinstance(d.get("quality"), (int, float))]
    return {"n_judged": len(out), "n_sample": len(sample), "answerable": rate("answerable"),
            "correct": rate("correct"), "self_contained": rate("self_contained"),
            "quality_mean": mean(q)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--bench-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--judge-n", type=int, default=60)
    ap.add_argument("--env-file", default=None)
    args = ap.parse_args()

    from app.evaluation.matching import best_window, numbers_consistent, score_pair
    from app.stages import graft
    from external_eval import doc_of, section_text
    from rag_gt.rag.retriever import BM25Retriever, DenseRetriever, HybridRetriever
    from rag_gt.validation.nli_check import nli_batch

    state = pickle.loads((args.run_dir / "state.pkl").read_bytes())
    chunks = graft._corpus_chunks(state)
    docs = sorted({doc_of(c["chunk_id"]) for c in chunks})
    pages_per_doc = {d: p.page_count for d, p in state["profiles"].items()}
    ours = [json.loads(l) for l in (args.run_dir / "artifacts" / "gt.jsonl").read_text().splitlines() if l.strip()]

    queries = json.loads((args.bench_dir / "queries.json").read_text())
    qrels = json.loads((args.bench_dir / "qrels.json").read_text())
    answers = json.loads((args.bench_dir / "answers.json").read_text())
    theirs = []
    for qid, rel in qrels.items():
        if rel["doc_id"] in docs:
            sec = section_text(args.bench_dir, rel["doc_id"], int(rel["section_id"]))
            if sec:
                theirs.append({"qid": qid, "doc": rel["doc_id"], "section_id": int(rel["section_id"]),
                               "question": queries[qid]["query"], "answer": answers.get(qid, ""),
                               "type": queries[qid].get("type"), "source": queries[qid].get("source"),
                               "section": sec})

    # unify: question, answer, evidence text, doc
    ours_u = [{"question": p["question"], "answer": p["answer"], "doc": p["doc"],
               "evidence": " ".join(c["text"] for c in p.get("answer_clauses", [])),
               "pages": p.get("gold_pages") or [], "hop": p.get("hop_type")} for p in ours]
    theirs_u = [{"question": t["question"], "answer": t["answer"], "doc": t["doc"],
                 "evidence": t["section"], "pages": [], "hop": "single"} for t in theirs]

    def grounding(items):
        jobs = [(best_window(it["answer"], it["evidence"]), it["answer"]) for it in items]
        scores = nli_batch(jobs) if jobs else []
        nums = [numbers_consistent(it["answer"], it["evidence"]) for it in items]
        return {"nli_entailed_rate": mean([1.0 if s >= 0.5 else 0.0 for s in scores]),
                "nli_mean": mean(scores), "numbers_consistent_rate": mean([1.0 if x else 0.0 for x in nums])}

    def shortcut(items):
        return mean([len(set(content(it["question"])) & set(toks(it["evidence"]))) / max(1, len(set(content(it["question"]))))
                     for it in items])

    def diversity(items):
        by = defaultdict(list)
        for it in items:
            by[it["doc"]].append(content(it["question"]))
        dup = tot = 0
        for qs in by.values():
            for i in range(len(qs)):
                tot += 1
                if any(jaccard(qs[i], qs[j]) >= 0.7 for j in range(len(qs)) if j != i):
                    dup += 1
        return {"near_duplicate_rate": round(dup / tot, 4) if tot else None,
                "question_words_mean": mean([len(toks(it["question"])) for it in items]),
                "answer_words_mean": mean([len(toks(it["answer"])) for it in items]),
                "question_word_mix": dict(Counter(qword(it["question"]) for it in items).most_common())}

    # retrieval hit@5 with the same retrievers: ours scored by evidence units, theirs by section containment
    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever(chunks, model="all-MiniLM-L6-v2")
    hybrid = HybridRetriever(chunks, dense_retriever=dense)
    text = {c["chunk_id"]: c["text"] for c in chunks}
    mem = {"bm25": bm25, "dense": dense, "hybrid": hybrid}
    dense.prime_queries([p["question"] for p in ours] + [t["question"] for t in theirs])

    def their_rel(cid, t, stoks):
        if doc_of(cid) != t["doc"]:
            return False
        ct = toks(text[cid])
        return bool(ct) and sum(x in stoks for x in ct) / len(ct) >= 0.5

    retrieval = {}
    for mode in ("bm25", "vector", "hybrid"):
        o = [score_pair(p, [text[c] for c, _ in graft._retrieve(mem, mode, p["question"], 5)]) for p in ours]
        th = []
        for t in theirs:
            st = set(toks(t["section"]))
            th.append(any(their_rel(c, t, st) for c, _ in graft._retrieve(mem, mode, t["question"], 5)))
        retrieval[mode] = {"graft_recall@5": mean([r["recall"] for r in o]),
                           "graft_doc_hit@5": mean([1.0 if any(doc_of(c) == p["doc"] for c, _ in graft._retrieve(mem, mode, p["question"], 5)) else 0.0 for p in ours]),
                           "bench_section_hit@5": mean([1.0 if x else 0.0 for x in th])}

    # coverage
    pages_touched = defaultdict(set)
    for p in ours:
        pages_touched[p["doc"]].update(p.get("gold_pages") or [])
    page_cov = mean([len(pages_touched[d]) / pages_per_doc[d] for d in docs if pages_per_doc.get(d)])
    sec_hits = []
    our_facts_by_doc = defaultdict(list)
    for p in ours:
        our_facts_by_doc[p["doc"]] += [set(toks(c["text"])) for c in p.get("answer_clauses", [])]
    for t in theirs:
        st = set(toks(t["section"]))
        sec_hits.append(any(f and len(f & st) / len(f) >= 0.8 for f in our_facts_by_doc[t["doc"]]))

    prof = json.loads((args.run_dir / "artifacts" / "stage_profile.json").read_text())["totals"]
    res = {
        "papers": len(docs),
        "graft": {"pairs": len(ours), "pairs_per_paper": round(len(ours) / len(docs), 2),
                  "multi_hop_share": mean([1.0 if p.get("hop_type") == "multi" else 0.0 for p in ours]),
                  "grounding": grounding(ours_u), "shortcut_overlap": shortcut(ours_u),
                  "diversity": diversity(ours_u),
                  "evidence": {"chars_mean": mean([len(x["evidence"]) for x in ours_u]),
                               "has_pages_rate": mean([1.0 if x["pages"] else 0.0 for x in ours_u]),
                               "provenance_stamped_rate": mean([1.0 if p.get("gt_provenance") else 0.0 for p in ours])},
                  "coverage": {"page_coverage_mean": page_cov},
                  "cost": {"llm_calls_per_pair": round(prof.get("llm_calls", 0) / max(1, len(ours)), 1),
                           "pipeline_wall_s_per_pair": round(prof.get("wall_s", 0) / max(1, len(ours)), 1)}},
        "benchmark": {"pairs": len(theirs), "pairs_per_paper": round(len(theirs) / len(docs), 2),
                      "grounding": grounding(theirs_u), "shortcut_overlap": shortcut(theirs_u),
                      "diversity": diversity(theirs_u),
                      "evidence": {"chars_mean": mean([len(x["evidence"]) for x in theirs_u]),
                                   "has_pages_rate": 0.0},
                      "type_mix": dict(Counter(t["type"] for t in theirs)),
                      "source_mix": dict(Counter(t["source"] for t in theirs))},
        "overlap": {"bench_sections_containing_graft_evidence": mean([1.0 if x else 0.0 for x in sec_hits])},
        "retrieval_hit@5": retrieval,
    }
    if args.judge_model:
        if args.env_file:
            load_env(args.env_file)
        if "rwth-aachen.de" not in os.getenv("API_BASE_URL", ""):
            raise SystemExit("judge refused: only the free RWTH endpoint is allowed")
        extra = {"chat_template_kwargs": {"enable_thinking": False}} if "qwen" in args.judge_model.lower() else {}
        res["judge"] = {"model": args.judge_model,
                        "graft": judge(ours_u, args.judge_model, extra, n=args.judge_n),
                        "benchmark": judge(theirs_u, args.judge_model, extra, n=args.judge_n)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1)[:4000])


if __name__ == "__main__":
    main()
