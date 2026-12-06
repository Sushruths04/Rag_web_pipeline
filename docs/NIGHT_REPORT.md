# Night report: GRAFT at 50 and 100 PDFs (2026-12-06)

Branch `wp8-night-scale` (off `scaleup-a100` @ 5262362). All numbers below come from commands that ran tonight. Raw outputs are in `docs/results/night/` (committed) and `docs/results/raw/night/` (git-ignored: run directories, logs, LLM exchanges).

**Setup**
- LLM: `Qwen/Qwen3.8-27B` via the free RWTH API (thinking off). Judge: `mistralai/Mistral-Small-3.2-24B-Instruct-2506`, also via RWTH.
- Small models ran locally on the laptop GPU (RTX A2000 8 GB).
- Corpus: Open RAG Bench (Vectara), arXiv papers with human/LLM-written questions, each with a gold paper and gold section. The PDFs stay local (CC-BY-NC-4.0).
- **Cost:** real cost is $0, since the RWTH API is free. Costs labelled "assumed" use a deliberately high $1 / $3 per million tokens.

## 1. Results in short

| Question | Answer |
|---|---|
| Does the pipeline run end to end at 50 PDFs? | Yes. All 19 stages completed for 50 papers (760 pages) in 25 min warm, with 0 failed stages. |
| Does it run at 100 PDFs? | Yes. All 19 stages completed for 100 papers (1,580 pages) in 78 min, with 0 failed stages, 0 LLM errors and 2,330 QA pairs. Scaling is about linear; quality holds (held-out recall 0.972 → 0.959). |
| Does GRAFT pick the same retrieval method as an independent benchmark? | **Yes, in both runs.** GRAFT and the benchmark's questions (385 at 50 PDFs, 618 at 100) both put hybrid+rerank first and vector last at every k. Kendall tau over all 12 setups: 0.82–0.85 at 50 PDFs, 0.75–0.82 at 100. |
| Is our generated GT as good as the benchmark's QA? | On correctness and evidence precision, yes. A blind judge (a different model) found 0/100 of our pairs wrong vs 7/100 of the benchmark's (Fisher exact p = 0.014). Our evidence is 20× tighter, with a page number on every pair. Weaker on question variety and multi-hop share. |
| What broke at scale? | 6 problems. All fixed with tests and committed; none of the fixes loosens a GT gate. |

## 2. Benchmarks used

| Benchmark | What it measures |
|---|---|
| API load test (`scripts/bench_llm.py`), real GRAFT prompt mix | Throughput, latency and errors vs concurrency |
| Open RAG Bench (Vectara): 385 questions on the 50 papers, 618 on the 100 | Retrieval quality on independent questions (gold section hit, MRR) |
| GT comparison (`scripts/compare_gt.py`) | Our pairs vs the benchmark's pairs on the same papers |
| Blind LLM judge (different model from the generator) | Answerable, correct, self-contained, quality 1–5 |
| Helper-model throughput (`scripts/bench_helpers.py`) | Embeddings, NLI, reranker and Docling on laptop vs GV100 vs V100 |

## 3. Run at 50 PDFs

`set50.json`: 50 papers with benchmark questions (≤ 30 pages each), 760 pages. Config: `doc_workers=8`, `max_single_chains=60`, sweep over bm25/vector/hybrid/hybrid+rerank × k 3/5/10, max_cost_usd 25.

| | |
|---|---|
| Status | completed, 19/19 stages, 0 failed |
| Wall time, warm (extraction from cache) | 1,501 s (25 min) |
| Wall time, cold (sum of measured cold stage times) | ~50 min: extract 991 s, graph 1,290 s, qagen 503 s, the rest ~300 s |
| LLM calls (warm run) | 6,868 (9.0 per page); 0 errors |
| Tokens (estimate) | 4.62 M in, 0.19 M out |
| Cost | $0 real; $5.19 assumed |
| Facts extracted / kept | 22,787 / 20,210 |
| Candidate questions | 3,000 single-fact (capped from 20,210) + 100 multi-hop |
| QA pairs passing all gates | 1,224 (39%); 861 tune / 363 held-out |
| Graph edges | 142 |

**GRAFT leaderboard** (tune split; score `f1_rw` = F1 weighted by required units):

| config | f1_rw | recall | hit rate |
|---|---|---|---|
| **hybrid+rerank@3 (winner)** | **0.941** | 0.960 | 0.954 |
| hybrid+rerank@5 | 0.939 | 0.972 | 0.968 |
| bm25@3 | 0.904 | 0.924 | 0.913 |
| hybrid@5 | 0.859 | 0.932 | 0.927 |
| vector@10 | 0.710 | 0.844 | 0.841 |

**Held-out evaluation** of the winner (363 pairs never used for selection):

| metric | value |
|---|---|
| lexical recall | 0.972 |
| f1_rw | 0.955 |
| hit rate | 0.970 (single-fact 0.974, multi-hop 0.895) |
| evidence recall, metric v1 | 0.639 |
| evidence recall, metric v2 (section 6, fix 5) | **0.941** |

## 4. Run at 100 PDFs

`set100.json` = the 50 papers above + 30 more with benchmark questions + 20 hard negatives (papers without benchmark questions), 1,580 pages. Same config. Extraction for the first 50 came from the 50-PDF run's cache; the other 50 papers ran cold.

| | 50 PDFs | 100 PDFs |
|---|---|---|
| status | completed, 0 failed | completed, 0 failed |
| wall time | 25 min (extraction from cache) | 78 min (half the papers cold) |
| LLM calls / errors | 6,868 / 0 | 17,996 / 0 |
| LLM calls per page | 9.0 | 11.4 |
| tokens (estimate) in / out | 4.6 M / 0.19 M | 13.0 M / 0.77 M |
| cost: real / assumed | $0 / $5.19 | $0 / $15.28 |
| Docling failures | not counted (run predates fix 3) | **0** |
| facts kept | 20,210 | 38,032 |
| QA pairs (tune / held-out) | 1,224 (861 / 363) | 2,330 (1,621 / 709) |
| pairs per paper | 24.5 | 23.3; hard negatives 22.8, papers with questions 23.4; no paper with 0 |
| GRAFT winner | hybrid+rerank@3 | hybrid+rerank@3 |
| held-out recall / f1_rw / hit rate | 0.972 / 0.955 / 0.970 | 0.959 / 0.945 / 0.955 |
| held-out evidence recall (v2) | 0.941 | 0.931 |

Stage times, 50 → 100 papers:

| stage | 50 | 100 | ratio |
|---|---|---|---|
| question generation | 503 s | 1,215 s | 2.4× |
| sweep (12 setups) | 324 s | 723 s | 2.2× |
| chunk | 36 s | 76 s | 2.1× |
| final_eval | 50 s | 89 s | 1.8× |
| extract | 38 s (cached) | 769 s (50 papers cold) | not comparable |
| graph | 345 s (edges cached) | 1,452 s (50 papers cold) | not comparable |

What this shows:
- **Linear scaling.** Where both runs did the same work, cost grows about linearly with the number of papers.
- **Stable quality.** The held-out metrics barely move: recall −0.013, evidence recall −0.010, with a corpus twice as large and twice as many distractor chunks.
- **Hard negatives behave like the rest.** Papers without benchmark questions produce as many pairs as the others.
- **A 1,000-PDF estimate.** On the RWTH API at ~1.3 req/s, extraction + graph + question generation for 1,000 PDFs would take about 1.5–2 days. That is the case for the A100.

**Run details.**
- The 100-PDF run's clean stage ran before fix 6, so its pairs still include reference-list entries.
- Its final evaluation loaded the evidence metric after fix 5 was committed, so it reports v2 directly.


## 5. External validation: does GRAFT choose what the benchmark would choose?

`scripts/external_eval.py` scores the same 12 retrieval setups on the benchmark's 385 questions for the 50 papers. A retrieved chunk counts as relevant when it comes from the gold paper and ≥ 50% of its tokens lie in the gold section.

| setup | GRAFT f1_rw | benchmark section hit | benchmark MRR |
|---|---|---|---|
| hybrid+rerank@3 | **0.941** | 0.969 | 0.931 |
| bm25@3 | 0.904 | 0.925 | 0.868 |
| hybrid@3 | 0.843 | 0.920 | 0.868 |
| vector@3 | 0.670 | 0.873 | 0.809 |
| hybrid+rerank@10 | 0.929 | **0.997** | **0.936** |

- **Same method.** Both put hybrid+rerank first and vector last, at every k, in both runs.
- **One swap in the middle.** BM25 and plain hybrid are close, and they swap at some k. Within each k: 50 PDFs, tau 1.0 at k=3 by section hit and 0.67 elsewhere; 100 PDFs, tau 0.67 at every k (one swap among 4).
- **Agreement across all 12 setups:** Kendall tau 0.815 (GRAFT recall vs section hit) and 0.848 (vs MRR). On `f1_rw` it is 0.42 / 0.58.
- **Where they differ is k.** GRAFT picks top-3 because `f1_rw` penalizes extra context. The benchmark's hit rate always rewards more context. That's why GRAFT's pick ranks 5th of 12 by hit rate. By MRR it ranks 3rd, only 0.006 below the best.

At 100 PDFs (618 questions, 12,748 chunks):
- **Benchmark best:** hybrid+rerank@10, section hit 0.981, MRR 0.917.
- **GRAFT's pick:** hybrid+rerank@3, section hit 0.950, MRR 0.911.
- **Agreement:** tau 0.754 (recall vs section hit) and 0.818 (recall vs MRR).

Query latency: bm25 3 ms, vector 2 ms, hybrid 9 ms, hybrid+rerank 103 ms per query (laptop).

## 6. Our GT vs the benchmark's QA (same 50 papers)

`scripts/compare_gt.py`. Every check is applied the same way to both sets.

| check | GRAFT, 50 PDFs | Benchmark, 50 | GRAFT, 100 PDFs | Benchmark, 100 |
|---|---|---|---|---|
| pairs (per paper) | 1,224 (24.5) | 385 (7.7) | 2,330 (23.3) | 618 (7.7 on its 80 papers) |
| evidence pointer, mean size | 168 characters + page | 3,601 characters (section) | 166 characters + page | 3,361 characters |
| page given / provenance stamp | 100% / 100% | 0% / none | 100% / 100% | 0% / none |
| **blind judge: correct** | **100%** (n=60) | 91.7% | **100%** (n=100) | 93% |
| blind judge: answerable | 100% | 95% | 100% | 95% |
| blind judge: self-contained | 100% | 98.3% | 99% | 100% |
| blind judge: quality 1–5 | **4.33** | 4.05 | **4.32** | 4.05 |
| answer entailed by evidence (local NLI) | 98.0% | 38.4% | 97.9% | 38.4% |
| numbers in answer found in evidence | 100% | 96.1% | 99.8% | 95.8% |
| keyword shortcut (lower = harder) | 0.69 | 0.72 | 0.68 | 0.71 |
| bm25 / vector / hybrid hit@5 | 0.95 / 0.79 / 0.93 | 0.95 / 0.92 / 0.96 | 0.95 / 0.78 / 0.93 | 0.94 / 0.91 / 0.95 |
| near-duplicate questions | 1.3% | 0% | 1.9% | 0% |
| questions starting with "what" | 76% | 35% | 77% | 36% |
| multi-hop share | 4.9% | n/a | 4.3% | n/a |
| pages of each paper covered | 77% | n/a | 74% | n/a |
| benchmark gold sections containing our evidence | 69% | n/a | 69% | n/a |
| cost per pair | 5.6 calls, 1.2 s, $0 (warm) | curated | 7.7 calls, 2.0 s, $0 | curated |

Judge significance at 100 pairs each (Fisher exact): correct 100 vs 93, p = 0.014; answerable 100 vs 95, p = 0.059.

How to read this:
- **Precision of evidence.** This is GRAFT's clearest advantage. Each pair points to a 168-character span on a known page, where the benchmark points to a whole section. A RAG evaluator can check the exact supporting text instead of a 3,600-character section.
- **Quality, judged by a different model.** Across 160 judged GRAFT pairs (60 + 100), none was judged wrong. 12 of 160 benchmark pairs were. The difference at 100 pairs is significant (p = 0.014).
- **The NLI grounding gap (98% vs 38%) is partly built in.** Our generator already uses that same NLI model as a gate. Also, 62% of the benchmark answers are abstractive, which NLI scores harshly. The judge row is the fairer comparison.
- **Not easier.** The keyword-shortcut rate and BM25 hit@5 are about the same as the benchmark's, so our questions are not easier for lexical retrieval.
- **Weaker:**
  - question variety (mostly "what"; yes/no questions are rejected by design)
  - multi-hop share (5%)
  - no questions about figures (a third of the benchmark's questions use images)

## 7. Problems found at scale, and fixes (all on `wp8-night-scale`, with tests)

| # | Problem (measured) | Fix | Commit |
|---|---|---|---|
| 1 | Graph and qagen handled one paper at a time; at ~2.7 min per paper waiting on the API, 100 PDFs would not finish in a night | `doc_workers`: papers run in a thread pool. Graph went from 160 s to 26 s per paper (6×). Also fixed 3 thread bugs this exposed: lost counter updates, lost cost spend, papers swapping gate statistics | 2c9b9d9 |
| 2 | QA generation made one candidate per kept fact: 20,210 candidates for 50 papers, ~11 h of API calls, while far fewer pairs are kept | `max_single_chains`: N single-fact candidates per paper, evenly spread in document order. Multi-hop chains are always kept; gates unchanged | e084fec |
| 3 | Docling's model files were not cached in offline mode, so 8/50 papers silently lost all table structure | Fallback now leaves a `docling_failed` note, metric and warning. Models cached (506 MB; downloads needed IPv4, see #4). The 100-PDF run had 0 failures | cbe2caf |
| 4 | On this network IPv6 connections hang silently; external_eval sat idle for 12 min | Fetches use IPv4, time out after 60 s, and skip the paper on failure | d111371 |
| 5 | Evidence metric v1 rejected 120/363 held-out pairs whose gold fact sat word for word in the retrieved chunk: a caption in the NLI premise drove DeBERTa from 0.95 to 0.006 | Metric v2 (evaluation only): word-for-word support (≥ 90% coverage, blocks of ≥ 4 tokens, no added negation; the number check runs first) plus 1–3-sentence NLI windows. 0.639 → 0.941 | 0f1ec8a |
| 6 | 25/1,224 pairs were built on reference-list entries ("What journal published …?") | `is_bibliography_entry` added to all 3 filter tiers; flags 2% of facts, and 12/12 sampled flags were real references. Stricter gate | e4314a2 |

Also measured, unchanged:
- **Rejected yes/no questions.** About 9% of chains produce "no parsable question" because the model writes yes/no questions, which the gate rejects on purpose.
- **Document types.** 43/50 arXiv papers are typed NARRATIVE; the profiler has no "scientific paper" type.

Tests: engine 840 passed / 4 skipped, backend 122 passed (`scripts/test_all.sh`).

## 8. Hardware: what the A100 would change, measured on what we have

**API (RWTH, Qwen3.8-27B), real GRAFT prompt mix, 32 requests per level:**

| concurrency | req/s | output tok/s | p50 | p95 | errors |
|---|---|---|---|---|---|
| 2 | 0.46 | 81 | 1.0 s | 18.5 s | 0 |
| 4 | 0.75 | 127 | 1.5 s | 18.0 s | 0 |
| 8 | 1.14 | 208 | 2.1 s | 19.3 s | 0 |
| 16 | 1.31 | 228 | 2.7 s | 19.6 s | 0 |

The ceiling is about 1.3 req/s. Fact extraction prompts (segment, ~650 output tokens) take about 16 s each. At 1,000 PDFs (~16k pages, ~9 calls per page), the API alone would need about 30 h. A self-hosted vLLM on the A100 is what removes that bottleneck (`deploy/k8s/vllm-a100-*.yaml`).

**Helper models (items/s; Docling in pages/s):**

| model | laptop RTX A2000 | Quadro GV100 | Tesla V100 16 GB | GV100 node CPU |
|---|---|---|---|---|
| embeddings MiniLM | 368 | 787 | 807 | 100 |
| embeddings bge-base | 26 | 110 | 112 | 7.3 |
| NLI DeBERTa-v3-base | 14.5 | 64 | 73 | 2.3 |
| reranker MiniLM | 148 | 642 | 670 | 33 |
| Docling with tables (8 papers, 188 pages) | not measured | 4.2 p/s | 3.8 p/s | 0.73 p/s |

- **Speed-up:** a V100 or GV100 is 4–5× the laptop GPU for NLI and the reranker, and 28–32× CPU for NLI.
- **Docling at 1,000 PDFs:** about 1 h on one Volta GPU vs about 6 h on CPU.
- **Cleanup:** both cluster pods were deleted after their run. No API key was on the cluster.

## 9. Reproduce

```bash
python scripts/bench_llm.py --env-file ../../RAG_GT/.env --model Qwen/Qwen3.8-27B \
  --extra-body '{"chat_template_kwargs":{"enable_thinking":false}}' --concurrency 2 4 8 16 --requests 32
python scripts/scale_run.py --env-file ../../RAG_GT/.env --pdf-dir ../data_bench/open_ragbench/pdfs \
  --docs-json ../data_bench/open_ragbench/set50.json --label s50 --config '{"doc_workers":8,"max_single_chains":60}'
python scripts/external_eval.py --run-dir <run> --bench-dir ../data_bench/open_ragbench --out docs/results/night/ext_50.json
python scripts/compare_gt.py --run-dir <run> --bench-dir ../data_bench/open_ragbench --out docs/results/night/compare_50.json \
  --judge-model mistralai/Mistral-Small-3.2-24B-Instruct-2506 --env-file ../../RAG_GT/.env
python scripts/rescore_evidence.py --run-dir <run> --out docs/results/night/evidence_50.json
```

## 10. Next steps

1. **Question variety:** steer QA generation toward "how/why" questions and more multi-hop chains (5% now), then re-run the comparison.
2. **Profiler:** add a scientific-paper document type, so arXiv papers stop being classified as NARRATIVE.
3. **Figures:** questions that need a figure (a third of the benchmark) are out of scope today.
4. **A100:** deploy vLLM, rerun 100 PDFs, then 1,000.
