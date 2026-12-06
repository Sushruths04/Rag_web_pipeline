# Night goal (2026-12-06, ~8 h, autonomous)

Validate GRAFT end to end at 50 and 100 PDFs on a public benchmark, compare our generated GT with the benchmark's own QA in detail, and leave a report for the morning. A100 is not available: use the API for the LLM, the laptop / cluster GV100 + V100 for small models.

Corpus: Open RAG Bench (Vectara, arXiv PDFs, 3,045 queries with gold doc + section + answer, CC-BY-NC-4.0; PDFs stay local, never committed).

## Checklist (done = result in docs/results/night/ + docs/NIGHT_REPORT.md)

1. [ ] API load test: throughput / latency / errors vs concurrency (RWTH, Qwen3.8-27B) → choose concurrency.
2. [ ] Corpus: 50-PDF set (questions on every paper) ⊂ 100-PDF set (+30 with questions, +20 hard negatives).
3. [ ] GRAFT live run, 50 PDFs: all 19 stages, stage profile, failures per doc, calls/page, cost (assumed prices), GT counts, gate statistics, holdout eval.
4. [ ] GRAFT live run, 100 PDFs: same + scaling vs 50 (time per PDF, calls per page, memory).
5. [ ] External validation: rank our retrieval configs by the benchmark's queries; Kendall tau vs GRAFT's own leaderboard; does GRAFT pick the externally best config?
6. [ ] GT vs benchmark QA comparison, same papers, same checks:
   - grounding: answer entailed by its cited evidence (local NLI), number consistency
   - evidence precision: verbatim span + page/bbox (ours) vs section (theirs)
   - coverage: share of paper sections / pages touched
   - difficulty: retrieval recall@k on our questions vs theirs; lexical shortcut (question–evidence overlap); multi-hop share
   - diversity: near-duplicate rate, question types
   - blind LLM judge on a sample (different model from the generator, via API): answerable-from-evidence, correct, self-contained
   - cost and time per QA pair
7. [ ] Cluster GPU (GV100 / V100): helper models (embeddings, NLI, reranker, Docling) throughput on GPU vs laptop; key never on the cluster; free the GPU afterwards.
8. [ ] Robustness checks seen at scale (failures, fallbacks, OOM, rate limits) → fix with tests where it is a code bug; never loosen GT gates.
9. [ ] Morning report: docs/NIGHT_REPORT.md + published report page; every number from a command that ran.

Rules: one commit per change with tests, never push, never print keys, no Ollama/local LLM servers, never loosen GT gates, assumed upper-bound prices labelled as such.
