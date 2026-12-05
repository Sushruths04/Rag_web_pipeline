# GRAFT / RAG Ground-Truth — Demo, Scale-Up and "Best RAG Strategy" Plan

Written 2026-12-05. Based on reading all four codebases (local `RAG_GT` folder plus GitHub `RAG_ground_truth`, `Rag_web_pipeline`, `Rag_software_stack`), their run logs and audit docs, the April research notes, and a fresh web scan of 2026 RAG work.

---

## 0. Summary

1. **The pipeline is real and works end to end on a laptop.** It runs from raw PDFs through profiling, Docling ingestion with bboxes, LLM fact units, a typed fact graph, single- and multi-hop QA, NLI/necessity gates, BM25/dense/hybrid/rerank indexes and an LLM-free evaluation, ending in an auto-tune leaderboard and an HTML report. Two front ends sit on top: the web app (`Rag_web_pipeline`) and the block studio (`Rag_software_stack`).
2. **It is not yet ready for a cluster.** The code is split across four copies that have drifted. The newest engine branch (`hop-evidence-v2`, with 742 engine tests) is **not on GitHub**. There is no Docker image, no CI and no tests in the vendored engine copies. Run state is kept in process memory, and embeddings and reranking are pinned to CPU.
3. **The "best RAG strategy" claim is only half built.** Today the auto-tune sweeps **4 retrieval modes × 3 top-k values = 12 configs**, and chunking is fixed to `"profiler"`. Chunking, embedding model, query rewriting and agentic retrieval are **not** compared yet. This is the main feature to build next, and the GT design is well suited to it (see §5).
4. **The order of work:** (A) consolidate and containerize while waiting for the cluster, (B) prove 10 → 100 → 1000 PDFs on one L40S with measured throughput, (C) widen the strategy search and benchmark against the 2026 alternatives.

---

## 1. What exists today (inventory)

| Codebase | Where | Version / state | Tests (from its own docs) |
|---|---|---|---|
| `RAG_GT` (this folder) | laptop only, **not a git repo** | V9.2: rule-based facts, per-doc FAISS, 3-layer validation | ~20 test files |
| `RAG_ground_truth` | GitHub, private | `main` = V12 (SFU + CGA + SAE). Newest pushed branch `v18-decomp-frontmatter` (2026-06-30, 76 test files) | 151 on V12 |
| `hop-evidence-v2` branch | **only on the Windows machine (`D:\Mini Thesis\RAG_GT`)** | the real trunk the spinouts were exported from | 742 passed / 3 skipped |
| `Rag_web_pipeline` | GitHub, public | 19-stage GRAFT pipeline, FastAPI + React Flow, import/live modes, cost cap | 48 backend + 20 frontend. **Engine tests not shipped** |
| `Rag_software_stack` | GitHub, public | GRAFT Block Studio (Tauri/React). 13 of 33 blocks real, 20 are stubs; stub mode is the API default | 126 backend + 323 frontend + 8 cargo. **Engine tests not shipped** |

### The GRAFT engine stages (`rag_gt.allpdf` + `production/backend/app/stages/graft.py`)

| # | Stage | What it does |
|---|---|---|
| 0 | preflight/profile | page count, scanned?, table density, doc type → picks the ingest backend (`docling_table` / `legacy` / `docling_ocr`) |
| 1 | ingest | Docling (tables serialised to markdown, dropped pages retried) → `SourceUnit`s with page + bbox + char span. Gate: ≥90% page coverage |
| 2 | chunk | `table_aware` / `clause` / `heading` / `recursive` / `ocr_block`, chosen from the profile; chunk-level bboxes rolled up |
| 3 | extract | LLM Semantic Fact Units, each with a span |
| 4 | clean/filter | adaptive filter: boilerplate, front matter, self-containment |
| 5 | graph | typed fact edges (LLM classifier) |
| 6–8 | sample → QA gen → verify | single-hop neighbour pairs, multi-hop clusters/bridges; clause NLI 0.65, joint NLI 0.85, leave-one-out necessity, grounding, leak, dedup |
| 9 | gt_dataset | verified QA with source/page/bbox provenance |
| 10–13 | bm25 / vector / fusion / rerank warm-up | `all-MiniLM-L6-v2`, RRF hybrid, `ms-marco-MiniLM-L-6-v2` cross-encoder |
| 14–16 | sweep → leaderboard → select | 12 configs, winner chosen by rank-weighted F1 |
| 17–18 | final eval → report | self-contained HTML report |

### Measured results we can quote

| Run | Input | Output | Notes |
|---|---|---|---|
| V9.2 laptop, 2026-05-08 | 30 sepsis papers | 230 QA, 10,308 facts, **26.1 min** | 36% of candidates kept; the NLI gate is the biggest drop (249) |
| GRAFT live rerun, 2026-08-01 | 5 DIN/ISO standards, 136 pages | 484 QA, **100% page coverage**, 3/5 PASS | after the table fix, 13919-1 went FAIL → PASS (6 → 39 QA) |
| Web app acceptance (import mode, before export) | bundled set | 492 pairs, recall 0.896 / precision 0.491 / F1 0.635 | **not re-run in live mode on the exported repo** |
| V12 on Sutton-Barto | 33 multi-hop Qs | GT quality 0.988, FSR 0.914, 4.36× faster than RAGAS, $0 vs $0.82 | chain coherence 6–9% loose/vacuous (audit) |

---

## 2. The demo (what to show now, before the cluster)

**Goal:** show one clean run from a folder of PDFs to a report on the laptop. Every number on screen should come from that run.

### 2.1 Prep (must be done first)
1. **Do one live-mode run on the exported `Rag_web_pipeline`.** Its own TODO (P1-4) says live mode has never been verified on the exported code. Use 2 small PDFs and set `max_cost_usd` to about 2.
2. **Pin the engine:** create a separate venv per repo and check `python -c "import rag_gt; print(rag_gt.__file__)"`. This import trap has already broken a live run once.
3. **Set real prices** (`price_in_per_mtok` / `price_out_per_mtok`). Otherwise the cost panel shows $0 while Nebius is billing.
4. Leave `RAG_LLM_CHAT_MODEL` empty, or document that it overrides every per-role model setting.

### 2.2 Demo script (~10 min)
| Step | Show | Point to make |
|---|---|---|
| 1 | Drag the 5 DIN PDFs into the web app, pipeline `graft`, live mode | one folder in, no code |
| 2 | The graph lights up stage by stage; open the preflight output | the pipeline picks the parser and chunker per document |
| 3 | Open a fact, then click through to the page and bbox | every value is traceable to its location on the page |
| 4 | Open a multi-hop QA and its verification gates | NLI + leave-one-out necessity, not an LLM judge |
| 5 | Show the auto-tune leaderboard | the pipeline tells you which retrieval config wins **on your documents** |
| 6 | Open `report.html` | a shareable artifact with a SHA-256 provenance manifest |
| 7 | Backup: import mode on the bundled dataset | zero cost, cannot fail on the API |
| 8 | Optional: Studio, `pdf_source` → chunker → index → evaluator | composable blocks, all of them real |

**What to say about limitations (it makes the demo stronger):** `din_iso_3834_1` correctly produces 0 graph edges, because the standard has no cross-fact relations to find. Table rows still need templating (Stage 4). No threshold was loosened to make a document pass.

---

## 3. Gap analysis: what blocks 100–1000 PDFs

### 3.1 Engineering (must fix before the cluster)
| # | Gap | Why it matters at scale | Fix |
|---|---|---|---|
| E1 | 4 drifted copies; `hop-evidence-v2` not pushed; vendored engine in 2 repos | the cluster image would be built from an unknown version | Push `hop-evidence-v2`. Make the engine **one installable package** (`graft-engine`) and have both front ends depend on a pinned version instead of vendoring it |
| E2 | No engine tests in the spinouts; no CI | a change made for scale-up can silently corrupt GT | Port the 742-test suite to the engine repo. Add GitHub Actions: pytest + vitest + cargo |
| E3 | No Dockerfile | Kubernetes needs images | 3 images: `engine` (CPU), `engine-gpu` (CUDA 12.8, Docling + torch), `web` |
| E4 | Run state in process memory (`_MEM`), JSON state file, SQLite | a pod restart loses the run; work cannot be spread over several pods | Put artifacts on the PVC / object store keyed by content hash. Use Postgres for runs and stages, and a work queue for the per-document stages |
| E5 | Embedding and rerank device hard-coded to CPU | wastes the L40S; 1000 PDFs ≈ hundreds of thousands of chunk embeddings | `device` from env/config, plus batched GPU encoding |
| E6 | The whole corpus is one run with stages in sequence | one bad PDF holds up 999 others | Stages 0–4 per document (embarrassingly parallel, idempotent, cached by file hash). Stages 5–9 per shard. Stages 10–18 per corpus |
| E7 | Cost cap per run only | a 1000-PDF run needs budgets per stage and per document, plus resume | per-stage budgets, a dry-run cost estimate from a 2% sample, and a resume-from-stage option |
| E8 | Logs per run, no metrics | at 1000 PDFs nobody reads logs | Prometheus metrics (docs/min, LLM calls, gate pass rates, cost) into the cluster's Grafana |

### 3.2 GT quality (shows up as yield or trust problems at scale)
| # | Gap | Evidence | Fix |
|---|---|---|---|
| Q1 | Table rows have no self-contained fact form | 13919-1 only recovered after the table fix; the row-template fix is still open | template each row against its header row in Stage 3 (design already written in `STAGE4_SELF_CONTAINMENT_FINDING`) |
| Q2 | Chain coherence is not enforced in both directions | 6–9% loose or vacuous chains in the V12 audit | add a question→fact coverage check (every concept in the question is grounded), with an independent judge model for the audit |
| Q3 | Cross-document questions | V9.2 built its FAISS index per document. **Verify GRAFT's graph stage at corpus level** | with 1000 PDFs, cross-doc multi-hop is the most useful GT: build the graph over shards, not single documents |
| Q4 | Yield | V9.2 kept 36%; GRAFT keep rates 7–66% per document | gather drop reasons for each document type; tune only with evidence, and never loosen the NLI 0.65 / 0.85 rules |
| Q5 | No human-verified subset | everything is checked by the model | a stratified 2–5% sample for human review, reported as GT precision with a confidence interval |
| Q6 | Near-duplicate QA across 1000 docs | dedup is per run, by string | dedup on embeddings at corpus level (MinHash/LSH) |

### 3.3 Product (the "best strategy" claim)
- The sweep fixes chunking to `"profiler"`, embedding to MiniLM, and covers retrieval × top-k only. **We cannot claim "best chunking strategy" yet.**
- No query-side strategies (decomposition exists as a v18 ablation but is not in the sweep), and no agentic or iterative retrieval arm.
- The winner is one global config. A mixed corpus needs a **recommendation per document type**.

---

## 4. Target architecture on Kubernetes (single L40S)

**Constraint (cluster notes):** in practice one L40S (46 GB) per project, namespace `isaac-sim`, no SSH, PVC `isaac-sim-data`, Argo CD for long-lived apps, port-forward instead of ingress.

```
                    ┌──────────────── web pod (FastAPI + React) ───────────────┐
 upload / S3 / PVC ─►  run API ── Postgres (runs, stages, metrics)            │
                    └──────────┬───────────────────────────────────────────────┘
                               │ enqueue per-doc tasks (Redis / Postgres queue)
          ┌────────────────────┼─────────────────────────────┐
          ▼                    ▼                             ▼
  CPU worker pods (N)   GPU pod (1× L40S)             LLM endpoint
  preflight, chunk,     ├─ Docling (table/OCR)        ├─ Nebius API (today), or
  filter, BM25,         ├─ embed server (Qwen3-Emb    └─ vLLM on the same L40S
  sampling, eval          / bge) batched                 (e.g. a ~30B MoE in FP8)
                        ├─ NLI + reranker batched
                        └─ (optional) vLLM
          │                    │
          └──── artifacts on PVC, keyed by sha256(file)+stage+config ────┘
```

- **One GPU pod with several model servers** (Docling, embeddings, NLI, rerank) behind a small batching service. Use `--gpu-memory-utilization` budgets if vLLM shares the card.
- **LLM decision:** keep Nebius Qwen3-235B for quality-critical calls (QA generation, verification). Optionally move bulk calls (fact extraction, edge typing) to a local vLLM model. **Measure quality vs. the 235B model on 50 documents before switching.** 46 GB cannot hold the 235B model.
- **Idempotence:** every stage output is keyed by content hash, so a rerun of 1000 PDFs after a fix only recomputes what changed.
- **Jobs:** a Kubernetes `Job` (with `activeDeadlineSeconds`) for batch runs. The web app runs as an Argo-managed Deployment. Free the GPU when done (`scale --replicas=0`).

### Capacity estimate (assumptions stated; replace with Phase 1 measurements)
| Item | Assumption | 100 PDFs | 1000 PDFs |
|---|---|---|---|
| Pages | ~20 pages/PDF | 2k | 20k |
| Docling on GPU | 3–8 pages/s (published Docling GPU figures) | ~5–12 min | ~0.7–2 h |
| Facts extracted | ~8/page (GRAFT DIN rerun: ~1.1k facts over 136 pages) | ~16k | ~160k |
| LLM calls (extract + edges + QA + necessity) | order 5–15 per page | 10k–30k | 100k–300k |
| LLM wall time | 8 concurrent API calls × ~3 s | ~1–3 h | ~10–30 h. **Concurrency is the main lever** |
| Simple baseline (V9.2, measured) | 0.87 min/doc on the laptop, sequential | ~1.5 h | ~14.5 h |

The LLM budget dominates. **Phase 1 must measure calls/page, tokens/call and $/page on 10 PDFs** before anyone promises a time or cost for 1000.

---

## 5. The "Best RAG Strategy" recommender (the differentiator)

### 5.1 Why our GT suits this better than the alternatives
Our GT is **anchored to source spans and bboxes, not chunk IDs**, and the evaluator matches on text/span overlap. So the **same GT can score any chunker fairly**: fixed, recursive, clause, semantic, late chunking, parent-child, propositions, or even vectorless page-tree retrieval. Tools that tie GT to chunk IDs cannot compare chunkers without regenerating GT for each one, which is both biased and expensive.

### 5.2 Search space (widen the existing sweep stage)
| Axis | Today | Add |
|---|---|---|
| Parsing | profiler-chosen | Docling vs PyMuPDF vs VLM-OCR (for scanned PDFs) |
| Chunking | fixed `"profiler"` | recursive 256/512/1024, clause, heading, table-aware, semantic (max-min), late chunking, parent-child, proposition |
| Embedding | MiniLM | bge-base, Qwen3-Embedding-8B, a domain model |
| Retrieval | bm25, vector, hybrid, hybrid+rerank | + metadata filters, multi-vector |
| top-k | 3/5/10 | adaptive top-k (already in V11) |
| Query side | none | decomposition (v18), HyDE, multi-query |
| Agentic | none | iterative retrieve → reflect → re-retrieve; PageIndex-style tree navigation as one arm |

### 5.3 How to search without exploding cost
- The full grid is roughly 3×9×3×5×3×4 ≈ 5,000 configs, which is too many. Use **successive halving / bandit search** (Optuna was already planned in the V8 stubs): score all configs on 10% of QA, keep the top third, then repeat at larger samples.
- Chunking is the expensive axis (it needs re-indexing), so **cache indexes per chunker × embedding** and sweep the cheap retrieval axes inside each.
- **Fairness:** GT is generated from profiler chunks, so keep a **held-out QA split**, report hop type separately (single, multi, cross-doc), and include bootstrap confidence intervals. "Best" must mean significantly better, not +0.01.

### 5.4 Output
A **recommendation card** for each corpus *and each document type* (ISO standard, clinical paper, report, ...). It gives the winning config, recall/precision/F1 with CIs by hop type, latency, index size and cost per 1k queries. It also includes a runner-up that is "nearly as good and cheaper" and a short "why" grounded in profile features (table density, clause numbering, ...). Over many corpora this builds the dataset that maps **document features to the best strategy**, which can later train a predictor that skips the sweep.

### 5.5 Where we stand vs. 2026 work
| Project | What it does | Gap we fill |
|---|---|---|
| ekimetrics **adaptive-chunking** (LREC 2026) | selects a chunker per document using 5 **intrinsic** metrics | no QA ground truth, so it never measures retrieval or answer quality end to end |
| **AutoRAG / AutoRAG-Research** | optimizes RAG pipelines | **you must supply the QA dataset**. We generate verified, source-anchored GT |
| **RAGAS** testset generator | KG-based synthetic QA, LLM-judge metrics | weak grounding, judge cost; we were 4.36× faster and $0 per 33 Qs |
| **PageIndex** (VectifyAI; trending 2026, ~38k stars per secondary sources) | vectorless, reasoning-based retrieval | a retrieval *method*, not an evaluator. **We should include it as one arm** and let the data decide |

The honest claim is that GRAFT is the only pipeline found that *generates verified, source-anchored GT and then uses it to pick the strategy*. To say "best", publish a head-to-head on 2–3 corpora: GRAFT-selected config vs. a fixed 512-token recursive baseline vs. adaptive-chunking's pick vs. PageIndex.

---

## 6. Roadmap with exit criteria

| Phase | When | Work | Done when |
|---|---|---|---|
| **0 — Consolidate** | now, no cluster | push `hop-evidence-v2`; engine as one package; port tests; CI; Dockerfiles; fix price defaults and model precedence; verified live run; demo dry-run | CI green on all repos; `docker run engine --dry-run` passes on 5 DIN docs; live run completes |
| **1 — Cluster smoke** | cluster arrives | GPU image on the L40S; Docling, embedding, NLI and rerank on GPU; 10 PDFs | same QA output as the laptop for the same seed (diff ≤ known nondeterminism); per-stage throughput and $/page measured |
| **2 — 100 PDFs** | +1–2 wks | per-doc queue, Postgres, PVC artifacts, resume, Grafana metrics, per-stage budgets; cross-doc graph over shards | 100 PDFs unattended; one forced pod kill resumes without lost work; cost within ±20% of the estimate |
| **3 — 1000 PDFs** | +2–3 wks | concurrency tuning, optional vLLM for bulk calls (after A/B quality check), corpus-level dedup, human-audited 2–5% sample | 1000 PDFs in a single job; GT precision from human audit with CI; drop-reason dashboard by doc type |
| **4 — Strategy recommender v2** | in parallel from Phase 2 | widen the sweep (§5.2), successive halving, cards per doc type, held-out split, CIs | recommendation cards on 3 corpora; head-to-head benchmark written up |
| **5 — Agentic / next-gen GT** | after 4 | multi-turn and agentic-RAG GT (tool trajectories), table-row templating (Q1), question→fact coverage (Q2), drift-aware GT updates when documents change | each feature has its own gate and tests |

### Issue loop at scale (how problems get found and fixed)
1. Every gate failure is recorded with the stage, document, reason and an example.
2. A nightly report lists the top drop reasons by document type, with links back to the PDF page and bbox.
3. Root cause before any fix. Rules carried over from the August work: check which `rag_gt` is actually running; **do not loosen thresholds to pass**; fix the representation upstream.
4. Each fix ships with a regression test plus a rerun of only the affected documents (content-hash cache).

---

## 7. Decisions needed from you
1. **LLM for bulk calls:** stay on Nebius (simpler, costs money), or self-host on the L40S (free per call, lower quality, shares the GPU)? Recommendation: Nebius for Phase 1–2, A/B a local model in Phase 3.
2. **Which repo is canonical:** merge into one monorepo (engine + web + studio), or keep 3 repos around a published engine package? Recommendation: one monorepo; it removes the drift and the import trap.
3. **Corpora for 100/1000:** which PDF sets? DIN/ISO (licensing!), sepsis papers, or an open corpus (arXiv / PubMed OA) for the public benchmark?
4. **The trending repo you mentioned:** send the link. The closest matches found were ekimetrics/adaptive-chunking and PageIndex, both covered in §5.5.
5. **Cluster access:** confirm we get the L40S full-time for batch jobs, or whether we must schedule around other users.

---

## v2 changes (2026-12-06)

- **GPU:** all runs on **A100 80 GB** (40 GB as a fallback); the L40S stays free for other work. Still to confirm: the A100 node name and its `nvidia.com/gpu.product` label (the cluster notes only document the L40S node; the cluster wasn't reachable off-VPN).
- **Correction:** v1 said 1–3 h for 100 PDFs and 10–30 h for 1000, assuming 8 parallel calls to a paid API.
- **Local model:** vLLM on the A100 serving Qwen3-30B-A3B-Instruct (int4 AWQ, about 3B active parameters), 64–128 parallel requests. The gates make quality independent of the model: a weaker model lowers yield, not GT quality. A/B against Nebius 235B on 50 docs.
- **Speed levers:** local vLLM; prefix caching; JSON-schema outputs (no retries); about 4 LLM calls/page via batching and embedding prefilters; stop early per doc once N questions pass; per-doc streaming so stages overlap; GPU embed/NLI/rerank; content-hash cache.
- **Estimates on one A100 80 GB (to be measured with `vllm bench serve`):** 10 PDFs in ~3–5 min (demo); 100 PDFs in ~20–40 min; 1000 PDFs in ~3–6 h (overnight).
- **Phase order:** A web app fast and demo-ready (only the vLLM pod in the cluster) → B everything on Kubernetes → C modern RAG side + recommender → D GT upgrades → E Studio.
- **2026 landscape:** GT competitors are TRIAD (unanswerable questions), MiRAGE (multimodal), MHTS/GRADE (difficulty), DataMorgana (personas), and the TREC 2026 RAG track (nugget coverage + citation support). On the RAG side, current arms are Qwen3 embeddings/rerankers, contextual retrieval, late chunking, RAPTOR/GraphRAG, visual retrieval (ColQwen/ViDoRe V3), adaptive routing, agentic multi-step, and PageIndex. Verdict: the GT core is strong on grounding and verification but not yet rock solid; the candidate RAG pipelines we test use 2023-era models and need upgrading most.

---

## Errata after independent review (2026-12-06)
- Speed: the "~4 LLM calls/page" figure was a target, not an estimate. Counted from the code, it is ~27–38 calls/page today. The 20–40 min (100 PDFs) and 3–6 h (1000 PDFs) figures hold only after call reduction (IMPLEMENTATION_PLAN WP2a) and must be measured on the A100.
- "484 QA, 3/5 PASS" combined numbers from different runs; quote results by run id.
- ekimetrics adaptive-chunking does include a downstream RAG evaluation step; the "never measures retrieval or answer quality" claim is withdrawn.
- See IMPLEMENTATION_PLAN.md, "Independent review and response", for the full list of corrections and the revised order.
