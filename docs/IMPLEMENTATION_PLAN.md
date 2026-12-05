# Implementation Plan: Corpus Store, Speed, Robustness, GT and RAG Upgrades

Branch: `scaleup-a100` (in `/home/laptop/GRAFT/Rag_web_pipeline`). Status: **plan v2.0: v1.1 plus an independent review (see "Independent review and response", which overrides earlier sections where they conflict); nothing built yet.**
Companion to `SCALEUP_PLAN.md` (the why). This file is the how: work packages, files, tests, order, and the A100 day-1 runbook.

## Ground rules

- Work on `scaleup-a100`. No push or merge without an explicit OK.
- **No local LLM servers (no Ollama, no vLLM on the laptop).** Real LLM runs happen on the A100 only.
- Local verification uses three methods: unit tests, **no-LLM dry runs** (stages 0–4 plus import mode, which already run end to end without an LLM), and **record/replay** of LLM responses captured from earlier real runs.
- Never loosen the GT gates (clause NLI 0.65, joint NLI 0.85, necessity, grounding) to raise yield.
- Every artifact records the engine version, model id and config hash.

## Starting point (what the code already has)

| Area | Exists today | File |
|---|---|---|
| Run DB | SQLite `runs`, `stages`, `events` (run bookkeeping only, no corpus data) | `production/backend/app/db/schema.sql` |
| Run state | JSON state file + in-process `_MEM` for indexes | `production/backend/app/stages/graft.py` |
| Extraction cache | per-chunk JSON cache (`cache_dir`), parallel `workers` | `src/rag_gt/allpdf/extract.py:348` |
| PDF slice cache | keyed on file size + mtime | `src/rag_gt/allpdf/ingest.py:172` |
| LLM client | requests, retries/backoff, timeout env, **concurrency default 8** | `src/rag_gt/core/llm.py:113,285` |
| Fact index | FAISS built **per document** | `src/rag_gt/allpdf/pipeline.py:98` |
| Graph | TypedSFG with an LLM edge classifier, `max_candidate_pairs` | `src/rag_gt/allpdf/pipeline.py:110` |
| Retrievers | BM25, Dense (MiniLM default), Hybrid RRF | `src/rag_gt/rag/retriever.py` |
| Distractors / twins | generator code exists; wiring into the dataset to be verified | `src/rag_gt/generation/distractors.py`, `twins.py` |
| Difficulty matrix | exists | `src/rag_gt/evaluation/difficulty_matrix.py` |

---

## WP1: Corpus Store (the "database"): build once, reuse for GT and RAG

**Idea.** The expensive work (parsing, chunking, LLM fact extraction, graph, embeddings) is done **once per document** and stored. GT generation, RAG candidate pipelines, evaluation, reruns and the demo all read from the store. Adding 100 new PDFs only processes those 100. Changing one setting recomputes only the layer it affects.

### Layers (each keyed by `doc_sha256 + layer + layer_config_hash + engine_version`)

| Layer | Content | Cost | Used by |
|---|---|---|---|
| L0 documents | sha, name, pages, profile (doc type, table density, scanned) | trivial | everything |
| L1 parse | source units: text, page, bbox, char span, extractor used | Docling on GPU, once | GT, RAG, bbox viewer |
| L2 chunks | **several chunking strategies side by side** (profiler, recursive 256/512/1024, semantic, parent-child, ...) | cheap, CPU | RAG sweep, GT spans |
| L3 facts | SFU facts with spans, bboxes, role, quality, filter verdict + reason | **LLM, once** | GT |
| L4 graph | typed fact edges, **corpus-level** (enables cross-doc multi-hop) | LLM, once per new pair | GT |
| L5 indexes | BM25 + dense vectors per (chunk strategy × embedding model), FAISS on disk; fact vectors | GPU, once | RAG sweep, GT sampling, unanswerable check |
| L6 GT sets | versioned QA sets: question, answer, required fact ids, spans, gate results, difficulty | LLM | evaluation |
| L7 eval results | per (GT set × RAG config) scores | cheap | leaderboard, recommendation |

### Storage
- Metadata in **SQLite (WAL) locally, Postgres on the cluster**, behind one small repository class with the same schema.
- Large arrays (vectors) as `.npy` / FAISS files; source units, chunks and facts as JSONL or Parquet per document. Writes are atomic (temp file + rename).
- Layout: `corpus_store/<corpus_id>/{db, docs/<sha>/L1..L3, indexes/<strategy>__<model>/, gt/<gt_version>/}`.

### API (new module `src/rag_gt/store/`)
- `CorpusStore.open(path)`, `add_documents(paths) -> new/changed/unchanged`, `get_or_build(doc, layer, cfg, builder)`, `status()`, `invalidate(layer, cfg)`.
- Per-document lock; idempotent builders; a crash mid-document leaves that document "incomplete" and the next run resumes it.
- The existing per-chunk extraction cache becomes the L3 builder's internal checkpoint (no lost work mid-document).

### Web app changes
- The graft stages read and write the store instead of the JSON state and `_MEM`. A run references a `corpus_id`.
- New **Corpus** tab: documents with their per-layer status (built / stale / failed), "add PDFs" (incremental), "rebuild layer".
- A run on an already-built corpus skips straight to GT generation or the RAG sweep (seconds to minutes, not hours).

### Tests
Incremental add (only new docs built); config change invalidates only downstream layers; resume after a simulated crash; identical PDFs under two names stored once; SQLite↔Postgres schema parity (Postgres test skipped locally).

---

## WP2: Speed

| # | Change | Where | Local test |
|---|---|---|---|
| S1 | Concurrency per backend profile (`vllm` → 96, `api` → 8), `requests.Session` connection pooling | `core/llm.py` | unit, fake endpoint |
| S2 | Structured output, **opt-in per backend profile** (`vllm` only): `response_format: json_schema` for extraction, edge and QA prompts. The code avoids `response_format` on purpose today, so the API path keeps `json_repair` unchanged | `core/llm.py`, `generation/prompts` | schema tests; vLLM path verified on the A100 |
| S3 | Prompt layout for prefix caching: static instructions first, variable content last | prompts | snapshot tests |
| S4 | Multi-chunk extraction: k chunks per call behind a flag, results split by chunk id | `allpdf/extract.py` | replay fixtures |
| S5 | Edge typing: embedding/lexical prefilter before the LLM (raise reliance on existing `pair_prefilter`) | `graph/typed_sfg.py` | count of LLM calls ↓ on fixture |
| S7 | Per-document streaming orchestrator: parse/chunk pool feeds LLM stages; overlap instead of corpus-wide barriers | `production/backend/app/orchestrator` | timing test with fake LLM latency |
| S8 | GPU for embeddings, reranker and NLI (`EMBED_DEVICE`, batch sizes) | `rag/retriever.py`, `vectorstore`, `core/models.py` | CPU path unit-tested; GPU on the A100 |
| S9 | Early stop per document via the yield controller | `allpdf/pipeline.py` | unit |
| S10 | Benchmark harness: per-stage seconds, LLM calls/page, tokens/call, docs/min, JSON report | `scripts/bench_pipeline.py` | runs with fake LLM |

Target on one A100 80 GB (to be measured on day 1): 10 PDFs ≤ 5 min, 100 PDFs ≤ 1 h, 1000 PDFs overnight. **Rebuilding GT or rerunning the RAG sweep on an existing store: minutes.**

---

## WP3: Robustness

| # | Change |
|---|---|
| B1 | Per-document failure isolation: a failed document is recorded with stage, reason and traceback; the rest continue. The run ends `PARTIAL` with a report |
| B2 | Resume from the store (WP1); every stage idempotent |
| B3 | Input hardening: encrypted, corrupt, zero-text, scanned, huge (page cap with streaming), non-PDF, duplicate (sha) files. Clear status per document |
| B4 | Endpoint health check before a run; circuit breaker after N consecutive LLM failures (pause, don't burn the queue) |
| B5 | Fix model precedence (`RAG_LLM_CHAT_MODEL` silently overrides roles); log the resolved model per role at start |
| B6 | Cost and GPU accounting: real price defaults for API runs; GPU-seconds for local vLLM runs |
| B7 | Import-trap guard: assert `rag_gt.__file__` is inside this repo at start-up |
| B8 | Determinism: fixed seeds, temperature 0 for verification calls, model id + engine version + config hash stamped on every artifact |
| B9 | Observability: `/metrics` (Prometheus): docs/min, calls/s, gate pass rates, failures by reason; structured per-document logs |
| B10 | CI: GitHub Actions running backend + engine tests on every push (pytest, vitest) |
| B11 | Upload safety: size limits, PDF magic-byte check, filename sanitising; no secrets in traces |

---

## WP4: Ground-truth upgrades (closing the known weaknesses)

| # | Weakness | Upgrade | Gate / test |
|---|---|---|---|
| G1 | Table rows never become self-contained facts | Stage 3 table-row templating: header + row label + cell → one sentence fact, with the cell's bbox | 13919-1 fixture: table facts survive Stage 4 **without** threshold change |
| G2 | Self-containment scores are quantized (1.0/0.5/0.2/0) | continuous score (or calibrated buckets) so the 0.75 floor means something | distribution test on the fixture |
| G3 | Chain coherence checked one way only (6–9% loose/vacuous) | question → fact coverage gate: each content concept in the question must be NLI-supported by some chain fact | the recorded loose/vacuous cases (q006, q021, q027) are rejected |
| G4 | No unanswerable questions | wire `distractors.py`/`twins.py`: near-miss questions; the gold answer is "not in the corpus", **verified by searching the whole store** (no fact above the NLI threshold) | false-unanswerable rate on fixtures; abstention metric uses them |
| G5 | Multi-hop only within one document | corpus-level fact index and graph (L4) → cross-document bridges | cross-doc share reported; gates unchanged |
| G6 | No figure/chart questions | QA from Docling picture items + captions (text only now; VLM later on the A100) | labelled as `modality=figure` |
| G7 | Uniform question style | persona and style variation (expert / novice / auditor; short / scenario) at generation time | diversity metric (distinct n-grams, embedding spread) |
| G8 | Near-duplicates at scale | corpus-level embedding dedup | dedup test |
| G9 | No human-verified accuracy | **audit page** in the web app: stratified 2–5% sample, accept/reject with reason, GT precision with a confidence interval | export + CI computation tests |
| G10 | Output format isolated | export fields as nuggets + citation spans (TREC 2026 RAG style) alongside our JSONL | schema test |

---

## WP5: RAG-side upgrades (what the web app's strategy search compares)

| # | Arm / feature | Notes |
|---|---|---|
| R1 | Embedding models: current MiniLM + bge-m3 + Qwen3-Embedding (0.6B / 8B) on GPU | stored per model in L5 |
| R2 | Rerankers: MiniLM + bge-reranker-v2 + Qwen3-Reranker | |
| R3 | Chunking arms from L2: profiler, recursive 256/512/1024, semantic, parent-child, late chunking | GT spans make every arm comparable |
| R4 | Contextual retrieval: LLM-written context prefix per chunk, built once into the store | costs LLM calls once per chunk |
| R5 | Query-side: decomposition (exists, v18), HyDE, multi-query | |
| R6 | **Fact-graph retrieval**: retrieve over our own L3/L4 fact graph (GraphRAG-style, unique to us) | |
| R7 | Hierarchical (RAPTOR-lite) summaries for global questions | |
| R8 | Agentic multi-step: retrieve → check sufficiency → re-retrieve, using the local model | A100 only |
| R9 | Visual retrieval (ColQwen-style) for table/figure-heavy PDFs | A100 only, later |
| R10 | Search: successive halving over arms, held-out QA split, bootstrap CIs, results by hop type / doc type / difficulty | |
| R11 | Answer-level, judge-free metrics: nugget coverage and citation support via NLI against GT facts | |
| R12 | Report: a **recommendation card** per corpus and per document type (winner, cheaper runner-up, why) and a suggested query router | |

---

## WP6: A100 readiness (deploy files; written and linted locally, run on the cluster)

- `deploy/docker/`: `engine.Dockerfile` (CPU), `engine-gpu.Dockerfile` (CUDA 12.x, torch, Docling), `web.Dockerfile`. **Images are built in CI or on the cluster, not on the laptop** (19 GB free disk).
- `deploy/k8s/`: `vllm-deployment.yaml` (A100 nodeSelector **placeholder until the label is confirmed**, `Recreate` strategy), `vllm-service.yaml`, `pvc.yaml`, `gt-job.yaml` (batch run with `activeDeadlineSeconds`), `web-deployment.yaml`. Validated with `kubectl apply --dry-run=client` once on the VPN.
- vLLM settings: `Qwen3-30B-A3B-Instruct-2507` (AWQ int4), `--max-model-len 16384 --gpu-memory-utilization 0.90 --enable-prefix-caching --max-num-seqs 128`; A100 40 GB variant with lower `max-num-seqs`.
- `.env.vllm` profile: `API_BASE_URL=http://vllm:8000/v1`, `LLM_PROFILE=vllm`. Switching back to Nebius is one env change.

### Day-1 runbook on the A100 (time-boxed)
1. (30 min) Apply the PVC + vLLM deployment, wait for the model to load, `curl /v1/models`.
2. (30 min) `vllm bench serve` at 32/64/128 concurrency with our real prompt sizes → choose `max-num-seqs`.
3. (30 min) Port-forward; run the web app locally against it; smoke-test 2 PDFs.
4. (1 h) 10-PDF run: per-stage timings and calls/page from the benchmark harness; compare gate pass rates with the Nebius run on the same PDFs.
5. (2 h) 100-PDF run into a fresh store; then rerun GT only (store reuse) and time it.
6. Decide: model, concurrency, 40 vs 80 GB; note results in `SCALEUP_PLAN.md`.

---

## Local verification (before the A100, no LLM)

| Check | How |
|---|---|
| Existing suites | engine + backend + frontend tests stay green (baseline recorded first) |
| New units | each WP above lists its tests |
| End-to-end without an LLM | stages 0–4 dry run + **import mode** on the local PDFs (5 DIN standards, 30 sepsis papers): store build, incremental add, indexes, full RAG sweep, report |
| LLM stages | a deterministic **stub LLM** with schema-valid canned responses now. Traces store only the first 4,000 characters of each prompt, so old runs cannot be replayed. The first real run (API key or A100) **records full prompt-hash → response fixtures**, and from then on replay tests run offline |
| Throughput logic | fake LLM with configurable latency checks that concurrency, streaming and early stop behave as designed |
| Deploy files | YAML lint + `--dry-run=client`; Dockerfiles lint (hadolint) |

**Needs your OK first:** creating the Python environment. The plan is to reuse the existing torch/CUDA install from `RAG_GT/venv311` (no second 5 GB copy) and add only the missing packages, about 1–2 GB, with 19 GB free.

---

## Plan verification (read-only check against the code, 2026-12-06)

Each assumption in this plan was checked in the source. Results:

| # | Plan assumption | Verdict | Evidence | Plan change |
|---|---|---|---|---|
| V1 | Run state lives in a JSON state file + in-memory `_MEM` | ✅ confirmed | `graft.py:49-62`, 10 `_MEM` uses | WP1 as planned |
| V2 | One bad document can fail a whole run | ✅ confirmed | the ingest/extract stage loops have no per-document try/except (`graft.py:116`, `186`) | B1 stays P0 |
| V3 | Necessity uses LLM leave-one-out calls | ❌ **wrong**: it already uses batched, cached local NLI | `allpdf/necessity.py:7,70-108` | **S6 removed**; necessity is already cheap |
| V4 | An edge prefilter exists | ✅ confirmed | `graph/pair_prefilter.py:213,325`, configured in `allpdf/pipeline.py:62` | S5 = tune it, not build it |
| V5 | Distractors/unanswerable are wired into the dataset | ❌ not wired | no import in `allpdf/` or `answer_first_v2` | G4 stays |
| V6 | A no-LLM path exists for local testing | ✅ confirmed | `run_doc_pipeline(dry_run=True)` (`pipeline.py:503,520`); web `llm_mode=import` | local E2E plan holds |
| V7 | The structured output option is simply unused | ⚠ deliberate | modules say "never response_format" | S2 made opt-in for vLLM only |
| V8 | Traces can be replayed | ❌ not fully | `_PAYLOAD_CAP = 4000` truncates prompts (`graft.py:273`) | record full fixtures on the first real run |
| V9 | Model precedence is a silent bug | ⚠ documented behaviour | `get_llm()` docstring | B5 = log the resolved model per role + warn; no behaviour change |
| V10 | Multi-hop is per document | ✅ confirmed | `allpdf/run.py:60` loops docs → `run_doc_pipeline` | G5 needs the corpus-level store (WP1 L4) |
| V11 | Concurrency default is 8 | ✅ confirmed | `core/llm.py:285-294` (env override exists) | S1 as planned |
| V12 | Self-containment floor 0.75 | ✅ confirmed | `allpdf/filter_adaptive.py:54` | G2 as planned |

### New issues found during verification (added to the plan)

| # | Issue | Evidence | Impact | Fix (new item) |
|---|---|---|---|---|
| N1 | **The web app still uses `docling_page_cap=8`.** The August fix raised the engine defaults to 40–60, but the web stage reads `ctx.config.get("docling_page_cap", 8)`. Any table-dense PDF over 8 pages skips Docling and loses table structure: the same failure as Bug 3, through a different door | `graft.py:122` vs `allpdf/ingest.py:82,105` | most real PDFs (DIN standards are 15–47 pages) | **B12 (P0):** web default = engine default; config validation; a test that a 24-page table PDF uses Docling |
| N2 | **LLM extraction is capped at 80 chunks per document in live mode** (engine default 40). The loop only processes `chunks[:llm_cap]`; no handling of the rest was found, so later chunks appear to be silently dropped | `graft.py:194`, `extract.py:355,384-406` | long documents lose most of their content at 100–1000 PDFs | **B13 (P0):** confirm with a test first; then process all chunks (the cap becomes a cost guard that fails loudly), or fall back to rule-based facts **and report it** |
| N3 | Docling runs only when the PDF fits the cap, so on large documents the bad_alloc memory problem returns | `ingest.py:86-120` | memory on big PDFs | **S11:** page-window batching for Docling (e.g. 10 pages per batch) instead of all-or-nothing |

---

## Git workflow (every change versioned and reversible)

- **Base:** `scaleup-a100` branched from `main@a275b62`. Tag `baseline-2026-12-06` marks the untouched starting point.
- **One branch per work package** off `scaleup-a100`: `wp1-corpus-store`, `wp2-speed`, `wp3-robustness`, `wp4-gt`, `wp5-rag`, `wp6-deploy`. Each is merged back only when its tests pass.
- **One commit per change**, each with its tests in the same commit, so any commit can be checked out and tested on its own. Messages say what changed and why (`fix(ingest): ...`, `feat(store): ...`).
- **Milestone tags:** `m0-plan-verified`, `m1-store-core`, `m2-robust`, `m3-speed`, `m4-a100-day1`, ... Each tag records its test results in `docs/RESULTS.md`.
- **Rollback:** `git checkout <tag>`, or `git revert <commit>`, never history rewrites. Data compatibility: the store records `engine_version`, so an older checkout refuses (or rebuilds) layers written by a newer one.
- **Kept out of git:** `.env` and API keys, venvs, `corpus_store/`, run directories, model weights. Results (metrics JSON, reports) are committed under `docs/results/`.
- **Remote:** nothing pushed until you say so. When approved, push `scaleup-a100` and its WP branches to GitHub and open a PR per WP.
- **API keys:** go in `.env` only (gitignored), never in code, commits or logs. The first keyed run records replay fixtures (V8).

## Build gate (what happens before any code is written)

1. ✅ Plan written (v1.0).
2. ✅ Plan verified against the code (v1.1, this section): 1 claim wrong (V3), 3 adjusted (V7, V8, V9), 3 new P0/P1 issues (N1–N3).
3. ⏳ **Your approval** of this plan, including the environment step.
4. Then: tag the baseline, record baseline test results, and start with B12/B13 (they are small, and they fix silent data loss) before WP1.

---

## Independent review and response (v2.0, 2026-12-06)

An independent reviewer (another AI agent, prompt in `docs/REVIEW_PROMPT.md`) re-read the code, ran the offline tests and an engine dry run, and measured prompt token sizes. Its verdict: **build with changes. Pilot 10 PDFs first; hold the 100–1000-PDF promise and the "best RAG strategy" claim until held-out evidence supports them.** I re-checked the main findings in the code before accepting them.

### Corrections to my own plan
- **N2 was wrong.** Chunks beyond the cap get rule-based facts (`extract.py:~477`), not silently dropped. The real issue is the counters (F7). B13 is replaced by F7.
- **V1:** the stage snapshot is a pickle (overwritten in place), not JSON.
- **V11:** the server's concurrency limit does not create parallel requests. Graph classification and web QA loop serially (`graph/typed_sfg.py:308`, `allpdf/pipeline.py:317`).
- **N3 restated:** over-cap table PDFs skip Docling. The memory risk is OCR-routed PDFs and explicit page ranges.
- **Speed:** "4 LLM calls/page" was a target, not an estimate. Counted from the code, it is **~27–38 calls/page** (segmentation, up to 3 rewrites per span, containment, one call per uncached edge, question + answer per chain). At the current call count, 100 PDFs is ~6–35 h. **Hitting the speed targets now depends on cutting calls (new WP2a), not only on serving.**
- **SCALEUP_PLAN errors:** (a) adaptive-chunking *does* include a downstream RAG step, so that claim is removed; (b) "484 QA, 3/5 PASS" mixed two runs; quote runs by run id.

### Finding-by-finding response
| ID | Finding (short) | Re-checked | Response |
|---|---|---|---|
| F1 | Lexical 60% overlap gives a contradictory chunk full credit | ✅ `matching.py:25-36` | **Accept, P0.** Score against source evidence spans (union across retrieved chunks, alternative valid passages); NLI/negation check for answer support; rename the current metric "lexical overlap" |
| F2 | Live and imported GT pass different gates | ✅ by reading (`graft.py:438-491` vs `answer_first_v2.py`) | **Accept, P0.** Stamp every pair with generator, gate version, checks run and scores; report by route; the demo states which route it shows |
| F3 | Winner chosen and scored on the same questions | ✅ `graft.py:700-712,776-790` | **Accept, P0.** Frozen document-family holdout; paired, clustered uncertainty |
| F4 | Edge cache key uses model "unknown" via TracedLLM; parse failures cached as "no edge" | ✅ `edge_classifier.py:333`, `graft.py:292` | **Accept, P0.** Expose the model on TracedLLM; key includes model + revision + prompt version; invalidate "unknown"; parse failure ≠ rejection |
| F5 | Uploads overwrite by basename; prefix doc matching (empty doc matches all) | ✅ `main.py:65`, `graft.py:509-511` | **Accept, P0.** Content-addressed uploads with aliases; exact manifest mapping; reject empty or ambiguous |
| F6 | Fact offsets measured after cleaning; spans copy all chunk bboxes | not yet re-checked | **Accept pending test**: offset map to source units; table facts need row/column/header/unit |
| F7 | Fallback counters understate rule-based share; default 0.5 marked "known" | partly (counter logic at `extract.py:~480`) | **Accept**: per-chunk outcome + reason recorded |
| F8 | Cost cap per stage, post-hoc, estimated tokens; broad excepts | not yet re-checked | **Accept**: one shared run budget; separate cancel/budget/endpoint errors from bad content |
| F9 | Killed worker strands a run; retry lacks in-memory objects; torn pickles | not yet re-checked | **Accept**: worker-exit detection, atomic writes, rehydrate on retry, kill-and-resume test |
| F10 | Sweep recomputes full scoring per query and top-k | not yet re-checked | **Accept**: rank once per query and arm to max depth, then slice; batch queries |
| F11 | Trace and state writes grow huge at scale | plausible | **Accept**: per-document artifacts, batched telemetry, sampled payloads |
| F12 | PDF text flows into prompts and traces | ✅ (known) | **Accept**: validate outputs against source ids and quotes; log status and usage, not payloads, by default |
| F13 | Scans pass ingest checks; shared mutable `last_obs` | not yet re-checked | **Accept**: OCR coverage must be positive; return observations per document |
| F14 | Mixed-run reporting | ✅ | **Accept**: errata in SCALEUP_PLAN; quote by run id |

### Where I disagree or add
- **Speed is a demo requirement, not a stretch goal.** The reviewer cuts call-reduction from the first build. I keep it, but as **WP2a, measured first**: count calls per stage on the 10-PDF pilot, then cut the biggest ones. Candidates: at most 1 rewrite with skip when already self-contained; containment merged into the rewrite response; edge calls only for top-k prefiltered pairs per fact; QA for the needed N chains, not all. Each cut is A/B-checked for gate pass rate and evidence quality.
- **KV cache:** the reviewer's 1.5 GiB per sequence is for a full 16k context. Our prompts are ~0.2–1.2k input tokens with short outputs (~0.1–0.2 GiB each), so ~50 GiB of KV holds a few hundred of them. Concurrency is limited by our serial loops, not the A100. Parallelising graph and QA loops (thread-safe, F13) is therefore part of WP2a.

### Revised build order (supersedes "Order and realistic timing")
| When | Work | Exit condition |
|---|---|---|
| Day 1 a.m. | Environment (approved step). Pin and cache the embedding and reranker models. Make the offline 19-stage import run repeatable | the test that failed at `vector_index` passes; full run gives GT artifact, leaderboard, report |
| Day 1 p.m. | **P0 fixes:** F5 (content-addressed uploads, exact mapping), F4 (edge cache key), N1 (one Docling routing default), F7 (outcome counters) | regression tests: ambiguous edition, empty doc id, 81 chunks, within-cap fallback, 24-page table PDF with correct last-page fact and table cell evidence |
| Day 2 a.m. | **F3** frozen holdout split; **F1** evidence-based scoring next to the lexical score; **F2** gate/generator stamps | a test where lexical and evidence scores disagree (reversed requirement, split evidence) |
| Day 2 p.m. | Stage call/time counters (WP2a instrumentation); atomic writes, worker-death and cancel tests (F9); pinned vLLM manifest + benchmark script; rehearse the offline demo | cold/warm timing report; kill-and-resume test passes |
| A100 day 1 | Verify hardware, image, model revision, kernel and KV capacity. 1 prose + 1 table PDF, then 10 PDFs cold and warm; concurrency sweep until throughput plateaus | measured calls/page, tokens, stage times, fallback share; projection for 100 from measurements |
| After | WP2a call cuts (A/B checked), then the 100-PDF run; then the WP1 store as **per-document immutable artifacts + a small SQLite manifest** (reviewer's simpler design), then WP4 and WP5 against the frozen holdout |

**Cut from the demo:** Corpus tab, Postgres, cross-document graph, agentic arms, model grid, router, personas, figure QA, audit UI, and any promise of an overnight 1000-PDF run before measurements.

### Decisions still open (from the review)
1. Which GT does the demo promise: imported answer-first GT, live web GT, or both, clearly labelled?
2. What counts as valid evidence in a standard (editions, equivalent clauses, informative annexes, table headers)?
3. The workload behind the time target (pages, scans, QA per doc, cold vs warm, retrieval eval included or not).
4. Who labels the blind holdout sample, and what error rate blocks a recommendation?
5. What exactly is reserved on the cluster (A100 variant, sharing, CPU/RAM, PVC mode)?

---

## Order and realistic timing (v1.1, superseded by the revised build order above)

| When | Work |
|---|---|
| Before the A100 (next ~2 days) | environment + baseline tests; **B12, B13 (silent data loss)**; **WP1 store core** (L0–L3, L5); WP3 B1–B5, B7; WP2 S1–S3, S8, S10; WP6 files; stub LLM + fixture recorder |
| A100 day 1 | runbook above |
| Week 1 after | WP1 L4 (corpus graph) + web Corpus tab; WP2 S4–S7, S9; WP3 rest + CI |
| Weeks 2–3 | WP4 G1–G5, G9 first (the trust items), then G6–G8, G10 |
| Weeks 2–4 | WP5 R1–R3, R10–R12 first (the recommender), then R4–R9 |
| After | Studio: wire its stub blocks to the same store and engine |

Honest scope note: by the time the A100 arrives, the store, the speed basics, the robustness basics and the deploy files can be built and tested offline. The GT and RAG upgrades are about 2–4 weeks of work after that.

## Open decisions
1. OK to create the environment as described (reuse the existing torch install)?
2. Push `hop-evidence-v2` from the Windows machine, or treat `Rag_web_pipeline`'s vendored engine as the base? (The plan assumes the latter until told otherwise.)
3. Local model: Qwen3-30B-A3B (recommended) vs gpt-oss-120b.
4. Demo corpus: the 5 DIN standards, the sepsis papers, or both.
5. Contextual retrieval (R4) costs one LLM call per chunk at build time. Fine on the local model?
