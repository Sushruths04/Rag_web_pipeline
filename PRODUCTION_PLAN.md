# GRAFT → production: review and plan for 10–20k documents on Kubernetes

Written 2026-09-28. This plan is based on reading the code on
`claude/fervent-bell-76v070`. It is not based on a run at scale. Every time and
cost figure below is an estimate that the Phase 1 pilot has to confirm.

---

## 0. Verdict

The engine quality is good. Ingestion bugs were root-caused, gates are
honest, and provenance goes down to the bbox. **The serving and orchestration
layer is a single-machine demo.** It cannot process 20k documents, and it is
not safe to expose on a network. The work is mostly re-platforming, plus one
real change to the benchmark design (§3). The engine needs little change.

Already fixed and pushed on this branch:

| Fix | Where |
|---|---|
| The web app defaulted `docling_page_cap` to **8** (the engine uses 60). Every document over 8 pages lost Docling table extraction. | `production/backend/app/stages/graft.py` `ingest_stage` |
| `max_cost_usd` was enforced **per stage**, not per run: extract and graph each created their own budget, so real spend could be about 2× the cap. | `graft.py` `_run_budget()` |
| Uploads named `*.PDF` (upper case) were silently ignored on Linux. | `graft.py` `_docs()` |
| One corrupt, encrypted, empty or unparseable PDF failed the **whole run**. Now that document is quarantined, the rest continue, and `failed_docs.json` records why. The run fails only if every document fails. | `graft.py` `_drop_doc()` in profile, ingest and chunk |

---

## 1. Findings

### 1a. Scale blockers (these prevent 20k documents)

| # | Problem | Where | Consequence at 20k docs |
|---|---|---|---|
| S1 | Every document runs sequentially in one process, stage by stage | `orchestrator/runner.py`, each `*_stage` loops `for doc_id in profiles` | Days of wall-clock time; the cluster has nothing to parallelize |
| S2 | All run state lives in one `state.pkl`, rewritten after every stage | `graft.py` `_save_state` | Pickle grows to many GB and is rewritten 10+ times; one crash loses everything |
| S3 | Indexes, the fact graph and the budget live only in process memory (`_MEM`) | `graft.py` `_MEM` | Any pod restart or retry past `graph` fails ("retry from graph") |
| S4 | Uploads go through one multipart request, and each file is read fully into RAM | `main.py` `start_run` (`await f.read()`) | 20k PDFs in one HTTP request is not workable |
| S5 | BM25 is a pure-Python dict index, built **twice** (the BM25 stage plus inside `HybridRetriever`) | `rag/retriever.py` `HybridRetriever.__init__` | Millions of chunks means tens of GB of RAM and slow queries |
| S6 | Dense search is brute-force numpy and **recomputes all norms on every query** | `retriever.py` `DenseRetriever.retrieve` | O(N·d) per query across millions of vectors |
| S7 | QA generation calls the LLM sequentially | `allpdf/pipeline.py` `_run_qgen` | The generation stage alone takes a very long time |
| S8 | SQLite with one connection, and a commit on every event or span | `db/store.py` | Cannot run more than one API replica; millions of spans slow it down |
| S9 | Cost uses `len(text)//4` instead of the API's `usage` field | `graft.py` `TracedLLM.generate` | Budget enforcement is inaccurate |
| S10 | Retry after a process restart loses `_MEM`, and the budget resets to $0 spent | `manager.py` process mode | The cap can be exceeded across retries |

### 1b. Security (current state: **no protection at all**)

| # | Problem | Where |
|---|---|---|
| X1 | **No authentication or authorization** on any REST or WebSocket endpoint. Anyone who can reach the port can start paid runs, read every run's documents, facts and traces, and cancel runs. | `app/main.py` (all routes) |
| X2 | Spans store up to 4,000 characters of every prompt and output, which means customer document content, readable by anyone (X1) | `graft.py` `_PAYLOAD_CAP`, `/traces/export` |
| X3 | No limits on uploads: no size cap, no file-count cap, no PDF magic-byte check, no page cap. Docling and PyMuPDF parse untrusted files in the same process as the orchestration. | `main.py`, `ingest_stage` |
| X4 | `pickle.load` on `state.pkl`. Anyone who can write the run directory gets remote code execution. | `graft.py` `_load_state` |
| X5 | Secrets come from a `.env` file found by walking up parent directories | `graft.py` `_bootstrap`, `core/llm.py` |
| X6 | Dependencies are not pinned and there is no lockfile, no vulnerability scanning and no container image | `pyproject.toml`, `requirements.txt` |
| X7 | `report.html` is served inline from the API origin. It escapes content correctly today (`html.escape`), but it needs a CSP and an iframe `sandbox` as defence in depth. | `main.py` `artifact_file` |
| X8 | No rate limiting, no audit log, no data retention or deletion policy | — |

### 1c. Benchmark quality (these matter more at 20k than at 6 docs)

| # | Problem | Why it gets worse at scale |
|---|---|---|
| Q1 | Questions are generated **per document** but evaluated against the **whole corpus**. "What is the maximum preheat temperature?" is unambiguous inside one standard and ambiguous across 20k. | Gold becomes wrong: a retriever that returns a different but equally valid document is scored as a miss |
| Q2 | Gold matching is 60% token overlap against a single chunk (`evaluation/matching.py` `unit_hit`) | Near-duplicate documents (revisions, translations, amendments) create false hits and false misses |
| Q3 | No near-duplicate detection before sampling | Leaks and double-counting |
| Q4 | Import-mode document matching uses a loose `startswith` in both directions (`gt_dataset_stage`) | Wrong pairs are attached to similarly named documents |
| Q5 | The sweep only tunes retrieval mode and top-k. Chunking is fixed by the profiler. | "Best configuration" covers only part of the search space |

---

## 2. Target architecture on Kubernetes

```
            Ingress (TLS, OIDC via oauth2-proxy, WAF/rate limit)
                 │
      ┌──────────┴───────────┐
   frontend (static)     api (FastAPI, stateless, 2+ replicas)
                              │ enqueue / read status
         ┌────────────────────┼─────────────────────────┐
     Postgres            Redis / queue            Object storage (S3/MinIO)
  (runs, docs, tasks,   (task queue, rate-      (PDFs, per-doc outputs,
   events, spans meta)   limit tokens)            artifacts, reports)
                              │
   ┌──────────────┬───────────┴──────────┬───────────────────┐
 ingest workers   llm workers            index workers      eval workers
 (CPU/GPU,        (I/O-bound, high       (build OpenSearch  (sweep, report)
 Docling, sandboxed) concurrency, via    / Qdrant indexes)
                  LLM gateway)
                              │
      embedding + reranker service (TEI on GPU)   LLM gateway (rate limit,
                                                   token accounting, retries)
```

Key decisions:

1. **Tasks are per document, not per run.** Each document is an idempotent
   task, `(doc_sha256, stage, config_hash) → output in object storage`.
   Reruns skip completed work, and a crash loses one document, not the run.
   This replaces `state.pkl` and `_MEM` (S2, S3, S10, X4).
2. **Queue plus autoscaled workers.** Use Redis (or RabbitMQ) with a worker
   Deployment per stage type, scaled by KEDA on queue depth. For one-off
   batches, k8s Indexed Jobs or Argo Workflows also work. Recommendation:
   Celery or Dramatiq on Redis plus KEDA. It is the least new infrastructure,
   and it serves both the "always-on app" and "20k batch" cases.
3. **Postgres replaces SQLite** (S8). Span payloads go to object storage, or
   are not stored at all by default; Postgres keeps only metadata.
4. **Direct-to-bucket ingestion** (S4). The API issues presigned upload URLs,
   or registers an existing bucket prefix. PDFs never pass through the API
   pod.
5. **A real search backend** (S5, S6). OpenSearch provides BM25 and kNN in one
   system, which matches the current bm25/vector/hybrid sweep exactly. Qdrant
   plus a BM25 index is an alternative. Embeddings and reranking come from a
   GPU **text-embeddings-inference** service, batched.
6. **An LLM gateway** (S7, S9). One service owns concurrency limits per
   endpoint, 429 backoff, and **real token counts from `response.usage`**. It
   enforces the run budget atomically in Redis or Postgres, so the cap holds
   across pods and retries.
7. **The engine stays vendored for now**, but every call into it goes through
   one per-document task function, which is the existing `run_doc_pipeline`
   shape.

---

## 3. Benchmark design: the most accurate ground truth in the shortest time

**Core idea: index all 20k documents, but generate QA from a stratified sample
of documents.** Generating QA on all 20k gives no extra measurement power. It
only multiplies cost. Retrieval difficulty comes from the size of the
**corpus**, not from the number of questions.

Pipeline:

1. **Ingest and chunk all 20k documents** (CPU/GPU-bound, no LLM cost).
   Compute the SHA-256 of each document plus MinHash/SimHash, and **cluster
   near-duplicates** (Q3). Record the clusters.
2. **Profile and stratify.** Group by doc type, domain, length, table density,
   scanned or not, and language. Sample about **500–1,000 documents**
   proportionally, with a floor per stratum, one document per duplicate
   cluster.
3. **Extract facts and generate QA on the sample only.** This is the existing
   engine, run in parallel per document. Target about 3–5k QA pairs. That
   gives confidence intervals of roughly ±1.5pp on recall per stratum-level
   metric.
4. **Corpus-level uniqueness gate (new, fixes Q1).** For each candidate
   question, run hybrid retrieval over the full 20k-document index and take
   the top 20. An LLM judge checks whether any chunk **outside** the gold
   document also answers it.
   - It does, and the documents are duplicates → add those chunks as
     **alternative gold** (multi-gold).
   - It does, and the documents are different → **rewrite the question** with
     disambiguating context (standard number, product, section), or drop it.
   - It does not → keep the question.
5. **Chunk-ID gold plus text gold (fixes Q2).** Store gold as the set of
   chunk IDs (across the duplicate cluster) **and** evidence spans. Score
   with ID match first and token containment second, reported separately.
6. **Human audit.** Take a stratified random 2–5% sample into a review UI
   (accept, edit or reject). Report precision of the GT itself. That number is
   what makes the benchmark trustworthy to industry users.
7. **Freeze and version.** Store the dataset with its corpus hash, config
   hash and engine commit, so any evaluation can be reproduced exactly.
8. **Sweep a larger configuration space (Q5).** Chunking strategy × retrieval
   mode × top-k × reranker, over the full index, with a query subsample per
   cell and the full set on the top 3 configurations.

Rough cost and time (**confirm in the pilot**; this assumes about 30 pages per
document):

| Step | Scope | Order of magnitude |
|---|---|---|
| Ingest and chunk | 20k docs, about 600k pages | A few hours with about 50 CPU pods; Docling on GPU is several times faster |
| Embed | Several million chunks | Under 1–2 h on one or two GPUs with TEI |
| Facts, QA and gates | 500–1,000 docs | The LLM share of the budget; linear in the sample size |
| Uniqueness gate | 3–5k questions | One retrieval and one judge call per question |

---

## 4. Security hardening ("hack-free")

No system is hack-proof. The goal is defence in depth, then an external
penetration test before real customer data goes in.

**Identity and access**
- OIDC login (company SSO) through oauth2-proxy at the ingress. The API also
  verifies the JWT on every REST **and WebSocket** route.
- Every run has an `owner` / `tenant_id`. All reads are filtered by it, and
  another tenant's run returns 404.
- Roles: `viewer`, `runner` (can spend money), `admin`.

**Network (Kubernetes)**
- Default-deny NetworkPolicies. Only the ingress reaches the frontend and API.
  Workers have **no ingress**.
- Egress is allowlisted: workers reach only the LLM endpoint, object storage,
  the queue and the database.
- TLS everywhere. Postgres, Redis and object storage are never exposed
  outside the namespace.

**Workloads**
- Pod Security Standard `restricted`: non-root, read-only root filesystem,
  all capabilities dropped, seccomp `RuntimeDefault`.
- PDF parsing runs in a **separate worker pool** with CPU and memory limits,
  per-file timeouts, and no access to secrets or the database (X3).
- Uploads are validated: size limit, `%PDF` magic bytes, page cap, file-count
  cap per run. Optionally, run a ClamAV scan before a file is accepted.

**Data**
- Replace pickle with JSON or Parquet everywhere (X4).
- Span payloads are **off by default** (metadata only). When on, they are
  stored in object storage with the run's access control and a retention TTL
  (X2).
- Encrypt at rest (bucket and database). Deleting a run deletes its objects.
- Audit log of who started, viewed, exported or deleted what.

**Secrets and supply chain**
- API keys live in k8s Secrets through External Secrets or Vault, never in an
  image or a `.env` (X5).
- Pin every dependency with a lockfile (uv or pip-tools, plus the npm
  lockfile).
- CI gates: `pip-audit`, `npm audit`, Trivy image scan, gitleaks, and an SBOM
  (X6).
- Minimal, distroless or slim images, signed (cosign).

**API**
- Rate limits per user. Request body limits. Security headers (HSTS, CSP,
  X-Content-Type-Options). The report iframe gets
  `sandbox="allow-same-origin"` or is served from a separate origin (X7).

---

## 5. Keeping it bug-free

- **CI gates on every PR:** ruff, mypy on `production/backend` and new code,
  backend tests, engine tests, frontend tests, and the security scans above.
- **Golden regression benchmark:** a fixed 20–50 PDF corpus with frozen GT.
  CI fails if recall, precision or pair count drops beyond a tolerance. This
  catches the kind of silent regressions the 2026-08-01 fixes addressed
  (page truncation, dropped tables).
- **Idempotency and chaos tests:** kill a worker mid-document, and the rerun
  gives an identical output hash. Budget enforcement is tested across two
  pods.
- **Load tests before scale:** 100 → 1k → 5k → 20k documents, with dashboards
  at each step.
- **Observability:** OpenTelemetry traces, Prometheus metrics (queue depth,
  documents per minute, LLM cost per minute, failure rate by stage), and
  alerts on stuck queues or budget at 80%.
- **Resolve the vendored-engine drift** with `Rag_software_stack`: make
  `rag_gt` one versioned package, so a fix is applied once.

---

## 5b. Working on every kind of document

Rule: **a bad document never stops the batch.** Each document gets a status
(`ok`, `degraded`, `quarantined`), a reason, and the extractor that handled
it. The dashboard shows counts by status, and a quarantined document can be
re-queued once the extractor is fixed.

| Document kind | Today | Plan |
|---|---|---|
| Born-digital text PDF | ✅ PyMuPDF (legacy) | Keep |
| Table-heavy (standards, datasheets) | ✅ Docling tables → markdown (fixed 2026-08-01) | Template each table row with its header into a sentence at extraction time (§4 of `ARCHITECTURE_AND_FIXES`) |
| Scanned or image-only | ⚠️ routed to `docling_ocr`, untested at scale | Run OCR on a GPU pool; score OCR confidence per page; mark low-confidence pages `degraded` |
| Mixed (some pages scanned) | ⚠️ decided per document from 24 sampled pages | Decide the route **per page**, not per document |
| Multi-column, forms, drawings | ⚠️ layout detection only | Docling layout, with figure captions kept as units; engineering drawings extract only their title block and notes |
| Very large (500–5,000 pages) | ⚠️ over `docling_page_cap`, falls back to legacy | Split into page windows processed in parallel, then stitch; memory limit per window |
| Encrypted, corrupt, 0 pages | ❌ failed the whole run → ✅ now quarantined | Also try repairing with `qpdf`; a password list can be supplied per tenant |
| DOCX, PPTX, XLSX, HTML, e-mail, images | ❌ PDF only (`python-docx` present but not wired) | Docling already reads DOCX, PPTX, HTML and images; route by magic bytes, not by extension |
| Non-English or multilingual | ⚠️ English spaCy model and English embedder | Detect language per document; use a multilingual embedder (e.g. `bge-m3`) and reranker; write prompts in the document's language |
| Duplicates and revisions | ❌ | Exact hash plus MinHash near-duplicate clusters (§3) |

**How we prove it:** build a "hard documents" test corpus with 5–10 real
examples of each row above. CI runs it and checks four things per class: page
coverage (≥ 90%), a text-quality score, table survival, and bbox coverage.
New document types join the corpus when a customer sends one that fails.

---

## 5c. New and changed PDFs are picked up and updated automatically

```
bucket / folder ──event──▶ intake queue ──▶ classify: NEW | CHANGED | DELETED | SAME
                                              │
      NEW     → ingest → chunk → index upsert → (in sample quota?) → facts → QA → gates
      CHANGED → re-ingest → diff old vs new chunks/facts
                 ├─ unchanged facts: keep their QA pairs (re-check grounding only)
                 ├─ changed/removed facts: retire their QA pairs, generate replacements
                 └─ old version: kept as a tombstone, marked "superseded by"
      DELETED → remove from index; retire its QA pairs
      SAME    → nothing (identified by SHA-256; renames cost nothing)
```

- **Detection:** S3 or MinIO bucket notifications, or a periodic scan of a
  watched folder or SharePoint. Either way it lands on the intake queue. There
  is also an "upload" button and an API endpoint.
- **Identity is the content hash, not the file name.** The same file uploaded
  twice is processed once. A new file with an old name is a new version.
- **Incremental, not a full rerun:** only changed documents are processed.
  Index updates are upserts. The QA dataset gets a new **minor version**
  (v1.0 → v1.1) with a changelog: pairs added, retired or re-grounded, and
  why.
- **Re-benchmark on a diff:** after an update, re-evaluate only the affected
  questions, plus a fixed random slice as a drift check. Run the full sweep
  nightly or weekly.
- **Consistency job (nightly):** every indexed chunk has a live source
  document, every QA pair's evidence still exists, and no orphans are left.
- **Guarding cost:** a daily LLM budget for continuous updates, separate from
  one-off benchmark runs.

---

## 5d. Features that make industrial users faster

These are ordered by value relative to effort. The first four reuse what the
engine already produces (facts with page and bbox, a typed fact graph, the
retrieval leaderboard).

1. **Benchmark → deploy.** The sweep already finds the best retrieval
   configuration for *this* corpus. Expose it as a question-answering endpoint
   and chat UI, so the benchmark directly produces a tuned, measured
   assistant. Every answer comes with a cited page, and clicking it opens the
   PDF with the bbox highlighted.
2. **Revision-change alerts.** When a new revision of a standard or procedure
   arrives (§5c), show a fact-level diff: "limit for quality level B changed
   from 0.5 mm to 0.3 mm (p. 14)". Engineers today find these by hand.
3. **Contradiction and gap finder.** The fact graph can flag two documents
   that state different values for the same thing, such as a supplier spec
   against an internal standard. Questions the corpus cannot answer become a
   "missing documentation" list.
4. **Bring-your-own-RAG evaluation.** Customers point us at *their* RAG
   endpoint. We score it against the frozen GT, on every release, like CI for
   their assistant. This is the benchmark as a product.
5. **Table lookup.** Tolerance and limit tables are turned into structured
   rows, so "max undercut for 8 mm, level C" is a lookup, not a
   language-model guess.
6. **Fast human review.** A keyboard-driven accept, edit or reject screen for
   QA pairs, with the evidence highlighted. Reviewer agreement is tracked, and
   the human-audited precision is published with every dataset version.
7. **Domain packs.** Glossary, abbreviations and unit normalisation per
   industry (welding, automotive, pharma), so prompts and matching understand
   "HAZ", "WPS", "Rz" and similar terms.

---

## 6. Phased roadmap

| Phase | Deliverable | Exit criteria |
|---|---|---|
| **0 — Hardening basics** (can start now, no cluster needed) | Dockerfiles, pinned deps, auth middleware, upload validation, pickle → JSON, spans off by default, CI security scans | All tests green; unauthenticated requests get 401; container runs as non-root |
| **1 — Pilot on k8s** (needs cluster access) | Helm chart: API, Postgres, Redis, MinIO or S3, one worker type; per-document tasks; 100–500 document run | End-to-end on 500 docs; measured docs/hour and $/doc feed the §3 estimates |
| **2 — Scale path** | Split worker pools, KEDA autoscaling, OpenSearch, TEI, LLM gateway with atomic budget | 5k docs ingested and indexed; resumes after a killed pod with no duplicate LLM spend |
| **3 — Benchmark v1** | Stratified sampling, dedup clusters, uniqueness gate, multi-gold, human-audit UI, frozen dataset; hard-document corpus in CI (§5b) | 20k-doc corpus, 3–5k QA, audited GT precision reported; every document class ≥ 90% page coverage |
| **3b — Continuous updates** | Bucket watcher, hash-based intake, incremental index upsert, QA retire/regenerate, dataset minor versions, nightly consistency job (§5c) | Adding 100 PDFs updates index and GT without a full rerun; a changed PDF retires exactly the affected pairs |
| **4 — Productization** | Multi-tenant, roles, audit log, retention, dashboards, alerts, external pentest | Pentest findings closed; runbook written; SLOs defined |
| **5 — Industrial features** | Benchmark → deploy assistant, revision alerts, contradiction/gap finder, BYO-RAG evaluation (§5d, items 1–4 first) | Pilot users confirm time saved on a real task |

---

## 7. What I need from you to start Phase 1

1. **Cluster details:** k8s version, managed or self-hosted, GPU nodes (type
   and count), storage class, whether an S3-compatible store is available,
   and which ingress controller is in use.
2. **APIs:** LLM endpoint or endpoints and models, **rate limits (RPM/TPM)**,
   price per 1M tokens, and whether an embedding API exists or GPUs host
   embeddings.
3. **Corpus:** document types, average pages, languages, share of scanned
   documents, and whether duplicates or revisions are expected.
4. **Access model:** SSO provider (Azure AD, Google, Keycloak, …), single
   tenant or multi-tenant, and data-residency rules.
5. **Budget and timeline:** maximum LLM spend for the 20k benchmark, and the
   target date.
