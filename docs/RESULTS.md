# RESULTS: build log for the scale-up work

Every entry: date, commit/tag, what was run, and the outcome. Numbers come from commands actually run.

## Environment (2026-12-06)

- Machine: laptop with RTX A2000 8 GB, 20 CPU threads, 31 GB RAM, ~17 GB free disk.
- Python: `/usr/bin/python3.11` is **3.11.0rc1**. torch ≥ 2.12 fails on it (`sys.get_int_max_str_digits` missing in torch._dynamo). The venv therefore uses the shared **torch 2.11.0+cu130** from `RAG_GT/venv311` (via a `.pth` file) plus `torchvision 0.26.0`. On the cluster, use a final Python 3.11/3.12 image.
- Models: pinned in `deploy/models.lock.json`; `python scripts/fetch_models.py` downloads them and `--check` verifies offline loading. Pinned snapshots need `refs/main` written for `HF_HUB_OFFLINE=1`, which the script does.
- LLM API (old key in `RAG_GT/.env`): RWTH ITC endpoint `llm.hpc.itc.rwth-aachen.de`, `GET /models` → 200, 7 models (gpt-oss-120b, Qwen3.8-27B, Mistral-Small-3.2-24B, Mistral-Small-4-119B, Devstral-Small-2, Qwen3-Embedding-8B, ...).
  - Reasoning models return **empty content** when the token budget is spent on hidden reasoning (20/20 reasoning tokens in the test).
  - Fix per request: Qwen3.8-27B with `chat_template_kwargs: {enable_thinking: false}` → "ready", 2 output tokens, 0.2 s. gpt-oss-120b with `reasoning_effort: low` → still 9 reasoning tokens. Mistral-Small-3.2 / 4 → no reasoning.
  - Needed in the client: a configurable extra request body (planned change).

## Baseline tests (branch scaleup-a100 @ bf13959 code, offline, `HF_HUB_OFFLINE=1`)

| Suite | Command | Result |
|---|---|---|
| Engine | `venv/bin/python -m pytest -q tests` | **784 passed, 4 skipped** |
| Backend | `cd production/backend && PYTHONPATH=.:../../src ../../venv/bin/python -m pytest -q tests` | **51 passed**, incl. `test_full_graft_import_mode_end_to_end` (19 stages, import mode) |

Before the model pinning, the same runs gave 6 engine failures (torch 2.12 on 3.11.0rc1) and then 2 + 1 failures (models not cached offline). This is the failure the independent reviewer saw at `vector_index`.

**Item 1 (offline import demo repeatable): done.**

## Item 2: P0 fixes (branch wp3-robustness, 2026-12-06)

| Finding | Commit | What changed | New tests |
|---|---|---|---|
| F5 uploads / doc identity | afeabab | Uploads stored by sha256 (duplicates once, same name + different content → `__<sha8>`), PDF/size validation before the run is created (422), `uploads/manifest.json`; imported GT matched exactly (doc_map → exact → `_full` → normalised exact), never by prefix; empty doc never matches | 17 (backend) |
| F4 edge cache key | 485e7f3 | TracedLLM exposes `.model`; cache key = real model + prompt fingerprint; unknown model → persistent cache bypassed; parse failures no longer cached as "no edge"; `EDGE_STATS` counters | 8 engine + 4 backend |
| N1 Docling page cap | 741a859, 89b4a77 | One default `DEFAULT_DOCLING_PAGE_CAP` (60, env `GRAFT_DOCLING_PAGE_CAP`) for the web and the engine (web was 8); over-cap fallback flagged `tables_skipped_over_cap` | 4 (engine) |
| F7 outcome counters | ccc6ea0 | `ExtractResult.chunk_outcomes` (llm_ok / empty / error fallback / cached / beyond cap / rule-only); web logs fallbacks | 5 (engine) |

After item 2: engine **801 passed, 4 skipped**; backend **69 passed** (`scripts/test_all.sh`).

Note: 741a859 was committed with 4 failing engine tests (the shell pipeline hid the pytest exit code). 89b4a77 fixed them. From now on `scripts/test_all.sh` (set -euo pipefail) gates every commit.

## Item 3: evaluation integrity (branch wp4-eval-integrity, 2026-12-06)

| Finding | Commit | What changed | New tests |
|---|---|---|---|
| F3 holdout | d72f7b6 | Frozen tune/holdout split (30%, salted hash; pairs sharing a gold fact stay together). Sweep tunes on `tune`; final eval scores `holdout` only and records the winner's tune F1 for the gap. Fewer than 10 pairs → labelled "no holdout, optimistic" | 7 unit + E2E |
| F1 evidence score | 6aa94bb | Evidence recall beside lexical: numbers must match + local NLI entailment of each gold unit by its best sentence window. Report labels "recall (lexical overlap)" vs "recall (evidence)". Sweep still ranks by the free lexical score | 6 unit + E2E |
| F2 provenance | b36b345 | Every pair carries `gt_provenance` (route, generator, checks, gate version). Live pairs converted to the imported schema (they were scored against the answer text before). Live necessity check on by default. Report banner shows the GT source | 5 unit + E2E |

Also 3b28da9: `scripts/test_all.sh` works from any checkout. A background monitor reruns it on a clean worktree for every new commit.

After item 3: engine **801 passed, 4 skipped**; backend **87 passed**.

Open: no end-to-end test of the live route yet. Item 5 (recorded live run, replayed offline) adds it.

## Item 4: scale readiness (branch wp5-scale-readiness, 2026-12-06)

| Item | Commit | What changed | New tests |
|---|---|---|---|
| WP2a stage profile | c4a85f1 | Every run writes `artifacts/stage_profile.json`: per stage wall time, LLM calls (per role), LLM seconds, estimated tokens, LLM errors, NLI requests / cache hits / model pairs / model seconds, edge-cache counters; also `profile.*` metrics | 3 + E2E |
| F9 crash safety | 186f8ea | Killed worker → run fails with "worker died (exit code N)" instead of hanging in "running"; atomic `state.pkl`; eval stages rebuild retrievers after a restart; **one persisted LLM budget per run** (extract had its own, so a live run could spend ~2× `max_cost_usd`, and a retry reset the spend) | 5 (incl. real SIGKILL + resume) |
| 4c vLLM + benchmark | 2174fb3 | `deploy/k8s/` pinned manifests (vLLM v0.34.0 by digest; Qwen3-30B-A3B-Instruct-2507 4-bit by revision) for A100 80/40 GB; `scripts/bench_llm.py` replays GRAFT's real prompt mix | 12 |

Prompt mix measured by `bench_llm.py --dry-run` (char/4 estimate, test corpus): canonical ≈1,140 tokens, edge ≈895, segment ≈780, self-containment ≈213 input tokens per call.

After item 4: engine **813 passed, 4 skipped**; backend **95 passed**.

Not done yet: `kubectl apply --dry-run=client` (needs cluster access), the real A100 benchmark (needs the GPU).

## Item 5: recorded live run (branch wp6-live-replay, 2026-12-06)

| Commit | What |
|---|---|
| d270104 | `API_EXTRA_BODY` (e.g. `enable_thinking: false`), `LLM_BACKEND=record|replay` (strict replay, no key or network) |
| f7fa83c | Live run recorded + offline replay E2E test |

Live run: `scripts/record_live_run.py`, RWTH API, `Qwen/Qwen3.8-27B` (thinking off), `ecma404_json.pdf` (16 pages), LLM on 12 chunks.

| Measure | Value |
|---|---|
| Status | completed, 19/19 stages, 200.8 s wall |
| LLM calls | 232 (0 errors), ≈163k input / ≈11k output tokens (char/4 estimate) |
| Cost | ≤ $0.197 at **assumed** upper-bound prices (1.0 / 3.0 USD per Mtok); the real tariff was not given |
| GT | 75 facts → 33 live pairs (gates dropped 23 abstentions, 5 ungrounded answers); 22 tune / 11 holdout |
| Holdout eval | lexical recall 1.000, evidence recall 0.909 (one unit's lexical credit withdrawn by the evidence check) |

Replay: `production/backend/tests/test_live_replay.py` reruns the live route offline in ≈6 s with the same 232 calls, same 33 pairs, 0 replay misses. The fixture holds prompt hashes and responses only; checked that the API key is not in any committed file.

After item 5: engine **819 passed, 4 skipped**; backend **96 passed**.

## Demo rehearsal (2026-12-06)

`scripts/demo_rehearsal.py`: backend in production mode (worker process per run), both routes over HTTP, offline. **DEMO READY.**

| Run | Status | Pairs (holdout) | Recall lexical / evidence | Wall |
|---|---|---|---|---|
| A imported | completed | 49 (17) | 0.941 / 0.824 | 13 s |
| B live, replayed | completed | 33 (11) | 1.000 / 0.909 | 7 s |

Both reports show the GT-source banner and the holdout note. See `docs/DEMO.md`.

## Status of the pre-A100 build

Items 1–5 done (tags m1–m5). Waiting on outside input: `kubectl --dry-run` validation (cluster access), the A100 benchmark (GPU), the real API tariff (the cost figures use assumed upper-bound prices).
