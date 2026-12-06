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
