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
