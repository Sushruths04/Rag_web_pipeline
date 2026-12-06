# Demo guide (offline, no API key needed)

## One-command check

```bash
venv/bin/python scripts/demo_rehearsal.py      # prints DEMO READY
```

It starts the backend in production mode and runs both GT routes over the REST API the UI uses.

| Run | GT route | Result (rehearsal 2026-12-06, ecma404_json.pdf) |
|---|---|---|
| A | **Imported**: offline answer_first_v2 pairs | 49 pairs, 17 held out; recall 0.941 lexical / 0.824 evidence; 13 s |
| B | **Live**: Qwen3.8-27B via the RWTH API, replayed from the recording | 33 pairs, 11 held out; recall 1.000 lexical / 0.909 evidence; 7 s |

## What to point at in the report

1. **Ground-truth source** banner: which route made the pairs, the generator (file + sha256, or model id), the checks each pair passed, the gate version.
2. **Holdout note**: the winner was chosen on the tuning pairs; the headline numbers come from held-out pairs.
3. **Two recall numbers**: lexical overlap (free, used for ranking) vs evidence (numbers must match + NLI entailment). On run A the evidence check withdraws credit the lexical rule gave (0.941 → 0.824), which is the point of review finding F1.
4. `stage_profile.json`: per-stage wall time, LLM calls, NLI calls.

## Live, for real (costs money, needs the key)

```bash
venv/bin/python scripts/record_live_run.py --env-file ../../RAG_GT/.env
```

## Web UI

Backend: `cd production/backend && PYTHONPATH=.:../../src ../../venv/bin/uvicorn --factory app.main:create_app --port 8000`
Frontend: `cd production/frontend && npm run dev` (proxies `/api` to the backend).
For a live-route demo without the API, start the backend with `LLM_BACKEND=replay GRAFT_LLM_FIXTURES=tests/fixtures/live/ecma404_qwen38.jsonl RAG_LLM_CHAT_MODEL=Qwen/Qwen3.8-27B` and use the config in `scripts/record_live_run.py` (`LIVE_CONFIG`).
