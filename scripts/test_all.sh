#!/usr/bin/env bash
# Run every offline test suite; exit non-zero if ANY suite fails.
# Use this before each commit:  scripts/test_all.sh && git commit ...
# Works from any checkout (incl. git worktrees): this checkout's src/ is put
# first on PYTHONPATH so an editable install of another tree is not tested.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="${PY:-$ROOT/venv/bin/python}"
case "$PY" in /*) ;; *) PY="$ROOT/$PY" ;; esac
echo "== engine";  PYTHONPATH="$ROOT/src" "$PY" -m pytest -q -p no:cacheprovider tests
echo "== backend"; (cd production/backend && PYTHONPATH=".:$ROOT/src" "$PY" -m pytest -q -p no:cacheprovider tests)
