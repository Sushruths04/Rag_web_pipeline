#!/usr/bin/env bash
# Run every offline test suite; exit non-zero if ANY suite fails.
# Use this before each commit:  scripts/test_all.sh && git commit ...
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="${PY:-venv/bin/python}"
echo "== engine";  "$PY" -m pytest -q -p no:cacheprovider tests
echo "== backend"; (cd production/backend && PYTHONPATH=.:../../src "../../$PY" -m pytest -q -p no:cacheprovider tests)
