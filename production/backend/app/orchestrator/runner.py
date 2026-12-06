"""Topological DAG execution with failure/skip propagation.

Runs stages sequentially in topo order (per-item parallelism belongs inside
stages). Pure function of its inputs: all effects go through `put`, so it
runs identically in a thread (tests) or a subprocess (production).
"""
from __future__ import annotations

import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from app.orchestrator.context import RunCancelled, StageContext
from app.orchestrator.dag import PipelineDAG


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# WP2a: engine-wide counters, read only if the module is already loaded (the
# dummy pipeline must not import torch just to report zeros).
_ENGINE_COUNTERS = (
    ("rag_gt.validation.nli_check", "NLI_STATS", "nli"),
    ("rag_gt.graph.edge_classifier", "EDGE_STATS", "edge"),
)


def _engine_snapshot() -> dict[str, float]:
    import sys

    snap: dict[str, float] = {}
    for mod_name, attr, prefix in _ENGINE_COUNTERS:
        mod = sys.modules.get(mod_name)
        stats = getattr(mod, attr, None) if mod else None
        for k, v in (stats or {}).items():
            if isinstance(v, (int, float)):
                snap[f"{prefix}_{k}"] = float(v)
    return snap


def _stage_profile(ctx: StageContext, before: dict, wall_s: float, status: str) -> dict:
    after = _engine_snapshot()
    prof: dict[str, float | str] = {"status": status, "wall_s": round(wall_s, 3)}
    for k in sorted(set(before) | set(after)):
        d = after.get(k, 0.0) - before.get(k, 0.0)
        if d:
            prof[k] = round(d, 3)
    for k, v in sorted(ctx.counters.items()):
        prof[k] = round(v, 3)
    return prof


def _write_profile(run_dir: Path, run_id: str, profiles: dict, put) -> None:
    import json

    art_dir = Path(run_dir) / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    path = art_dir / "stage_profile.json"
    totals: dict[str, float] = {}
    for prof in profiles.values():
        for k, v in prof.items():
            if isinstance(v, (int, float)):
                totals[k] = round(totals.get(k, 0.0) + v, 3)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"stages": profiles, "totals": totals}, indent=1), encoding="utf-8")
    tmp.replace(path)
    put({"kind": "artifact", "artifact": {
        "run_id": run_id, "stage": "_run", "name": "stage_profile.json",
        "path": str(path), "kind": "json", "size_bytes": path.stat().st_size,
    }})


def execute_run(
    dag: PipelineDAG,
    run_id: str,
    run_dir: Path,
    config: dict,
    put: Callable[[dict], None],
    cancel: Any,
    completed: frozenset[str] = frozenset(),
) -> str:
    def event(stage: str | None, type: str, payload: dict) -> None:
        put(
            {
                "kind": "event",
                "event": {
                    "run_id": run_id,
                    "stage": stage,
                    "type": type,
                    "ts": _now(),
                    "payload": payload,
                },
            }
        )

    skipped: set[str] = set()
    failed_any = False
    cancelled = False
    profiles: dict[str, dict] = {}

    def profile(ctx: StageContext, before: dict, t0: float, status: str) -> None:
        prof = _stage_profile(ctx, before, time.perf_counter() - t0, status)
        profiles[ctx.stage] = prof
        for k, v in prof.items():
            if isinstance(v, (int, float)) and k != "wall_s":
                ctx.metric(f"profile.{k}", v)

    for name in dag.topo_order():
        if name in completed:
            continue
        if name in skipped:
            event(name, "stage_skipped", {"reason": "upstream_failed"})
            continue
        if cancelled or cancel.is_set():
            cancelled = True
            event(name, "stage_skipped", {"reason": "run_cancelled"})
            continue

        sdef = dag.stage(name)
        ctx = StageContext(run_id, name, run_dir, config, put, cancel)
        event(name, "stage_started", {"label": sdef.label, "track": sdef.track})
        t0 = time.perf_counter()
        before = _engine_snapshot()
        try:
            if sdef.fn is None:
                raise RuntimeError(f"stage {name!r} has no bound function")
            sdef.fn(ctx)
        except RunCancelled:
            cancelled = True
            profile(ctx, before, t0, "cancelled")
            event(name, "stage_skipped", {"reason": "run_cancelled"})
            continue
        except Exception as exc:  # noqa: BLE001 — every stage error must be captured
            failed_any = True
            profile(ctx, before, t0, "failed")
            event(
                name,
                "stage_failed",
                {
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "duration_s": time.perf_counter() - t0,
                },
            )
            skipped |= dag.downstream(name) - completed
            continue
        profile(ctx, before, t0, "completed")
        event(name, "stage_completed", {"duration_s": time.perf_counter() - t0})

    if profiles:
        try:
            _write_profile(run_dir, run_id, profiles, put)
        except OSError:
            pass  # profiling must never fail a run
    if cancelled:
        status = "cancelled"
        event(None, "run_cancelled", {})
    elif failed_any:
        status = "failed"
        event(None, "run_failed", {})
    else:
        status = "completed"
        event(None, "run_completed", {})
    put({"kind": "done", "status": status})
    return status
