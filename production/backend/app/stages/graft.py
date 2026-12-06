"""Real GRAFT pipeline stages — thin wrappers around the worktree's
`src/rag_gt` building blocks (the same call sites `rag_gt.allpdf.pipeline.
run_doc_pipeline` uses, verified against that file).

Heavy imports (rag_gt, torch, docling, pdfplumber) happen INSIDE stage
functions so the API process never pays for them — only the worker does.

Inter-stage state: picklable objects (profiles, ingests, chunk results,
facts, chains, pairs) are persisted to `<run_dir>/state.pkl` after each
stage, which is what makes per-stage retry/resume work. Non-picklable
objects (FAISS index, TypedSFG) live in the in-process `_MEM` carry; if a
retry lands on a stage whose carry is gone, the stage raises with a clear
"retry from graph" message.
"""
from __future__ import annotations

import json
import threading
import time
import pickle
import sys
from pathlib import Path
from typing import Any

from app.orchestrator.context import StageContext
from app.orchestrator.dag import PipelineDAG, StageDef
from app.stages.topology import GRAFT_TOPOLOGY

_WORKTREE_ROOT = Path(__file__).resolve().parents[4]
_SRC = _WORKTREE_ROOT / "src"

# in-process carry for non-picklable stage products, keyed by run_id
_MEM: dict[str, dict[str, Any]] = {}


def _bootstrap() -> None:
    """Make rag_gt importable and load API credentials."""
    if str(_SRC) not in sys.path:
        sys.path.insert(0, str(_SRC))
    from dotenv import load_dotenv

    for cand in (_WORKTREE_ROOT / ".env", _WORKTREE_ROOT.parents[1] / ".env"):
        if cand.exists():
            load_dotenv(cand)
            break


# -- state ---------------------------------------------------------------


def _state_path(ctx: StageContext) -> Path:
    return ctx.run_dir / "state.pkl"


def _load_state(ctx: StageContext) -> dict:
    p = _state_path(ctx)
    if p.exists():
        try:
            with open(p, "rb") as fh:
                return pickle.load(fh)
        except (EOFError, pickle.UnpicklingError) as e:
            raise RuntimeError(
                f"run state {p} is unreadable ({type(e).__name__}); "
                "retry from the 'profile' stage"
            ) from e
    return {}


def _save_state(ctx: StageContext, state: dict) -> None:
    """Atomic: write a temp file, fsync, then rename over the old state
    (review F9). A crash mid-write leaves the previous state intact instead of
    a torn pickle."""
    import os

    budget = _MEM.get(ctx.run_id, {}).get("budget")
    if budget is not None:  # spend survives a worker restart (review F9)
        state["llm_cost_spent"] = budget.spent
    p = _state_path(ctx)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(state, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)


def _require(state: dict, key: str, produced_by: str) -> Any:
    if key not in state:
        raise RuntimeError(
            f"missing {key!r} in run state — retry from the {produced_by!r} stage"
        )
    return state[key]


def _docs(ctx: StageContext) -> list[tuple[str, str]]:
    pdfs = sorted((ctx.run_dir / "uploads").glob("*.pdf"))
    if not pdfs:
        raise RuntimeError("no PDFs uploaded — the graft pipeline needs at least one PDF")
    return [(p.stem, str(p)) for p in pdfs]


# -- Track 1 stages ---------------------------------------------------------


def profile_stage(ctx: StageContext) -> None:
    _bootstrap()
    from rag_gt.allpdf.preflight import profile_pdf

    docs = _docs(ctx)
    state = _load_state(ctx)
    profiles: dict[str, Any] = {}
    total_pages = 0
    for i, (doc_id, path) in enumerate(docs, 1):
        ctx.check_cancel()
        with ctx.span("processing", f"profile_{doc_id}", input={"path": path}) as sp:
            prof = profile_pdf(path, doc_id)
            profiles[doc_id] = prof
            total_pages += prof.page_count
            sp.output = {
                "pages": prof.page_count,
                "doc_type": prof.doc_type_guess,
                "backend": prof.recommended_backend,
                "scanned": prof.scanned,
            }
        ctx.log(
            "info",
            f"{doc_id}: {prof.page_count} pages, type={prof.doc_type_guess}, "
            f"backend={prof.recommended_backend}",
        )
        ctx.progress(i, len(docs), doc_id)
    state["profiles"] = profiles
    _save_state(ctx, state)
    ctx.metric("docs", len(docs))
    ctx.metric("total_pages", total_pages)


def ingest_stage(ctx: StageContext) -> None:
    _bootstrap()
    from rag_gt.allpdf.ingest import ingest_document

    state = _load_state(ctx)
    profiles = _require(state, "profiles", "profile")
    from rag_gt.allpdf.ingest import DEFAULT_DOCLING_PAGE_CAP, DOCLING_FAILED_NOTE, TABLES_SKIPPED_NOTE

    # One default for web and engine (review N1); an explicit config still wins.
    page_cap = int(ctx.config.get("docling_page_cap", DEFAULT_DOCLING_PAGE_CAP))
    ingests: dict[str, Any] = {}
    total_units = 0
    docling_failed: list[str] = []
    for i, (doc_id, prof) in enumerate(profiles.items(), 1):
        ctx.check_cancel()
        with ctx.span("processing", f"ingest_{doc_id}", input={"backend": prof.recommended_backend}) as sp:
            ing = ingest_document(prof, docling_page_cap=page_cap)
            ingests[doc_id] = ing
            total_units += ing.n_units
            tables_skipped = TABLES_SKIPPED_NOTE in ing.notes
            if DOCLING_FAILED_NOTE in ing.notes:
                docling_failed.append(doc_id)
            sp.output = {
                "units": ing.n_units, "chars": ing.char_count, "backend": ing.backend_used,
                "pages_covered": ing.pages_covered, "page_count": prof.page_count,
                "tables_skipped": tables_skipped, "notes": ing.notes,
            }
        if tables_skipped:
            ctx.log("warning", f"{doc_id}: {prof.page_count} pages > docling_page_cap={page_cap}; "
                    "table structure NOT extracted (legacy text only)")
        ctx.log("info", f"{doc_id}: {ing.n_units} units, {ing.char_count} chars via {ing.backend_used}")
        ctx.progress(i, len(profiles), doc_id)
    state["ingests"] = ingests
    state["docling_failed"] = docling_failed
    _save_state(ctx, state)
    ctx.metric("units", total_units)
    # A silent fallback loses every table of the paper (night run: missing
    # model files in offline mode hit 8 of 50 papers without any error).
    ctx.metric("docling_failed", len(docling_failed))
    if docling_failed:
        ctx.log("warning", f"Docling failed for {len(docling_failed)}/{len(profiles)} papers; "
                f"they were read as plain text without table structure: {', '.join(docling_failed[:10])}")


def chunk_stage(ctx: StageContext) -> None:
    _bootstrap()
    from rag_gt.allpdf.chunk import agentic_chunk

    state = _load_state(ctx)
    profiles = _require(state, "profiles", "profile")
    ingests = _require(state, "ingests", "ingest")
    chunk_results: dict[str, Any] = {}
    total_chunks = 0
    for i, doc_id in enumerate(profiles, 1):
        ctx.check_cancel()
        with ctx.span("processing", f"chunk_{doc_id}") as sp:
            cr = agentic_chunk(profiles[doc_id], ingests[doc_id])
            chunk_results[doc_id] = cr
            total_chunks += len(cr.chunks)
            sp.output = {"chunks": len(cr.chunks), "strategy": cr.strategy}
        ctx.log("info", f"{doc_id}: {len(cr.chunks)} chunks via strategy={cr.strategy}")
        # chunks are the contract with the RAG track — persist per doc
        art = ctx.run_dir / "artifacts" / f"chunks_{doc_id}.json"
        art.write_text(json.dumps(cr.chunks, ensure_ascii=False), encoding="utf-8")
        ctx.artifact(f"chunks_{doc_id}.json", art, kind="json")
        ctx.progress(i, len(profiles), doc_id)
    state["chunk_results"] = chunk_results
    _save_state(ctx, state)
    ctx.metric("chunks", total_chunks)


def _fact_provenance(f: Any) -> dict:
    """Auditable fact record — mirrors `_prov()` in rag_gt.allpdf.pipeline."""
    sp = f.supporting_spans[0] if f.supporting_spans else None
    return {
        "fact_id": f.fact_id,
        "text": f.text,
        "canonical_form": f.canonical_form,
        "raw_text": getattr(f, "raw_text", None),
        "self_containment_score": f.self_containment_score,
        "page_start": getattr(sp, "page_start", None) if sp else None,
        "char_start": getattr(sp, "char_start", None) if sp else None,
        "char_end": getattr(sp, "char_end", None) if sp else None,
        "chunk_id": getattr(sp, "chunk_id", None) if sp else None,
        "bboxes": [
            b.to_dict() if hasattr(b, "to_dict") else b
            for b in (getattr(sp, "bboxes", []) or [])
        ] if sp else [],
    }


def extract_stage(ctx: StageContext) -> None:
    _bootstrap()
    from rag_gt.allpdf.extract import extract_sfu_facts

    state = _load_state(ctx)
    profiles = _require(state, "profiles", "profile")
    chunk_results = _require(state, "chunk_results", "chunk")
    live = ctx.config.get("llm_mode", "import") == "live"
    llm = _traced_llm(ctx, "gt", _run_budget(ctx, state)) if live else None
    cap = int(ctx.config.get("llm_chunk_cap", 80)) if live else 0

    extracts: dict[str, Any] = {}
    total = 0
    for i, doc_id in enumerate(profiles, 1):
        ctx.check_cancel()
        with ctx.span(
            "processing", f"extract_{doc_id}",
            input={"path": "llm" if live else "rule-based", "llm_chunk_cap": cap},
        ) as sp:
            res = extract_sfu_facts(
                profiles[doc_id], chunk_results[doc_id], llm=llm,
                llm_chunk_cap=cap,
                cache_dir=str(ctx.run_dir / "llm_cache" / f"extract_{doc_id}") if live else None,
            )
            extracts[doc_id] = res
            total += res.n_facts
            sp.output = {"facts": res.n_facts, "canonical": res.n_canonical,
                         "path": res.extraction_path, "chunk_outcomes": res.chunk_outcomes}
        fb = res.chunk_outcomes.get("llm_error_fallback", 0) + res.chunk_outcomes.get("llm_empty_fallback", 0)
        if fb:
            ctx.log("warning", f"{doc_id}: {fb} chunk(s) fell back to rule-based extraction "
                    f"({res.chunk_outcomes})")
        ctx.log("info", f"{doc_id}: {res.n_facts} facts ({res.extraction_path}), {res.n_canonical} canonical")
        ctx.progress(i, len(profiles), doc_id)
    state["extracts"] = extracts
    _save_state(ctx, state)
    ctx.metric("facts_extracted", total)


def clean_stage(ctx: StageContext) -> None:
    _bootstrap()
    from rag_gt.allpdf.filter_adaptive import filter_facts_adaptive

    state = _load_state(ctx)
    profiles = _require(state, "profiles", "profile")
    extracts = _require(state, "extracts", "extract")
    kept_by_doc: dict[str, list] = {}
    total_kept = total_dropped = 0
    for i, doc_id in enumerate(profiles, 1):
        ctx.check_cancel()
        with ctx.span("processing", f"clean_{doc_id}") as sp:
            kept, drop_counts = filter_facts_adaptive(extracts[doc_id].facts, profiles[doc_id])
            kept_by_doc[doc_id] = kept
            dropped = sum(drop_counts.values())
            total_kept += len(kept)
            total_dropped += dropped
            sp.output = {"kept": len(kept), "dropped": dropped, "reasons": drop_counts}
        for reason, n in sorted(drop_counts.items(), key=lambda kv: -kv[1]):
            ctx.log("info", f"{doc_id}: dropped {n} facts — {reason}")
        # provenance artifact: every kept fact with page/char span/bbox
        art = ctx.run_dir / "artifacts" / f"facts_{doc_id}.json"
        art.write_text(
            json.dumps([_fact_provenance(f) for f in kept], ensure_ascii=False),
            encoding="utf-8",
        )
        ctx.artifact(f"facts_{doc_id}.json", art, kind="json")
        ctx.progress(i, len(profiles), doc_id)
    state["kept_facts"] = kept_by_doc
    _save_state(ctx, state)
    ctx.metric("facts_kept", total_kept)
    ctx.metric("facts_dropped", total_dropped)


class BudgetExceeded(RuntimeError):
    pass


class CostBudget:
    """Shared across all TracedLLM instances of a run; aborts at the cap."""

    def __init__(self, max_cost_usd: float, spent: float = 0.0) -> None:
        self.max_cost_usd = float(max_cost_usd)
        self.spent = float(spent)
        self._lock = threading.Lock()

    def add(self, cost: float) -> None:
        with self._lock:  # extract / graph / qagen call the LLM from threads
            self.spent += cost
            spent = self.spent
        if self.max_cost_usd > 0 and spent > self.max_cost_usd:
            raise BudgetExceeded(
                f"LLM budget exceeded: ${spent:.4f} > ${self.max_cost_usd:.4f} cap"
            )


def _run_budget(ctx: StageContext, state: dict) -> "CostBudget":
    """ONE budget per run, shared by extract, graph and qagen.

    Each stage used to create its own, so max_cost_usd capped each stage
    separately; after a retry the spend restarted at $0. The budget now lives
    in the run carry and is seeded from the spend persisted in state.
    """
    mem = _MEM.setdefault(ctx.run_id, {})
    if "budget" not in mem:
        mem["budget"] = CostBudget(float(ctx.config.get("max_cost_usd", 5.0)),
                                   spent=float(state.get("llm_cost_spent", 0.0)))
    return mem["budget"]


_PAYLOAD_CAP = 4000  # chars of prompt/output stored per span


class LivePricingRequired(RuntimeError):
    """Raised when a live-mode LLM call starts without explicit per-token pricing.

    Defaulting price_in_per_mtok/price_out_per_mtok to 0.0 would make every
    live run "look free" in cost metrics while real API spend accrues against
    max_cost_usd — fail loudly instead, matching the rest of this codebase's
    convention of surfacing unknown pricing (see the "unknown" price-table
    entry and `price_unknown` flag in `rag_gt.comparison.cost_tracker`)
    rather than silently guessing a number.
    """


class TracedLLM:
    """Wraps the rag_gt `LLM` protocol; one `llm` span per generate() call."""

    @property
    def model(self) -> str | None:
        """The wrapped adapter's model id. Caches key on it (review F4): hiding
        it made every model share the edge-cache key "unknown"."""
        return getattr(self._inner, "model", None)

    def __getattr__(self, name: str) -> Any:
        # Delegate adapter attributes the engine probes for (e.g. _tracker),
        # without shadowing this wrapper's own fields.
        if name.startswith("__") or name in {"_inner", "_ctx", "_role", "_budget"}:
            raise AttributeError(name)
        return getattr(self._inner, name)

    def __init__(self, inner: Any, ctx: StageContext, role: str, budget: CostBudget) -> None:
        self._inner = inner
        self._ctx = ctx
        self._role = role
        self._budget = budget
        live = ctx.config.get("llm_mode", "import") == "live"
        price_in = ctx.config.get("price_in_per_mtok")
        price_out = ctx.config.get("price_out_per_mtok")
        if live and (price_in is None or price_out is None):
            missing = [
                name
                for name, val in (
                    ("price_in_per_mtok", price_in),
                    ("price_out_per_mtok", price_out),
                )
                if val is None
            ]
            raise LivePricingRequired(
                f"llm_mode=live requires {', '.join(missing)} to be set "
                "explicitly in the run config (USD per 1,000,000 tokens) — "
                "otherwise cost metrics silently read as $0 while real API "
                "spend accrues against max_cost_usd. Pass both fields in the "
                "run config before starting a live run (use 0.0 explicitly "
                "if the endpoint is genuinely free)."
            )
        self._price_in = float(price_in) if price_in is not None else 0.0
        self._price_out = float(price_out) if price_out is not None else 0.0

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 512) -> str:
        with self._ctx.span(
            "llm", f"{self._role}.generate", input={"prompt": prompt[:_PAYLOAD_CAP]}
        ) as sp:
            t0 = time.perf_counter()
            try:
                out = self._inner.generate(prompt, temperature=temperature, max_tokens=max_tokens)
            except Exception:
                self._ctx.count("llm_errors")
                raise
            tok_in = len(prompt) // 4  # char-estimate, same convention as cost_tracker
            tok_out = len(out) // 4
            # WP2a: per-stage call/time/token counters
            self._ctx.count("llm_calls")
            self._ctx.count("llm_sec", time.perf_counter() - t0)
            self._ctx.count("llm_tokens_in_est", tok_in)
            self._ctx.count("llm_tokens_out_est", tok_out)
            self._ctx.count(f"llm_calls.{self._role}")
            cost = tok_in / 1e6 * self._price_in + tok_out / 1e6 * self._price_out
            sp.output = {"text": out[:_PAYLOAD_CAP]}
            sp.tokens_in = tok_in
            sp.tokens_out = tok_out
            sp.cost_usd = cost
            sp.extra = {"temperature": temperature, "max_tokens": max_tokens}
            self._budget.add(cost)
        return out


def _traced_llm(ctx: StageContext, role: str, budget: CostBudget | None = None):
    from rag_gt.core.llm import get_llm

    budget = budget or CostBudget(float(ctx.config.get("max_cost_usd", 5.0)))
    return TracedLLM(get_llm(role), ctx, role, budget)


def _is_import(ctx: StageContext) -> bool:
    return ctx.config.get("llm_mode", "import") != "live"


def _skip_import(ctx: StageContext, what: str) -> bool:
    if _is_import(ctx):
        ctx.log("info", f"{ctx.stage}: llm_mode=import — {what} taken from the imported GT")
        return True
    return False


DEFAULT_GT_IMPORT = _WORKTREE_ROOT / "data" / "eval_results" / "allpdf_qa_pairs_verified_bbox.json"


_EMBED_LOCK = threading.Lock()


def _doc_workers(ctx: StageContext) -> int:
    """Papers processed concurrently in graph / qagen (config ``doc_workers``).

    The per-paper work in these stages is a sequence of LLM calls, so it is
    bound by API latency, not compute. 1 (default) keeps the sequential loop.
    """
    try:
        return max(1, int(ctx.config.get("doc_workers", 1)))
    except (TypeError, ValueError):
        return 1


def _map_docs(ctx: StageContext, docs: list, fn, workers: int) -> dict:
    """Run ``fn(doc_id)`` for every paper; results keyed in input order.

    Progress is reported as papers finish; the first error is re-raised after
    pending work is cancelled; a cancel request stops scheduling new papers.
    """
    out: dict = {}
    if workers <= 1 or len(docs) <= 1:
        for i, d in enumerate(docs, 1):
            ctx.check_cancel()
            out[d] = fn(d)
            ctx.progress(i, len(docs), d)
        return out
    from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait

    def run(d):
        ctx.check_cancel()
        return fn(d)

    done_n = 0
    with ThreadPoolExecutor(max_workers=min(workers, len(docs)),
                            thread_name_prefix=f"{ctx.stage}-doc") as pool:
        futs = {pool.submit(run, d): d for d in docs}
        pending = set(futs)
        while pending:
            finished, pending = wait(pending, return_when=FIRST_EXCEPTION)
            for f in finished:
                err = f.exception()
                if err is not None:
                    for p in pending:
                        p.cancel()
                    raise err
                out[futs[f]] = f.result()
                done_n += 1
                ctx.progress(done_n, len(docs), futs[f])
    return {d: out[d] for d in docs}


def graph_stage(ctx: StageContext) -> None:
    _bootstrap()
    if _skip_import(ctx, "the fact graph"):
        return
    from rag_gt.allpdf.pipeline import _build_graph, _embed_and_index

    state = _load_state(ctx)
    profiles = _require(state, "profiles", "profile")
    kept = _require(state, "kept_facts", "clean")
    budget = _run_budget(ctx, state)
    answer_llm = _traced_llm(ctx, "answer", budget)
    max_pairs = int(ctx.config.get("max_pairs", 400))

    mem = _MEM.setdefault(ctx.run_id, {})

    def one(doc_id):
        facts = kept[doc_id]
        eff = min(max_pairs, max(60, len(facts) * 3))
        with ctx.span("embedding", f"embed_{doc_id}", input={"facts": len(facts)}) as esp:
            with _EMBED_LOCK:  # one shared embedding model
                _, index, embed_sec = _embed_and_index(facts)
            esp.output = {"seconds": embed_sec}
            esp.extra = {"index": "faiss"}
        ctx.log("info", f"{doc_id}: embedded {len(facts)} facts in {embed_sec}s")
        with ctx.span("processing", f"graph_{doc_id}", input={"candidate_budget": eff}) as sp:
            sfg = _build_graph(facts, index, answer_llm, profiles[doc_id].doc_type_guess, eff)
            sp.output = {"edges": sfg.edge_count, "classified_pairs": sfg.classified_pairs}
        ctx.log("info", f"{doc_id}: {sfg.edge_count} edges from {sfg.classified_pairs} classified pairs")
        return sfg

    mem["sfg"] = _map_docs(ctx, list(profiles), one, _doc_workers(ctx))
    total_edges = sum(g.edge_count for g in mem["sfg"].values())
    ctx.metric("edges", total_edges)
    ctx.metric("llm_cost_usd", round(budget.spent, 6))


def _cap_single_chains(chains: list, n_single: int, cap: int) -> tuple[list, int]:
    """Keep at most ``cap`` single-fact chains, evenly spread over the paper.

    ``_build_chains`` returns the single-fact chains first, in document order,
    then the multi-hop chains. The multi-hop chains are always kept. Even
    spacing (not random) keeps page coverage and is deterministic. The QA
    gates downstream are unchanged: this only limits how many candidates are
    sent to them.
    """
    if cap <= 0 or n_single <= cap:
        return chains, n_single
    singles, rest = chains[:n_single], chains[n_single:]
    step = n_single / cap
    picked = [singles[int(i * step)] for i in range(cap)]
    return picked + rest, cap


def sample_stage(ctx: StageContext) -> None:
    _bootstrap()
    if _skip_import(ctx, "the chains"):
        return
    import random

    from rag_gt.allpdf.pipeline import _build_chains

    state = _load_state(ctx)
    kept = _require(state, "kept_facts", "clean")
    mem = _MEM.get(ctx.run_id, {})
    if "sfg" not in mem:
        raise RuntimeError("fact graph not in memory — retry from the 'graph' stage")
    rng = random.Random(int(ctx.config.get("seed", 42)))
    target = int(ctx.config.get("target_chains", 20))
    mh_chains = int(ctx.config.get("multihop_chains", 0))

    chains_by_doc: dict[str, list] = {}
    n_single_total = n_multi_total = 0
    # Candidate single-fact questions per paper (0 = one per kept fact). QA
    # generation otherwise scales with paper length, not with the pairs wanted.
    max_single = max(0, int(ctx.config.get("max_single_chains", 0) or 0))
    n_single_available = 0
    docs = list(kept)
    for i, doc_id in enumerate(docs, 1):
        ctx.check_cancel()
        sfg = mem["sfg"][doc_id]
        with ctx.span("processing", f"sample_{doc_id}") as sp:
            chains, n_single, n_two = _build_chains(sfg, kept[doc_id], target, rng)
            n_single_available += n_single
            chains, n_single = _cap_single_chains(chains, n_single, max_single)
            if mh_chains > 0:
                local = {tuple(c.fact_ids) for c in chains}
                mh = sfg.walk_typed_paths(
                    {2: mh_chains}, rng, cross_page_bias=2.0,
                    require_cross_page=True, min_page_gap=1,
                )
                chains += [c for c in mh if tuple(c.fact_ids) not in local]
            chains_by_doc[doc_id] = chains
            n_single_total += n_single
            n_multi_total += len(chains) - n_single
            sp.output = {"chains": len(chains), "single": n_single}
        ctx.log("info", f"{doc_id}: {len(chains)} chains ({n_single} single-fact)")
        ctx.progress(i, len(docs), doc_id)
    state["chains"] = chains_by_doc
    _save_state(ctx, state)
    ctx.metric("chains_single", n_single_total)
    ctx.metric("chains_single_available", n_single_available)
    ctx.metric("chains_multihop", n_multi_total)


def qagen_stage(ctx: StageContext) -> None:
    _bootstrap()
    if _skip_import(ctx, "the QA pairs"):
        return
    from rag_gt.allpdf.pipeline import _run_qgen

    state = _load_state(ctx)
    kept = _require(state, "kept_facts", "clean")
    chains_by_doc = _require(state, "chains", "sample")
    mem = _MEM.get(ctx.run_id, {})
    budget = _run_budget(ctx, state)
    llm = _traced_llm(ctx, "gt", budget)
    answer_llm = _traced_llm(ctx, "answer", budget)
    # Live multi-hop pairs get the leave-one-out necessity check that every
    # imported pair passed (review F2). Local NLI, no API cost.
    score_necessity = bool(ctx.config.get("score_necessity", True))

    def one(doc_id):
        facts_by_id = {f.fact_id: f for f in kept[doc_id]}
        obs: dict = {}
        with ctx.span("processing", f"qagen_{doc_id}", input={"chains": len(chains_by_doc[doc_id])}) as sp:
            pairs = _run_qgen(
                chains_by_doc[doc_id], facts_by_id, llm, answer_llm,
                score_necessity=score_necessity, obs_out=obs,
            )
            sp.output = {"pairs": len(pairs)}
        ctx.log("info", f"{doc_id}: {len(pairs)} QA pairs generated")
        return pairs, obs

    results = _map_docs(ctx, list(chains_by_doc), one, _doc_workers(ctx))
    pairs_by_doc = {d: r[0] for d, r in results.items()}
    obs_by_doc = {d: r[1] for d, r in results.items()}
    total = sum(len(p) for p in pairs_by_doc.values())
    state["pairs"] = pairs_by_doc
    state["qgen_obs"] = obs_by_doc
    state["generator"] = {"gt_model": llm.model, "answer_model": answer_llm.model,
                          "score_necessity": score_necessity}
    _save_state(ctx, state)
    ctx.metric("pairs_generated", total)
    ctx.metric("llm_cost_usd", round(budget.spent, 6))


def verify_stage(ctx: StageContext) -> None:
    _bootstrap()
    if _skip_import(ctx, "verification results"):
        return
    state = _load_state(ctx)
    obs_by_doc = state.get("qgen_obs", {})
    for doc_id, obs in obs_by_doc.items():
        for k, v in sorted(obs.items()):
            if isinstance(v, (int, float)):
                ctx.log("info", f"{doc_id}: {k}={v}")
    # verification is inline in _run_qgen (reframe/tautology/grounding gates);
    # surface the totals as metrics
    total_pairs = sum(len(p) for p in state.get("pairs", {}).values())
    ctx.metric("pairs_verified", total_pairs)


def gt_dataset_stage(ctx: StageContext) -> None:
    _bootstrap()
    state = _load_state(ctx)
    art = ctx.run_dir / "artifacts" / "gt.jsonl"

    if _is_import(ctx):
        src = Path(str(ctx.config.get("gt_import_path", DEFAULT_GT_IMPORT)))
        if not src.exists():
            raise RuntimeError(f"gt_import_path not found: {src}")
        uploaded = [doc_id for doc_id, _ in _docs(ctx)]
        with ctx.span("processing", "import_gt", input={"path": str(src)}) as sp:
            data = json.loads(src.read_text(encoding="utf-8"))
            all_pairs = data["pairs"] if isinstance(data, dict) and "pairs" in data else data
            # Keep only pairs whose source doc is EXACTLY an uploaded PDF
            # (optionally via an explicit config doc_map). The old two-way
            # prefix test matched empty doc names to everything and attached
            # labels to the wrong edition (review F5).
            from app.doc_identity import match_gt_doc
            from app.gt_provenance import file_sha256, stamp_imported

            src_sha = file_sha256(src)

            doc_map = ctx.config.get("doc_map") or {}
            pairs, unmatched = [], {}
            for p in all_pairs:
                pdoc = str(p.get("doc", ""))
                target = match_gt_doc(pdoc, uploaded, doc_map)
                if target is None:
                    unmatched[pdoc or "<empty>"] = unmatched.get(pdoc or "<empty>", 0) + 1
                    continue
                pairs.append(stamp_imported({**p, "doc_id": target}, src.name, src_sha))
            sp.output = {
                "pairs_total": len(all_pairs),
                "pairs_matching_corpus": len(pairs),
                "unmatched_by_doc": unmatched,
            }
        ctx.log(
            "info",
            f"imported {len(pairs)}/{len(all_pairs)} verified GT pairs from "
            f"{src.name} matching uploaded docs {uploaded}",
        )
        if not pairs:
            gt_docs = sorted({str(p.get("doc", "")) for p in all_pairs})
            raise RuntimeError(
                f"no imported GT pairs match the uploaded PDFs {uploaded}. "
                f"GT covers: {gt_docs}"
            )
    else:
        from app.gt_provenance import live_pair_to_gt
        from rag_gt.validation.nli_check import GT_CONSISTENCY_THRESHOLD

        pairs_by_doc = _require(state, "pairs", "qagen")
        generator = state.get("generator") or {}
        pairs = [
            live_pair_to_gt(p, doc_id, i, generator, GT_CONSISTENCY_THRESHOLD)
            for doc_id, doc_pairs in pairs_by_doc.items()
            for i, p in enumerate(doc_pairs, 1)
        ]

    # Frozen tune/holdout split (review F3): the sweep tunes on "tune", the
    # final eval reports "holdout" only.
    from app.evaluation.split import DEFAULT_HOLDOUT_FRAC, DEFAULT_SALT, assign_splits

    pairs, split_info = assign_splits(
        pairs,
        holdout_frac=float(ctx.config.get("holdout_frac", DEFAULT_HOLDOUT_FRAC)),
        salt=str(ctx.config.get("split_salt", DEFAULT_SALT)),
    )
    if split_info["mode"] != "holdout":
        ctx.log("warning", f"no holdout split ({split_info['reason']}): the final "
                "score is measured on the tuning questions and is optimistic")
    state["split"] = split_info
    from app.gt_provenance import route_summary

    state["gt_routes"] = route_summary(pairs)
    for route, n in state["gt_routes"]["by_route"].items():
        ctx.metric(f"pairs_route_{route}", n)
    ctx.metric("pairs_tune", split_info["n_tune"])
    ctx.metric("pairs_holdout", split_info["n_holdout"])

    with open(art, "w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p, ensure_ascii=False, default=str) + "\n")
    ctx.artifact("gt.jsonl", art, kind="jsonl")
    state["gt_pairs"] = pairs
    _save_state(ctx, state)
    ctx.metric("pairs_kept", len(pairs))


def _todo_stage(ctx: StageContext) -> None:
    """Placeholder for stages not yet implemented."""
    ctx.log("info", f"{ctx.stage}: arrives with a later plan")


# -- Track 2: RAG build ------------------------------------------------------


def _corpus_chunks(state: dict) -> list[dict]:
    chunk_results = _require(state, "chunk_results", "chunk")
    chunks: list[dict] = []
    for cr in chunk_results.values():
        chunks.extend(cr.chunks)
    bad = [c for c in chunks if not c.get("chunk_id") or not c.get("text")]
    if bad:
        raise RuntimeError(f"{len(bad)} chunks missing chunk_id/text — cannot index")
    return chunks


def bm25_index_stage(ctx: StageContext) -> None:
    _bootstrap()
    from rag_gt.rag.retriever import BM25Retriever

    state = _load_state(ctx)
    chunks = _corpus_chunks(state)
    with ctx.span("processing", "build_bm25", input={"chunks": len(chunks)}) as sp:
        retriever = BM25Retriever(chunks)
        sp.output = {"chunks": retriever.n_chunks}
    _MEM.setdefault(ctx.run_id, {})["bm25"] = retriever
    ctx.log("info", f"BM25 index over {len(chunks)} chunks")
    ctx.metric("indexed_chunks", len(chunks))


def vector_index_stage(ctx: StageContext) -> None:
    _bootstrap()
    from rag_gt.rag.retriever import DenseRetriever

    state = _load_state(ctx)
    chunks = _corpus_chunks(state)
    model = str(ctx.config.get("embed_model", "all-MiniLM-L6-v2"))
    with ctx.span("embedding", "embed_chunks", input={"chunks": len(chunks)}) as sp:
        retriever = DenseRetriever(chunks, model=model)
        sp.output = {"vectors": len(chunks), "dim": int(retriever._embeddings.shape[1])}
        sp.extra = {"model": model, "device": "cpu"}
    _MEM.setdefault(ctx.run_id, {})["dense"] = retriever
    ctx.log("info", f"dense index over {len(chunks)} chunks ({model})")
    ctx.metric("indexed_chunks", len(chunks))


def fusion_stage(ctx: StageContext) -> None:
    _bootstrap()
    from rag_gt.rag.retriever import HybridRetriever

    state = _load_state(ctx)
    chunks = _corpus_chunks(state)
    mem = _rehydrate_retrievers(ctx, {"bm25", "dense"})
    with ctx.span("processing", "build_fusion") as sp:
        hybrid = HybridRetriever(chunks, dense_retriever=mem["dense"])
        sp.output = {"rrf_k": hybrid.rrf_k}
    mem["hybrid"] = hybrid
    ctx.log("info", f"hybrid RRF fusion ready (rrf_k={hybrid.rrf_k})")


def rerank_warmup_stage(ctx: StageContext) -> None:
    _bootstrap()
    from app.ragengine.rerank import Reranker

    model = str(ctx.config.get("rerank_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
    with ctx.span("embedding", "load_reranker", input={"model": model}) as sp:
        reranker = Reranker(model)
        # warm-up inference so first sweep query isn't cold
        reranker._model.predict([("warm", "up")])
        sp.output = {"ready": True}
        sp.extra = {"model": model, "device": "cpu"}
    _MEM.setdefault(ctx.run_id, {})["reranker"] = reranker
    ctx.log("info", f"cross-encoder reranker ready ({model})")


# -- Track 3: evaluation & self-improvement ---------------------------------


def _retrieve(mem: dict, mode: str, query: str, top_k: int) -> list[tuple[str, float]]:
    """Retrieve (chunk_id, score) with the given mode from the run carry."""
    if mode == "bm25":
        return mem["bm25"].retrieve(query, top_k=top_k)
    if mode == "vector":
        return mem["dense"].retrieve(query, top_k=top_k)
    if mode == "hybrid":
        return mem["hybrid"].retrieve(query, top_k=top_k)
    if mode == "hybrid+rerank":
        candidates = mem["hybrid"].retrieve(query, top_k=max(top_k * 3, 30))
        return mem["reranker"].rerank(
            query, candidates, mem["bm25"].get_chunk_text, top_k=top_k
        )
    raise ValueError(f"unknown retrieval mode {mode!r}")


def _rehydrate_retrievers(ctx: StageContext, need: set[str]) -> dict:
    """Rebuild missing in-memory retrievers from the persisted chunks (review F9).

    A retry runs in a fresh worker, so objects built by earlier stages are
    gone. The indexes are deterministic functions of the saved chunks, so they
    are rebuilt instead of forcing the user to re-run from bm25_index.
    """
    mem = _MEM.setdefault(ctx.run_id, {})
    missing = need - mem.keys()
    if not missing:
        return mem
    ctx.log("warning", f"rebuilding retrievers after restart: {sorted(missing)}")
    if "bm25" in missing:
        bm25_index_stage(ctx)
    if "dense" in missing or "hybrid" in missing:
        if "dense" not in mem:
            vector_index_stage(ctx)
        if "hybrid" not in mem:
            fusion_stage(ctx)
    if "reranker" in missing:
        rerank_warmup_stage(ctx)
    ctx.count("retrievers_rehydrated", len(missing))
    return mem


def _eval_mem(ctx: StageContext) -> dict:
    return _rehydrate_retrievers(ctx, {"bm25", "dense", "hybrid", "reranker"})


def _eval_cell(
    ctx: StageContext,
    mem: dict,
    pairs: list[dict],
    mode: str,
    top_k: int,
    span_cap: int,
) -> tuple[dict, list[dict]]:
    """Score all pairs for one (mode, top_k) cell. Returns (aggregate, rows)."""
    from app.evaluation.matching import aggregate, score_pair, unit_hit

    rows = []
    for i, pair in enumerate(pairs):
        ctx.check_cancel()
        query = str(pair.get("question", ""))
        ranked = _retrieve(mem, mode, query, top_k)
        texts = [mem["bm25"].get_chunk_text(cid) for cid, _ in ranked]
        row = score_pair(pair, texts)
        row["retrieved"] = [cid for cid, _ in ranked]
        rows.append(row)
        if i < span_cap:
            units = [c["text"] for c in (pair.get("answer_clauses") or []) if c.get("text")] or [pair.get("answer", "")]
            with ctx.span(
                "retrieval", f"{mode}@{top_k}",
                input={"query": query, "mode": mode, "top_k": top_k},
            ) as sp:
                sp.output = {
                    "recall": row["recall"],
                    "hit": row["hit"],
                    "candidates": [
                        {
                            "chunk_id": cid,
                            "score": round(score, 5),
                            "relevant": any(unit_hit(u, [mem["bm25"].get_chunk_text(cid)]) for u in units),
                            "text": mem["bm25"].get_chunk_text(cid)[:300],
                        }
                        for cid, score in ranked
                    ],
                    "gold_units": [u[:300] for u in units],
                }
                sp.extra = {"qa_id": pair.get("qa_id"), "hop_type": pair.get("hop_type")}
    return aggregate(rows), rows


def sweep_stage(ctx: StageContext) -> None:
    _bootstrap()
    import random

    from app.evaluation.split import tune_pairs

    state = _load_state(ctx)
    pairs = tune_pairs(_require(state, "gt_pairs", "gt_dataset"))  # never the holdout
    mem = _eval_mem(ctx)

    modes = list(ctx.config.get("sweep_modes", ["bm25", "vector", "hybrid", "hybrid+rerank"]))
    top_ks = [int(k) for k in ctx.config.get("sweep_top_ks", [3, 5, 10])]
    sample_n = int(ctx.config.get("sweep_sample", 100))
    rng = random.Random(int(ctx.config.get("seed", 42)))
    sample = pairs if (sample_n <= 0 or sample_n >= len(pairs)) else rng.sample(pairs, sample_n)

    # one batched query embedding for all dense/hybrid cells
    mem["dense"].prime_queries([str(p.get("question", "")) for p in sample])

    cells = [(m, k) for m in modes for k in top_ks]
    leaderboard = []
    for i, (mode, top_k) in enumerate(cells, 1):
        agg, _ = _eval_cell(ctx, mem, sample, mode, top_k, span_cap=3)
        leaderboard.append(
            {
                "config": f"{mode}@{top_k}",
                "chunking": "profiler",
                "retrieval": mode,
                "top_k": top_k,
                "recall": round(agg["recall"], 4),
                "precision": round(agg["precision"], 4),
                "precision_rw": round(agg["precision_rw"], 4),
                "f1": round(agg["f1"], 4),
                "f1_rw": round(agg["f1_rw"], 4),
                "hit_rate": round(agg["hit_rate"], 4),
                "n": agg["n"],
            }
        )
        ctx.log(
            "info",
            f"{mode}@{top_k}: recall={agg['recall']:.3f} prec_rw={agg['precision_rw']:.3f} "
            f"f1_rw={agg['f1_rw']:.3f} (raw precision={agg['precision']:.3f}, n={agg['n']})",
        )
        ctx.progress(i, len(cells), f"{mode}@{top_k}")

    from app.evaluation.matching import pick_winner

    best = pick_winner(leaderboard)
    for r in leaderboard:
        r["winner"] = r is best
    art = ctx.run_dir / "artifacts" / "leaderboard.json"
    art.write_text(json.dumps({"rows": leaderboard}, indent=1), encoding="utf-8")
    ctx.artifact("leaderboard.json", art, kind="json")
    state["leaderboard"] = leaderboard
    _save_state(ctx, state)
    ctx.metric("configs_evaluated", len(cells))
    ctx.metric("sweep_pairs", len(sample))


def leaderboard_stage(ctx: StageContext) -> None:
    _bootstrap()
    state = _load_state(ctx)
    rows = _require(state, "leaderboard", "sweep")
    for r in sorted(rows, key=lambda r: -r["f1_rw"])[:5]:
        ctx.log("info", f"{'* ' if r.get('winner') else '  '}{r['config']}: f1_rw={r['f1_rw']:.3f} (raw f1={r['f1']:.3f})")
    ctx.metric("best_f1", max(r["f1"] for r in rows))
    ctx.metric("best_f1_rw", max(r["f1_rw"] for r in rows))


def select_config_stage(ctx: StageContext) -> None:
    _bootstrap()
    state = _load_state(ctx)
    rows = _require(state, "leaderboard", "sweep")
    winner = next(r for r in rows if r.get("winner"))
    state["winner"] = winner
    _save_state(ctx, state)
    ctx.log(
        "info",
        f"selected {winner['config']} — f1_rw={winner['f1_rw']:.3f} "
        f"(recall={winner['recall']:.3f}, precision_rw={winner['precision_rw']:.3f}, raw f1={winner['f1']:.3f})",
    )
    ctx.metric("winner_top_k", winner["top_k"])


def final_eval_stage(ctx: StageContext) -> None:
    _bootstrap()
    from app.evaluation.split import holdout_pairs

    state = _load_state(ctx)
    pairs = holdout_pairs(_require(state, "gt_pairs", "gt_dataset"))
    split_info = state.get("split") or {"mode": "no_holdout", "reason": "legacy run"}
    winner = _require(state, "winner", "select_config")
    mem = _eval_mem(ctx)
    span_cap = int(ctx.config.get("eval_span_cap", 300))

    mem["dense"].prime_queries([str(p.get("question", "")) for p in pairs])
    agg, rows = _eval_cell(ctx, mem, pairs, winner["retrieval"], winner["top_k"], span_cap)

    # Evidence-based score beside the lexical one (review F1): numbers must
    # match and the small local NLI model must entail each gold unit.
    if ctx.config.get("eval_evidence", True):
        from app.evaluation.matching import (
            EVIDENCE_NLI_THRESHOLD, aggregate_evidence, score_pair_evidence,
        )
        from rag_gt.validation.nli_check import nli_batch

        thr = float(ctx.config.get("evidence_nli_threshold", EVIDENCE_NLI_THRESHOLD))
        by_qa = {p.get("qa_id"): p for p in pairs}
        with ctx.span("processing", "evidence_scoring", input={"threshold": thr}) as sp:
            for i, row in enumerate(rows):
                ctx.check_cancel()
                texts = [mem["bm25"].get_chunk_text(cid) for cid in row["retrieved"]]
                row.update(score_pair_evidence(by_qa[row["qa_id"]], texts, nli_batch, thr))
                ctx.progress(i + 1, len(rows), "evidence scoring")
            agg["evidence"] = {**aggregate_evidence(rows), "nli_threshold": thr}
            sp.output = agg["evidence"]

    results = {
        "winner": winner,
        "evaluated_on": "holdout" if split_info["mode"] == "holdout" else "all (no holdout)",
        "split": split_info,
        # winner's score on the questions it was selected on, for the gap
        "tune_f1_rw": winner.get("f1_rw"),
        "aggregate": agg,
        "rows": [
            {
                "qa_id": r["qa_id"], "hop_type": r["hop_type"],
                "recall": round(r["recall"], 4), "precision": round(r["precision"], 4),
                "precision_rw": round(r["precision_rw"], 4),
                "hit": r["hit"], "retrieved": r["retrieved"],
                **({"evidence_recall": round(r["evidence_recall"], 4),
                    "evidence_hit": r["evidence_hit"],
                    "evidence_unit_scores": r["evidence_unit_scores"]}
                   if "evidence_recall" in r else {}),
            }
            for r in rows
        ],
    }
    art = ctx.run_dir / "artifacts" / "eval_results.json"
    art.write_text(json.dumps(results, indent=1), encoding="utf-8")
    ctx.artifact("eval_results.json", art, kind="json")
    state["eval_results"] = results
    _save_state(ctx, state)
    ctx.metric("final_recall", round(agg["recall"], 4))
    ctx.metric("final_precision", round(agg["precision"], 4))
    ctx.metric("final_precision_rw", round(agg["precision_rw"], 4))
    ctx.metric("final_f1", round(agg["f1"], 4))
    ctx.metric("final_f1_rw", round(agg["f1_rw"], 4))
    if "evidence" in agg:
        ctx.metric("final_evidence_recall", round(agg["evidence"]["evidence_recall"], 4))
        ctx.metric("final_evidence_hit_rate", round(agg["evidence"]["evidence_hit_rate"], 4))
    ctx.log(
        "info",
        f"final eval at {winner['config']}: recall={agg['recall']:.3f} "
        f"precision={agg['precision']:.3f} f1={agg['f1']:.3f} over {agg['n']} "
        f"{results['evaluated_on']} pairs (tune f1_rw={winner.get('f1_rw')})",
    )


def report_stage(ctx: StageContext) -> None:
    _bootstrap()
    from app.evaluation.report import build_report

    state = _load_state(ctx)
    eval_results = _require(state, "eval_results", "final_eval")
    leaderboard = _require(state, "leaderboard", "sweep")
    gt_pairs = _require(state, "gt_pairs", "gt_dataset")
    chunks = _corpus_chunks(state)
    chunk_texts = {c["chunk_id"]: c.get("text", "") for c in chunks}
    docs = [doc_id for doc_id, _ in _docs(ctx)]

    with ctx.span("processing", "build_report") as sp:
        html_doc = build_report(
            run_id=ctx.run_id,
            docs=docs,
            n_pairs=len(gt_pairs),
            leaderboard=leaderboard,
            eval_results=eval_results,
            gt_pairs=gt_pairs,
            chunk_texts=chunk_texts,
        )
        art = ctx.run_dir / "artifacts" / "report.html"
        art.write_text(html_doc, encoding="utf-8")
        sp.output = {"bytes": len(html_doc)}
    ctx.artifact("report.html", art, kind="html")
    ctx.log("info", f"report.html written ({len(html_doc)} bytes)")


# -- DAG builders ---------------------------------------------------------

_P3_IMPLEMENTED = {
    "profile": profile_stage,
    "ingest": ingest_stage,
    "chunk": chunk_stage,
    "extract": extract_stage,
    "clean": clean_stage,
}

_IMPLEMENTED = {
    **_P3_IMPLEMENTED,
    "graph": graph_stage,
    "sample": sample_stage,
    "qagen": qagen_stage,
    "verify": verify_stage,
    "gt_dataset": gt_dataset_stage,
    "bm25_index": bm25_index_stage,
    "vector_index": vector_index_stage,
    "fusion": fusion_stage,
    "rerank_warmup": rerank_warmup_stage,
    "sweep": sweep_stage,
    "leaderboard": leaderboard_stage,
    "select_config": select_config_stage,
    "final_eval": final_eval_stage,
    "report": report_stage,
}


def build_graft_p3_dag() -> PipelineDAG:
    """Front-end only (profile -> ingest -> chunk -> extract -> clean):
    integration-test pipeline, zero LLM."""
    stages = [
        StageDef(s.name, s.label, s.deps, s.track, _P3_IMPLEMENTED[s.name])
        for s in GRAFT_TOPOLOGY
        if s.name in _P3_IMPLEMENTED
    ]
    return PipelineDAG(stages)


def build_graft_dag() -> PipelineDAG:
    """Full pipeline. GT track is real; rag/eval stages are Plan-4 no-ops."""
    stages = [
        StageDef(s.name, s.label, s.deps, s.track, _IMPLEMENTED.get(s.name, _todo_stage))
        for s in GRAFT_TOPOLOGY
    ]
    return PipelineDAG(stages)


def register(pipelines: dict) -> None:
    pipelines["graft_p3"] = build_graft_p3_dag
    pipelines["graft"] = build_graft_dag
