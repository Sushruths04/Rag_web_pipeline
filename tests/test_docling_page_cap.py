"""Review N1: one Docling page-cap default for web and engine, and skipped
table extraction must be visible, not silent."""
import inspect

import pytest

import rag_gt.allpdf.ingest as ing
from rag_gt.allpdf.preflight import BACKEND_DOCLING_TABLE, DocProfile


def _profile(pages: int) -> DocProfile:
    return DocProfile(
        doc_id="din_iso_13919_1", path="/nonexistent.pdf", source_sha256="0" * 64,
        page_count=pages, sampled_pages=pages, digital_text_ratio=1.0, scanned=False,
        mixed=False, avg_chars_per_page=1500.0, figure_density=0.2, table_density=0.6,
        multi_column=False, reading_order_risk="low", recommended_backend=BACKEND_DOCLING_TABLE,
    )


@pytest.fixture()
def calls(monkeypatch):
    seen = {"docling": 0, "legacy": 0}

    def fake_docling(path, doc_id, **kw):
        seen["docling"] += 1
        from rag_gt.core.types import SourceUnit
        return "t", [SourceUnit(**_unit_kwargs(doc_id))]

    def fake_legacy(path, doc_id, sha, page_range):
        seen["legacy"] += 1
        from rag_gt.core.types import SourceUnit
        return "t", [SourceUnit(**_unit_kwargs(doc_id))]

    import rag_gt.ingestion.docling_pdf as dp
    monkeypatch.setattr(dp, "extract_pdf_docling_with_layout", fake_docling)
    monkeypatch.setattr(ing, "_legacy", fake_legacy)
    return seen


def _unit_kwargs(doc_id):
    from rag_gt.core.types import SourceUnit
    params = inspect.signature(SourceUnit).parameters
    kw = {}
    for name, p in params.items():
        if p.default is not inspect.Parameter.empty:
            continue
        kw[name] = {"doc_id": doc_id, "text": "x", "page_no": 1}.get(name, 0 if "char" in name or "id" in name else "x")
    return kw


def test_default_cap_is_60_and_shared():
    assert ing.DEFAULT_DOCLING_PAGE_CAP == 60


def test_24_page_table_pdf_uses_docling_by_default(calls):
    res = ing.ingest_document(_profile(24))
    assert calls == {"docling": 1, "legacy": 0}
    assert ing.TABLES_SKIPPED_NOTE not in res.notes


def test_over_cap_falls_back_and_says_so(calls):
    res = ing.ingest_document(_profile(24), docling_page_cap=8)
    assert calls == {"docling": 0, "legacy": 1}
    assert ing.TABLES_SKIPPED_NOTE in res.notes


def test_web_stage_uses_engine_default():
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1]
           / "production/backend/app/stages/graft.py").read_text()
    assert 'ctx.config.get("docling_page_cap", 8)' not in src
    assert "DEFAULT_DOCLING_PAGE_CAP" in src


def test_docling_failure_is_marked_not_silent(calls, monkeypatch):
    """Night run: missing Docling model files (offline) silently dropped every
    table of 8/50 papers. The fallback must carry a machine-readable note."""
    import rag_gt.ingestion.docling_pdf as dp

    def broken(*a, **k):
        raise RuntimeError("LocalEntryNotFoundError: model not cached")

    monkeypatch.setattr(dp, "extract_pdf_docling_with_layout", broken)
    res = ing.ingest_document(_profile(12))
    assert res.backend_used == ing.BACKEND_LEGACY
    assert ing.DOCLING_FAILED_NOTE in res.notes
    assert calls["legacy"] == 1


def test_docling_success_has_no_failure_note(calls):
    res = ing.ingest_document(_profile(12))
    assert ing.DOCLING_FAILED_NOTE not in res.notes
