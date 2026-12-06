"""Regression tests for review finding F5: upload identity and exact GT matching."""
import json

import pytest
from fastapi.testclient import TestClient

from app.doc_identity import (
    AmbiguousMapping,
    UploadRejected,
    load_manifest,
    match_gt_doc,
    save_upload,
    safe_stem,
)
from app.main import create_app

PDF_A = b"%PDF-1.4 edition A"
PDF_B = b"%PDF-1.4 edition B"


# -- uploads ---------------------------------------------------------------

def test_same_name_different_content_keeps_both(tmp_path):
    a = save_upload(tmp_path, "standard.pdf", PDF_A)
    b = save_upload(tmp_path, "standard.pdf", PDF_B)
    assert a.doc_id == "standard"
    assert b.doc_id.startswith("standard__") and b.doc_id != a.doc_id
    assert a.path.read_bytes() == PDF_A  # first file NOT overwritten
    assert b.path.read_bytes() == PDF_B
    m = load_manifest(tmp_path)
    assert {m[a.doc_id]["sha256"], m[b.doc_id]["sha256"]} == {a.sha256, b.sha256}


def test_identical_content_stored_once_with_alias(tmp_path):
    a = save_upload(tmp_path, "standard.pdf", PDF_A)
    b = save_upload(tmp_path, "copy of standard.pdf", PDF_A)
    assert b.duplicate_of == a.doc_id and b.doc_id == a.doc_id
    assert len(list(tmp_path.glob("*.pdf"))) == 1
    assert load_manifest(tmp_path)[a.doc_id]["aliases"] == ["copy of standard.pdf"]


@pytest.mark.parametrize("name,data", [
    ("empty.pdf", b""),
    ("notes.pdf", b"hello, I am a text file"),
    ("image.pdf", b"\x89PNG\r\n\x1a\n...."),
])
def test_rejects_non_pdf_and_empty(tmp_path, name, data):
    with pytest.raises(UploadRejected):
        save_upload(tmp_path, name, data)
    assert not list(tmp_path.glob("*.pdf"))


def test_rejects_oversize(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAFT_MAX_UPLOAD_MB", "0.0001")  # ~100 bytes
    with pytest.raises(UploadRejected):
        save_upload(tmp_path, "big.pdf", b"%PDF-" + b"x" * 500)


def test_path_traversal_is_neutralised(tmp_path):
    s = save_upload(tmp_path, "../../etc/passwd.pdf", PDF_A)
    assert s.path.parent == tmp_path
    assert safe_stem("../../a b/c d?.pdf") == "c_d"


# -- GT matching -----------------------------------------------------------

UPLOADED = ["din_iso_6507_1", "din_iso_6507_2", "ecma404_json"]


def test_empty_doc_never_matches():
    assert match_gt_doc("", UPLOADED) is None
    assert match_gt_doc("   ", UPLOADED) is None


def test_no_prefix_match_across_editions():
    # the old matcher attached 'din_iso_6507' labels to BOTH editions
    assert match_gt_doc("din_iso_6507", UPLOADED) is None
    assert match_gt_doc("din_iso_6507_full", UPLOADED) is None


def test_exact_and_legacy_full_suffix():
    assert match_gt_doc("ecma404_json", UPLOADED) == "ecma404_json"
    assert match_gt_doc("ecma404_json_full", UPLOADED) == "ecma404_json"
    assert match_gt_doc("ECMA404-JSON", UPLOADED) == "ecma404_json"


def test_normalised_collision_is_ambiguous():
    assert match_gt_doc("a-b", ["a_b", "A-B"]) is None


def test_explicit_doc_map():
    assert match_gt_doc("din_iso_6507_vickers_full", UPLOADED,
                        {"din_iso_6507_vickers_full": "din_iso_6507_1"}) == "din_iso_6507_1"
    with pytest.raises(AmbiguousMapping):
        match_gt_doc("x", UPLOADED, {"x": "not_uploaded"})


# -- API -------------------------------------------------------------------

@pytest.fixture()
def client(tmp_path):
    with TestClient(create_app(data_dir=tmp_path, mode="thread")) as c:
        yield c


def _post(client, files):
    data = {"config": json.dumps({"sleep_scale": 0.0}), "pipeline": "dummy"}
    return client.post("/api/runs", data=data, files=files)


def test_api_keeps_same_named_uploads_apart(client, tmp_path):
    r = _post(client, [("files", ("s.pdf", PDF_A, "application/pdf")),
                       ("files", ("s.pdf", PDF_B, "application/pdf"))])
    assert r.status_code == 201
    docs = r.json()["documents"]
    assert len({d["doc_id"] for d in docs}) == 2
    up = tmp_path / "runs" / r.json()["run_id"] / "uploads"
    assert sorted(p.read_bytes() for p in up.glob("*.pdf")) == sorted([PDF_A, PDF_B])


def test_api_rejects_non_pdf_without_creating_run(client):
    before = client.get("/api/runs").json()["runs"]
    r = _post(client, [("files", ("notes.pdf", b"plain text", "application/pdf"))])
    assert r.status_code == 422
    assert client.get("/api/runs").json()["runs"] == before
