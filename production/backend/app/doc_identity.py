"""Document identity: safe uploads and exact GT-to-document matching (review F5).

Two bugs this replaces:

1. Uploads were written by basename, so two files with the same name (e.g. two
   editions both called ``standard.pdf``) silently overwrote each other.
2. Imported GT pairs were matched to uploads by a two-way *prefix* test. An
   empty ``doc`` matched every upload, and ``din_iso_6507`` matched both
   ``din_iso_6507_1`` and ``din_iso_6507_2`` (wrong edition, same score).

Here every upload is identified by its SHA-256. Identical content uploaded
twice is stored once; different content with the same name gets a
``__<sha8>`` suffix. A ``manifest.json`` in the uploads directory records
``doc_id -> {sha256, original_name, file, bytes}``. Matching GT to documents is
exact (after an optional explicit ``doc_map`` and the legacy ``_full`` suffix),
never prefix-based.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional

MANIFEST = "manifest.json"
PDF_MAGIC = b"%PDF-"
DEFAULT_MAX_UPLOAD_MB = 200
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


class UploadRejected(ValueError):
    """An uploaded file failed validation (not a PDF, empty, too large)."""


def max_upload_bytes() -> int:
    try:
        mb = float(os.getenv("GRAFT_MAX_UPLOAD_MB", DEFAULT_MAX_UPLOAD_MB))
    except ValueError:
        mb = DEFAULT_MAX_UPLOAD_MB
    return int(mb * 1024 * 1024)


def safe_stem(filename: str) -> str:
    """Filesystem-safe document id from an uploaded filename (no path parts)."""
    stem = Path(Path(filename or "").name).stem
    stem = _SAFE.sub("_", stem).strip("._-")
    return stem or "document"


def validate_upload(filename: str, data: bytes) -> None:
    if not data:
        raise UploadRejected(f"{filename!r}: empty file")
    if len(data) > max_upload_bytes():
        raise UploadRejected(
            f"{filename!r}: {len(data)} bytes exceeds GRAFT_MAX_UPLOAD_MB={max_upload_bytes() // (1024 * 1024)}"
        )
    # Some PDFs have a few junk bytes before the header; the spec allows 1 KiB.
    if PDF_MAGIC not in data[:1024]:
        raise UploadRejected(f"{filename!r}: not a PDF (no %PDF- header)")


def load_manifest(updir: Path) -> dict:
    p = Path(updir) / MANIFEST
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _write_manifest(updir: Path, manifest: dict) -> None:
    p = Path(updir) / MANIFEST
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)


@dataclass(frozen=True)
class SavedUpload:
    doc_id: str
    path: Path
    sha256: str
    duplicate_of: Optional[str] = None  # set when identical content was already stored


def save_upload(updir: Path, filename: str, data: bytes) -> SavedUpload:
    """Validate and store one upload under a content-safe, collision-free name."""
    validate_upload(filename, data)
    updir = Path(updir)
    updir.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(data).hexdigest()
    manifest = load_manifest(updir)

    for doc_id, rec in manifest.items():
        if rec["sha256"] == sha:
            rec.setdefault("aliases", [])
            if filename not in rec["aliases"] and filename != rec["original_name"]:
                rec["aliases"].append(filename)
                _write_manifest(updir, manifest)
            return SavedUpload(doc_id, updir / rec["file"], sha, duplicate_of=doc_id)

    doc_id = safe_stem(filename)
    if doc_id in manifest or (updir / f"{doc_id}.pdf").exists():
        doc_id = f"{doc_id}__{sha[:8]}"
    target = updir / f"{doc_id}.pdf"
    tmp = target.with_name(target.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, target)
    manifest[doc_id] = {
        "sha256": sha,
        "original_name": filename,
        "file": target.name,
        "bytes": len(data),
    }
    _write_manifest(updir, manifest)
    return SavedUpload(doc_id, target, sha)


class AmbiguousMapping(ValueError):
    """A ``doc_map`` entry points at a document that was not uploaded."""


_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _normalize(name: str) -> str:
    """Case- and punctuation-insensitive key: 'ECMA404-JSON' == 'ecma404_json'."""
    return _NON_ALNUM.sub("_", name.strip().lower()).strip("_")


def match_gt_doc(
    pair_doc: str,
    uploaded: Iterable[str],
    doc_map: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Return the uploaded doc_id an imported GT pair belongs to, or None.

    Order: explicit ``doc_map`` → exact id → exact id without the legacy
    ``_full`` suffix → case/punctuation-insensitive exact id. Never a prefix
    match, and an empty ``pair_doc`` never matches.
    """
    uploaded = list(uploaded)
    doc = (pair_doc or "").strip()
    if not doc:
        return None
    if doc_map and doc in doc_map:
        target = doc_map[doc]
        if target not in uploaded:
            raise AmbiguousMapping(f"doc_map maps {doc!r} to {target!r}, which was not uploaded")
        return target
    candidates = [doc]
    if doc.endswith("_full"):
        candidates.append(doc[: -len("_full")])
    for c in candidates:
        if c in uploaded:
            return c
    by_norm: dict[str, list[str]] = {}
    for u in uploaded:
        by_norm.setdefault(_normalize(u), []).append(u)
    for c in candidates:
        hits = by_norm.get(_normalize(c), [])
        if len(hits) == 1:  # two uploads that normalize alike are ambiguous: no match
            return hits[0]
    return None
