#!/usr/bin/env python3
"""Throughput of GRAFT's small helper models (no LLM): embeddings, NLI,
reranker, and optionally Docling, on whatever device is present.

Self-contained (only torch, sentence-transformers, optional docling, pymupdf),
so it runs unchanged on the laptop and inside a plain PyTorch pod on the
cluster (GV100 / V100). Input texts come from a JSON list (--texts) or from
PDFs (--pdf-dir). Output: one JSON with items/s per model and device.

    python scripts/bench_helpers.py --pdf-dir ../data_bench/open_ragbench/pdfs --out bench.json
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import time
from pathlib import Path

MODELS = {
    "embed_minilm": ("bi", "sentence-transformers/all-MiniLM-L6-v2"),
    "embed_bge_base": ("bi", "BAAI/bge-base-en-v1.5"),
    "nli_deberta": ("cross", "cross-encoder/nli-deberta-v3-base"),
    "rerank_minilm": ("cross", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
}


def texts_from_pdfs(pdf_dir: Path, limit: int, size: int = 1200) -> list[str]:
    import fitz

    out = []
    for p in sorted(pdf_dir.glob("*.pdf")):
        try:
            with fitz.open(p) as d:
                t = " ".join(" ".join(pg.get_text() for pg in d).split())
        except Exception:
            continue
        out += [t[i:i + size] for i in range(0, len(t), size) if len(t[i:i + size]) > 200]
        if len(out) >= limit:
            break
    return out[:limit]


def bench_model(kind, name, texts, device, batch):
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    rng = random.Random(0)
    t0 = time.perf_counter()
    if kind == "bi":
        m = SentenceTransformer(name, device=device)
        load = time.perf_counter() - t0
        m.encode(texts[:batch], batch_size=batch)  # warm-up
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        m.encode(texts, batch_size=batch)
        n = len(texts)
    else:
        m = CrossEncoder(name, device=device)
        load = time.perf_counter() - t0
        pairs = [(texts[i], rng.choice(texts)[:300]) for i in range(len(texts))]
        m.predict(pairs[:batch], batch_size=batch)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        m.predict(pairs, batch_size=batch)
        n = len(pairs)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    dt = time.perf_counter() - t1
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else None
    return {"model": name, "device": device, "items": n, "seconds": round(dt, 3),
            "items_per_s": round(n / dt, 1), "load_s": round(load, 1),
            "peak_gpu_mb": round(peak) if peak else None}


def bench_docling(pdf_dir: Path, n_pdfs: int, device: str):
    try:
        from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption
    except Exception as e:  # noqa: BLE001
        return {"skipped": f"docling not importable: {type(e).__name__}: {e}"}
    import fitz

    opts = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    opts.accelerator_options = AcceleratorOptions(
        device=AcceleratorDevice.CUDA if device.startswith("cuda") else AcceleratorDevice.CPU)
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    pdfs = sorted(pdf_dir.glob("*.pdf"))[:n_pdfs]
    pages = sum(len(fitz.open(p)) for p in pdfs)
    conv.convert(pdfs[0])  # warm-up (model load)
    t0 = time.perf_counter()
    ok = 0
    for p in pdfs:
        try:
            conv.convert(p)
            ok += 1
        except Exception:
            pass
    dt = time.perf_counter() - t0
    return {"device": device, "pdfs": len(pdfs), "ok": ok, "pages": pages,
            "seconds": round(dt, 1), "pages_per_s": round(pages / dt, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", type=Path)
    ap.add_argument("--pdf-dir", type=Path)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--devices", nargs="+", default=None)
    ap.add_argument("--docling-pdfs", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch

    texts = json.loads(args.texts.read_text()) if args.texts else texts_from_pdfs(args.pdf_dir, args.n)
    texts = texts[:args.n]
    devices = args.devices or (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    info = {"host": platform.node(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cpu_threads": torch.get_num_threads(), "n_texts": len(texts), "batch": args.batch}
    print(json.dumps(info), flush=True)
    results = []
    for dev in devices:
        sub = texts if dev.startswith("cuda") else texts[: min(len(texts), 400)]  # CPU is slow: smaller sample
        for key, (kind, name) in MODELS.items():
            try:
                r = bench_model(kind, name, sub, dev, args.batch)
            except Exception as e:  # noqa: BLE001
                r = {"model": name, "device": dev, "error": f"{type(e).__name__}: {e}"[:300]}
            r["key"] = key
            results.append(r)
            print(json.dumps(r), flush=True)
    docling = {}
    if args.docling_pdfs and args.pdf_dir:
        for dev in devices:
            docling[dev] = bench_docling(args.pdf_dir, args.docling_pdfs, dev)
            print(json.dumps({"docling": docling[dev]}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"info": info, "models": results, "docling": docling}, indent=1))
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
