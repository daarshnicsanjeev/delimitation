"""Sharded GitHub Actions deterministic PP-OCRv4_mobile runner for Maharashtra Form 20 PDFs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("FLAGS_enable_pir_api", "0")
os.environ.setdefault("FLAGS_enable_pir_in_executor", "0")

import numpy as np
import pypdfium2 as pdfium
import requests
import urllib3
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.parsers.form20_parser import (  # noqa: E402
    NonForm20PDFError,
    OcrWord,
    ScannedPDFError,
    export_form20_outputs,
    parse_ocr_word_pages,
)
from core.validators.test_form20_checksums import validate_form20_checksums  # noqa: E402

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

HF_REPO_ID = "daarshnicsanjeev/mh-delimitation-checkpoints"
FORM20_REPO_PREFIX = "maharashtra/form20"
MAX_RETRIES = 5
MAX_PDF_SECONDS = 300  # 5-minute hard OS-level timeout per PDF
MAX_SHARD_SECONDS = 2.5 * 3600  # Guard inside 180-minute workflow timeout


def _download_pdf(url: str, dest: Path) -> None:
    """Download a PDF with retry/backoff to survive cdn.s3waas.gov.in throttling."""
    last_err = ""
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(url, timeout=45, verify=False, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200 and r.content:
                dest.write_bytes(r.content)
                return
            last_err = f"HTTP {r.status_code}"
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(min(10.0, 2.0 * (attempt + 1)))
    raise RuntimeError(f"Download failed after {MAX_RETRIES} retries: {last_err}")


def _split_box_tokens(text: str, left: int, top: int, width: int, height: int) -> list[OcrWord]:
    """Split multi-token OCR boxes horizontally so adjacent numbers align to distinct columns."""
    tokens = [t for t in text.split() if t]
    if not tokens:
        return []
    if len(tokens) == 1:
        return [OcrWord(text=tokens[0], left=left, top=top, width=max(1, width), height=max(1, height))]
    total_chars = max(1, sum(len(t) for t in tokens))
    words: list[OcrWord] = []
    cursor = float(left)
    for tok in tokens:
        tok_w = max(1.0, width * (len(tok) / total_chars))
        words.append(OcrWord(text=tok, left=int(round(cursor)), top=top, width=int(round(tok_w)), height=max(1, height)))
        cursor += tok_w
    return words


def _paddle_res_to_ocr_words(res: object) -> list[OcrWord]:
    """Convert PaddleOCR v2/v3 output into OcrWord bounding boxes."""
    words: list[OcrWord] = []
    if not res:
        return words

    # PaddleOCR v3 dict-like / OCRResult items: [{"dt_polys": ..., "rec_texts": ...}, ...]
    res_list = list(res) if not isinstance(res, list) else res
    if res_list and hasattr(res_list[0], "get"):
        for item in res_list:
            payload = item.get("res") if isinstance(item.get("res"), dict) else item
            texts = payload.get("rec_texts") or []
            polys = payload.get("rec_polys") or payload.get("dt_polys") or []
            for poly, text in zip(polys, texts):
                xs = [float(p[0]) for p in poly]
                ys = [float(p[1]) for p in poly]
                left, top = int(round(min(xs))), int(round(min(ys)))
                width, height = max(1, int(round(max(xs) - left))), max(1, int(round(max(ys) - top)))
                words.extend(_split_box_tokens(str(text), left, top, width, height))
        return words

    # PaddleOCR v2 nested list: [[[poly, (text, conf)], ...]]
    for page_res in res if isinstance(res, list) else []:
        if not page_res:
            continue
        for entry in page_res:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            poly, rec = entry[0], entry[1]
            text = rec[0] if isinstance(rec, (list, tuple)) and rec else str(rec)
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            left, top = int(round(min(xs))), int(round(min(ys)))
            width, height = max(1, int(round(max(xs) - left))), max(1, int(round(max(ys) - top)))
            words.extend(_split_box_tokens(str(text), left, top, width, height))
    return words


def _init_paddleocr() -> object:
    """Initialize PP-OCRv4_mobile on CPU with PIR/MKLDNN workarounds for Paddle 3.x."""
    from paddleocr import PaddleOCR  # type: ignore[import-not-found]

    last_exc: Exception | None = None
    for kwargs in (
        {
            "ocr_version": "PP-OCRv4",
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "enable_mkldnn": False,
            "lang": "en",
        },
        {"ocr_version": "PP-OCRv4", "use_textline_orientation": False, "enable_mkldnn": False, "lang": "en"},
        {"use_textline_orientation": False, "lang": "en", "enable_mkldnn": False},
        {"lang": "en", "enable_mkldnn": False},
        {"lang": "en"},
    ):
        try:
            return PaddleOCR(**kwargs)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
    raise last_exc or RuntimeError("PaddleOCR initialization failed")


def _ocr_pil_image(paddle_ocr: object, pil_img: object) -> list[OcrWord]:
    """Run PaddleOCR on a PIL image and return OcrWord tokens."""
    img_arr = np.array(pil_img)
    if hasattr(paddle_ocr, "predict"):
        res = paddle_ocr.predict(img_arr)
    else:
        try:
            res = paddle_ocr.ocr(img_arr, cls=False)
        except TypeError:
            res = paddle_ocr.ocr(img_arr)
    return _paddle_res_to_ocr_words(res)


def _has_form20_markers(words: list[OcrWord]) -> bool:
    joined = " ".join(w.text.upper() for w in words)
    return any(tok in joined for tok in ("FORM 20", "FORM-20", "FINAL RESULT", "POLLING", "ELECTORS", "VALID VOTES"))


def _process_single_pdf(stem: str, url: str, out_dir: Path) -> dict[str, object]:
    pdf_path = out_dir / f"{stem}.pdf"
    _download_pdf(url, pdf_path)

    paddle_ocr = _init_paddleocr()
    doc = pdfium.PdfDocument(str(pdf_path))
    if len(doc) == 0:
        raise ScannedPDFError(f"{stem}.pdf has 0 pages")

    pages_words: list[list[OcrWord]] = []
    rotation_deg = 0
    for idx, page in enumerate(doc):
        pil_img = page.render(scale=2.0).to_pil().convert("RGB")
        if idx == 0:
            words = _ocr_pil_image(paddle_ocr, pil_img)
            if pil_img.width < pil_img.height and not _has_form20_markers(words):
                for deg in (90, 270):
                    rot_img = pil_img.rotate(deg, expand=True)
                    rot_words = _ocr_pil_image(paddle_ocr, rot_img)
                    if _has_form20_markers(rot_words):
                        rotation_deg = deg
                        words = rot_words
                        break
            pages_words.append(words)
        else:
            if rotation_deg:
                pil_img = pil_img.rotate(rotation_deg, expand=True)
            pages_words.append(_ocr_pil_image(paddle_ocr, pil_img))

    if not any(pages_words):
        raise ScannedPDFError(f"PaddleOCR extracted 0 words for {stem}.pdf")

    if not _has_form20_markers(pages_words[0]) and (len(pages_words) < 2 or not _has_form20_markers(pages_words[1])):
        raise NonForm20PDFError(f"{stem}.pdf missing Form 20 markers on first 2 pages")

    parsed = parse_ocr_word_pages(pdf_path, pages_words)
    validate_form20_checksums(parsed)
    csv_path, json_path = export_form20_outputs(parsed, out_dir, stem=stem)
    return {"status": "pass", "csv": str(csv_path), "json": str(json_path), "booths": len(parsed.booths)}


def _run_worker(stem: str, url: str, prev_cat: str) -> None:
    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    utc_now = datetime.now(timezone.utc).isoformat()
    prefix = f"{FORM20_REPO_PREFIX}/"
    with tempfile.TemporaryDirectory(prefix=f"f20_p_{stem}_") as tmp:
        out_dir = Path(tmp)
        try:
            res = _process_single_pdf(stem, url, out_dir)
            ops = [
                CommitOperationAdd(path_in_repo=f"{prefix}{stem}_booths.csv", path_or_fileobj=str(res["csv"])),
                CommitOperationAdd(path_in_repo=f"{prefix}{stem}_summary.json", path_or_fileobj=str(res["json"])),
                CommitOperationDelete(path_in_repo=f"{prefix}{stem}_error.json"),
            ]
            api.create_commit(
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                operations=ops,
                commit_message=f"GH PP-OCRv4 PASS {stem}",
            )
            print(f"PASS {stem} ({res['booths']} booths)")
        except NonForm20PDFError as exc:
            err_path = out_dir / f"{stem}_error.json"
            err_path.write_text(
                json.dumps(
                    {
                        "stem": stem,
                        "url": url,
                        "category": "non_form20",
                        "ocr_backend": "PP-OCRv4_mobile",
                        "error": str(exc),
                        "timestamp_utc": utc_now,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            api.create_commit(
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                operations=[CommitOperationAdd(path_in_repo=f"{prefix}{err_path.name}", path_or_fileobj=str(err_path))],
                commit_message=f"GH PP-OCRv4 non_form20 {stem}",
            )
            print(f"NON_FORM20 {stem}: {exc}")
        except Exception as exc:  # noqa: BLE001
            err_path = out_dir / f"{stem}_error.json"
            err_path.write_text(
                json.dumps(
                    {
                        "stem": stem,
                        "url": url,
                        "category": prev_cat,
                        "ocr_backend": "PP-OCRv4_mobile",
                        "error": f"{type(exc).__name__}: {exc}",
                        "timestamp_utc": utc_now,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            api.create_commit(
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                operations=[CommitOperationAdd(path_in_repo=f"{prefix}{err_path.name}", path_or_fileobj=str(err_path))],
                commit_message=f"GH PP-OCRv4 error {stem}",
            )
            print(f"FAIL {stem}: {type(exc).__name__}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sharded GitHub Actions PP-OCRv4_mobile runner for Maharashtra Form 20.")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--total-shards", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker-pdf", nargs=3, metavar=("STEM", "URL", "PREV_CAT"))
    args = parser.parse_args()

    if args.worker_pdf:
        _run_worker(args.worker_pdf[0], args.worker_pdf[1], args.worker_pdf[2])
        return

    start_time = time.monotonic()
    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    repo_files = api.list_repo_files(repo_id=HF_REPO_ID, repo_type="dataset")
    prefix = f"{FORM20_REPO_PREFIX}/"
    passed = {f[len(prefix) : -len("_booths.csv")] for f in repo_files if f.startswith(prefix) and f.endswith("_booths.csv")}
    snap_dir = Path(api.snapshot_download(repo_id=HF_REPO_ID, repo_type="dataset", allow_patterns=[f"{prefix}*_error.json"]))

    queue: list[tuple[str, str, str]] = []
    for err_local in sorted((snap_dir / FORM20_REPO_PREFIX).glob("*_error.json")):
        d = json.loads(err_local.read_text(encoding="utf-8"))
        stem, url, cat = d.get("stem", ""), d.get("url", ""), d.get("category", "")
        if not stem or stem in passed or cat not in ("scanned_ocr_needed", "failed"):
            continue
        if any(k in url for k in ("/uploads/2024/11/", "/uploads/2024/12/", "/uploads/2025/01/", "Form20", "form20")):
            queue.append((stem, url, cat))

    shard_items = [item for i, item in enumerate(queue) if i % args.total_shards == args.shard]
    if args.limit > 0:
        shard_items = shard_items[: args.limit]
    print(f"Shard {args.shard}/{args.total_shards}: {len(shard_items)} items (global queue={len(queue)}, passed={len(passed)}, backend=PP-OCRv4_mobile)")

    if args.dry_run:
        return

    for idx, (stem, url, prev_cat) in enumerate(shard_items, start=1):
        if time.monotonic() - start_time >= MAX_SHARD_SECONDS:
            print("Reached 2.5h shard runtime guard; exiting cleanly.")
            break
        print(f"[{idx}/{len(shard_items)}] Processing {stem}...")
        try:
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker-pdf", stem, url, prev_cat],
                timeout=MAX_PDF_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            print(f"TIMEOUT {stem} after {MAX_PDF_SECONDS}s (killed cleanly)")


if __name__ == "__main__":
    main()
