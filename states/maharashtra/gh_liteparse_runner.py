"""Sharded GitHub Actions LiteParse + OCRia-nano-1 runner for Maharashtra Form 20 PDFs."""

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
from statistics import median

import pypdfium2 as pdfium
import requests
import urllib3
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from liteparse import LiteParse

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
QUEUE_FILE = Path(__file__).resolve().parent / "pending_queue.json"
MAX_RETRIES = 5
MAX_PDF_SECONDS = 300  # 5-minute hard OS-level timeout per PDF (OCRia-nano takes ~15-30s/PDF)
MAX_SHARD_SECONDS = 2.5 * 3600
ORIENT_KEYWORDS = ("FORM", "FINAL", "ELECTION", "POLLING", "TOTAL", "ELECTORS", "VALID", "VOTES")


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


def _score_page_items(items: list[object]) -> tuple[int, float]:
    ratios: list[float] = []
    texts: list[str] = []
    for it in items:
        s = (getattr(it, "text", "") or "").strip().upper()
        if not s:
            continue
        texts.append(s)
        if len(s) >= 4:
            w = float(getattr(it, "width", 0.0) or 0.0)
            h = float(getattr(it, "height", 0.0) or 0.0)
            if w > 0 and h > 0:
                ratios.append(w / h)
    joined = " ".join(texts)
    return (sum(1 for k in ORIENT_KEYWORDS if k in joined), median(ratios) if ratios else 0.0)


def _detect_rotation(parser: LiteParse, pdf_path: Path, tmp_dir: Path) -> int:
    """Detect CCW rotation (0, 90, 270, 180) needed to make page 1 upright."""
    doc = pdfium.PdfDocument(str(pdf_path))
    if len(doc) == 0:
        return 0
    p1_img = doc[0].render(scale=1.5).to_pil().convert("RGB")
    p1_pdf = tmp_dir / "orient_0.pdf"
    p1_img.save(p1_pdf)
    r0 = parser.parse(str(p1_pdf))
    items0 = r0.pages[0].text_items if r0.pages else []
    kw0, med0 = _score_page_items(items0)
    if kw0 >= 3 and med0 >= 1.15:
        return 0

    best_deg, best_score = 0, (kw0, med0)
    for deg in (90, 270, 180):
        rot_pdf = tmp_dir / f"orient_{deg}.pdf"
        p1_img.rotate(deg, expand=True).save(rot_pdf)
        rr = parser.parse(str(rot_pdf))
        items = rr.pages[0].text_items if rr.pages else []
        score = _score_page_items(items)
        if score > best_score:
            best_score = score
            best_deg = deg
    return best_deg


def _build_rotated_pdf(src_pdf: Path, dest_pdf: Path, deg: int) -> None:
    doc = pdfium.PdfDocument(str(src_pdf))
    imgs = [p.render(scale=2.0).to_pil().convert("RGB").rotate(deg, expand=True) for p in doc]
    if not imgs:
        raise ScannedPDFError(f"{src_pdf.name} has 0 pages")
    imgs[0].save(dest_pdf, save_all=True, append_images=imgs[1:])


def _liteparse_pages_to_words(pages: list[object]) -> list[list[OcrWord]]:
    pages_words: list[list[OcrWord]] = []
    for pg in pages:
        items = getattr(pg, "text_items", []) or []
        hs = [float(getattr(it, "height", 0.0) or 0.0) for it in items if float(getattr(it, "height", 0.0) or 0.0) > 0]
        scale = 20.0 / median(hs) if hs and median(hs) < 12.0 else 1.0
        words: list[OcrWord] = []
        for it in items:
            txt = (getattr(it, "text", "") or "").strip()
            if not txt:
                continue
            l = int(round(float(getattr(it, "x", 0.0) or 0.0) * scale))
            t = int(round(float(getattr(it, "y", 0.0) or 0.0) * scale))
            w = max(1, int(round(float(getattr(it, "width", 10.0) or 10.0) * scale)))
            h = max(1, int(round(float(getattr(it, "height", 10.0) or 10.0) * scale)))
            for tok in txt.split():
                words.append(OcrWord(tok, l, t, w, h))
        pages_words.append(words)
    return pages_words


def _process_single_pdf(stem: str, url: str, out_dir: Path) -> dict[str, object]:
    pdf_path = out_dir / f"{stem}.pdf"
    _download_pdf(url, pdf_path)

    parser = LiteParse(ocr_backend="ocria-nano")
    rot_deg = _detect_rotation(parser, pdf_path, out_dir)
    target_pdf = pdf_path
    if rot_deg != 0:
        target_pdf = out_dir / f"{stem}_rot{rot_deg}.pdf"
        _build_rotated_pdf(pdf_path, target_pdf, rot_deg)

    res = parser.parse(str(target_pdf))
    full_text_upper = (res.text or "").upper()
    if not any(k in full_text_upper for k in ("FORM 20", "FORM-20", "FINAL RESULT", "POLLING", "ELECTORS", "VALID VOTES")):
        raise NonForm20PDFError(f"{stem}.pdf missing Form 20 markers across all pages (rot={rot_deg})")

    pages_words = _liteparse_pages_to_words(res.pages or [])
    if not any(pages_words):
        raise ScannedPDFError(f"LiteParse/ocria-nano extracted 0 words for {stem}.pdf")

    parsed = parse_ocr_word_pages(pdf_path, pages_words)
    validate_form20_checksums(parsed)
    csv_path, json_path = export_form20_outputs(parsed, out_dir, stem=stem)
    return {"status": "pass", "csv": str(csv_path), "json": str(json_path), "booths": len(parsed.booths), "rot": rot_deg}


def _run_worker(stem: str, url: str, prev_cat: str) -> None:
    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    utc_now = datetime.now(timezone.utc).isoformat()
    prefix = f"{FORM20_REPO_PREFIX}/"
    with tempfile.TemporaryDirectory(prefix=f"f20_lp_{stem}_") as tmp:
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
                commit_message=f"GH LiteParse PASS {stem} (rot={res['rot']})",
            )
            print(f"PASS {stem} ({res['booths']} booths, rot={res['rot']})")
        except NonForm20PDFError as exc:
            err_path = out_dir / f"{stem}_error.json"
            err_path.write_text(
                json.dumps(
                    {
                        "stem": stem,
                        "url": url,
                        "category": "non_form20",
                        "ocr_backend": "LiteParse:ocria-nano",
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
                commit_message=f"GH LiteParse non_form20 {stem}",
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
                        "ocr_backend": "LiteParse:ocria-nano",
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
                commit_message=f"GH LiteParse error {stem}",
            )
            print(f"FAIL {stem}: {type(exc).__name__}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sharded GitHub Actions LiteParse + OCRia-nano-1 runner.")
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

    raw_queue = json.loads(QUEUE_FILE.read_text(encoding="utf-8"))
    queue = [(d["stem"], d["url"], d.get("category", "scanned_ocr_needed")) for d in raw_queue if d.get("stem") not in passed]
    shard_items = [item for i, item in enumerate(queue) if i % args.total_shards == args.shard]
    if args.limit > 0:
        shard_items = shard_items[: args.limit]
    print(f"Shard {args.shard}/{args.total_shards}: {len(shard_items)} items (global queue={len(queue)}, passed={len(passed)}, backend=LiteParse:ocria-nano)")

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
