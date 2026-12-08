"""Sharded GitHub Actions OpenCV-grid + Tesseract/RapidOCR runner for Maharashtra Form 20 PDFs."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import pypdfium2 as pdfium
import pytesseract
import requests
import urllib3
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from rapidocr_onnxruntime import RapidOCR

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.parsers.form20_parser import (  # noqa: E402
    BoothVoteRow,
    Form20Constituency,
    NonForm20PDFError,
    OcrWord,
    ScannedPDFError,
    SummaryVoteRow,
    _normalize_summary_label,
    export_form20_outputs,
    parse_ocr_word_pages,
)
from core.validators.test_form20_checksums import validate_form20_checksums  # noqa: E402

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

HF_REPO_ID = "daarshnicsanjeev/mh-delimitation-checkpoints"
FORM20_REPO_PREFIX = "maharashtra/form20"
MAX_RETRIES = 5
MAX_PDF_SECONDS = 900  # 15-minute hard OS-level timeout per PDF
MAX_SHARD_SECONDS = 3.5 * 3600  # Guard inside 240-minute workflow timeout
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


def _score_orientation(ocr: RapidOCR, pil_img: object) -> tuple[int, float]:
    res, _ = ocr(np.array(pil_img))
    if not res:
        return (0, 0.0)
    ratios: list[float] = []
    texts: list[str] = []
    for box, txt, _ in res:
        s = str(txt).strip().upper()
        texts.append(s)
        if len(s) >= 4:
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            w, h = max(xs) - min(xs), max(ys) - min(ys)
            if h > 0 and w > 0:
                ratios.append(w / h)
    joined = " ".join(texts)
    return (sum(1 for k in ORIENT_KEYWORDS if k in joined), median(ratios) if ratios else 0.0)


def _detect_rotation(ocr: RapidOCR, page: object) -> int:
    """Detect CCW rotation (0, 90, 270, 180) needed to make Form 20 text upright."""
    small = page.render(scale=1.0).to_pil().convert("RGB")  # type: ignore[attr-defined]
    kw0, med0 = _score_orientation(ocr, small)
    if kw0 >= 3 and med0 >= 1.2:
        return 0
    best_deg, best_score = 0, (kw0, med0)
    for deg in (90, 270, 180):
        score = _score_orientation(ocr, small.rotate(deg, expand=True))
        if score > best_score:
            best_score = score
            best_deg = deg
    return best_deg


def _cluster_1d(vals: list[int], tol: int = 8) -> list[int]:
    if not vals:
        return []
    vals = sorted(vals)
    clusters = [[vals[0]]]
    for v in vals[1:]:
        if v - clusters[-1][-1] <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [int(round(sum(c) / len(c))) for c in clusters]


def _boxes_to_words(res: object, y_offset: int = 0) -> list[OcrWord]:
    words: list[OcrWord] = []
    for box, txt, _ in (res or []):  # type: ignore[union-attr]
        bxs = [float(p[0]) for p in box]
        bys = [float(p[1]) for p in box]
        l, t = int(round(min(bxs))), int(round(min(bys))) + y_offset
        w, h = max(1, int(round(max(bxs) - l))), max(1, int(round(max(bys) - min(bys))))
        for tok in str(txt).split():
            words.append(OcrWord(tok, l, t, w, h))
    return words


def _prep_cell_crop(crop: np.ndarray) -> np.ndarray | None:
    """Trim residual edge dark lines, pad white, and upscale 2x for crisp digit OCR."""
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop.copy()
    if int(np.min(gray)) > 210:
        return None
    # Zero out edge rows/cols that are mostly dark residual grid lines
    for k in range(min(4, gray.shape[0] // 4)):
        if float(np.mean(gray[k, :])) < 165.0:
            gray[k, :] = 255
        if float(np.mean(gray[-1 - k, :])) < 165.0:
            gray[-1 - k, :] = 255
    for k in range(min(4, gray.shape[1] // 4)):
        if float(np.mean(gray[:, k])) < 165.0:
            gray[:, k] = 255
        if float(np.mean(gray[:, -1 - k])) < 165.0:
            gray[:, -1 - k] = 255
    if int(np.min(gray)) > 210:
        return None
    up = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(up, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)


def _tesseract_digits(prep_img: np.ndarray) -> str:
    txt = pytesseract.image_to_string(
        prep_img,
        config="--psm 7 -c tessedit_char_whitelist=0123456789",
    )
    return re.sub(r"\D", "", txt or "")


def _tesseract_text(prep_img: np.ndarray) -> str:
    txt = pytesseract.image_to_string(prep_img, config="--psm 7")
    return " ".join((txt or "").split())


def _ocr_cells_tesseract(crops: list[np.ndarray | None], numeric_mask: list[bool]) -> list[str]:
    has_tess = shutil.which("tesseract") is not None
    if not has_tess:
        return [""] * len(crops)

    def _run(idx: int) -> str:
        c = crops[idx]
        if c is None:
            return ""
        return _tesseract_digits(c) if numeric_mask[idx] else _tesseract_text(c)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(_run, range(len(crops))))


def _detect_grid(arr: np.ndarray) -> tuple[list[int], list[int], np.ndarray] | None:
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    bw = cv2.adaptiveThreshold(~gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -2)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, arr.shape[1] // 15), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, arr.shape[0] // 15)))
    h_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_kernel)
    v_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kernel)

    h_contours, _ = cv2.findContours(h_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    v_contours, _ = cv2.findContours(v_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ys = _cluster_1d(
        [cv2.boundingRect(c)[1] + cv2.boundingRect(c)[3] // 2 for c in h_contours if cv2.boundingRect(c)[2] > arr.shape[1] * 0.25],
        tol=8,
    )
    xs = _cluster_1d(
        [cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2] // 2 for c in v_contours if cv2.boundingRect(c)[3] > arr.shape[0] * 0.15],
        tol=8,
    )
    if len(xs) < 6 or len(ys) < 4:
        return None
    grid_erase = cv2.dilate(cv2.bitwise_or(h_mask, v_mask), np.ones((3, 3), np.uint8))
    return ys, xs, grid_erase


def _classify_header_cols(col_headers: list[str]) -> dict[str, object]:
    """Identify serial, station, candidate, and trailing summary columns from header strings."""
    serial_col: int | None = None
    station_col: int | None = None
    tv_col: int | None = None
    rej_col: int | None = None
    nota_col: int | None = None
    tot_col: int | None = None
    tend_col: int | None = None

    for idx, raw in enumerate(col_headers):
        low = " ".join(raw.lower().split())
        if not low:
            continue
        if serial_col is None and ("serial" in low or low in ("sl", "sl.", "sr", "sr.", "sl no", "sr no")):
            serial_col = idx
        elif station_col is None and ("station" in low or "polling" in low):
            station_col = idx
        elif "valid" in low and ("total" in low or "vote" in low):
            tv_col = idx
        elif "reject" in low:
            rej_col = idx
        elif "nota" in low:
            nota_col = idx
        elif "tender" in low:
            tend_col = idx
        elif "total" in low and "elector" not in low:
            tot_col = idx

    if tv_col is None:
        return {}

    start_cand = 0
    if station_col is not None:
        start_cand = station_col + 1
    elif serial_col is not None:
        start_cand = serial_col + 1
    else:
        start_cand = 2

    cand_cols = [c for c in range(start_cand, tv_col)]
    if not cand_cols:
        return {}

    cand_names = [col_headers[c].strip() or f"Candidate_{i + 1}" for i, c in enumerate(cand_cols)]
    return {
        "serial_col": serial_col if serial_col is not None else 0,
        "station_col": station_col if station_col is not None else min(1, start_cand - 1),
        "cand_cols": cand_cols,
        "cand_names": cand_names,
        "tv_col": tv_col,
        "rej_col": rej_col,
        "nota_col": nota_col,
        "tot_col": tot_col,
        "tend_col": tend_col,
    }


def _extract_pdf_via_grid(pdf_path: Path, ocr: RapidOCR) -> Form20Constituency | None:
    """Attempt direct OpenCV 2D grid extraction; return None to fall back if borderless."""
    doc = pdfium.PdfDocument(str(pdf_path))
    if len(doc) == 0:
        raise ScannedPDFError(f"{pdf_path.name} has 0 pages")

    rot_deg = _detect_rotation(ocr, doc[0])
    constituency_name = "UNKNOWN"
    total_electors: int | None = None
    col_spec: dict[str, object] = {}
    booths: list[BoothVoteRow] = []
    summaries: dict[str, SummaryVoteRow] = {}
    has_tess = shutil.which("tesseract") is not None

    for page_idx, page in enumerate(doc):
        pil_img = page.render(scale=3.0).to_pil().convert("RGB")
        if rot_deg:
            pil_img = pil_img.rotate(rot_deg, expand=True)
        arr = np.array(pil_img)
        grid = _detect_grid(arr)
        if grid is None:
            if page_idx == 0:
                return None
            continue

        ys, xs, grid_erase = grid
        clean = arr.copy()
        clean[grid_erase > 0] = 255

        row_heights = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
        med_rh = median(row_heights) if row_heights else 30
        first_data_r = 0
        for r, rh in enumerate(row_heights):
            if rh > med_rh * 1.6 and r < 4:
                first_data_r = r + 1

        # Header + top metadata via RapidOCR det+rec
        header_bottom = ys[first_data_r] + 3 if first_data_r > 0 else ys[0] + 3
        if header_bottom > 20:
            hdr_res, _ = ocr(arr[:header_bottom, :])
            hdr_words = _boxes_to_words(hdr_res)
            joined_top = " ".join(w.text for w in hdr_words)
            if page_idx == 0:
                if not any(k in joined_top.upper() for k in ("FORM", "FINAL", "ELECTION", "RESULT", "POLLING")):
                    raise NonForm20PDFError(f"{pdf_path.name} missing Form 20 markers on page 1")
                m_ac = re.search(r"(\d+\s*-\s*[A-Za-z][A-Za-z\s().-]+)", joined_top)
                if m_ac:
                    constituency_name = m_ac.group(1).strip()
                m_el = re.search(r"electors[^0-9]{0,40}(\d{4,7})", joined_top, re.IGNORECASE)
                if m_el:
                    total_electors = int(m_el.group(1))

            if not col_spec and first_data_r > 0:
                hdr_row_top = ys[first_data_r - 1]
                col_tokens: list[list[str]] = [[] for _ in range(len(xs) - 1)]
                for w in sorted(hdr_words, key=lambda x: (x.y_center, x.left)):
                    if w.y_center < hdr_row_top - 5:
                        continue
                    xc = w.left + w.width / 2.0
                    for c in range(len(xs) - 1):
                        if xs[c] - 4 <= xc <= xs[c + 1] + 4:
                            col_tokens[c].append(w.text)
                            break
                col_headers = [" ".join(t) for t in col_tokens]
                col_spec = _classify_header_cols(col_headers)

        if not col_spec:
            if page_idx == 0:
                return None
            continue

        ncols = len(xs) - 1
        data_rows = list(range(first_data_r, len(ys) - 1))
        crops: list[np.ndarray | None] = []
        numeric_mask: list[bool] = []
        station_col = int(col_spec["station_col"])  # type: ignore[arg-type]
        for r in data_rows:
            for c in range(ncols):
                crop = clean[ys[r] + 2 : ys[r + 1] - 2, xs[c] + 2 : xs[c + 1] - 2]
                crops.append(_prep_cell_crop(crop))
                numeric_mask.append(c != station_col)

        if has_tess:
            texts = _ocr_cells_tesseract(crops, numeric_mask)
        else:
            valid_idx = [i for i, c in enumerate(crops) if c is not None]
            texts = [""] * len(crops)
            if valid_idx:
                rec_out, _ = ocr.text_rec([cv2.cvtColor(crops[i], cv2.COLOR_GRAY2RGB) for i in valid_idx])
                for i, (txt, _sc) in zip(valid_idx, rec_out):
                    texts[i] = str(txt).strip()

        cand_cols: list[int] = col_spec["cand_cols"]  # type: ignore[assignment]
        cand_names: list[str] = col_spec["cand_names"]  # type: ignore[assignment]
        serial_col = int(col_spec["serial_col"])  # type: ignore[arg-type]
        tv_col = int(col_spec["tv_col"])  # type: ignore[arg-type]
        rej_col = col_spec["rej_col"]
        nota_col = col_spec["nota_col"]
        tot_col = col_spec["tot_col"]
        tend_col = col_spec["tend_col"]

        def _cell_int(row_vals: list[str], col: int | None) -> int:
            if col is None or col >= len(row_vals):
                return 0
            digits = re.sub(r"\D", "", row_vals[col])
            return int(digits) if digits else 0

        for r_i, _r in enumerate(data_rows):
            row_vals = texts[r_i * ncols : (r_i + 1) * ncols]
            if not any(row_vals):
                continue
            lead_txt = " ".join(row_vals[: min(3, ncols)]).strip()
            norm_sum = _normalize_summary_label(lead_txt) if any(k in lead_txt.lower() for k in ("total", "evm", "postal", "polling")) else ""
            c_votes = [_cell_int(row_vals, c) for c in cand_cols]
            tv = _cell_int(row_vals, tv_col)
            rej = _cell_int(row_vals, int(rej_col) if rej_col is not None else None)
            nota = _cell_int(row_vals, int(nota_col) if nota_col is not None else None)
            tot = _cell_int(row_vals, int(tot_col) if tot_col is not None else None)
            tend = _cell_int(row_vals, int(tend_col) if tend_col is not None else None)

            if norm_sum:
                summaries[norm_sum] = SummaryVoteRow(
                    label=norm_sum,
                    candidate_votes=dict(zip(cand_names, c_votes)),
                    total_valid_votes=tv,
                    rejected_votes=rej,
                    nota=nota,
                    total_votes=tot,
                    tendered_votes=tend,
                )
            else:
                sr = row_vals[serial_col] if serial_col < len(row_vals) else ""
                ps = row_vals[station_col] if station_col < len(row_vals) else sr
                if not sr and tv == 0 and sum(c_votes) == 0:
                    continue
                booths.append(
                    BoothVoteRow(
                        serial_no=sr or str(len(booths) + 1),
                        polling_station=ps or sr or str(len(booths) + 1),
                        candidate_votes=dict(zip(cand_names, c_votes)),
                        total_valid_votes=tv,
                        rejected_votes=rej,
                        nota=nota,
                        total_votes=tot,
                        tendered_votes=tend,
                    )
                )

    if not booths:
        return None
    return Form20Constituency(pdf_path.name, constituency_name, total_electors, cand_names, booths, summaries)


def _extract_pdf_fallback(pdf_path: Path, ocr: RapidOCR) -> Form20Constituency:
    doc = pdfium.PdfDocument(str(pdf_path))
    rot_deg = _detect_rotation(ocr, doc[0])
    pages_words: list[list[OcrWord]] = []
    for page in doc:
        pil_img = page.render(scale=2.0).to_pil().convert("RGB")
        if rot_deg:
            pil_img = pil_img.rotate(rot_deg, expand=True)
        res, _ = ocr(np.array(pil_img))
        pages_words.append(_boxes_to_words(res))
    return parse_ocr_word_pages(pdf_path, pages_words)


def _process_single_pdf(stem: str, url: str, out_dir: Path) -> dict[str, object]:
    pdf_path = out_dir / f"{stem}.pdf"
    _download_pdf(url, pdf_path)

    ocr = RapidOCR()
    parsed = _extract_pdf_via_grid(pdf_path, ocr)
    mode = "opencv_grid"
    if parsed is None:
        mode = "rapidocr_fallback"
        parsed = _extract_pdf_fallback(pdf_path, ocr)

    validate_form20_checksums(parsed)
    csv_path, json_path = export_form20_outputs(parsed, out_dir, stem=stem)
    return {"status": "pass", "csv": str(csv_path), "json": str(json_path), "booths": len(parsed.booths), "mode": mode}


def _run_worker(stem: str, url: str, prev_cat: str) -> None:
    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    utc_now = datetime.now(timezone.utc).isoformat()
    prefix = f"{FORM20_REPO_PREFIX}/"
    with tempfile.TemporaryDirectory(prefix=f"f20_g_{stem}_") as tmp:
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
                commit_message=f"GH GridOCR PASS {stem} ({res['mode']})",
            )
            print(f"PASS {stem} ({res['booths']} booths, {res['mode']})")
        except NonForm20PDFError as exc:
            err_path = out_dir / f"{stem}_error.json"
            err_path.write_text(
                json.dumps(
                    {
                        "stem": stem,
                        "url": url,
                        "category": "non_form20",
                        "ocr_backend": "OpenCV+Tesseract+RapidOCR",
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
                commit_message=f"GH GridOCR non_form20 {stem}",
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
                        "ocr_backend": "OpenCV+Tesseract+RapidOCR",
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
                commit_message=f"GH GridOCR error {stem}",
            )
            print(f"FAIL {stem}: {type(exc).__name__}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sharded GitHub Actions OpenCV-grid + Tesseract/RapidOCR runner.")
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
    print(f"Shard {args.shard}/{args.total_shards}: {len(shard_items)} items (global queue={len(queue)}, passed={len(passed)}, backend=GridOCR)")

    if args.dry_run:
        return

    for idx, (stem, url, prev_cat) in enumerate(shard_items, start=1):
        if time.monotonic() - start_time >= MAX_SHARD_SECONDS:
            print("Reached 3.5h shard runtime guard; exiting cleanly.")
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
