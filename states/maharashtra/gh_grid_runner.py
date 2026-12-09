"""Sharded GitHub Actions deskew + anchor-grid + rec_latin.u8.onnx runner for Maharashtra Form 20."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import onnxruntime as ort
import pypdfium2 as pdfium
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
QUEUE_FILE = Path(__file__).resolve().parent / "pending_queue.json"
MAX_RETRIES = 5
MAX_PDF_SECONDS = 300
MAX_SHARD_SECONDS = 2.5 * 3600
TOP_HEADER_KWS = ("FORM", "FINAL", "ELECTION", "ASSEMBLY", "PARLIAMENTARY", "RESULT")
ORIENT_KEYWORDS = ("FORM", "FINAL", "ELECTION", "POLLING", "TOTAL", "ELECTORS", "VALID", "VOTES")


def _find_ocria_dir() -> Path:
    candidates = [
        Path.home() / ".local" / "share" / "liteparse" / "models" / "ocria-nano",
        Path.home() / "AppData" / "Local" / "liteparse" / "models" / "ocria-nano",
        Path.home() / ".cache" / "liteparse" / "models" / "ocria-nano",
    ]
    for p in candidates:
        if (p / "rec_latin.u8.onnx").exists():
            return p
    raise FileNotFoundError("rec_latin.u8.onnx not found; run `lit models pull ocria-nano`")


class _RecLatinONNX:
    def __init__(self, model_dir: Path) -> None:
        self.sess = ort.InferenceSession(str(model_dir / "rec_latin.u8.onnx"))
        self.cs: list[str] = json.loads((model_dir / "rec_latin.charset.json").read_text(encoding="utf-8"))

    def recognize_batch(self, crops: list[np.ndarray | None], batch_size: int = 64) -> list[str]:
        out = [""] * len(crops)
        valid = [(i, c) for i, c in enumerate(crops) if c is not None]
        if not valid:
            return out
        resized: list[tuple[int, np.ndarray]] = []
        for idx, c in valid:
            h, w = c.shape[:2]
            nw = max(48, int(round(w * 48 / h)))
            resized.append((idx, cv2.resize(c, (nw, 48))))
        resized.sort(key=lambda x: x[1].shape[1])

        for start in range(0, len(resized), batch_size):
            chunk = resized[start : start + batch_size]
            max_w = max(im.shape[1] for _, im in chunk)
            batch = np.ones((len(chunk), 1, 48, max_w), dtype=np.float32)
            for b_i, (_, im) in enumerate(chunk):
                x = ((im.astype(np.float32) / 255.0) - 0.5) / 0.5
                batch[b_i, 0, :, : im.shape[1]] = x
            ids, _ = self.sess.run(None, {"x": batch})
            for b_i, (orig_idx, _) in enumerate(chunk):
                prev, chars = -1, []
                for tok_id in ids[b_i]:
                    ti = int(tok_id)
                    if ti > 0 and ti != prev and ti - 1 < len(self.cs):
                        chars.append(self.cs[ti - 1])
                    prev = ti
                out[orig_idx] = "".join(chars).strip()
        return out


def _download_pdf(url: str, dest: Path) -> None:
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


def _detect_rotation_smart(ocr: RapidOCR, page: object) -> int:
    """Score 0/90/270/180 by upright horizontal title keywords in the top 35% of the page."""
    small = page.render(scale=1.0).to_pil().convert("RGB")  # type: ignore[attr-defined]
    best_deg, best_score = 0, (-1, -1, 0.0)
    for deg in (0, 90, 270, 180):
        rot = small.rotate(deg, expand=True) if deg else small
        _w_img, h_img = rot.size
        res, _ = ocr(np.array(rot))
        ratios: list[float] = []
        seen_top, seen_all = set(), set()
        for box, txt, _ in (res or []):
            s = str(txt).strip().upper()
            bxs = [float(p[0]) for p in box]
            bys = [float(p[1]) for p in box]
            bw, bh = max(bxs) - min(bxs), max(bys) - min(bys)
            yc = (min(bys) + max(bys)) / 2.0
            if len(s) >= 4 and bw > 0 and bh > 0:
                ratios.append(bw / bh)
            for k in ORIENT_KEYWORDS:
                if k in s:
                    seen_all.add(k)
            if bw > bh and yc <= h_img * 0.35:
                for k in TOP_HEADER_KWS:
                    if k in s:
                        seen_top.add(k)
        score = (len(seen_top), len(seen_all), median(ratios) if ratios else 0.0)
        if score > best_score:
            best_score = score
            best_deg = deg
    return best_deg


def _deskew_rgb(arr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    scale = min(1.0, 700.0 / max(h, w))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    sh, sw = bw.shape
    center = (sw / 2.0, sh / 2.0)

    best_ang, best_var = 0.0, -1.0
    for ang in np.arange(-6.0, 6.01, 0.5):
        m = cv2.getRotationMatrix2D(center, float(ang), 1.0)
        rot = cv2.warpAffine(bw, m, (sw, sh), flags=cv2.INTER_NEAREST)
        v = float(np.var(np.sum(rot, axis=1)))
        if v > best_var:
            best_var = v
            best_ang = float(ang)
    for ang in np.arange(best_ang - 0.5, best_ang + 0.51, 0.2):
        m = cv2.getRotationMatrix2D(center, float(ang), 1.0)
        rot = cv2.warpAffine(bw, m, (sw, sh), flags=cv2.INTER_NEAREST)
        v = float(np.var(np.sum(rot, axis=1)))
        if v > best_var:
            best_var = v
            best_ang = float(ang)

    if abs(best_ang) < 0.2:
        return arr
    m_full = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), best_ang, 1.0)
    return cv2.warpAffine(arr, m_full, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))


def _peaks_from_1d(proj: np.ndarray, thresh: float, min_dist: int = 10) -> list[int]:
    idx = np.where(proj >= thresh)[0]
    if idx.size == 0:
        return []
    clusters = [[int(idx[0])]]
    for x in idx[1:]:
        xi = int(x)
        if xi - clusters[-1][-1] <= min_dist:
            clusters[-1].append(xi)
        else:
            clusters.append([xi])
    return [int(round(sum(c) / len(c))) for c in clusters]


def _detect_anchor_bands(arr: np.ndarray) -> tuple[list[int], list[int], np.ndarray]:
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    bw = cv2.adaptiveThreshold(~gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -2)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, arr.shape[1] // 20), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, arr.shape[0] // 25)))
    h_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_kernel)
    v_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kernel)

    ys = _peaks_from_1d(np.mean(h_mask > 0, axis=1), thresh=0.18, min_dist=10)
    y_top = ys[0] if len(ys) >= 2 else 0
    y_bot = ys[-1] if len(ys) >= 2 else arr.shape[0]
    xs = _peaks_from_1d(np.mean(v_mask[y_top:y_bot, :] > 0, axis=0), thresh=0.12, min_dist=12)
    grid_erase = cv2.dilate(cv2.bitwise_or(h_mask, v_mask), np.ones((4, 4), np.uint8))
    return ys, xs, grid_erase


def _align_xs_affine(xs_page: list[int], xs_ref: list[int]) -> list[int]:
    if len(xs_page) == len(xs_ref):
        return xs_page
    if len(xs_page) < 2:
        return xs_ref
    ref_span = max(1, xs_ref[-1] - xs_ref[0])
    best_score, best_mapped = -1, xs_ref
    for li in range(min(4, len(xs_page))):
        for ri in range(max(li + 2, len(xs_page) - 4), len(xs_page)):
            page_span = xs_page[ri] - xs_page[li]
            if page_span < ref_span * 0.96 or page_span > ref_span * 1.04:
                continue
            scale = page_span / ref_span
            x0 = xs_page[li]
            mapped, hits = [], 0
            for xr in xs_ref:
                target = int(round(x0 + (xr - xs_ref[0]) * scale))
                near = [p for p in xs_page if abs(p - target) <= 12]
                if near:
                    hits += 1
                    mapped.append(min(near, key=lambda p: abs(p - target)))
                else:
                    mapped.append(target)
            if hits > best_score:
                best_score = hits
                best_mapped = mapped
    return best_mapped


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
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop.copy()
    if int(np.min(gray)) > 210:
        return None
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


def _classify_header_cols(col_headers: list[str]) -> dict[str, object]:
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
        elif ("valid" in low or "valld" in low) and ("total" in low or "vote" in low):
            tv_col = idx
        elif "reject" in low or "roject" in low:
            rej_col = idx
        elif "nota" in low:
            nota_col = idx
        elif "tender" in low:
            tend_col = idx
        elif "total" in low and "elector" not in low:
            tot_col = idx

    if tv_col is None:
        return {}

    start_cand = (station_col + 1) if station_col is not None else ((serial_col + 1) if serial_col is not None else 2)
    cand_cols = [c for c in range(start_cand, tv_col)]
    if not cand_cols:
        return {}

    if len(col_headers) >= tv_col + 5:
        rej_col, nota_col, tot_col, tend_col = tv_col + 1, tv_col + 2, tv_col + 3, tv_col + 4

    cand_names = [col_headers[c].strip() or f"Candidate_{i + 1}" for i, c in enumerate(cand_cols)]
    if cand_cols[0] == 2 and len(col_headers) > 2 and not col_headers[2].strip():
        station_col = 2
        cand_cols = cand_cols[1:]
        cand_names = cand_names[1:]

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


def _ci(rv: list[str], col: int | None) -> int:
    if col is None or col >= len(rv):
        return 0
    d = re.sub(r"\D", "", rv[col])
    return int(d) if d else 0


def _booth_is_valid(b: BoothVoteRow) -> bool:
    return (
        sum(b.candidate_votes.values()) == b.total_valid_votes
        and b.total_valid_votes + b.rejected_votes + b.nota == b.total_votes
    )


def _save_partial_and_crops(
    stem: str,
    parsed: Form20Constituency,
    row_meta: list[tuple[int, int, int, int]],
    pdf_path: Path,
    rot_deg: int,
    stage_dir: Path,
) -> None:
    """Save Gate-1-valid booth rows and cropped PNGs of only the failing rows under partial/."""
    import csv
    from PIL import Image

    partial_dir = stage_dir / "partial"
    partial_dir.mkdir(parents=True, exist_ok=True)
    ok_booths = [b for b in parsed.booths if _booth_is_valid(b)]
    bad_items = [(idx, b) for idx, b in enumerate(parsed.booths) if not _booth_is_valid(b)]
    if ok_booths:
        csv_p = partial_dir / f"{stem}_partial_booths.csv"
        fieldnames = ["serial_no", "polling_station", *parsed.candidates, "total_valid_votes", "rejected_votes", "nota", "total_votes", "tendered_votes"]
        with csv_p.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for b in ok_booths:
                writer.writerow({
                    "serial_no": b.serial_no,
                    "polling_station": b.polling_station,
                    **b.candidate_votes,
                    "total_valid_votes": b.total_valid_votes,
                    "rejected_votes": b.rejected_votes,
                    "nota": b.nota,
                    "total_votes": b.total_votes,
                    "tendered_votes": b.tendered_votes,
                })

    discrepancies = [
        {
            "idx": idx,
            "serial_no": b.serial_no,
            "cand_sum": sum(b.candidate_votes.values()),
            "total_valid_votes": b.total_valid_votes,
            "expected_total": b.total_valid_votes + b.rejected_votes + b.nota,
            "total_votes": b.total_votes,
        }
        for idx, b in bad_items
    ]
    (partial_dir / f"{stem}_discrepancies.json").write_text(
        json.dumps({"stem": stem, "ok_booths": len(ok_booths), "total_booths": len(parsed.booths), "bad": discrepancies}, indent=2),
        encoding="utf-8",
    )

    if bad_items and row_meta:
        doc = pdfium.PdfDocument(str(pdf_path))
        page_cache: dict[int, np.ndarray] = {}
        for idx, b in bad_items[:20]:
            if idx >= len(row_meta):
                continue
            pg_idx, pg_rot, y1, y2 = row_meta[idx]
            if pg_idx not in page_cache and pg_idx < len(doc):
                im = doc[pg_idx].render(scale=3.0).to_pil().convert("RGB")
                if pg_rot:
                    im = im.rotate(pg_rot, expand=True)
                page_cache[pg_idx] = _deskew_rgb(np.array(im))
            arr = page_cache.get(pg_idx)
            if arr is not None:
                strip = arr[max(0, y1 - 4) : min(arr.shape[0], y2 + 4), :]
                if strip.size > 0:
                    Image.fromarray(strip).save(partial_dir / f"{stem}_bad_{idx}_{b.serial_no}.png")


def _extract_pdf_via_anchor_grid(
    pdf_path: Path, ocr: RapidOCR, rec: _RecLatinONNX
) -> tuple[Form20Constituency | None, list[tuple[int, int, int, int]], int]:
    doc = pdfium.PdfDocument(str(pdf_path))
    if len(doc) == 0:
        raise ScannedPDFError(f"{pdf_path.name} has 0 pages")

    rot_deg = _detect_rotation_smart(ocr, doc[0])
    constituency_name = "UNKNOWN"
    total_electors: int | None = None
    col_spec: dict[str, object] = {}
    xs_ref: list[int] = []
    booths: list[BoothVoteRow] = []
    summaries: dict[str, SummaryVoteRow] = {}
    row_meta: list[tuple[int, int, int, int]] = []

    def _run_page(page_idx: int, page_obj: object, use_rot: int) -> tuple[list[BoothVoteRow], dict[str, SummaryVoteRow], list[tuple[int, int, int, int]], int]:
        nonlocal constituency_name, total_electors, col_spec, xs_ref
        pil_img = page_obj.render(scale=3.0).to_pil().convert("RGB")  # type: ignore[attr-defined]
        if use_rot:
            pil_img = pil_img.rotate(use_rot, expand=True)
        arr = _deskew_rgb(np.array(pil_img))
        ys, xs_raw, grid_erase = _detect_anchor_bands(arr)
        if len(xs_raw) < 6 or len(ys) < 4:
            return [], {}, [], 0

        row_heights = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
        med_rh = median(row_heights) if row_heights else 30
        first_data_r = 0
        for r, rh in enumerate(row_heights):
            if rh > med_rh * 1.6 and r < 4:
                first_data_r = r + 1

        if page_idx == 0 and not col_spec:
            xs_ref = xs_raw
            xs = xs_raw
            header_bottom = max(ys[first_data_r] + 3 if first_data_r > 0 else ys[0] + 3, int(arr.shape[0] * 0.35))
            hdr_res, _ = ocr(arr[:header_bottom, :])
            hdr_words = _boxes_to_words(hdr_res)
            joined_top = " ".join(w.text for w in hdr_words)
            m_ac = re.search(r"(\d+\s*-\s*[A-Za-z][A-Za-z\s().-]+)", joined_top)
            if m_ac:
                constituency_name = m_ac.group(1).strip()
            m_el = re.search(r"electors[^0-9]{0,40}(\d{4,7})", joined_top, re.IGNORECASE)
            if m_el:
                total_electors = int(m_el.group(1))
            hdr_row_top = ys[first_data_r - 1] if first_data_r > 0 else ys[0]
            col_tokens: list[list[str]] = [[] for _ in range(len(xs) - 1)]
            for w in sorted(hdr_words, key=lambda x: (x.y_center, x.left)):
                if w.y_center < hdr_row_top - 5 or w.y_center > ys[first_data_r] + 5:
                    continue
                xc = w.left + w.width / 2.0
                for c in range(len(xs) - 1):
                    if xs[c] - 4 <= xc <= xs[c + 1] + 4:
                        col_tokens[c].append(w.text)
                        break
            col_spec = _classify_header_cols([" ".join(t) for t in col_tokens])
            if not col_spec and first_data_r > 0:
                # Fallback for vertical 90-deg rotated header cells (e.g. 2024121920, 2024121948)
                h_band = arr[max(0, hdr_row_top - 5) : min(arr.shape[0], ys[first_data_r] + 5), :]
                if h_band.size > 0:
                    rot_band = cv2.rotate(h_band, cv2.ROTATE_90_CLOCKWISE)
                    rb_h = rot_band.shape[0]
                    v_res, _ = ocr(rot_band)
                    v_tokens: list[list[str]] = [[] for _ in range(len(xs) - 1)]
                    for box, txt, _sc in (v_res or []):
                        # After 90 deg CW: original x == rotated y; rotated x == (band_h - original y)
                        orig_x = sum(float(p[1]) for p in box) / 4.0
                        for c in range(len(xs) - 1):
                            if xs[c] - 4 <= orig_x <= xs[c + 1] + 4:
                                v_tokens[c].append(str(txt).strip())
                                break
                    col_spec = _classify_header_cols([" ".join(t) for t in v_tokens])
            if not col_spec:
                return [], {}, [], 0
        else:
            xs = _align_xs_affine(xs_raw, xs_ref)

        clean = arr.copy()
        clean[grid_erase > 0] = 255
        ncols = len(xs) - 1
        data_rows = list(range(first_data_r, len(ys) - 1))
        crops = [
            _prep_cell_crop(clean[max(0, ys[r] + 2) : max(0, ys[r + 1] - 2), max(0, xs[c] + 2) : max(0, xs[c + 1] - 2)])
            for r in data_rows
            for c in range(ncols)
        ]
        texts = rec.recognize_batch(crops)

        cand_cols: list[int] = col_spec["cand_cols"]  # type: ignore[assignment]
        cand_names: list[str] = col_spec["cand_names"]  # type: ignore[assignment]
        serial_col = int(col_spec["serial_col"])  # type: ignore[arg-type]
        station_col = int(col_spec["station_col"])  # type: ignore[arg-type]
        tv_col = int(col_spec["tv_col"])  # type: ignore[arg-type]
        rej_col = int(col_spec["rej_col"]) if col_spec["rej_col"] is not None else None
        nota_col = int(col_spec["nota_col"]) if col_spec["nota_col"] is not None else None
        tot_col = int(col_spec["tot_col"]) if col_spec["tot_col"] is not None else None
        tend_col = int(col_spec["tend_col"]) if col_spec["tend_col"] is not None else None

        best_shift, best_hits = 0, -1
        for sh in (0, -1, 1):
            hits = 0
            for r_i in range(len(data_rows)):
                rv = texts[r_i * ncols : (r_i + 1) * ncols]
                c_idx = [c + sh for c in cand_cols]
                t_idx = tv_col + sh
                if min(c_idx) < 0 or t_idx >= ncols or t_idx < 0:
                    continue
                tv_v = _ci(rv, t_idx)
                if tv_v > 0 and sum(_ci(rv, c) for c in c_idx) == tv_v:
                    hits += 1
            if hits > best_hits:
                best_hits = hits
                best_shift = sh

        p_booths: list[BoothVoteRow] = []
        p_sums: dict[str, SummaryVoteRow] = {}
        p_meta: list[tuple[int, int, int, int]] = []
        for r_i, r in enumerate(data_rows):
            rv = texts[r_i * ncols : (r_i + 1) * ncols]
            if not any(rv):
                continue
            sh = best_shift
            s_c = serial_col + sh if 0 <= serial_col + sh < ncols else serial_col
            p_c = station_col + sh if 0 <= station_col + sh < ncols else station_col
            c_cs = [c + sh for c in cand_cols if 0 <= c + sh < ncols]
            t_c = tv_col + sh if 0 <= tv_col + sh < ncols else tv_col
            rj_c = rej_col + sh if rej_col is not None and 0 <= rej_col + sh < ncols else rej_col
            nt_c = nota_col + sh if nota_col is not None and 0 <= nota_col + sh < ncols else nota_col
            tt_c = tot_col + sh if tot_col is not None and 0 <= tot_col + sh < ncols else tot_col
            td_c = tend_col + sh if tend_col is not None and 0 <= tend_col + sh < ncols else tend_col

            lead = " ".join(rv[: max(1, c_cs[0])]).strip()
            if (page_idx == len(doc) - 1 or _ci(rv, t_c) > 3000) and not any(k in lead.lower() for k in ("total", "evm", "postal", "polling", "recorded")):
                sr_chk = re.sub(r"\D", "", rv[s_c]) if s_c < len(rv) else ""
                if not sr_chk or _ci(rv, t_c) > 3000:
                    strip_rgb = arr[max(0, ys[r] - 2) : min(arr.shape[0], ys[r + 1] + 2), max(0, xs[0] - 2) : min(arr.shape[1], xs[c_cs[0]] + 2)]
                    if strip_rgb.size > 0:
                        s_res, _ = ocr(strip_rgb)
                        if s_res:
                            lead = " ".join(str(t) for _, t, _ in s_res)

            norm_sum = _normalize_summary_label(lead) if any(k in lead.lower() for k in ("total", "evm", "postal", "polling", "recorded")) else ""
            cv = [_ci(rv, c) for c in c_cs]
            tv = _ci(rv, t_c)
            rej = _ci(rv, rj_c)
            nota = _ci(rv, nt_c)
            tot = _ci(rv, tt_c)
            tend = _ci(rv, td_c)
            if norm_sum:
                p_sums[norm_sum] = SummaryVoteRow(norm_sum, dict(zip(cand_names, cv)), tv, rej, nota, tot, tend)
            elif sum(cv) == 0 and tv > 3000:
                continue
            else:
                # Focused constraint-guided cell re-read if row fails Gate 1 checksum
                if sum(cv) != tv or tv + rej + nota != tot:
                    alt_crops = []
                    for c in range(ncols):
                        raw_c = clean[max(0, ys[r] + 1) : max(0, ys[r + 1] - 1), max(0, xs[c] + 1) : max(0, xs[c + 1] - 1)]
                        if raw_c.size == 0:
                            alt_crops.append(None)
                            continue
                        g = cv2.cvtColor(raw_c, cv2.COLOR_RGB2GRAY) if raw_c.ndim == 3 else raw_c
                        if int(np.min(g)) > 215:
                            alt_crops.append(None)
                            continue
                        _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                        up = cv2.resize(otsu, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
                        alt_crops.append(cv2.copyMakeBorder(up, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255))
                    alt_rv = rec.recognize_batch(alt_crops)
                    alt_cv = [_ci(alt_rv, c) for c in c_cs]
                    alt_tv = _ci(alt_rv, t_c)
                    alt_rej = _ci(alt_rv, rj_c)
                    alt_nota = _ci(alt_rv, nt_c)
                    alt_tot = _ci(alt_rv, tt_c)
                    alt_tend = _ci(alt_rv, td_c)
                    if sum(alt_cv) == alt_tv and alt_tv + alt_rej + alt_nota == alt_tot and alt_tv > 0:
                        rv, cv, tv, rej, nota, tot, tend = alt_rv, alt_cv, alt_tv, alt_rej, alt_nota, alt_tot, alt_tend

                sr = re.sub(r"\D", "", rv[s_c]) if s_c < len(rv) else ""
                ps = re.sub(r"[^0-9A-Za-z]", "", rv[p_c]) if p_c < len(rv) else sr
                if not sr and tv == 0 and sum(cv) == 0:
                    continue
                p_booths.append(BoothVoteRow(sr or str(len(booths) + len(p_booths) + 1), ps or sr or str(len(booths) + len(p_booths) + 1), dict(zip(cand_names, cv)), tv, rej, nota, tot, tend))
                p_meta.append((page_idx, use_rot, ys[r], ys[r + 1]))
        ok_cnt = sum(1 for b in p_booths if _booth_is_valid(b))
        return p_booths, p_sums, p_meta, ok_cnt

    for page_idx, page in enumerate(doc):
        p_booths, p_sums, p_meta, ok_cnt = _run_page(page_idx, page, rot_deg)
        if page_idx == 0 and not col_spec:
            return None, [], rot_deg
        # Per-page fallback rotation when a continuation page yields 0 valid booths
        if page_idx > 0 and ok_cnt == 0:
            best_res = (p_booths, p_sums, p_meta, ok_cnt)
            for alt in ((rot_deg + 90) % 360, (rot_deg + 180) % 360, (rot_deg + 270) % 360):
                cand_res = _run_page(page_idx, page, alt)
                if cand_res[3] > best_res[3]:
                    best_res = cand_res
            p_booths, p_sums, p_meta, ok_cnt = best_res
        booths.extend(p_booths)
        summaries.update(p_sums)
        row_meta.extend(p_meta)

    if not booths:
        return None, [], rot_deg
    return Form20Constituency(pdf_path.name, constituency_name, total_electors, col_spec["cand_names"], booths, summaries), row_meta, rot_deg  # type: ignore[arg-type]


def _extract_pdf_fallback(pdf_path: Path, ocr: RapidOCR) -> Form20Constituency:
    doc = pdfium.PdfDocument(str(pdf_path))
    rot_deg = _detect_rotation_smart(ocr, doc[0])
    pages_words: list[list[OcrWord]] = []
    for page in doc:
        pil_img = page.render(scale=2.0).to_pil().convert("RGB")
        if rot_deg:
            pil_img = pil_img.rotate(rot_deg, expand=True)
        res, _ = ocr(np.array(_deskew_rgb(np.array(pil_img))))
        pages_words.append(_boxes_to_words(res))
    full_text = " ".join(w.text for pw in pages_words[:2] for w in pw).upper()
    if ("LIST OF POLLING STATIONS" in full_text or "ANNEXURE-IV" in full_text or "ANNEXURE - IV" in full_text) and "FORM 20" not in full_text and "FINAL RESULT" not in full_text:
        raise NonForm20PDFError(f"{pdf_path.name} is a Polling Station List (not Form 20)")
    if not any(k in full_text for k in ("FORM 20", "FORM-20", "FINAL RESULT", "POLLING", "ELECTORS", "VALID VOTES", "(NOTA)", "NONE OF THE ABOVE", "TENDERED VOTES", "REJECTED VOTES")):
        raise NonForm20PDFError(f"{pdf_path.name} missing Form 20 markers on first 2 pages")
    return parse_ocr_word_pages(pdf_path, pages_words)


NON_FORM20_PREFIXES = ("202401", "201804", "201903", "202201", "1752")


def _process_single_pdf(stem: str, url: str, stage_dir: Path, work_dir: Path) -> dict[str, object]:
    if stem.startswith(NON_FORM20_PREFIXES):
        raise NonForm20PDFError(f"{stem}.pdf matches confirmed non-Form-20 prefix")
    pdf_path = work_dir / f"{stem}.pdf"
    _download_pdf(url, pdf_path)

    ocr = RapidOCR()
    rec = _RecLatinONNX(_find_ocria_dir())
    parsed, row_meta, rot_deg = _extract_pdf_via_anchor_grid(pdf_path, ocr, rec)
    mode = "anchor_rec_latin"
    if parsed is None:
        mode = "rapidocr_fallback"
        parsed = _extract_pdf_fallback(pdf_path, ocr)

    try:
        validate_form20_checksums(parsed)
    except AssertionError:
        if row_meta:
            _save_partial_and_crops(stem, parsed, row_meta, pdf_path, rot_deg, stage_dir)
        raise
    csv_path, json_path = export_form20_outputs(parsed, stage_dir, stem=stem)
    return {"status": "pass", "csv": str(csv_path), "json": str(json_path), "booths": len(parsed.booths), "mode": mode}


def _run_worker(stem: str, url: str, prev_cat: str, stage_dir: Path) -> None:
    utc_now = datetime.now(timezone.utc).isoformat()
    stage_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"f20_g_{stem}_") as tmp:
        work_dir = Path(tmp)
        try:
            res = _process_single_pdf(stem, url, stage_dir, work_dir)
            print(f"PASS {stem} ({res['booths']} booths, {res['mode']})")
        except NonForm20PDFError as exc:
            err_path = stage_dir / f"{stem}_error.json"
            err_path.write_text(
                json.dumps(
                    {
                        "stem": stem,
                        "url": url,
                        "category": "non_form20",
                        "ocr_backend": "AnchorGrid+rec_latin.u8",
                        "error": str(exc),
                        "timestamp_utc": utc_now,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"NON_FORM20 {stem}: {exc}")
        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exc()
            tb_frames = traceback.extract_tb(exc.__traceback__)
            last_f = tb_frames[-1] if tb_frames else None
            err_line = f"{Path(last_f.filename).name}:{last_f.lineno}: {last_f.line}" if last_f else ""
            err_path = stage_dir / f"{stem}_error.json"
            err_path.write_text(
                json.dumps(
                    {
                        "stem": stem,
                        "url": url,
                        "category": prev_cat,
                        "ocr_backend": "AnchorGrid+rec_latin.u8",
                        "error": f"{type(exc).__name__}: {exc}",
                        "error_line": err_line,
                        "traceback": tb,
                        "timestamp_utc": utc_now,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"FAIL {stem}: {type(exc).__name__}: {exc} ({err_line})")


def _commit_staged_results(api: HfApi, stage_dir: Path, shard: int) -> None:
    prefix = f"{FORM20_REPO_PREFIX}/"
    ops: list[object] = []
    passed_stems: list[str] = []
    for p in sorted(stage_dir.glob("*_booths.csv")):
        stem = p.name[: -len("_booths.csv")]
        passed_stems.append(stem)
        ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{p.name}", path_or_fileobj=str(p)))
        summary_p = stage_dir / f"{stem}_summary.json"
        if summary_p.exists():
            ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{summary_p.name}", path_or_fileobj=str(summary_p)))
        ops.append(CommitOperationDelete(path_in_repo=f"{prefix}{stem}_error.json"))
    for err_p in sorted(stage_dir.glob("*_error.json")):
        ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{err_p.name}", path_or_fileobj=str(err_p)))
    partial_dir = stage_dir / "partial"
    if partial_dir.exists():
        for part_p in sorted(partial_dir.iterdir()):
            if part_p.is_file():
                ops.append(CommitOperationAdd(path_in_repo=f"maharashtra/form20_partial/{part_p.name}", path_or_fileobj=str(part_p)))
    if not ops:
        print(f"Shard {shard}: 0 staged operations to commit.")
        return
    for attempt in range(8):
        try:
            api.create_commit(
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                operations=ops,
                commit_message=f"GH AnchorGrid shard {shard} batch ({len(passed_stems)} PASS, {len(list(stage_dir.glob('*_error.json')))} err)",
            )
            print(f"Shard {shard}: committed {len(ops)} ops ({len(passed_stems)} PASS) in 1 HF commit.")
            return
        except Exception as exc:  # noqa: BLE001
            if "429" in str(exc) and attempt < 7:
                wait_s = 600 if attempt >= 2 else 60 * (attempt + 1)
                print(f"Shard {shard}: HF 429 rate limit; retrying commit in {wait_s}s...")
                time.sleep(wait_s)
            else:
                raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Sharded GitHub Actions deskew + anchor-grid + rec_latin.u8 runner.")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--total-shards", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stage-dir", type=str, default="")
    parser.add_argument("--worker-pdf", nargs=3, metavar=("STEM", "URL", "PREV_CAT"))
    args = parser.parse_args()

    if args.worker_pdf:
        _run_worker(args.worker_pdf[0], args.worker_pdf[1], args.worker_pdf[2], Path(args.stage_dir))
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
    print(f"Shard {args.shard}/{args.total_shards}: {len(shard_items)} items (global queue={len(queue)}, passed={len(passed)}, backend=AnchorGrid+rec_latin.u8)")

    if args.dry_run:
        return

    with tempfile.TemporaryDirectory(prefix=f"f20_gshard_{args.shard}_") as stage_tmp:
        stage_dir = Path(stage_tmp)
        for idx, (stem, url, prev_cat) in enumerate(shard_items, start=1):
            if time.monotonic() - start_time >= MAX_SHARD_SECONDS:
                print("Reached 2.5h shard runtime guard; exiting cleanly.")
                break
            print(f"[{idx}/{len(shard_items)}] Processing {stem}...")
            try:
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--stage-dir",
                        str(stage_dir),
                        "--worker-pdf",
                        stem,
                        url,
                        prev_cat,
                    ],
                    timeout=MAX_PDF_SECONDS,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                print(f"TIMEOUT {stem} after {MAX_PDF_SECONDS}s (killed cleanly)")
        _commit_staged_results(api, stage_dir, args.shard)


if __name__ == "__main__":
    main()
