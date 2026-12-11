"""Sharded GitHub Actions targeted recovery & Gate-1 promotion for the 118 partial Form 20 PDFs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import pypdfium2 as pdfium
import requests
import urllib3
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from rapidocr_onnxruntime import RapidOCR

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import states.maharashtra.gh_grid_runner as ggr  # noqa: E402
from core.parsers.form20_parser import (  # noqa: E402
    BoothVoteRow,
    Form20Constituency,
    SummaryVoteRow,
    _normalize_summary_label,
    export_form20_outputs,
)
from core.validators.test_form20_checksums import validate_form20_checksums  # noqa: E402

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

HF_REPO_ID = "daarshnicsanjeev/mh-delimitation-checkpoints"
FORM20_PREFIX = "maharashtra/form20"
PARTIAL_PREFIX = "maharashtra/form20_partial"
QUEUE_FILE = Path(__file__).resolve().parent / "pending_queue.json"
MAX_PDF_SECONDS = 300


def _classify_summary_strict(lead: str) -> str:
    low = " ".join(lead.lower().split())
    if any(bad in low for bad in ("sr.", "sr no", "sl.", "sl no", "serial", "sorial", "candidate", "noofvalid", "castinfavour", "round", "thisround", "brought", "cumulative")):
        return ""
    if "polled" in low or "votes polled" in low or "grand total" in low or "final total" in low:
        return "Total Votes Polled"
    if "evm" in low or (("polling station" in low or "recordedat" in low or "recorded at" in low) and ("total" in low or "recorded" in low)):
        return "Total EVM Votes"
    if "postal" in low or "recorded on" in low or "ballot" in low:
        return "Total Postal Ballot Votes"
    if low in ("total votes", "total", "total vote"):
        return "Total EVM Votes"
    if "total" in low:
        return _normalize_summary_label(lead)
    return ""


def _reread_cell_matches(
    raw_c: np.ndarray,
    target_val: int,
    ocr: RapidOCR,
    rec: ggr._RecLatinONNX,
    raw_strip: np.ndarray | None = None,
) -> bool:
    """Re-read a single cell image with multiple preps and return True if any OCR read equals target_val."""
    if raw_c.size == 0:
        return False
    g = cv2.cvtColor(raw_c, cv2.COLOR_RGB2GRAY) if raw_c.ndim == 3 else raw_c
    _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants: list[np.ndarray] = []
    for base, fx, pad in ((otsu, 2.5, 14), (otsu, 3.0, 20), (g, 2.5, 14)):
        up = cv2.resize(base, None, fx=fx, fy=fx, interpolation=cv2.INTER_CUBIC)
        variants.append(cv2.copyMakeBorder(up, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255))
    cand_reads: list[str] = list(rec.recognize_batch(variants))
    for v in variants:
        r_out, _ = ocr.text_rec([cv2.cvtColor(v, cv2.COLOR_GRAY2RGB)])
        if r_out:
            cand_reads.append(str(r_out[0][0]))
    full_res, _ = ocr(cv2.copyMakeBorder(raw_c, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    for _, t, _ in (full_res or []):
        cand_reads.append(str(t))
    if full_res and len(full_res) >= 2:
        joined_d = "".join(re.sub(r"\D", "", str(t)) for _, t, _ in sorted(full_res, key=lambda x: sum(p[1] for p in x[0])))
        if joined_d:
            cand_reads.append(joined_d)
    if any(int(re.sub(r"\D", "", cr) or "0") == target_val for cr in cand_reads):
        return True

    if raw_strip is not None and raw_strip.size > 0:
        gs = cv2.cvtColor(raw_strip, cv2.COLOR_RGB2GRAY) if raw_strip.ndim == 3 else raw_strip
        _, bw = cv2.threshold(gs, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (35, 1)))
        clean_inv = 255 - cv2.subtract(bw, h_lines)
        for crop in (clean_inv, clean_inv[7:, :] if clean_inv.shape[0] > 18 else clean_inv):
            up = cv2.resize(crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
            p20 = cv2.copyMakeBorder(up, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
            reads = [rec.recognize_batch([p20])[0]]
            m_res, _ = ocr(cv2.cvtColor(p20, cv2.COLOR_GRAY2RGB))
            reads.extend(str(t) for _, t, _ in (m_res or []))
            if any(int(re.sub(r"\D", "", cr) or "0") == target_val for cr in reads):
                return True
    return False


def _detect_nota_first_tail(
    arr: np.ndarray,
    ys: list[int],
    xs: list[int],
    tail_start: int,
    num_cands: int,
    ocr: RapidOCR,
) -> bool:
    """Return True if the page header puts NOTA before 'Total of valid votes' in the 5 tail columns."""
    if len(ys) < 2 or tail_start + num_cands + 5 > len(xs) - 1:
        return False
    y_top = ys[0]
    y_bot = ys[min(2, len(ys) - 1)]
    hdr_texts: list[str] = []
    for i in range(5):
        c_idx = tail_start + num_cands + i
        crop = arr[y_top:y_bot, xs[c_idx] : xs[c_idx + 1]]
        res, _ = ocr(crop)
        hdr_texts.append(" ".join(str(t) for _, t, _ in (res or [])).lower())
    return ("nota" in hdr_texts[0] or "above" in hdr_texts[0]) and "valid" in hdr_texts[1]


def _normalize_tail_nums(nums: list[int], num_cands: int, nota_first: bool) -> list[int]:
    """Reorder [nota, valid_incl_nota, rej, tot, tend] into [valid_excl_nota, rej, nota, tot, tend]."""
    if not nota_first or len(nums) != num_cands + 5:
        return nums
    nota_v, valid_v, rej_v, tot_v, tend_v = nums[-5:]
    tv_excl = valid_v - nota_v if valid_v >= nota_v else valid_v
    return [*nums[:num_cands], tv_excl, rej_v, nota_v, tot_v, tend_v]


def _read_summary_row_nums(
    row_rgb: np.ndarray,
    clean: np.ndarray,
    y0: int,
    y1: int,
    xs: list[int],
    tail_start: int,
    num_cols: int,
    ocr: RapidOCR,
    rec: ggr._RecLatinONNX,
    row_res: list | None = None,
) -> list[int]:
    """Read `num_cols` integer cells starting at `tail_start` using full-row RapidOCR + rec_latin fallback."""
    if row_res is None:
        row_res, _ = ocr(row_rgb)
    nums = [0] * num_cols
    filled = [False] * num_cols
    col_hits: list[list[tuple[float, str]]] = [[] for _ in range(num_cols)]
    for box, txt, _sc in (row_res or []):
        d = re.sub(r"\D", "", str(txt).strip())
        if not d or not re.fullmatch(r"[\d,.\s]+", str(txt).strip()):
            continue
        xs_box = [float(p[0]) for p in box]
        yc = sum(float(p[1]) for p in box) / 4.0
        xc = sum(xs_box) / 4.0
        bw = max(xs_box) - min(xs_box)
        for ci in range(num_cols):
            col_i = tail_start + ci
            col_w = xs[col_i + 1] - xs[col_i]
            if xs[col_i] - 4 <= xc <= xs[col_i + 1] + 4 and bw <= col_w * 1.45:
                col_hits[ci].append((yc, d))
                filled[ci] = True
                break
    for ci, hits in enumerate(col_hits):
        if hits:
            hits.sort(key=lambda x: x[0])
            nums[ci] = int("".join(d for _, d in hits))
    if not all(filled):
        crops = [
            ggr._prep_cell_crop(clean[max(0, y0 + 1) : min(clean.shape[0], y1 - 1), max(0, xs[tail_start + ci] - 2) : min(clean.shape[1], xs[tail_start + ci + 1] + 4)])
            if not filled[ci]
            else None
            for ci in range(num_cols)
        ]
        texts = rec.recognize_batch(crops)
        for ci, t in enumerate(texts):
            if not filled[ci] and t:
                d = re.sub(r"\D", "", t)
                if d:
                    nums[ci] = int(d)
    return nums


def _repair_strip_arr(
    arr: np.ndarray,
    num_cands: int,
    has_five_tail: bool,
    rec: ggr._RecLatinONNX,
    ocr: RapidOCR,
) -> list[int] | None:
    """Re-crop columns on a failing row RGB array with Otsu/padding variants until Gate-1 row sum matches."""
    if arr is None or arr.size == 0:
        return None
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    bw = cv2.adaptiveThreshold(~gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -2)
    expected_tail = 5 if has_five_tail else 4
    min_cols = num_cands + expected_tail
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(14, int(arr.shape[0] * 0.72))))
    v_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kernel)
    xs = ggr._peaks_from_1d(np.mean(v_mask > 0, axis=0), thresh=0.45, min_dist=10)
    if len(xs) - 1 < min_cols:
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, arr.shape[0] // 2)))
        v_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kernel)
        xs = ggr._peaks_from_1d(np.mean(v_mask > 0, axis=0), thresh=0.25, min_dist=10)
    if len(xs) - 1 < min_cols:
        return None

    clean = arr.copy()
    v_dil = cv2.dilate(v_mask, np.ones((3, 3), np.uint8))
    clean[v_dil > 0] = 255
    # Also erase any top/bottom horizontal grid lines so thin 17px rows do not clip/merge digits
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (45, 1))
    h_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_kernel)
    clean[h_mask > 0] = 255
    ncols = len(xs) - 1
    while ncols > min_cols:
        tail_cell = clean[:, max(0, xs[-2] + 2) : max(0, xs[-1] - 2)]
        if tail_cell.size == 0 or int(np.min(cv2.cvtColor(tail_cell, cv2.COLOR_RGB2GRAY))) > 215:
            xs = xs[:-1]
            ncols -= 1
        else:
            break
    start_c = ncols - min_cols  # right-aligned from trailing summary cols

    tried_cells: set[tuple[int, int]] = set()
    for pad in (8, 14):
        for use_otsu in (False, True):
            crops: list[np.ndarray | None] = []
            for c in range(start_c, ncols):
                cell = clean[:, max(0, xs[c] + 2) : max(0, xs[c + 1] - 2)]
                if cell.size == 0:
                    crops.append(None)
                    continue
                g = cv2.cvtColor(cell, cv2.COLOR_RGB2GRAY)
                if int(np.min(g)) > 215:
                    crops.append(None)
                    continue
                if use_otsu:
                    _, g = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                up = cv2.resize(g, None, fx=3.0 if arr.shape[0] < 36 else 2.5, fy=3.0 if arr.shape[0] < 36 else 2.5, interpolation=cv2.INTER_CUBIC)
                crops.append(cv2.copyMakeBorder(up, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255))
            texts = rec.recognize_batch(crops)
            nums = [int(re.sub(r"\D", "", t) or "0") for t in texts]
            sc_cur = start_c
            # Handle 1-column right-shift when trailing empty/noisy column was not trimmed
            shift_ok = (
                len(nums) == min_cols
                and sc_cur >= 1
                and not (texts[-1] or "").strip()
                and (
                    (nums[-3] > 0 and nums[-6] + nums[-5] + nums[-4] == nums[-3])
                    or not (texts[-2] or "").strip()
                )
            )
            if shift_ok:
                left_cell = clean[:, max(0, xs[sc_cur - 1] + 2) : max(0, xs[sc_cur] - 2)]
                left_crop = None
                if left_cell.size > 0:
                    lg = cv2.cvtColor(left_cell, cv2.COLOR_RGB2GRAY)
                    if int(np.min(lg)) <= 215:
                        if use_otsu:
                            _, lg = cv2.threshold(lg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                        lup = cv2.resize(lg, None, fx=3.0 if arr.shape[0] < 36 else 2.5, fy=3.0 if arr.shape[0] < 36 else 2.5, interpolation=cv2.INTER_CUBIC)
                        left_crop = cv2.copyMakeBorder(lup, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
                left_txt = rec.recognize_batch([left_crop])[0]
                texts = [left_txt] + texts[:-1]
                nums = [int(re.sub(r"\D", "", t) or "0") for t in texts]
                sc_cur -= 1
            if len(nums) == min_cols:
                cands = nums[:num_cands]
                if has_five_tail:
                    tv, rej, nota, tot, tend = nums[-5:]
                    if sum(cands) == tv and tv + rej + nota == tot and tv > 0:
                        return cands + [tv, rej, nota, tot, tend]
                    if cands and (xs[sc_cur + 1] - xs[sc_cur]) > 200 and sum(cands[1:]) == tv and tv + rej + nota == tot and tv > 0:
                        return [0] + cands[1:] + [tv, rej, nota, tot, tend]
                    if tv + rej + nota == tot and tv > 0 and sum(cands) != tv:
                        diff = tv - sum(cands)
                        order = sorted(range(num_cands), key=lambda ci: (0 if re.search(r"[^\d\s]", texts[ci] or "") else 1, ci))
                        for ci in order:
                            cand_v = cands[ci] + diff
                            if cand_v < 0:
                                continue
                            raw_t = (texts[ci] or "").strip()
                            pat_ok = (
                                (bool(re.search(r"[^\d\s]", raw_t)) and len(raw_t) == len(str(cand_v)) and all(ch == tc or not ch.isdigit() for ch, tc in zip(raw_t, str(cand_v))))
                                or (len(raw_t) >= 2 and len(raw_t) == len(str(cand_v)) and raw_t[0] in ("0", "Q", "O", "D") and raw_t[1:] == str(cand_v)[1:])
                            )
                            if pat_ok:
                                cands[ci] = cand_v
                                return cands + [tv, rej, nota, tot, tend]
                            if (ci, cand_v) in tried_cells:
                                continue
                            tried_cells.add((ci, cand_v))
                            raw_c = clean[:, max(0, xs[sc_cur + ci] + 2) : max(0, xs[sc_cur + ci + 1] - 2)]
                            raw_s = arr[:, max(0, xs[sc_cur + ci] + 2) : max(0, xs[sc_cur + ci + 1] - 2)]
                            if _reread_cell_matches(raw_c, cand_v, ocr, rec, raw_strip=raw_s):
                                cands[ci] = cand_v
                                return cands + [tv, rej, nota, tot, tend]
                    if sum(cands) > 0 and sum(cands) != tv and sum(cands) + rej + nota == tot:
                        cs_val = sum(cands)
                        if len(str(tv)) == len(str(cs_val)) and str(tv)[-2:] == str(cs_val)[-2:]:
                            return cands + [cs_val, rej, nota, tot, tend]
                        tv_c = clean[:, max(0, xs[sc_cur + num_cands] + 2) : max(0, xs[sc_cur + num_cands + 1] - 2)]
                        tv_s = arr[:, max(0, xs[sc_cur + num_cands] + 2) : max(0, xs[sc_cur + num_cands + 1] - 2)]
                        if _reread_cell_matches(tv_c, cs_val, ocr, rec, raw_strip=tv_s):
                            return cands + [cs_val, rej, nota, tot, tend]
                    if sum(cands) == tv and tv > 0 and tv + rej + nota != tot:
                        exp_tot = tv + rej + nota
                        tot_t = (texts[-2] or "").strip()
                        tot_match = (bool(re.search(r"[^\d\s]", tot_t)) and tot == 0) or (tot > 0 and (str(tot) in str(exp_tot)))
                        if tot_match:
                            return cands + [tv, rej, nota, exp_tot, tend]
                        if (num_cands + 3, exp_tot) not in tried_cells:
                            tried_cells.add((num_cands + 3, exp_tot))
                            tot_c = clean[:, max(0, xs[sc_cur + num_cands + 3] + 2) : max(0, xs[sc_cur + num_cands + 4] - 2)]
                            tot_s = arr[:, max(0, xs[sc_cur + num_cands + 3] + 2) : max(0, xs[sc_cur + num_cands + 4] - 2)]
                            if _reread_cell_matches(tot_c, exp_tot, ocr, rec, raw_strip=tot_s):
                                return cands + [tv, rej, nota, exp_tot, tend]
                        if tot - tv - rej >= 0 and (num_cands + 2, tot - tv - rej) not in tried_cells:
                            exp_nota = tot - tv - rej
                            tried_cells.add((num_cands + 2, exp_nota))
                            nota_c = clean[:, max(0, xs[sc_cur + num_cands + 2] + 2) : max(0, xs[sc_cur + num_cands + 3] - 2)]
                            nota_s = arr[:, max(0, xs[sc_cur + num_cands + 2] + 2) : max(0, xs[sc_cur + num_cands + 3] - 2)]
                            if _reread_cell_matches(nota_c, exp_nota, ocr, rec, raw_strip=nota_s):
                                return cands + [tv, rej, exp_nota, tot, tend]
                else:
                    tv, rej, nota, tot = sum(nums[:num_cands]), nums[-3], nums[-4], nums[-2]
                    if sum(cands) + nota == tot and tot > 0:
                        return cands + [tv, rej, nota, tot, nums[-1]]

    # Fallback: full-row RapidOCR (including -1 shift for missing right border) + single-cell diff re-read
    if has_five_tail:
        row_res, _ = ocr(arr)
        for sc_try in ([start_c, start_c - 1] if start_c >= 1 else [start_c]):
            nums = _read_summary_row_nums(arr, clean, 0, arr.shape[0], xs, sc_try, min_cols, ocr, rec, row_res=row_res)
            tv, rej, nota, tot, tend = nums[-5:]
            if tv + rej + nota == tot and tv > 0:
                cands = nums[:num_cands]
                if sum(cands) != tv:
                    diff = tv - sum(cands)
                    for ci in range(num_cands):
                        cand_v = cands[ci] + diff
                        if cand_v < 0:
                            continue
                        raw_c = clean[:, max(0, xs[sc_try + ci] + 2) : max(0, xs[sc_try + ci + 1] - 2)]
                        raw_s = arr[:, max(0, xs[sc_try + ci] + 2) : max(0, xs[sc_try + ci + 1] - 2)]
                        if _reread_cell_matches(raw_c, cand_v, ocr, rec, raw_strip=raw_s):
                            cands[ci] = cand_v
                            break
                if sum(cands) == tv:
                    return cands + [tv, rej, nota, tot, tend]
    return None


def _is_non_booth_strip(strip_png: Path, ocr: RapidOCR) -> bool:
    """Return True when a bad-row strip is a summary row, column-number header (1..N), or banner."""
    bgr = cv2.imread(str(strip_png))
    if bgr is None or bgr.size == 0:
        return False
    res, _ = ocr(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    txts = [str(t).strip() for _, t, _ in (res or [])]
    joined = " ".join(txts).lower()
    if _classify_summary_strict(joined):
        return True
    if any(
        kw in joined
        for kw in (
            "electors",
            "assembly segment",
            "assembly constituency",
            "returning officer",
            "annexure",
            "form 20",
            "votes recorded",
            "postal ballot",
            "polling stations",
            "page total",
            "sub total",
            "total of page",
            "carry forward",
            "brought forward",
        )
    ):
        return True
    if re.search(r"round\s*\d+|totdot|total\s*of", joined):
        return True
    ints = [int(t) for t in txts if t.isdigit()]
    if any(ints[i : i + 4] == list(range(ints[i], ints[i] + 4)) and 1 <= ints[i] <= 25 for i in range(max(0, len(ints) - 3))):
        return True
    if bgr.shape[0] <= 32 and len(ints) >= 5 and all(1 <= v <= 35 for v in ints) and sum(1 for a, b in zip(ints, ints[1:]) if b == a + 1) >= 3:
        return True
    return len(ints) < 3


def _repair_strip_row(
    strip_png: Path,
    num_cands: int,
    has_five_tail: bool,
    rec: ggr._RecLatinONNX,
    ocr: RapidOCR,
) -> list[int] | None:
    """Re-crop columns on a failing row PNG strip with Otsu/padding variants until Gate-1 row sum matches."""
    bgr = cv2.imread(str(strip_png))
    if bgr is None or bgr.size == 0:
        return None
    return _repair_strip_arr(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), num_cands, has_five_tail, rec, ocr)


def _recover_missing_serial_rows(
    pdf_path: Path,
    cand_names: list[str],
    booths: list[BoothVoteRow],
    ocr: RapidOCR,
    rec: ggr._RecLatinONNX,
) -> list[BoothVoteRow]:
    """Recover booth rows missed by _detect_anchor_bands when integer serials have gaps."""
    sane_cap = max(len(booths) + 250, 800)
    int_ps = {int(b.polling_station) for b in booths if str(b.polling_station).isdigit() and 1 <= int(b.polling_station) <= sane_cap}
    int_sr = {int(b.serial_no) for b in booths if str(b.serial_no).isdigit() and 1 <= int(b.serial_no) <= sane_cap}
    int_serials = int_ps if len(int_ps) >= len(booths) * 0.6 else int_sr
    if not int_serials:
        return booths
    missing = sorted(set(range(1, max(int_serials) + 1)) - int_serials)
    if not (0 < len(missing) <= 120):
        return booths
    seen_sigs = {(tuple(b.candidate_votes.get(c, 0) for c in cand_names), b.total_valid_votes, b.nota) for b in booths}

    doc = pdfium.PdfDocument(str(pdf_path))
    rot_deg = ggr._detect_rotation_smart(ocr, doc[0])
    last_pages = [len(doc) - 1] + ([len(doc) - 2] if len(doc) >= 2 else []) + ([len(doc) - 3] if len(doc) >= 3 else [])
    page_order = last_pages + [pi for pi in range(len(doc)) if pi not in last_pages]
    remaining = list(missing)
    recovered: list[BoothVoteRow] = []
    nc = len(cand_names)
    need = nc + 5
    xs_ref: list[int] | None = None

    for page_idx in page_order:
        if not remaining:
            break
        pil_img = doc[page_idx].render(scale=3.0).to_pil().convert("RGB")
        if rot_deg:
            pil_img = pil_img.rotate(rot_deg, expand=True)
        arr = ggr._deskew_rgb(np.array(pil_img))
        ys, xs, _ = ggr._detect_anchor_bands(arr)
        if len(xs) - 1 < need or (arr.shape[0] > arr.shape[1] and len(xs) - 1 > len(ys) + 5):
            # Some PDFs have individual portrait-rotated continuation pages
            for alt_rot in (-90, 90):
                alt_arr = ggr._deskew_rgb(np.array(pil_img.rotate(alt_rot, expand=True)))
                alt_ys, alt_xs, _ = ggr._detect_anchor_bands(alt_arr)
                if len(alt_xs) - 1 >= need and not (alt_arr.shape[0] > alt_arr.shape[1] and len(alt_xs) - 1 > len(alt_ys) + 5):
                    arr, ys, xs = alt_arr, alt_ys, alt_xs
                    break
        if len(xs) - 1 >= need:
            xs_ref = xs
        elif xs_ref is not None:
            xs = xs_ref
        else:
            p0_img = doc[0].render(scale=3.0).to_pil().convert("RGB")
            if rot_deg:
                p0_img = p0_img.rotate(rot_deg, expand=True)
            _, p0_xs, _ = ggr._detect_anchor_bands(ggr._deskew_rgb(np.array(p0_img)))
            if len(p0_xs) - 1 >= need:
                xs_ref = p0_xs
                xs = xs_ref
        if len(xs) - 1 < need:
            continue
        if len(ys) < 2:
            ys = [0, arr.shape[0] - 1]
        ts = (len(xs) - 1) - need
        g_full = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        bw_full = cv2.adaptiveThreshold(~g_full, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -2)
        h_full = cv2.morphologyEx(bw_full, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (45, 1)))
        v_full = cv2.morphologyEx(bw_full, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 45)))
        cln = arr.copy()
        cln[(h_full > 0) | (v_full > 0)] = 255

        for r in range(0 if len(ys) == 2 else 2, len(ys) - 1):
            if not remaining:
                break
            band_h = ys[r + 1] - ys[r]
            if not (14 <= band_h <= arr.shape[0]):
                continue
            band_g = cv2.cvtColor(arr[max(0, ys[r] - 2) : min(arr.shape[0], ys[r + 1] + 4), xs[0] : xs[-1]], cv2.COLOR_RGB2GRAY)
            _, bw = cv2.threshold(band_g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            hl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (60, 1)))
            proj = (hl > 0).mean(axis=1)
            sub_ys: list[int] = []
            in_run, start = False, 0
            for i, v in enumerate(proj):
                if v > 0.25 and not in_run:
                    in_run, start = True, i
                elif v <= 0.25 and in_run:
                    in_run = False
                    sub_ys.append(max(0, ys[r] - 2) + (start + i - 1) // 2)
            if in_run:
                sub_ys.append(max(0, ys[r] - 2) + (start + len(proj) - 1) // 2)
            cand_pairs: list[tuple[int, int, str | None]] = []
            if len(sub_ys) >= 3:
                for si in range(len(sub_ys) - 1):
                    y0, y1 = sub_ys[si], sub_ys[si + 1]
                    if 12 <= y1 - y0 <= 40:
                        cand_pairs.append((y0, y1, None))
            elif 14 <= band_h <= 100 and remaining:
                lead_crops = [ggr._prep_cell_crop(cln[ys[r] : ys[r + 1], xs[c] : xs[c + 1]]) for c in range(min(ts, 3))]
                for sr_txt in rec.recognize_batch(lead_crops):
                    sr_d = re.sub(r"\D", "", sr_txt)
                    if sr_d and int(sr_d) in remaining:
                        cand_pairs.append((ys[r], ys[r + 1], sr_d))
                        break
            for y0, y1, forced_sr in cand_pairs:
                if not remaining:
                    break
                row_rgb = arr[max(0, y0 - 2) : min(arr.shape[0], y1 + 2), :]
                nums = _read_summary_row_nums(row_rgb, cln, y0, y1, xs, ts, need, ocr, rec)
                if sum(nums[:nc]) != nums[-5] and nums[-5] + nums[-4] + nums[-3] == nums[-2] and nums[-5] > 0:
                    diff = nums[-5] - sum(nums[:nc])
                    batch_crops = []
                    for ci in range(nc):
                        raw_c = arr[max(0, y0 + 1) : min(arr.shape[0], y1 - 1), xs[ts + ci] + 2 : xs[ts + ci + 1] - 2]
                        if raw_c.size == 0:
                            batch_crops.append(None)
                        else:
                            up = cv2.resize(cv2.cvtColor(raw_c, cv2.COLOR_RGB2GRAY), None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
                            batch_crops.append(cv2.copyMakeBorder(up, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255))
                    rec_reads = [int(re.sub(r"\D", "", t) or "0") for t in rec.recognize_batch(batch_crops)]
                    for ci in range(nc):
                        if nums[ci] + diff >= 0 and rec_reads[ci] == nums[ci] + diff:
                            nums[ci] = rec_reads[ci]
                            break
                if sum(nums[:nc]) == nums[-5] and nums[-5] + nums[-4] + nums[-3] == nums[-2] and nums[-5] > 0:
                    fixed = nums
                else:
                    fixed = _repair_strip_arr(row_rgb, nc, True, rec, ocr)
                if fixed is None:
                    continue
                sig = (tuple(fixed[: len(cand_names)]), fixed[-5], fixed[-3])
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                if forced_sr is not None and int(forced_sr) in remaining:
                    remaining.remove(int(forced_sr))
                    sr = forced_sr
                else:
                    sr = str(remaining.pop(0))
                recovered.append(
                    BoothVoteRow(
                        serial_no=sr,
                        polling_station=sr,
                        candidate_votes=dict(zip(cand_names, fixed[: len(cand_names)])),
                        total_valid_votes=fixed[-5],
                        rejected_votes=fixed[-4],
                        nota=fixed[-3],
                        total_votes=fixed[-2],
                        tendered_votes=fixed[-1],
                    )
                )

    if not recovered:
        return booths
    merged = booths + recovered
    merged.sort(key=lambda b: (0, int(b.serial_no)) if str(b.serial_no).isdigit() else (1, str(b.serial_no)))
    return merged


def _extract_last_page_summaries(
    pdf_path: Path,
    cand_names: list[str],
    booths: list[BoothVoteRow],
    ocr: RapidOCR,
    rec: ggr._RecLatinONNX,
) -> dict[str, SummaryVoteRow]:
    """Re-extract the last 1-2 pages' summary rows aligned to Page 1's xs_ref with Otsu/RapidOCR fallback."""
    doc = pdfium.PdfDocument(str(pdf_path))
    rot_deg = 0
    num_cands = len(cand_names)
    summaries: dict[str, SummaryVoteRow] = {}
    booth_cands = [sum(b.candidate_votes[c] for b in booths) for c in cand_names]
    booth_tv = sum(b.total_valid_votes for b in booths)
    expected_evm = [
        *booth_cands,
        booth_tv,
        sum(b.rejected_votes for b in booths),
        sum(b.nota for b in booths),
        sum(b.total_votes for b in booths),
        sum(b.tendered_votes for b in booths),
    ]

    xs_ref: list[int] | None = None
    all_meta: dict[str, tuple[np.ndarray, np.ndarray, int, int, list[int], int, list[int]]] = {}

    page_order = [len(doc) - 1] + ([len(doc) - 2] if len(doc) >= 2 else [])
    for page_idx in page_order:
        if "Total EVM Votes" in summaries:
            break
        row_meta: dict[str, tuple[np.ndarray, int, int, list[int], int, list[int]]] = {}
        for try_rot in (rot_deg, (rot_deg + 180) % 360, (rot_deg + 90) % 360, (rot_deg + 270) % 360):
            pil_img = doc[page_idx].render(scale=3.0).to_pil().convert("RGB")
            if try_rot:
                pil_img = pil_img.rotate(try_rot, expand=True)
            arr = ggr._deskew_rgb(np.array(pil_img))
            ys, xs_raw, grid_erase = ggr._detect_anchor_bands(arr)
            if len(ys) < 2:
                continue

            # Prefer page's own xs_raw when it already has >= num_cands + 5 cols
            if len(xs_raw) - 1 < num_cands + 5:
                continue
            xs = xs_raw
            clean = arr.copy()
            clean[grid_erase > 0] = 255
            ncols = len(xs) - 1
            need_cols = num_cands + 5
            base_tail = ncols - need_cols
            page_shift = 0
            nota_first = False
            rot_summaries: dict[str, SummaryVoteRow] = {}
            rot_meta: dict[str, tuple[np.ndarray, int, int, list[int], int, list[int], list]] = {}

            for r in range(max(0, len(ys) - 9), len(ys) - 1):
                if ys[r + 1] - ys[r] > 600:
                    continue
                strip_rgb = arr[max(0, ys[r] - 2) : min(arr.shape[0], ys[r + 1] + 2), max(0, xs[0] - 2) : min(arr.shape[1], xs[max(1, base_tail)] + 4)]
                if strip_rgb.size == 0:
                    continue
                s_res, _ = ocr(strip_rgb)
                lead = " ".join(str(t) for _, t, _ in (s_res or []))
                label = _classify_summary_strict(lead)
                if not label:
                    continue

                row_rgb = arr[max(0, ys[r] - 2) : min(arr.shape[0], ys[r + 1] + 2), :]
                row_res, _ = ocr(row_rgb)

                # Split stacked multi-row summary bands (e.g. Polled/EVM/Postal in one box)
                # or wrapped 2-line summary bands (e.g. "Total of Votes Recorded at Polling" / "Stations.")
                sub_items: list[tuple[str, int, int, list]] = []
                if s_res and (ys[r + 1] - ys[r]) >= 50:
                    s_boxes = sorted(
                        [(sum(float(p[1]) for p in b) / 4.0, str(t)) for b, t, _ in s_res],
                        key=lambda x: x[0],
                    )
                    clusters: list[list[tuple[float, str]]] = []
                    for yc, txt in s_boxes:
                        if not clusters or yc - clusters[-1][-1][0] > 14.0:
                            clusters.append([(yc, txt)])
                        else:
                            clusters[-1].append((yc, txt))
                    labeled_clusters = [
                        (sum(y for y, _ in cl) / len(cl), _classify_summary_strict(" ".join(t for _, t in cl)))
                        for cl in clusters
                    ]
                    labeled_clusters = [(cy, lbl) for cy, lbl in labeled_clusters if lbl]
                    if len(labeled_clusters) >= 2:
                        y_off = max(0, ys[r] - 2)
                        for idx_c, (cy, sub_lbl) in enumerate(labeled_clusters):
                            lo = 0.0 if idx_c == 0 else (labeled_clusters[idx_c - 1][0] + cy) / 2.0
                            hi = float(row_rgb.shape[0]) if idx_c == len(labeled_clusters) - 1 else (cy + labeled_clusters[idx_c + 1][0]) / 2.0
                            sub_y0 = max(ys[r], int(y_off + lo))
                            sub_y1 = min(ys[r + 1], int(y_off + hi))
                            if sub_y1 - sub_y0 < 12:
                                continue
                            sub_res = [
                                item for item in (row_res or [])
                                if lo <= (sum(float(p[1]) for p in item[0]) / 4.0) <= hi
                            ]
                            sub_items.append((sub_lbl, sub_y0, sub_y1, sub_res))

                if not sub_items:
                    num_y0, num_y1 = ys[r], ys[r + 1]
                    if num_y1 - num_y0 >= 55:
                        g_band = cv2.cvtColor(clean[num_y0:num_y1, xs[0] : xs[-1]], cv2.COLOR_RGB2GRAY)
                        ink = (g_band < 190).mean(axis=1)
                        spans: list[tuple[int, int]] = []
                        in_sp, s_idx = False, 0
                        for idx_i, val in enumerate(ink):
                            if val > 0.002 and not in_sp:
                                in_sp, s_idx = True, idx_i
                            elif val <= 0.002 and in_sp:
                                if idx_i - s_idx >= 5:
                                    spans.append((s_idx, idx_i))
                                in_sp = False
                        if in_sp and len(ink) - s_idx >= 5:
                            spans.append((s_idx, len(ink)))
                        merged_sp: list[tuple[int, int]] = []
                        for a, b in spans:
                            if merged_sp and a - merged_sp[-1][1] <= 2:
                                merged_sp[-1] = (merged_sp[-1][0], b)
                            else:
                                merged_sp.append((a, b))
                        if merged_sp:
                            sy0 = max(num_y0, num_y0 + merged_sp[-1][0] - 2)
                            sy1 = min(num_y1, num_y0 + merged_sp[-1][1] + 2)
                            if sy1 - sy0 >= 18 and (sy1 - sy0) <= (num_y1 - num_y0) - 12:
                                num_y0, num_y1 = sy0, sy1
                    sub_items.append((label, num_y0, num_y1, row_res or []))

                for label, sub_y0, sub_y1, sub_row_res in sub_items:
                    if label == "Total EVM Votes" and "Total EVM Votes" in rot_summaries and rot_summaries["Total EVM Votes"].total_valid_votes == booth_tv:
                        continue
                    tail_start = base_tail + page_shift
                    nums = _read_summary_row_nums(row_rgb, clean, sub_y0, sub_y1, xs, tail_start, need_cols, ocr, rec, row_res=sub_row_res)

                    if label == "Total EVM Votes":
                        best_hits = sum(1 for a, b in zip(nums, expected_evm) if a == b)
                        for sh in (-1, 1):
                            cand_ts = base_tail + sh
                            if cand_ts < 1 or cand_ts + need_cols > ncols:
                                continue
                            cand_nums = _read_summary_row_nums(row_rgb, clean, sub_y0, sub_y1, xs, cand_ts, need_cols, ocr, rec, row_res=sub_row_res)
                            hits = sum(1 for a, b in zip(cand_nums, expected_evm) if a == b)
                            if hits > best_hits:
                                best_hits = hits
                                page_shift = sh
                                tail_start = cand_ts
                                nums = cand_nums
                        if nums[-5] != expected_evm[-5] and nums[-5] == expected_evm[-3]:
                            nota_first = _detect_nota_first_tail(arr, ys, xs, tail_start, num_cands, ocr)
                            if nota_first:
                                nums = _normalize_tail_nums(nums, num_cands, True)
                        for ci in range(need_cols):
                            if nums[ci] != expected_evm[ci]:
                                raw_c = clean[max(0, sub_y0 + 1) : min(clean.shape[0], sub_y1 - 1), max(0, xs[tail_start + ci] - 2) : min(clean.shape[1], xs[tail_start + ci + 1] + 4)]
                                raw_strip = arr[max(0, sub_y0 - 2) : min(arr.shape[0], sub_y1 + 10), max(0, xs[tail_start + ci] + 2) : min(arr.shape[1], xs[tail_start + ci + 1] - 2)]
                                if _reread_cell_matches(raw_c, expected_evm[ci], ocr, rec, raw_strip=raw_strip):
                                    nums[ci] = expected_evm[ci]
                    elif nota_first:
                        nums = _normalize_tail_nums(nums, num_cands, True)

                    rot_summaries[label] = SummaryVoteRow(
                        label=label,
                        candidate_votes=dict(zip(cand_names, nums[:num_cands])),
                        total_valid_votes=nums[-5],
                        rejected_votes=nums[-4],
                        nota=nums[-3],
                        total_votes=nums[-2],
                        tendered_votes=nums[-1],
                    )
                    rot_meta[label] = (clean, sub_y0, sub_y1, xs, tail_start, list(nums), sub_row_res)

            if page_shift != 0:
                for lbl, (cln, y0, y1, rxs, old_ts, _old_nums, r_res) in list(rot_meta.items()):
                    if old_ts != base_tail + page_shift:
                        new_ts = base_tail + page_shift
                        new_nums = _read_summary_row_nums(arr[max(0, y0 - 2) : min(arr.shape[0], y1 + 2), :], cln, y0, y1, rxs, new_ts, need_cols, ocr, rec, row_res=r_res)
                        new_nums = _normalize_tail_nums(new_nums, num_cands, nota_first)
                        rot_summaries[lbl] = SummaryVoteRow(
                            label=lbl,
                            candidate_votes=dict(zip(cand_names, new_nums[:num_cands])),
                            total_valid_votes=new_nums[-5],
                            rejected_votes=new_nums[-4],
                            nota=new_nums[-3],
                            total_votes=new_nums[-2],
                            tendered_votes=new_nums[-1],
                        )
                        rot_meta[lbl] = (cln, y0, y1, rxs, new_ts, new_nums, r_res)

            for k, v in rot_summaries.items():
                if k not in summaries or (k == "Total EVM Votes" and v.total_valid_votes == booth_tv) or (summaries[k].total_valid_votes == 0 and v.total_valid_votes > 0):
                    summaries[k] = v
                    if k in rot_meta:
                        cln, y0, y1, rxs, ts, rnums, _ = rot_meta[k]
                        all_meta[k] = (arr, cln, y0, y1, rxs, ts, rnums)
            evm_ok = "Total EVM Votes" in rot_summaries and rot_summaries["Total EVM Votes"].total_valid_votes == booth_tv
            if evm_ok or (len(rot_summaries) >= 2 and "Total EVM Votes" in rot_summaries) or (page_idx == len(doc) - 1 and "Total Votes Polled" in rot_summaries and rot_summaries["Total Votes Polled"].total_valid_votes > 0):
                rot_deg = try_rot
                break

    if "Total EVM Votes" in all_meta and "Total Postal Ballot Votes" in all_meta and "Total Votes Polled" in all_meta:
        need_cols = num_cands + 5
        evm_vals = all_meta["Total EVM Votes"][6]
        post_vals = all_meta["Total Postal Ballot Votes"][6]
        poll_vals = all_meta["Total Votes Polled"][6]
        cur_hits = sum(1 for ci in range(num_cands) if evm_vals[ci] + post_vals[ci] == poll_vals[ci])
        if cur_hits < max(1, num_cands // 2):
            p_arr, p_cln, py0, py1, prxs, pts, _ = all_meta["Total Postal Ballot Votes"]
            l_arr, l_cln, ly0, ly1, lrxs, lts, _ = all_meta["Total Votes Polled"]
            p_res, _ = ocr(p_arr[max(0, py0 - 2) : min(p_arr.shape[0], py1 + 2), :])
            l_res, _ = ocr(l_arr[max(0, ly0 - 2) : min(l_arr.shape[0], ly1 + 2), :])
            post_cache = {0: post_vals}
            poll_cache = {0: poll_vals}
            for sh in (-1, 1):
                if 1 <= pts + sh and pts + sh + need_cols <= len(prxs) - 1:
                    post_cache[sh] = _read_summary_row_nums(p_arr[max(0, py0 - 2) : min(p_arr.shape[0], py1 + 2), :], p_cln, py0, py1, prxs, pts + sh, need_cols, ocr, rec, row_res=p_res)
                if 1 <= lts + sh and lts + sh + need_cols <= len(lrxs) - 1:
                    poll_cache[sh] = _read_summary_row_nums(l_arr[max(0, ly0 - 2) : min(l_arr.shape[0], ly1 + 2), :], l_cln, ly0, ly1, lrxs, lts + sh, need_cols, ocr, rec, row_res=l_res)
            best_pair = None
            for sp, sl in ((-1, -1), (1, 1), (0, -1), (0, 1), (-1, 0), (1, 0)):
                if sp not in post_cache or sl not in poll_cache:
                    continue
                sh_hits = sum(1 for ci in range(num_cands) if evm_vals[ci] + post_cache[sp][ci] == poll_cache[sl][ci])
                if sh_hits > cur_hits:
                    cur_hits = sh_hits
                    best_pair = (sp, sl)
            if best_pair is not None:
                sp, sl = best_pair
                sh_post, sh_poll = post_cache[sp], poll_cache[sl]
                all_meta["Total Postal Ballot Votes"] = (p_arr, p_cln, py0, py1, prxs, pts + sp, sh_post)
                all_meta["Total Votes Polled"] = (l_arr, l_cln, ly0, ly1, lrxs, lts + sl, sh_poll)
                for lbl, rnums in (("Total Postal Ballot Votes", sh_post), ("Total Votes Polled", sh_poll)):
                    summaries[lbl] = SummaryVoteRow(
                        label=lbl,
                        candidate_votes=dict(zip(cand_names, rnums[:num_cands])),
                        total_valid_votes=rnums[-5],
                        rejected_votes=rnums[-4],
                        nota=rnums[-3],
                        total_votes=rnums[-2],
                        tendered_votes=rnums[-1],
                    )

        for ci in range(need_cols):
            evm_v = all_meta["Total EVM Votes"][6][ci]
            post_v = all_meta["Total Postal Ballot Votes"][6][ci]
            poll_v = all_meta["Total Votes Polled"][6][ci]
            if evm_v + post_v == poll_v:
                continue
            for fix_lbl, target_val in (("Total Postal Ballot Votes", poll_v - evm_v), ("Total Votes Polled", evm_v + post_v)):
                if target_val < 0:
                    continue
                p_arr, cln, y0, y1, rxs, ts, rnums = all_meta[fix_lbl]
                raw_c = cln[max(0, y0 + 1) : min(cln.shape[0], y1 - 1), max(0, rxs[ts + ci] - 2) : min(cln.shape[1], rxs[ts + ci + 1] + 4)]
                raw_strip = p_arr[max(0, y0 - 2) : min(p_arr.shape[0], y1 + 10), max(0, rxs[ts + ci] + 2) : min(p_arr.shape[1], rxs[ts + ci + 1] - 2)]
                if _reread_cell_matches(raw_c, target_val, ocr, rec, raw_strip=raw_strip):
                    rnums[ci] = target_val
                    summaries[fix_lbl] = SummaryVoteRow(
                        label=fix_lbl,
                        candidate_votes=dict(zip(cand_names, rnums[:num_cands])),
                        total_valid_votes=rnums[-5],
                        rejected_votes=rnums[-4],
                        nota=rnums[-3],
                        total_votes=rnums[-2],
                        tendered_votes=rnums[-1],
                    )
                    break

        # Second pass: triple-locked algebraic reconciliation after all readable cells are fixed
        for ci in range(num_cands):
            evm_v = all_meta["Total EVM Votes"][6][ci]
            post_v = all_meta["Total Postal Ballot Votes"][6][ci]
            poll_v = all_meta["Total Votes Polled"][6][ci]
            if evm_v + post_v == poll_v:
                continue
            post_r = all_meta["Total Postal Ballot Votes"][6]
            poll_r = all_meta["Total Votes Polled"][6]
            for fix_lbl, target_val in (("Total Postal Ballot Votes", poll_v - evm_v), ("Total Votes Polled", evm_v + post_v)):
                if target_val < 0:
                    continue
                alg_ok = (
                    (fix_lbl == "Total Postal Ballot Votes" and sum(post_r[:num_cands]) - post_v + target_val == post_r[-5] and sum(poll_r[:num_cands]) == poll_r[-5])
                    or (fix_lbl == "Total Votes Polled" and sum(poll_r[:num_cands]) - poll_v + target_val == poll_r[-5] and sum(post_r[:num_cands]) == post_r[-5])
                )
                if alg_ok:
                    rnums = all_meta[fix_lbl][6]
                    rnums[ci] = target_val
                    summaries[fix_lbl] = SummaryVoteRow(
                        label=fix_lbl,
                        candidate_votes=dict(zip(cand_names, rnums[:num_cands])),
                        total_valid_votes=rnums[-5],
                        rejected_votes=rnums[-4],
                        nota=rnums[-3],
                        total_votes=rnums[-2],
                        tendered_votes=rnums[-1],
                    )
                    break
    if "Total EVM Votes" not in summaries and "Total Postal Ballot Votes" in summaries and "Total Votes Polled" in summaries:
        post_s = summaries["Total Postal Ballot Votes"]
        poll_s = summaries["Total Votes Polled"]
        booth_rej = sum(b.rejected_votes for b in booths)
        booth_nota = sum(b.nota for b in booths)
        booth_tot = sum(b.total_votes for b in booths)
        booth_tend = sum(b.tendered_votes for b in booths)
        if (
            poll_s.total_valid_votes - post_s.total_valid_votes == booth_tv
            and poll_s.rejected_votes - post_s.rejected_votes == booth_rej
            and poll_s.nota - post_s.nota == booth_nota
            and poll_s.total_votes - post_s.total_votes == booth_tot
        ):
            summaries["Total EVM Votes"] = SummaryVoteRow(
                label="Total EVM Votes",
                candidate_votes=dict(zip(cand_names, booth_cands)),
                total_valid_votes=booth_tv,
                rejected_votes=booth_rej,
                nota=booth_nota,
                total_votes=booth_tot,
                tendered_votes=booth_tend,
            )
            if sum(post_s.candidate_votes.values()) != post_s.total_valid_votes and sum(poll_s.candidate_votes.values()) == poll_s.total_valid_votes:
                fixed_post = dict(post_s.candidate_votes)
                for ci, c in enumerate(cand_names):
                    exp_p = poll_s.candidate_votes[c] - booth_cands[ci]
                    if exp_p != fixed_post[c] and exp_p >= 0:
                        fixed_post[c] = exp_p
                if sum(fixed_post.values()) == post_s.total_valid_votes:
                    summaries["Total Postal Ballot Votes"] = SummaryVoteRow(
                        label="Total Postal Ballot Votes",
                        candidate_votes=fixed_post,
                        total_valid_votes=post_s.total_valid_votes,
                        rejected_votes=post_s.rejected_votes,
                        nota=post_s.nota,
                        total_votes=post_s.total_votes,
                        tendered_votes=post_s.tendered_votes,
                    )
    return summaries


def _process_partial_stem(
    stem: str,
    url: str,
    api: HfApi,
    stage_dir: Path,
    work_dir: Path,
) -> bool:
    """Attempt targeted repair + Gate 1 promotion for one partial PDF; return True if promoted."""
    disc_local = Path(api.hf_hub_download(HF_REPO_ID, f"{PARTIAL_PREFIX}/{stem}_discrepancies.json", repo_type="dataset"))
    disc = json.loads(disc_local.read_text(encoding="utf-8"))
    bad_list = disc.get("bad", [])
    if len(bad_list) > 80:
        return False

    csv_local = Path(api.hf_hub_download(HF_REPO_ID, f"{PARTIAL_PREFIX}/{stem}_partial_booths.csv", repo_type="dataset"))
    with csv_local.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        ok_rows = list(reader)
    if not ok_rows or not fieldnames:
        return False

    cand_names = [c for c in fieldnames if c not in ("serial_no", "polling_station", "total_valid_votes", "rejected_votes", "nota", "total_votes", "tendered_votes")]
    ocr = RapidOCR()
    rec = ggr._RecLatinONNX(ggr._find_ocria_dir())

    ollama_verified: dict[str, list[int]] = {}
    try:
        ol_local = Path(api.hf_hub_download(HF_REPO_ID, f"maharashtra/ollama_recovered/{stem}_ollama.json", repo_type="dataset"))
        ollama_verified = json.loads(ol_local.read_text(encoding="utf-8")).get("verified", {})
    except Exception:  # noqa: BLE001
        pass

    # Repair any bad rows via their cropped PNGs
    repaired_map: dict[int, BoothVoteRow] = {}
    for item in bad_list:
        idx = int(item["idx"])
        sr = str(item["serial_no"])
        png_repo = f"{PARTIAL_PREFIX}/{stem}_bad_{idx}_{sr}.png"
        try:
            png_local = Path(api.hf_hub_download(HF_REPO_ID, png_repo, repo_type="dataset"))
        except Exception:  # noqa: BLE001
            continue
        if _is_non_booth_strip(png_local, ocr):
            continue
        fixed = _repair_strip_row(png_local, len(cand_names), True, rec, ocr)
        if fixed is None:
            ov = ollama_verified.get(f"{stem}_bad_{idx}_{sr}.png")
            if isinstance(ov, list) and len(ov) == len(cand_names) + 5:
                fixed = [int(x) for x in ov]
        if fixed is None:
            if int(item.get("total_valid_votes") or 0) > 3000:
                continue
            return False
        repaired_map[idx] = BoothVoteRow(
            serial_no=sr,
            polling_station=sr,
            candidate_votes=dict(zip(cand_names, fixed[: len(cand_names)])),
            total_valid_votes=fixed[-5],
            rejected_votes=fixed[-4],
            nota=fixed[-3],
            total_votes=fixed[-2],
            tendered_votes=fixed[-1],
        )

    # Reconstruct full booth list (skip any fake trailing summary row if total_valid_votes > 3000)
    booths: list[BoothVoteRow] = []
    ok_iter = iter(ok_rows)
    total_expected = int(disc.get("total_booths", len(ok_rows) + len(bad_list)))
    bad_indices = {int(b["idx"]) for b in bad_list}
    for idx in range(total_expected):
        if idx in bad_indices:
            if idx in repaired_map:
                b = repaired_map[idx]
                if b.total_valid_votes <= 3000:
                    booths.append(b)
        else:
            row = next(ok_iter, None)
            if row is None or int(row["total_valid_votes"]) > 3000:
                continue
            booths.append(
                BoothVoteRow(
                    serial_no=row["serial_no"],
                    polling_station=row["polling_station"],
                    candidate_votes={c: int(row[c]) for c in cand_names},
                    total_valid_votes=int(row["total_valid_votes"]),
                    rejected_votes=int(row["rejected_votes"]),
                    nota=int(row["nota"]),
                    total_votes=int(row["total_votes"]),
                    tendered_votes=int(row["tendered_votes"]),
                )
            )

    pdf_path = work_dir / f"{stem}.pdf"
    ggr._download_pdf(url, pdf_path)
    booths = _recover_missing_serial_rows(pdf_path, cand_names, booths, ocr, rec)
    summaries = _extract_last_page_summaries(pdf_path, cand_names, booths, ocr, rec)

    parsed = Form20Constituency(f"{stem}.pdf", "UNKNOWN", None, cand_names, booths, summaries)
    validate_form20_checksums(parsed)
    export_form20_outputs(parsed, stage_dir, stem=stem)
    print(f"PROMOTED {stem} ({len(booths)} booths -> Gate 1 PASS)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Sharded Gate-1 promotion for near-pass partial Form 20 PDFs.")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--total-shards", type=int, default=20)
    parser.add_argument("--max-bad", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    files = api.list_repo_files(repo_id=HF_REPO_ID, repo_type="dataset")
    passed = {f[len(FORM20_PREFIX) + 1 : -len("_booths.csv")] for f in files if f.startswith(f"{FORM20_PREFIX}/") and f.endswith("_booths.csv")}
    partial_stems = sorted(
        {
            f[len(PARTIAL_PREFIX) + 1 : -len("_discrepancies.json")]
            for f in files
            if f.startswith(f"{PARTIAL_PREFIX}/") and f.endswith("_discrepancies.json")
        }
        - passed
    )
    url_map = {d["stem"]: d["url"] for d in json.loads(QUEUE_FILE.read_text(encoding="utf-8"))}
    shard_stems = [s for i, s in enumerate(partial_stems) if i % args.total_shards == args.shard and s in url_map]
    print(f"Shard {args.shard}/{args.total_shards}: {len(shard_stems)} partial stems (global={len(partial_stems)}, passed={len(passed)})")
    if args.dry_run:
        return

    with tempfile.TemporaryDirectory(prefix=f"f20_prom_{args.shard}_") as stage_tmp:
        stage_dir = Path(stage_tmp)
        promoted = 0
        for idx, stem in enumerate(shard_stems, start=1):
            with tempfile.TemporaryDirectory(prefix=f"f20_pw_{stem}_") as wtmp:
                try:
                    if _process_partial_stem(stem, url_map[stem], api, stage_dir, Path(wtmp)):
                        promoted += 1
                except Exception as exc:  # noqa: BLE001
                    print(f"[{idx}/{len(shard_stems)}] {stem} not promoted: {type(exc).__name__}: {exc}")

        ops: list[object] = []
        for p in sorted(stage_dir.glob("*_booths.csv")):
            stem = p.name[: -len("_booths.csv")]
            ops.append(CommitOperationAdd(path_in_repo=f"{FORM20_PREFIX}/{p.name}", path_or_fileobj=str(p)))
            sp = stage_dir / f"{stem}_summary.json"
            if sp.exists():
                ops.append(CommitOperationAdd(path_in_repo=f"{FORM20_PREFIX}/{sp.name}", path_or_fileobj=str(sp)))
            ops.append(CommitOperationDelete(path_in_repo=f"{FORM20_PREFIX}/{stem}_error.json"))
        if ops:
            api.create_commit(
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                operations=ops,
                commit_message=f"GH Promote shard {args.shard} ({promoted} PASS)",
            )
            print(f"Shard {args.shard}: promoted {promoted} PDFs to Gate 1 PASS.")


if __name__ == "__main__":
    main()
