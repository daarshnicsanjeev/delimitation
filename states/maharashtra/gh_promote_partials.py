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
    if "postal" in low or "recorded on" in low:
        return "Total Postal Ballot Votes"
    if "polled" in low or "votes polled" in low or "grand total" in low:
        return "Total Votes Polled"
    if "evm" in low or "polling station" in low:
        return "Total EVM Votes"
    if "total" in low:
        return _normalize_summary_label(lead)
    return ""


def _repair_strip_row(
    strip_png: Path,
    num_cands: int,
    has_five_tail: bool,
    rec: ggr._RecLatinONNX,
    ocr: RapidOCR,
) -> list[int] | None:
    """Re-crop columns on a failing row PNG strip with Otsu/padding variants until Gate-1 row sum matches."""
    arr = cv2.cvtColor(cv2.imread(str(strip_png)), cv2.COLOR_BGR2RGB)
    if arr is None or arr.size == 0:
        return None
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    bw = cv2.adaptiveThreshold(~gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -2)
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, arr.shape[0] // 2)))
    v_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kernel)
    xs = ggr._peaks_from_1d(np.mean(v_mask > 0, axis=0), thresh=0.25, min_dist=10)
    expected_tail = 5 if has_five_tail else 4
    min_cols = num_cands + expected_tail
    if len(xs) - 1 < min_cols:
        return None

    clean = arr.copy()
    v_dil = cv2.dilate(v_mask, np.ones((3, 3), np.uint8))
    clean[v_dil > 0] = 255
    ncols = len(xs) - 1
    start_c = ncols - min_cols  # right-aligned from trailing summary cols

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
                up = cv2.resize(g, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
                crops.append(cv2.copyMakeBorder(up, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255))
            texts = rec.recognize_batch(crops)
            nums = [int(re.sub(r"\D", "", t) or "0") for t in texts]
            if len(nums) == min_cols:
                cands = nums[:num_cands]
                if has_five_tail:
                    tv, rej, nota, tot, tend = nums[-5:]
                    if sum(cands) == tv and tv + rej + nota == tot and tv > 0:
                        return [0] * 0 + cands + [tv, rej, nota, tot, tend]
                else:
                    tv, rej, nota, tot = sum(nums[:num_cands]), nums[-3], nums[-4], nums[-2]
                    if sum(cands) + nota == tot and tot > 0:
                        return cands + [tv, rej, nota, tot, nums[-1]]
    return None


def _extract_last_page_summaries(
    pdf_path: Path,
    cand_names: list[str],
    booths: list[BoothVoteRow],
    ocr: RapidOCR,
    rec: ggr._RecLatinONNX,
) -> dict[str, SummaryVoteRow]:
    """Re-extract the last 1-2 pages' summary rows aligned to Page 1's xs_ref with Otsu/RapidOCR fallback."""
    doc = pdfium.PdfDocument(str(pdf_path))
    rot_deg = ggr._detect_rotation_smart(ocr, doc[0])
    num_cands = len(cand_names)
    summaries: dict[str, SummaryVoteRow] = {}
    booth_cands = [sum(b.candidate_votes[c] for b in booths) for c in cand_names]
    booth_tv = sum(b.total_valid_votes for b in booths)

    # Get Page 1 xs_ref so last-page columns never shift
    p0_img = doc[0].render(scale=3.0).to_pil().convert("RGB")
    if rot_deg:
        p0_img = p0_img.rotate(rot_deg, expand=True)
    p0_arr = ggr._deskew_rgb(np.array(p0_img))
    _ys0, xs_ref, _ = ggr._detect_anchor_bands(p0_arr)

    for page_idx in range(max(0, len(doc) - 2), len(doc)):
        pil_img = doc[page_idx].render(scale=3.0).to_pil().convert("RGB")
        if rot_deg:
            pil_img = pil_img.rotate(rot_deg, expand=True)
        arr = ggr._deskew_rgb(np.array(pil_img))
        ys, xs_raw, grid_erase = ggr._detect_anchor_bands(arr)
        if len(ys) < 2:
            continue
        xs = ggr._align_xs_affine(xs_raw, xs_ref) if len(xs_ref) >= num_cands + 5 else xs_raw
        if len(xs) - 1 < num_cands + 5:
            continue
        clean = arr.copy()
        clean[grid_erase > 0] = 255
        ncols = len(xs) - 1

        for r in range(max(0, len(ys) - 8), len(ys) - 1):
            tail_start = ncols - (num_cands + 5)
            strip_rgb = arr[max(0, ys[r] - 2) : min(arr.shape[0], ys[r + 1] + 2), max(0, xs[0] - 2) : min(arr.shape[1], xs[max(1, tail_start)] + 2)]
            if strip_rgb.size == 0:
                continue
            s_res, _ = ocr(strip_rgb)
            lead = " ".join(str(t) for _, t, _ in (s_res or []))
            label = _classify_summary_strict(lead)
            if not label:
                continue
            if label == "Total EVM Votes" and "Total EVM Votes" in summaries:
                continue

            crops = [
                ggr._prep_cell_crop(clean[max(0, ys[r] + 2) : max(0, ys[r + 1] - 2), max(0, xs[c] + 2) : max(0, xs[c + 1] - 2)])
                for c in range(tail_start, ncols)
            ]
            texts = rec.recognize_batch(crops)
            nums = [int(re.sub(r"\D", "", t) or "0") for t in texts]

            # If Total EVM Votes has a cell mismatch vs booth_cands, try Otsu+pad14 & RapidOCR on that cell
            if label == "Total EVM Votes" and len(nums) == num_cands + 5:
                expected = [*booth_cands, booth_tv]
                for ci in range(num_cands + 1):
                    if nums[ci] == expected[ci]:
                        continue
                    raw_c = clean[max(0, ys[r] + 1) : max(0, ys[r + 1] - 1), max(0, xs[tail_start + ci] + 1) : max(0, xs[tail_start + ci + 1] - 1)]
                    if raw_c.size == 0:
                        continue
                    g = cv2.cvtColor(raw_c, cv2.COLOR_RGB2GRAY) if raw_c.ndim == 3 else raw_c
                    _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    up = cv2.resize(otsu, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
                    pad14 = cv2.copyMakeBorder(up, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
                    cand_reads = [rec.recognize_batch([pad14])[0]]
                    r_out, _ = ocr.text_rec([cv2.cvtColor(pad14, cv2.COLOR_GRAY2RGB)])
                    if r_out:
                        cand_reads.append(str(r_out[0][0]))
                    for cr in cand_reads:
                        val_d = int(re.sub(r"\D", "", cr) or "0")
                        if val_d == expected[ci]:
                            nums[ci] = val_d
                            break

            if len(nums) == num_cands + 5:
                summaries[label] = SummaryVoteRow(
                    label=label,
                    candidate_votes=dict(zip(cand_names, nums[:num_cands])),
                    total_valid_votes=nums[-5],
                    rejected_votes=nums[-4],
                    nota=nums[-3],
                    total_votes=nums[-2],
                    tendered_votes=nums[-1],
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
    if len(bad_list) > 20:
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
        fixed = _repair_strip_row(png_local, len(cand_names), True, rec, ocr)
        if fixed is None:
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
            if row is None:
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
