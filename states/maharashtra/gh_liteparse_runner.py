"""Sharded GitHub Actions LiteParse + OCRia-nano-1 runner for Maharashtra Form 20 PDFs."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from statistics import median

import pypdfium2 as pdfium
import requests
import urllib3
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from liteparse import LiteParse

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
ORIENT_KEYWORDS = ("FORM", "FINAL", "ELECTION", "POLLING", "TOTAL", "ELECTORS", "VALID", "VOTES")


class _HtmlTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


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


def _extract_table_rows_from_text(res_text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    if "<tr" in res_text.lower():
        tp = _HtmlTableParser()
        tp.feed(res_text)
        rows.extend(tp.rows)
    for line in res_text.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|") and "---" not in s:
            rows.append([c.strip() for c in s[1:-1].split("|")])
    return rows


def _parse_liteparse_tables(pdf_path: Path, res_text: str) -> Form20Constituency:
    """Parse LiteParse HTML/Markdown tables directly for Assembly and Parliamentary layouts."""
    raw_rows = _extract_table_rows_from_text(res_text)
    if not raw_rows:
        raise ScannedPDFError(f"{pdf_path.name} has no LiteParse table rows")

    # Identify candidate booth rows: start with 1 or 2 prefix tokens (serial / station) followed by >= 7 ints
    cand_rows: list[tuple[str, str, list[int]]] = []
    for row in raw_rows:
        vals = [c for c in row if c != ""]
        if len(vals) < 8:
            continue
        if vals == [str(i) for i in range(1, len(vals) + 1)]:
            continue
        if re.fullmatch(r"\d+[A-Za-z]?", vals[0]) and all(re.fullmatch(r"\d+", x) for x in vals[1:]):
            # Check if vals[1] is duplicate polling station == serial_no (e.g. ['1', '1', 15, ...])
            if len(vals) >= 10 and vals[1] == vals[0] and all(re.fullmatch(r"\d+", x) for x in vals[2:]):
                cand_rows.append((vals[0], vals[1], [int(x) for x in vals[2:]]))
            else:
                cand_rows.append((vals[0], vals[0], [int(x) for x in vals[1:]]))
        elif len(vals) >= 10 and re.fullmatch(r"\d+[A-Za-z]?", vals[0]) and all(re.fullmatch(r"\d+", x) for x in vals[2:]):
            cand_rows.append((vals[0], vals[1], [int(x) for x in vals[2:]]))

    if not cand_rows:
        raise ScannedPDFError(f"{pdf_path.name} has 0 numeric booth rows in LiteParse tables")

    modal_len = Counter(len(nums) for _, _, nums in cand_rows).most_common(1)[0][0]
    booth_tuples = [(sr, ps, nums) for sr, ps, nums in cand_rows if len(nums) == modal_len]
    if len(booth_tuples) < 3 or modal_len < 6:
        raise ScannedPDFError(f"{pdf_path.name} insufficient uniform booth rows ({len(booth_tuples)})")

    # Detect trailing schema on first 10 rows:
    # Schema A: [cands..., total_valid, rejected, nota, total, tendered]  (5 trailing cols)
    # Schema B: [cands..., nota, total, rejected, tendered]                (4 trailing cols, total = cands + nota)
    sample = [nums for _, _, nums in booth_tuples[:10]]
    hits_a = sum(1 for n in sample if len(n) >= 6 and sum(n[:-5]) == n[-5] and n[-5] + n[-4] + n[-3] == n[-2])
    hits_b = sum(1 for n in sample if len(n) >= 5 and sum(n[:-4]) + n[-4] == n[-3])
    schema = "A" if hits_a >= hits_b else "B"

    num_cands = modal_len - (5 if schema == "A" else 4)
    if num_cands < 1:
        raise ScannedPDFError(f"{pdf_path.name} invalid candidate count {num_cands}")
    cand_names = [f"Candidate_{i + 1}" for i in range(num_cands)]

    booths: list[BoothVoteRow] = []
    for sr, ps, nums in booth_tuples:
        if schema == "A":
            cands, tv, rej, nota, tot, tend = nums[:num_cands], nums[-5], nums[-4], nums[-3], nums[-2], nums[-1]
        else:
            cands, nota, tot, rej, tend = nums[:num_cands], nums[-4], nums[-3], nums[-2], nums[-1]
            tv = sum(cands)
        booths.append(BoothVoteRow(sr, ps, dict(zip(cand_names, cands)), tv, rej, nota, tot, tend))

    summaries: dict[str, SummaryVoteRow] = {}
    for row in raw_rows:
        vals = [c for c in row if c != ""]
        if len(vals) < modal_len + 1:
            continue
        lead = " ".join(vals[: len(vals) - modal_len]).strip()
        if not any(k in lead.lower() for k in ("total", "evm", "postal", "polling")):
            continue
        tail = vals[-modal_len:]
        if not all(re.fullmatch(r"\d+", x) for x in tail):
            continue
        nums = [int(x) for x in tail]
        norm = _normalize_summary_label(lead)
        if schema == "A":
            cands, tv, rej, nota, tot, tend = nums[:num_cands], nums[-5], nums[-4], nums[-3], nums[-2], nums[-1]
        else:
            cands, nota, tot, rej, tend = nums[:num_cands], nums[-4], nums[-3], nums[-2], nums[-1]
            tv = sum(cands)
        summaries[norm] = SummaryVoteRow(norm, dict(zip(cand_names, cands)), tv, rej, nota, tot, tend)

    ac_match = re.search(r"Name of Assembly/segment[^\n]*?(\d+\s*-\s*[A-Za-z][A-Za-z\s().-]+)", res_text, re.IGNORECASE)
    constituency_name = ac_match.group(1).strip() if ac_match else "UNKNOWN"
    el_match = re.search(r"Electors[^\n]*?(\d{4,7})", res_text, re.IGNORECASE)
    total_electors = int(el_match.group(1)) if el_match else None

    return Form20Constituency(pdf_path.name, constituency_name, total_electors, cand_names, booths, summaries)


def _process_single_pdf(stem: str, url: str, work_dir: Path, stage_dir: Path) -> dict[str, object]:
    pdf_path = work_dir / f"{stem}.pdf"
    _download_pdf(url, pdf_path)

    parser = LiteParse(ocr_backend="ocria-nano", output_format="markdown")
    rot_deg = _detect_rotation(parser, pdf_path, work_dir)
    target_pdf = pdf_path
    if rot_deg != 0:
        target_pdf = work_dir / f"{stem}_rot{rot_deg}.pdf"
        _build_rotated_pdf(pdf_path, target_pdf, rot_deg)

    res = parser.parse(str(target_pdf))
    full_text_upper = (res.text or "").upper()
    if not any(k in full_text_upper for k in ("FORM 20", "FORM-20", "FINAL RESULT", "POLLING", "ELECTORS", "VALID VOTES")):
        raise NonForm20PDFError(f"{stem}.pdf missing Form 20 markers across all pages (rot={rot_deg})")

    pages_words = _liteparse_pages_to_words(res.pages or [])
    if not any(pages_words):
        raise ScannedPDFError(f"LiteParse/ocria-nano extracted 0 words for {stem}.pdf")

    mode = "word_pages"
    try:
        parsed = parse_ocr_word_pages(pdf_path, pages_words)
        validate_form20_checksums(parsed)
    except Exception:  # noqa: BLE001
        mode = "tablenet_fallback"
        parsed = _parse_liteparse_tables(pdf_path, res.text or "")
        validate_form20_checksums(parsed)

    csv_path, json_path = export_form20_outputs(parsed, stage_dir, stem=stem)
    return {"status": "pass", "csv": str(csv_path), "json": str(json_path), "booths": len(parsed.booths), "rot": rot_deg, "mode": mode}


def _run_worker(stem: str, url: str, prev_cat: str, stage_dir: Path) -> None:
    utc_now = datetime.now(timezone.utc).isoformat()
    stage_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"f20_lp_{stem}_") as tmp:
        work_dir = Path(tmp)
        try:
            res = _process_single_pdf(stem, url, work_dir, stage_dir)
            print(f"PASS {stem} ({res['booths']} booths, rot={res['rot']}, {res['mode']})")
        except NonForm20PDFError as exc:
            err_path = stage_dir / f"{stem}_error.json"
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
            print(f"NON_FORM20 {stem}: {exc}")
        except Exception as exc:  # noqa: BLE001
            err_path = stage_dir / f"{stem}_error.json"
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
            print(f"FAIL {stem}: {type(exc).__name__}: {exc}")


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
    if not ops:
        print(f"Shard {shard}: 0 staged operations to commit.")
        return
    for attempt in range(8):
        try:
            api.create_commit(
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                operations=ops,
                commit_message=f"GH LiteParse shard {shard} batch ({len(passed_stems)} PASS, {len(list(stage_dir.glob('*_error.json')))} err)",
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
    parser = argparse.ArgumentParser(description="Sharded GitHub Actions LiteParse + OCRia-nano-1 runner.")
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
    print(f"Shard {args.shard}/{args.total_shards}: {len(shard_items)} items (global queue={len(queue)}, passed={len(passed)}, backend=LiteParse:ocria-nano)")

    if args.dry_run:
        return

    with tempfile.TemporaryDirectory(prefix=f"f20_shard_{args.shard}_") as stage_tmp:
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
