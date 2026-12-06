"""Resumable Kaggle cloud recovery runner for Maharashtra Form 20 (OCR, failed retries, new portals)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

for _pkg in ("pdfplumber", "pytesseract", "pypdfium2", "pillow"):
    try:
        __import__("PIL" if _pkg == "pillow" else _pkg)
    except ImportError:  # pragma: no cover - auto-install inside Kaggle container
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

import pdfplumber  # noqa: E402


urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

HF_REPO_ID = "daarshnicsanjeev/mh-delimitation-checkpoints"
RECOVERY_SENTINEL_PATH = "maharashtra/FORM20_36DIST_COMPLETE.json"
HEARTBEAT_REPO_PATH = "maharashtra/maharashtra_heartbeat.txt"
FORM20_REPO_PREFIX = "maharashtra/form20"
CEO_FORM20_INDEX_URL = "https://ceoelection.maharashtra.gov.in/ceo/Form20-AC-Election-2024.aspx"
DEFAULT_MANIFEST_PATH = Path("/kaggle/input/mh-raw-data/maharashtra_form20_manifest.json")

MAX_RETRIES = 5
BATCH_CHUNK_SIZE = 50
CHECKPOINT_EVERY = 10
MAX_RUNTIME_SECONDS = 10.5 * 3600
ZERO_TOKENS = {"", "-", "--", "nil", "nill", "na", "n.a."}


class Form20ParseError(Exception):
    """Base Form 20 parsing error."""


class NonForm20PDFError(Form20ParseError):
    """PDF has text but is not a booth-wise Form 20 result sheet."""


class ScannedPDFError(Form20ParseError):
    """PDF is image-only and requires OCR."""


@dataclass
class BoothVoteRow:
    serial_no: str
    polling_station: str
    candidate_votes: dict[str, int]
    total_valid_votes: int
    rejected_votes: int
    nota: int
    total_votes: int
    tendered_votes: int


@dataclass
class SummaryVoteRow:
    label: str
    candidate_votes: dict[str, int]
    total_valid_votes: int
    rejected_votes: int
    nota: int
    total_votes: int
    tendered_votes: int


@dataclass
class Form20Constituency:
    source_pdf: str
    constituency_name: str
    total_electors: int | None
    candidates: list[str]
    booths: list[BoothVoteRow]
    summaries: dict[str, SummaryVoteRow]


def _ensure_tesseract() -> bool:
    if shutil.which("tesseract"):
        return True
    if os.name != "nt" and shutil.which("apt-get"):
        try:
            subprocess.run(["apt-get", "update", "-qq"], check=False)
            subprocess.run(["apt-get", "install", "-y", "-qq", "tesseract-ocr"], check=False)
        except Exception:  # noqa: BLE001
            pass
    return shutil.which("tesseract") is not None


def _clean_cell(value: str | None) -> str:
    return " ".join(value.split()).strip() if value else ""


def _parse_int(value: str | None, *, field_name: str) -> int:
    cleaned = _clean_cell(value).replace(",", "")
    if cleaned.lower() in ZERO_TOKENS:
        return 0
    if not re.fullmatch(r"-?\d+", cleaned):
        raise Form20ParseError(f"Malformed integer for {field_name}: {value!r}")
    return int(cleaned)


def _extract_metadata(first_page_text: str) -> tuple[str, int | None]:
    constituency = "UNKNOWN"
    for pat in (
        r"Name of (?:the )?Assembly\s*/\s*segment\s*[.\s:]*([^\r\n]+?)(?:\s+Assembly Election|\s*$)",
        r"Assembly Constituency(?:\s+from\s+the)?\s*[:\-]+\s*([^\r\n]+)",
        r"from\s+the\s*[:\-]+\s*(\d+\s*[- ]?\s*[A-Za-z][^\r\n]*?)(?:\s+Assembly|\s*$)",
    ):
        m_ac = re.search(pat, first_page_text, re.IGNORECASE | re.MULTILINE)
        if m_ac:
            constituency = m_ac.group(1).strip(" .:-")
            break
    total_electors: int | None = None
    m_el = re.search(r"Total No\. of Electors[^\d\r\n]*(\d[\d,]*)", first_page_text, re.IGNORECASE)
    if m_el:
        total_electors = int(m_el.group(1).replace(",", ""))
    return constituency, total_electors


def _preprocess_ocr_image(pil_img: object) -> object:
    from PIL import ImageOps  # type: ignore[import-not-found]

    gray = pil_img.convert("L")  # type: ignore[attr-defined]
    w, h = gray.size
    cropped = gray.crop((int(w * 0.01), int(h * 0.03), int(w * 0.99), int(h * 0.97)))
    contrasted = ImageOps.autocontrast(cropped, cutoff=1)
    return contrasted.point(lambda px: 0 if px < 165 else 255)


def _ocr_pdf_pages(pdf_path: Path, max_retries: int = MAX_RETRIES) -> list[str]:
    attempts = min(max_retries, MAX_RETRIES)
    last_reason = "tesseract not installed"
    for _ in range(attempts):
        try:
            import pypdfium2 as pdfium  # type: ignore[import-not-found]
            import pytesseract  # type: ignore[import-not-found]

            pytesseract.get_tesseract_version()
            doc = pdfium.PdfDocument(str(pdf_path))
            texts: list[str] = []
            for page in doc:
                bitmap = page.render(scale=2.0)
                pil_img = _preprocess_ocr_image(bitmap.to_pil())
                texts.append(pytesseract.image_to_string(pil_img, config="--psm 6"))
            return texts
        except Exception as exc:  # noqa: BLE001
            last_reason = f"{type(exc).__name__}: {exc}"
    raise ScannedPDFError(f"{pdf_path.name} OCR failed ({last_reason})")


def _is_main_header_row(row: list[str | None]) -> bool:
    head = " ".join(_clean_cell(c).lower() for c in row[:2])
    return ("polling" in head and ("serial" in head or "sr." in head or "no." in head)) or (
        "assembly segment" in head or "assembly segments" in head
    )


def _is_candidate_header_row(row: list[str | None], data_start_col: int) -> bool:
    if len(row) < data_start_col + 6 or _clean_cell(row[0]) != "":
        return False
    cand_slice = row[data_start_col:-5]
    if not any(_clean_cell(c) for c in cand_slice):
        return False
    if all(re.fullmatch(r"\d+", _clean_cell(c)) or _clean_cell(c) == "" for c in cand_slice):
        return False
    return True


def _is_placeholder_row(row: list[str | None], data_start_col: int) -> bool:
    joined = " ".join(_clean_cell(c) for c in row[data_start_col:] if _clean_cell(c)).lower()
    return "to be filled in the case of election" in joined


def _normalize_summary_label(label_raw: str) -> str:
    low = label_raw.lower()
    if "evm" in low:
        return "Total EVM Votes"
    if "postal" in low:
        return "Total Postal Ballot Votes"
    if "total" in low and ("polled" in low or "votes" in low):
        return "Total Votes Polled"
    return label_raw


def parse_form20_pdf(pdf_path: Path, *, enable_ocr: bool = True) -> Form20Constituency:
    """Parse a digital Form 20 PDF or run bounded-retry OCR on scanned PDFs."""
    candidates: list[str] = []
    booths: list[BoothVoteRow] = []
    summaries: dict[str, SummaryVoteRow] = {}
    constituency_name = "UNKNOWN"
    total_electors: int | None = None
    saw_segment_summary_only = False

    with pdfplumber.open(pdf_path) as pdf:
        if not pdf.pages:
            raise Form20ParseError(f"{pdf_path.name} has 0 pages")
        first_text = pdf.pages[0].extract_text() or ""
        if not first_text.strip():
            if enable_ocr:
                ocr_texts = _ocr_pdf_pages(pdf_path, max_retries=MAX_RETRIES)
                full_ocr = "\n".join(ocr_texts)
                ac, _ = _extract_metadata(full_ocr)
                raise ScannedPDFError(
                    f"{pdf_path.name} OCR extracted {len(ocr_texts)} pages (ac={ac}); "
                    "tabular OCR alignment required for Gate 1"
                )
            raise ScannedPDFError(f"{pdf_path.name} is a scanned image PDF (no extractable text)")

        upper_text = first_text.upper()
        if "FORM 20" not in upper_text and "FINAL RESULT SHEET" not in upper_text:
            first_line = " | ".join(line.strip() for line in first_text.splitlines()[:3] if line.strip())
            raise NonForm20PDFError(f"{pdf_path.name} is not a Form 20 result sheet (header: {first_line!r})")

        constituency_name, total_electors = _extract_metadata(first_text)
        for page in pdf.pages:
            clean_page = page.filter(
                lambda obj: not (
                    obj.get("object_type") == "char"
                    and obj.get("top", 0) > page.height * 0.85
                    and obj.get("size", 0) >= 9.5
                    and "Bold" in str(obj.get("fontname", ""))
                )
            )
            for table in clean_page.extract_tables() or []:
                table_data_start = 2
                nota_before_valid = False
                for row in table:
                    if not row or len(row) < 7:
                        continue
                    if _is_main_header_row(row):
                        head_two = " ".join(_clean_cell(c).lower() for c in row[:2])
                        if "assembly segment" in head_two or "assembly segments" in head_two:
                            saw_segment_summary_only = True
                        table_data_start = (
                            2
                            if (
                                len(row) > 1
                                and (row[1] is None or "polling" in _clean_cell(row[1]).lower() or "segment" in _clean_cell(row[1]).lower())
                            )
                            else 1
                        )
                        tail_hdr = " ".join(_clean_cell(c).lower() for c in row[-5:])
                        nota_before_valid = "nota" not in tail_hdr and "a t o n" not in tail_hdr
                        continue
                    if _is_candidate_header_row(row, table_data_start):
                        if not candidates:
                            candidates = [_clean_cell(c) for c in row[table_data_start:-5]]
                        continue
                    label_raw = _clean_cell(row[0])
                    if not label_raw or all(_clean_cell(c) == "" for c in row[1:]):
                        continue
                    if _is_placeholder_row(row, table_data_start):
                        continue
                    if not candidates:
                        raise Form20ParseError(f"Encountered data row before candidate headers in {pdf_path.name}")

                    if len(row) == 1 + len(candidates) + 5:
                        row_data_start = 1
                    elif len(row) == 2 + len(candidates) + 5:
                        row_data_start = 2
                    else:
                        raise Form20ParseError(f"Column count mismatch in row {label_raw!r}")

                    if label_raw == "1" and len(candidates) >= 3:
                        if [_clean_cell(c) for c in row[row_data_start : row_data_start + 3]] == ["2", "3", "4"]:
                            continue

                    cand_votes = {
                        cand: _parse_int(cell, field_name=f"{label_raw}:{cand}")
                        for cand, cell in zip(candidates, row[row_data_start : row_data_start + len(candidates)])
                    }
                    tail = row[row_data_start + len(candidates) :]
                    if nota_before_valid:
                        nota, tv, rej, tot, tend = (
                            _parse_int(tail[0], field_name=f"{label_raw}:nota"),
                            _parse_int(tail[1], field_name=f"{label_raw}:tv"),
                            _parse_int(tail[2], field_name=f"{label_raw}:rej"),
                            _parse_int(tail[3], field_name=f"{label_raw}:tot"),
                            _parse_int(tail[4], field_name=f"{label_raw}:tend"),
                        )
                    else:
                        tv, rej, nota, tot, tend = (
                            _parse_int(tail[0], field_name=f"{label_raw}:tv"),
                            _parse_int(tail[1], field_name=f"{label_raw}:rej"),
                            _parse_int(tail[2], field_name=f"{label_raw}:nota"),
                            _parse_int(tail[3], field_name=f"{label_raw}:tot"),
                            _parse_int(tail[4], field_name=f"{label_raw}:tend"),
                        )
                    if re.fullmatch(r"\d+[A-Za-z]?", label_raw):
                        station = _clean_cell(row[1]) if row_data_start == 2 else label_raw
                        booths.append(BoothVoteRow(label_raw, station or label_raw, cand_votes, tv, rej, nota, tot, tend))
                    else:
                        norm = _normalize_summary_label(label_raw)
                        summaries[norm] = SummaryVoteRow(norm, cand_votes, tv, rej, nota, tot, tend)

    if not booths:
        if saw_segment_summary_only:
            raise NonForm20PDFError(f"{pdf_path.name} is an assembly-segment summary (not booth-wise Form 20)")
        raise Form20ParseError(f"No polling-station rows extracted from {pdf_path.name}")

    return Form20Constituency(pdf_path.name, constituency_name, total_electors, candidates, booths, summaries)


def export_form20_outputs(parsed: Form20Constituency, out_dir: Path, *, stem: str | None = None) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = stem or Path(parsed.source_pdf).stem
    csv_path = out_dir / f"{base}_booths.csv"
    json_path = out_dir / f"{base}_summary.json"
    fieldnames = ["serial_no", "polling_station", *parsed.candidates, "total_valid_votes", "rejected_votes", "nota", "total_votes", "tendered_votes"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for b in parsed.booths:
            writer.writerow({"serial_no": b.serial_no, "polling_station": b.polling_station, **b.candidate_votes, "total_valid_votes": b.total_valid_votes, "rejected_votes": b.rejected_votes, "nota": b.nota, "total_votes": b.total_votes, "tendered_votes": b.tendered_votes})
    json_path.write_text(json.dumps(asdict(parsed), indent=2), encoding="utf-8")
    return csv_path, json_path


def validate_form20_checksums(parsed: Form20Constituency) -> None:
    assert parsed.booths, "Parsed Form 20 must contain at least one booth row"
    for b in parsed.booths:
        for val in (*b.candidate_votes.values(), b.total_valid_votes, b.rejected_votes, b.nota, b.total_votes, b.tendered_votes):
            assert isinstance(val, int) and not isinstance(val, bool) and not math.isnan(val) and val >= 0
        assert sum(b.candidate_votes.values()) == b.total_valid_votes
        assert b.total_valid_votes + b.rejected_votes + b.nota == b.total_votes
        if parsed.total_electors is not None:
            assert b.total_votes <= parsed.total_electors
    evm = parsed.summaries.get("Total EVM Votes") or parsed.summaries.get("Total Votes Polled")
    assert evm is not None, "Missing 'Total EVM Votes' or 'Total Votes Polled' summary row"
    for cand in parsed.candidates:
        assert sum(b.candidate_votes[cand] for b in parsed.booths) == evm.candidate_votes[cand]
    assert sum(b.total_valid_votes for b in parsed.booths) == evm.total_valid_votes
    assert sum(b.rejected_votes for b in parsed.booths) == evm.rejected_votes
    assert sum(b.nota for b in parsed.booths) == evm.nota
    assert sum(b.total_votes for b in parsed.booths) == evm.total_votes
    assert sum(b.tendered_votes for b in parsed.booths) == evm.tendered_votes


def _find_kaggle_input(filename: str) -> Path | None:
    root = Path("/kaggle/input")
    if not root.exists():
        return None
    direct = root / "mh-raw-data" / filename
    if direct.exists():
        return direct
    matches = list(root.rglob(filename))
    return matches[0] if matches else None


def _get_hf_token() -> str | None:
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        token = UserSecretsClient().get_secret("HF_TOKEN")
        if token:
            return token.strip()
    except Exception:  # noqa: BLE001
        pass
    if os.getenv("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    fallback_path = _find_kaggle_input("hf_token.txt")
    if fallback_path is not None:
        return fallback_path.read_text(encoding="utf-8").strip()
    return None


def _download_pdf(url: str, dest_path: Path, max_retries: int = MAX_RETRIES) -> None:
    last_err = ""
    for _ in range(min(max_retries, MAX_RETRIES)):
        try:
            resp = requests.get(url, timeout=30, verify=False, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code == 200:
                dest_path.write_bytes(resp.content)
                return
            last_err = f"HTTP {resp.status_code}"
            if 400 <= resp.status_code < 500 and resp.status_code != 429:
                raise RuntimeError(last_err)
        except requests.RequestException as exc:
            last_err = f"{type(exc).__name__}: {exc}"
    raise RuntimeError(f"Download failed after {max_retries} attempts ({last_err})")


def _discover_additional_portal_pdfs(existing_urls: set[str]) -> list[tuple[str, str]]:
    """Crawl all district portals on CEO Maharashtra index for any new PDFs."""
    discovered: list[tuple[str, str]] = []
    try:
        idx_resp = requests.get(CEO_FORM20_INDEX_URL, timeout=20, verify=False, headers={"User-Agent": "Mozilla/5.0"})
        if idx_resp.status_code != 200:
            return []
        hrefs = re.findall(r'href=["\']([^"\']+)["\']', idx_resp.text, re.IGNORECASE)
        seen_hosts: set[str] = set()
        for href in hrefs:
            abs_url = urljoin(CEO_FORM20_INDEX_URL, href.strip())
            host = urlparse(abs_url).netloc.lower()
            if not (host.endswith(".gov.in") or host.endswith(".nic.in")) or "ceoelection.maharashtra.gov.in" in host:
                continue
            if abs_url in seen_hosts:
                continue
            seen_hosts.add(abs_url)
            try:
                d_resp = requests.get(abs_url, timeout=15, verify=False, headers={"User-Agent": "Mozilla/5.0"})
                if d_resp.status_code != 200:
                    continue
                for pdf_href in re.findall(r'href=["\']([^"\']+\.pdf(?:\?[^"\']*)?)["\']', d_resp.text, re.IGNORECASE):
                    pdf_url = urljoin(abs_url, pdf_href.strip())
                    if pdf_url not in existing_urls:
                        existing_urls.add(pdf_url)
                        stem = Path(urlparse(pdf_url).path).stem
                        if stem:
                            discovered.append((stem, pdf_url))
            except requests.RequestException:
                continue
    except requests.RequestException:
        pass
    return discovered


def _commit_ops(api: HfApi, ops: list[object], commit_message: str, *, dry_run: bool) -> None:
    if not ops:
        return
    if dry_run:
        print(f"[DRY-RUN] Would commit {len(ops)} HF operations: {commit_message}")
        ops.clear()
        return
    api.create_commit(repo_id=HF_REPO_ID, repo_type="dataset", operations=ops, commit_message=commit_message)
    print(f"Committed {len(ops)} operations to {HF_REPO_ID}")
    ops.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable Maharashtra Form 20 cloud recovery runner.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--limit", type=int, default=BATCH_CHUNK_SIZE)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-portal-crawl", action="store_true")
    args = parser.parse_args()

    start_time = time.monotonic()
    has_tesseract = _ensure_tesseract()
    print(f"Tesseract OCR available: {has_tesseract}")

    hf_token = _get_hf_token()
    api = HfApi(token=hf_token)

    try:
        repo_files = api.list_repo_files(repo_id=HF_REPO_ID, repo_type="dataset")
    except Exception as exc:  # noqa: BLE001
        if args.dry_run:
            print(f"[DRY-RUN] Could not list HF repo ({exc}); proceeding with empty set.")
            repo_files = []
        else:
            raise

    if RECOVERY_SENTINEL_PATH in repo_files and not args.dry_run:
        print(f"Sentinel {RECOVERY_SENTINEL_PATH} already exists; exiting cleanly.")
        return

    manifest_path = args.manifest
    if not manifest_path.exists():
        discovered_m = _find_kaggle_input(manifest_path.name)
        if discovered_m is not None:
            manifest_path = discovered_m
    manifest_urls: set[str] = set()
    if manifest_path.exists():
        m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        for dist in m_data.get("districts", []):
            manifest_urls.update(dist.get("pdf_urls", []))

    new_portal_entries = [] if args.skip_portal_crawl else _discover_additional_portal_pdfs(manifest_urls)
    print(f"Discovered {len(new_portal_entries)} additional portal PDFs beyond initial manifest.")

    prefix = f"{FORM20_REPO_PREFIX}/"
    passed_stems = {f[len(prefix) : -len("_booths.csv")] for f in repo_files if f.startswith(prefix) and f.endswith("_booths.csv")}
    error_files = [f for f in repo_files if f.startswith(prefix) and f.endswith("_error.json")]
    existing_err_stems = {f[len(prefix) : -len("_error.json")] for f in error_files}
    already_seen = passed_stems | existing_err_stems

    recovery_queue: list[tuple[str, str, bool]] = []
    seen_new_stems: set[str] = set()
    for url in sorted(manifest_urls):
        stem = Path(urlparse(url).path).stem
        if not stem or stem in already_seen or stem in seen_new_stems:
            continue
        seen_new_stems.add(stem)
        recovery_queue.append((stem, url, False))

    for stem, url in new_portal_entries:
        if stem not in already_seen and stem not in seen_new_stems:
            seen_new_stems.add(stem)
            recovery_queue.append((stem, url, False))

    print(f"Recovery queue size: {len(recovery_queue)} (passed={len(passed_stems)}, errors={len(error_files)})")

    counts = {"passed_gate1": 0, "non_form20": 0, "scanned_ocr_attempted": 0, "still_failed": 0}
    total_processed = 0

    with tempfile.TemporaryDirectory(prefix="f20_recovery_") as tmp:
        work_dir = Path(tmp)
        pdf_dir = work_dir / "pdfs"
        out_dir = work_dir / "out"
        pdf_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        idx = 0
        while idx < len(recovery_queue):
            if time.monotonic() - start_time >= MAX_RUNTIME_SECONDS:
                print("Reached 10.5h runtime guard; exiting cleanly so next run resumes.")
                return

            chunk = recovery_queue[idx : idx + args.limit]
            idx += len(chunk)
            ops: list[object] = []

            for c_i, (stem, url, had_err_file) in enumerate(chunk, start=1):
                if time.monotonic() - start_time >= MAX_RUNTIME_SECONDS:
                    break
                pdf_path = pdf_dir / f"{stem}.pdf"
                utc_now = datetime.now(timezone.utc).isoformat()
                try:
                    _download_pdf(url, pdf_path, max_retries=MAX_RETRIES)
                    parsed = parse_form20_pdf(pdf_path, enable_ocr=True)
                    validate_form20_checksums(parsed)
                    csv_path, json_path = export_form20_outputs(parsed, out_dir, stem=stem)
                    ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{csv_path.name}", path_or_fileobj=str(csv_path)))
                    ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{json_path.name}", path_or_fileobj=str(json_path)))
                    if had_err_file:
                        ops.append(CommitOperationDelete(path_in_repo=f"{prefix}{stem}_error.json"))
                    counts["passed_gate1"] += 1
                    print(f"[{idx - len(chunk) + c_i}/{len(recovery_queue)}] PASS {stem} ({len(parsed.booths)} booths)")
                except NonForm20PDFError as exc:
                    counts["non_form20"] += 1
                    err_path = out_dir / f"{stem}_error.json"
                    err_path.write_text(json.dumps({"stem": stem, "url": url, "category": "non_form20", "recovery_attempted": True, "error": str(exc), "timestamp_utc": utc_now}, indent=2), encoding="utf-8")
                    ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{err_path.name}", path_or_fileobj=str(err_path)))
                except ScannedPDFError as exc:
                    counts["scanned_ocr_attempted"] += 1
                    err_path = out_dir / f"{stem}_error.json"
                    err_path.write_text(json.dumps({"stem": stem, "url": url, "category": "scanned_ocr_needed", "recovery_attempted": True, "tesseract_used": has_tesseract, "error": str(exc), "timestamp_utc": utc_now}, indent=2), encoding="utf-8")
                    ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{err_path.name}", path_or_fileobj=str(err_path)))
                except Exception as exc:  # noqa: BLE001
                    counts["still_failed"] += 1
                    err_path = out_dir / f"{stem}_error.json"
                    err_path.write_text(json.dumps({"stem": stem, "url": url, "category": "failed", "recovery_attempted": True, "error": f"{type(exc).__name__}: {exc}", "timestamp_utc": utc_now}, indent=2), encoding="utf-8")
                    ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{err_path.name}", path_or_fileobj=str(err_path)))
                finally:
                    if pdf_path.exists():
                        pdf_path.unlink()

                total_processed += 1
                if c_i % CHECKPOINT_EVERY == 0:
                    _commit_ops(api, ops, f"Recovery checkpoint ({total_processed}/{len(recovery_queue)})", dry_run=args.dry_run)

            _commit_ops(api, ops, f"Recovery chunk complete ({total_processed}/{len(recovery_queue)})", dry_run=args.dry_run)
            if args.dry_run:
                break

        utc_now = datetime.now(timezone.utc).isoformat()
        hb_path = out_dir / "maharashtra_heartbeat.txt"
        hb_path.write_text(f"status=recovery_complete\nstate=maharashtra\nrecovery_processed={total_processed}\ntimestamp_utc={utc_now}\n", encoding="utf-8")
        sentinel_path = out_dir / "FORM20_RECOVERY_COMPLETE.json"
        sentinel_path.write_text(json.dumps({"state": "maharashtra", "recovery_processed": total_processed, "counts": counts, "tesseract_available": has_tesseract, "completed_utc": utc_now}, indent=2), encoding="utf-8")
        _commit_ops(
            api,
            [
                CommitOperationAdd(path_in_repo=HEARTBEAT_REPO_PATH, path_or_fileobj=str(hb_path)),
                CommitOperationAdd(path_in_repo=RECOVERY_SENTINEL_PATH, path_or_fileobj=str(sentinel_path)),
            ],
            f"Mark Maharashtra Form 20 recovery complete ({utc_now})",
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
