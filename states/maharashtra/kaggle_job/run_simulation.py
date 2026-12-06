"""Resumable Kaggle batch runner for Maharashtra Form 20 parsing & Gate 1 validation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import urllib3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests
from huggingface_hub import CommitOperationAdd, HfApi

try:
    import pdfplumber
except ImportError:  # pragma: no cover - auto-install inside Kaggle container
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pdfplumber"])
    import pdfplumber

# Use local `core/` when present; otherwise use self-contained inline fallbacks
# because `kaggle kernels push` only uploads `code_file` (`run_simulation.py`).
SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "core").exists() and str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from core.parsers.form20_parser import (  # noqa: E402
        Form20ParseError,
        NonForm20PDFError,
        ScannedPDFError,
        export_form20_outputs,
        parse_form20_pdf,
    )
    from core.validators.test_form20_checksums import validate_form20_checksums  # noqa: E402
except ModuleNotFoundError:
    class Form20ParseError(Exception):
        pass

    class NonForm20PDFError(Form20ParseError):
        pass

    class ScannedPDFError(Form20ParseError):
        pass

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

    def _clean_cell(value: str | None) -> str:
        return " ".join(value.split()).strip() if value else ""

    def _parse_int(value: str | None, *, field_name: str) -> int:
        cleaned = _clean_cell(value).replace(",", "")
        if not cleaned or not re.fullmatch(r"-?\d+", cleaned):
            raise Form20ParseError(f"Malformed integer for {field_name}: {value!r}")
        return int(cleaned)

    def _extract_metadata(first_page_text: str) -> tuple[str, int | None]:
        constituency = "UNKNOWN"
        m_ac = re.search(
            r"Name of Assembly/segment\s*[.\s:]*([^\r\n]+?)(?:\s+Assembly Election|\s*$)",
            first_page_text,
            re.IGNORECASE | re.MULTILINE,
        )
        if m_ac:
            constituency = m_ac.group(1).strip(" .:-")
        total_electors: int | None = None
        m_el = re.search(r"Total No\. of Electors[^\d\r\n]*(\d[\d,]*)", first_page_text, re.IGNORECASE)
        if m_el:
            total_electors = int(m_el.group(1).replace(",", ""))
        return constituency, total_electors

    def parse_form20_pdf(pdf_path: Path, max_retries: int = 5) -> Form20Constituency:  # noqa: ARG001
        candidates: list[str] = []
        booths: list[BoothVoteRow] = []
        summaries: dict[str, SummaryVoteRow] = {}
        with pdfplumber.open(pdf_path) as pdf:
            if not pdf.pages:
                raise Form20ParseError(f"{pdf_path.name} has 0 pages")
            first_text = pdf.pages[0].extract_text() or ""
            if not first_text.strip():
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
                    for row in table:
                        if not row or len(row) < 8:
                            continue
                        first = _clean_cell(row[0]).lower()
                        if "serial" in first and "polling" in first:
                            continue
                        if row[0] is None and row[1] is None and any(_clean_cell(c) for c in row[2:-5]):
                            if not candidates:
                                candidates = [_clean_cell(c) for c in row[2:-5]]
                            continue
                        label_raw = _clean_cell(row[0])
                        if not label_raw:
                            continue
                        if not candidates:
                            raise Form20ParseError(f"Data row before candidate headers in {pdf_path.name}")
                        if len(row) != 2 + len(candidates) + 5:
                            raise Form20ParseError(f"Column count mismatch in row {label_raw!r}")
                        cand_votes = {
                            cand: _parse_int(cell, field_name=f"{label_raw}:{cand}")
                            for cand, cell in zip(candidates, row[2 : 2 + len(candidates)])
                        }
                        tail = row[2 + len(candidates) :]
                        tv, rej, nota, tot, tend = (
                            _parse_int(tail[0], field_name=f"{label_raw}:tv"),
                            _parse_int(tail[1], field_name=f"{label_raw}:rej"),
                            _parse_int(tail[2], field_name=f"{label_raw}:nota"),
                            _parse_int(tail[3], field_name=f"{label_raw}:tot"),
                            _parse_int(tail[4], field_name=f"{label_raw}:tend"),
                        )
                        if re.fullmatch(r"\d+", label_raw):
                            booths.append(
                                BoothVoteRow(label_raw, _clean_cell(row[1]) or label_raw, cand_votes, tv, rej, nota, tot, tend)
                            )
                        else:
                            summaries[label_raw] = SummaryVoteRow(label_raw, cand_votes, tv, rej, nota, tot, tend)
        if not booths:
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
        evm = parsed.summaries.get("Total EVM Votes")
        assert evm is not None, "Missing 'Total EVM Votes' summary row"
        for cand in parsed.candidates:
            assert sum(b.candidate_votes[cand] for b in parsed.booths) == evm.candidate_votes[cand]
        assert sum(b.total_valid_votes for b in parsed.booths) == evm.total_valid_votes
        assert sum(b.rejected_votes for b in parsed.booths) == evm.rejected_votes
        assert sum(b.nota for b in parsed.booths) == evm.nota
        assert sum(b.total_votes for b in parsed.booths) == evm.total_votes
        assert sum(b.tendered_votes for b in parsed.booths) == evm.tendered_votes


urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

HF_REPO_ID = "daarshnicsanjeev/mh-delimitation-checkpoints"
SENTINEL_REPO_PATH = "maharashtra/FORM20_BATCH_COMPLETE.json"
HEARTBEAT_REPO_PATH = "maharashtra/maharashtra_heartbeat.txt"
FORM20_REPO_PREFIX = "maharashtra/form20"
DEFAULT_MANIFEST_PATH = Path("/kaggle/input/mh-raw-data/maharashtra_form20_manifest.json")
MAX_RETRIES = 5
BATCH_CHUNK_SIZE = 100
DEFAULT_BATCH_LIMIT = BATCH_CHUNK_SIZE
CHECKPOINT_EVERY = 10
MAX_RUNTIME_SECONDS = 10.5 * 3600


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
            print("HF_TOKEN loaded from Kaggle UserSecretsClient")
            return token.strip()
    except Exception:  # noqa: BLE001
        pass
    import os

    if os.getenv("HF_TOKEN"):
        print("HF_TOKEN loaded from environment")
        return os.environ["HF_TOKEN"].strip()
    fallback_path = _find_kaggle_input("hf_token.txt")
    if fallback_path is not None:
        print(f"HF_TOKEN loaded from {fallback_path}")
        return fallback_path.read_text(encoding="utf-8").strip()
    print("WARNING: No HF_TOKEN found in secrets, env, or /kaggle/input")
    return None


def _download_pdf(url: str, dest_path: Path, max_retries: int = MAX_RETRIES) -> None:
    attempts = min(max_retries, MAX_RETRIES)
    verify_ssl = True
    last_err = ""
    for _ in range(attempts):
        try:
            resp = requests.get(
                url,
                timeout=45,
                stream=True,
                verify=verify_ssl,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            if resp.status_code == 200:
                with dest_path.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            fh.write(chunk)
                return
            last_err = f"HTTP {resp.status_code}"
            if 400 <= resp.status_code < 500 and resp.status_code != 429:
                raise RuntimeError(last_err)
        except requests.exceptions.SSLError as exc:
            last_err = f"SSLError: {exc}"
            if verify_ssl:
                verify_ssl = False
                continue
            break
        except requests.RequestException as exc:
            last_err = f"{type(exc).__name__}: {exc}"
    raise RuntimeError(f"Download failed after {attempts} attempts ({last_err})")


def _commit_files_to_hf(
    api: HfApi,
    pending_uploads: list[tuple[Path, str]],
    commit_message: str,
    *,
    dry_run: bool,
) -> None:
    if not pending_uploads:
        return
    if dry_run:
        print(f"[DRY-RUN] Would upload {len(pending_uploads)} file(s): {[r for _, r in pending_uploads]}")
        pending_uploads.clear()
        return

    operations = [
        CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(local_path))
        for local_path, repo_path in pending_uploads
    ]
    api.create_commit(
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        operations=operations,
        commit_message=commit_message,
    )
    print(f"Uploaded {len(pending_uploads)} file(s) to {HF_REPO_ID}")
    pending_uploads.clear()


def _extract_manifest_urls(manifest_path: Path) -> list[tuple[str, str]]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    seen_stems: set[str] = set()
    entries: list[tuple[str, str]] = []
    for dist in data.get("districts", []):
        for url in dist.get("pdf_urls", []):
            stem = Path(urlparse(url).path).stem
            if stem and stem not in seen_stems:
                seen_stems.add(stem)
                entries.append((stem, url))
    return entries


def _completed_stems_from_hf(repo_files: list[str]) -> set[str]:
    done: set[str] = set()
    prefix = f"{FORM20_REPO_PREFIX}/"
    for f in repo_files:
        if not f.startswith(prefix):
            continue
        name = f[len(prefix) :]
        if name.endswith("_booths.csv"):
            done.add(name[: -len("_booths.csv")])
        elif name.endswith("_error.json"):
            done.add(name[: -len("_error.json")])
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable Maharashtra Form 20 batch processor.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--limit", type=int, default=BATCH_CHUNK_SIZE)
    parser.add_argument("--dry-run", action="store_true", help="Run locally without committing to HF.")
    parser.add_argument(
        "--simulate-complete",
        action="store_true",
        help="In dry-run mode, simulate 0 remaining PDFs to test sentinel generation.",
    )
    args = parser.parse_args()

    start_time = time.monotonic()
    hf_token = _get_hf_token()
    api = HfApi(token=hf_token)

    manifest_path = args.manifest
    if not manifest_path.exists():
        discovered = _find_kaggle_input(manifest_path.name)
        if discovered is not None:
            manifest_path = discovered
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    all_entries = _extract_manifest_urls(manifest_path)

    counts = {
        "passed_gate1": 0,
        "scanned_ocr_needed": 0,
        "non_form20": 0,
        "failed": 0,
    }
    total_processed_this_run = 0
    chunk_num = 0

    with tempfile.TemporaryDirectory(prefix="f20_batch_") as tmp:
        work_dir = Path(tmp)
        pdf_dir = work_dir / "pdfs"
        out_dir = work_dir / "out"
        pdf_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        while True:
            elapsed = time.monotonic() - start_time
            if elapsed >= MAX_RUNTIME_SECONDS:
                print(
                    f"Elapsed runtime {elapsed / 3600:.2f}h reached {MAX_RUNTIME_SECONDS / 3600:.2f}h cap; "
                    "stopping cleanly for next run."
                )
                break

            try:
                repo_files = api.list_repo_files(repo_id=HF_REPO_ID, repo_type="dataset")
            except Exception as exc:  # noqa: BLE001
                if args.dry_run:
                    print(f"[DRY-RUN] Could not list HF repo ({exc}); assuming empty checkpoint set.")
                    repo_files = []
                else:
                    raise

            if SENTINEL_REPO_PATH in repo_files and not args.dry_run:
                print(f"Sentinel {SENTINEL_REPO_PATH} already exists; exiting cleanly.")
                return

            completed_stems = _completed_stems_from_hf(repo_files)
            unprocessed = [(stem, url) for stem, url in all_entries if stem not in completed_stems]

            print(
                f"Manifest PDFs: {len(all_entries)} | Already checkpointed: {len(completed_stems)} | "
                f"Remaining: {len(unprocessed)}"
            )

            batch = [] if args.simulate_complete else unprocessed[: args.limit]
            pending_uploads: list[tuple[Path, str]] = []

            if not batch:
                utc_now = datetime.now(timezone.utc).isoformat()
                hb_path = out_dir / "maharashtra_heartbeat.txt"
                hb_path.write_text(
                    f"status=complete\nstate=maharashtra\nbatch_processed={total_processed_this_run}\ntimestamp_utc={utc_now}\n",
                    encoding="utf-8",
                )
                pending_uploads.append((hb_path, HEARTBEAT_REPO_PATH))

                sentinel_path = out_dir / "FORM20_BATCH_COMPLETE.json"
                sentinel_payload = {
                    "state": "maharashtra",
                    "total_urls": len(all_entries),
                    "previously_checkpointed": len(completed_stems),
                    "run_counts": counts,
                    "completed_utc": utc_now,
                }
                sentinel_path.write_text(json.dumps(sentinel_payload, indent=2), encoding="utf-8")
                pending_uploads.append((sentinel_path, SENTINEL_REPO_PATH))
                _commit_files_to_hf(
                    api,
                    pending_uploads,
                    f"Mark Maharashtra Form 20 batch complete ({utc_now})",
                    dry_run=args.dry_run,
                )
                print(f"All manifest PDFs processed; uploaded sentinel {SENTINEL_REPO_PATH}.")
                break

            chunk_num += 1
            print(f"--- Starting chunk {chunk_num} ({len(batch)} PDFs) ---")

            for idx, (stem, url) in enumerate(batch, start=1):
                if time.monotonic() - start_time >= MAX_RUNTIME_SECONDS:
                    print("Approaching 10.5h runtime cap mid-chunk; flushing checkpoints and exiting cleanly.")
                    break

                pdf_path = pdf_dir / f"{stem}.pdf"
                utc_now = datetime.now(timezone.utc).isoformat()
                try:
                    _download_pdf(url, pdf_path, max_retries=MAX_RETRIES)
                    parsed = parse_form20_pdf(pdf_path, max_retries=MAX_RETRIES)
                    validate_form20_checksums(parsed)
                    csv_path, json_path = export_form20_outputs(parsed, out_dir, stem=stem)
                    pending_uploads.append((csv_path, f"{FORM20_REPO_PREFIX}/{csv_path.name}"))
                    pending_uploads.append((json_path, f"{FORM20_REPO_PREFIX}/{json_path.name}"))
                    counts["passed_gate1"] += 1
                    print(f"[c{chunk_num} {idx}/{len(batch)}] PASS {stem} ({len(parsed.booths)} booths)")
                except ScannedPDFError as exc:
                    counts["scanned_ocr_needed"] += 1
                    err_path = out_dir / f"{stem}_error.json"
                    err_path.write_text(
                        json.dumps(
                            {
                                "stem": stem,
                                "url": url,
                                "category": "scanned_ocr_needed",
                                "error": str(exc),
                                "timestamp_utc": utc_now,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    pending_uploads.append((err_path, f"{FORM20_REPO_PREFIX}/{err_path.name}"))
                    print(f"[c{chunk_num} {idx}/{len(batch)}] SCANNED {stem}: {exc}")
                except NonForm20PDFError as exc:
                    counts["non_form20"] += 1
                    err_path = out_dir / f"{stem}_error.json"
                    err_path.write_text(
                        json.dumps(
                            {
                                "stem": stem,
                                "url": url,
                                "category": "non_form20",
                                "error": str(exc),
                                "timestamp_utc": utc_now,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    pending_uploads.append((err_path, f"{FORM20_REPO_PREFIX}/{err_path.name}"))
                    print(f"[c{chunk_num} {idx}/{len(batch)}] NON_FORM20 {stem}: {exc}")
                except (Form20ParseError, AssertionError, Exception) as exc:  # noqa: BLE001
                    counts["failed"] += 1
                    err_path = out_dir / f"{stem}_error.json"
                    err_path.write_text(
                        json.dumps(
                            {
                                "stem": stem,
                                "url": url,
                                "category": "failed",
                                "error": f"{type(exc).__name__}: {exc}",
                                "timestamp_utc": utc_now,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    pending_uploads.append((err_path, f"{FORM20_REPO_PREFIX}/{err_path.name}"))
                    print(f"[c{chunk_num} {idx}/{len(batch)}] FAIL {stem}: {type(exc).__name__}: {exc}")
                finally:
                    if pdf_path.exists():
                        pdf_path.unlink()

                total_processed_this_run += 1

                if idx % CHECKPOINT_EVERY == 0:
                    _commit_files_to_hf(
                        api,
                        pending_uploads,
                        f"Checkpoint Form 20 chunk {chunk_num} ({idx}/{len(batch)})",
                        dry_run=args.dry_run,
                    )

            _commit_files_to_hf(
                api,
                pending_uploads,
                f"Final checkpoint Form 20 chunk {chunk_num} ({len(batch)} processed)",
                dry_run=args.dry_run,
            )

            utc_now = datetime.now(timezone.utc).isoformat()
            hb_path = out_dir / "maharashtra_heartbeat.txt"
            hb_path.write_text(
                f"status=running\nstate=maharashtra\nbatch_processed={total_processed_this_run}\ntimestamp_utc={utc_now}\n",
                encoding="utf-8",
            )
            _commit_files_to_hf(
                api,
                [(hb_path, HEARTBEAT_REPO_PATH)],
                f"Update Maharashtra heartbeat ({utc_now})",
                dry_run=args.dry_run,
            )

            if args.dry_run:
                print("[DRY-RUN] Stopping after 1 chunk.")
                break


if __name__ == "__main__":
    main()
