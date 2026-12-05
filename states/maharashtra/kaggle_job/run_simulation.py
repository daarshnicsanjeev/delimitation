"""Resumable Kaggle batch runner for Maharashtra Form 20 parsing & Gate 1 validation."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import urllib3
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests
from huggingface_hub import CommitOperationAdd, HfApi

# Ensure bundled `core/` inside kaggle_job/ is importable on Kaggle.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from core.parsers.form20_parser import (  # noqa: E402
    Form20ParseError,
    NonForm20PDFError,
    ScannedPDFError,
    export_form20_outputs,
    parse_form20_pdf,
)
from core.validators.test_form20_checksums import validate_form20_checksums  # noqa: E402


urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

HF_REPO_ID = "daarshnicsanjeev/mh-delimitation-checkpoints"
SENTINEL_REPO_PATH = "maharashtra/FORM20_BATCH_COMPLETE.json"
HEARTBEAT_REPO_PATH = "maharashtra/maharashtra_heartbeat.txt"
FORM20_REPO_PREFIX = "maharashtra/form20"
DEFAULT_MANIFEST_PATH = Path("/kaggle/input/mh-raw-data/maharashtra_form20_manifest.json")
MAX_RETRIES = 5
DEFAULT_BATCH_LIMIT = 35
CHECKPOINT_EVERY = 10


def _get_hf_token() -> str | None:
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:  # noqa: BLE001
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
    parser.add_argument("--limit", type=int, default=DEFAULT_BATCH_LIMIT)
    parser.add_argument("--dry-run", action="store_true", help="Run locally without committing to HF.")
    parser.add_argument(
        "--simulate-complete",
        action="store_true",
        help="In dry-run mode, simulate 0 remaining PDFs to test sentinel generation.",
    )
    args = parser.parse_args()

    hf_token = _get_hf_token()
    api = HfApi(token=hf_token)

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

    if not args.manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}")

    all_entries = _extract_manifest_urls(args.manifest)
    completed_stems = _completed_stems_from_hf(repo_files)
    unprocessed = [(stem, url) for stem, url in all_entries if stem not in completed_stems]

    print(
        f"Manifest PDFs: {len(all_entries)} | Already checkpointed: {len(completed_stems)} | "
        f"Remaining: {len(unprocessed)}"
    )

    counts = {
        "passed_gate1": 0,
        "scanned_ocr_needed": 0,
        "non_form20": 0,
        "failed": 0,
    }

    batch = [] if args.simulate_complete else unprocessed[: args.limit]
    with tempfile.TemporaryDirectory(prefix="f20_batch_") as tmp:
        work_dir = Path(tmp)
        pdf_dir = work_dir / "pdfs"
        out_dir = work_dir / "out"
        pdf_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        pending_uploads: list[tuple[Path, str]] = []

        for idx, (stem, url) in enumerate(batch, start=1):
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
                print(f"[{idx}/{len(batch)}] PASS {stem} ({len(parsed.booths)} booths)")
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
                print(f"[{idx}/{len(batch)}] SCANNED {stem}: {exc}")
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
                print(f"[{idx}/{len(batch)}] NON_FORM20 {stem}: {exc}")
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
                print(f"[{idx}/{len(batch)}] FAIL {stem}: {type(exc).__name__}: {exc}")
            finally:
                if pdf_path.exists():
                    pdf_path.unlink()

            if idx % CHECKPOINT_EVERY == 0:
                _commit_files_to_hf(
                    api,
                    pending_uploads,
                    f"Checkpoint Form 20 batch ({idx}/{len(batch)})",
                    dry_run=args.dry_run,
                )

        _commit_files_to_hf(
            api,
            pending_uploads,
            f"Final checkpoint Form 20 batch ({len(batch)} processed)",
            dry_run=args.dry_run,
        )

        # Update heartbeat
        utc_now = datetime.now(timezone.utc).isoformat()
        hb_path = out_dir / "maharashtra_heartbeat.txt"
        hb_path.write_text(
            f"status=running\nstate=maharashtra\nbatch_processed={len(batch)}\ntimestamp_utc={utc_now}\n",
            encoding="utf-8",
        )
        pending_uploads.append((hb_path, HEARTBEAT_REPO_PATH))

        remaining_after = 0 if args.simulate_complete else max(0, len(unprocessed) - len(batch))
        if remaining_after == 0:
            sentinel_path = out_dir / "FORM20_BATCH_COMPLETE.json"
            sentinel_payload = {
                "state": "maharashtra",
                "total_urls": len(all_entries),
                "previously_checkpointed": len(completed_stems),
                "batch_counts": counts,
                "completed_utc": utc_now,
            }
            sentinel_path.write_text(json.dumps(sentinel_payload, indent=2), encoding="utf-8")
            pending_uploads.append((sentinel_path, SENTINEL_REPO_PATH))
            print(f"All manifest PDFs processed; prepared sentinel {SENTINEL_REPO_PATH}.")

        _commit_files_to_hf(
            api,
            pending_uploads,
            f"Update Maharashtra heartbeat ({utc_now})",
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
