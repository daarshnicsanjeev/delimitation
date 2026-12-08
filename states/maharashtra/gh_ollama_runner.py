"""Sharded GitHub Actions Ollama runner for pending Maharashtra Form 20 PDFs."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pypdfium2 as pdfium
import requests
import urllib3
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.parsers.form20_parser import (  # noqa: E402
    BoothVoteRow,
    Form20Constituency,
    NonForm20PDFError,
    ScannedPDFError,
    SummaryVoteRow,
    _normalize_summary_label,
    _parse_int,
    export_form20_outputs,
)
from core.validators.test_form20_checksums import validate_form20_checksums  # noqa: E402

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

HF_REPO_ID = "daarshnicsanjeev/mh-delimitation-checkpoints"
FORM20_REPO_PREFIX = "maharashtra/form20"
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
MAX_RETRIES = 5
MAX_PDF_SECONDS = 9000  # 2.5-hour (2x expected) hard OS-level timeout per PDF
MAX_SHARD_SECONDS = 5.0 * 3600

VLM_FORM20_PROMPT = (
    "You are reading a scanned Indian Election Form 20 (Final Result Sheet). "
    "If this page is NOT a Form 20 result table (e.g. notice, cover page, map), reply ONLY: NON_FORM20\n"
    "Otherwise output ONLY lines in this exact pipe-delimited format (no extra text):\n"
    "AC: <AC No-Name or UNKNOWN>\n"
    "ELECTORS: <int or UNKNOWN>\n"
    "CANDIDATES: <cand1> | <cand2> | ...\n"
    "ROW: <serial_no> | <polling_station> | <v1> | <v2> | ... | <total_valid> | <rejected> | <nota> | <total> | <tendered>\n"
    "SUMMARY: <label> | <v1> | <v2> | ... | <total_valid> | <rejected> | <nota> | <total> | <tendered>"
)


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


def _parse_pipe_or_json_page(raw_out: str, model: str) -> dict[str, object]:
    text = raw_out.strip()
    if "NON_FORM20" in text.upper() and "ROW:" not in text.upper():
        return {"non_form20": True}
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            pass

    ac_name = "UNKNOWN"
    total_electors: int | None = None
    candidates: list[str] = []
    booths: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        up = line.upper()
        if up.startswith("AC:"):
            ac_name = line.split(":", 1)[1].strip() or "UNKNOWN"
        elif up.startswith("ELECTORS:"):
            val = line.split(":", 1)[1].strip()
            if val.isdigit():
                total_electors = int(val)
        elif up.startswith("CANDIDATES:"):
            candidates = [c.strip() for c in line.split(":", 1)[1].split("|") if c.strip()]
        elif up.startswith("ROW:"):
            parts = [p.strip() for p in line.split(":", 1)[1].split("|")]
            if len(parts) >= 8:
                booths.append({
                    "serial_no": parts[0],
                    "polling_station": parts[1],
                    "votes": parts[2:-5],
                    "total_valid_votes": parts[-5],
                    "rejected_votes": parts[-4],
                    "nota": parts[-3],
                    "total_votes": parts[-2],
                    "tendered_votes": parts[-1],
                })
        elif up.startswith("SUMMARY:"):
            parts = [p.strip() for p in line.split(":", 1)[1].split("|")]
            if len(parts) >= 7:
                summaries.append({
                    "label": parts[0],
                    "votes": parts[1:-5],
                    "total_valid_votes": parts[-5],
                    "rejected_votes": parts[-4],
                    "nota": parts[-3],
                    "total_votes": parts[-2],
                    "tendered_votes": parts[-1],
                })

    if not booths and not summaries:
        raise ScannedPDFError(f"Ollama:{model} returned unparseable output: {text[:120]}")
    return {
        "constituency_name": ac_name,
        "total_electors": total_electors,
        "candidates": candidates,
        "booths": booths,
        "summaries": summaries,
    }


def _ollama_extract_page(pil_img: object, model: str) -> dict[str, object]:
    img = pil_img.copy()  # type: ignore[attr-defined]
    if max(img.size) > 1400:
        img.thumbnail((1400, 1400))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    payload: dict[str, object] = {
        "model": model,
        "prompt": VLM_FORM20_PROMPT,
        "images": [b64],
        "think": False,
        "stream": False,
        "options": {"temperature": 0, "repeat_penalty": 1.05, "num_ctx": 8192, "num_predict": 4096},
    }
    resp = requests.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=600)
    if resp.status_code == 400 and "think" in resp.text.lower():
        payload.pop("think", None)
        resp = requests.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=600)
    if resp.status_code != 200:
        raise ScannedPDFError(f"Ollama HTTP {resp.status_code}: {resp.text[:160]}")
    raw_out = str(resp.json().get("response", "")).strip()
    return _parse_pipe_or_json_page(raw_out, model)


def _safe_int(val: object, *, field_name: str) -> int:
    if val is None:
        return 0
    s = str(val).strip()
    if s.lower() in ("", "none", "null", "-", "--", "nil", "nill", "na", "n.a."):
        return 0
    return _parse_int(s, field_name=field_name)


def _parse_page_dicts(pdf_name: str, page_dicts: list[dict[str, object]]) -> Form20Constituency:
    constituency_name = str(page_dicts[0].get("constituency_name") or "UNKNOWN")
    te_raw = page_dicts[0].get("total_electors")
    total_electors = _safe_int(te_raw, field_name="total_electors") if te_raw is not None else None
    candidates = [str(c).strip() for c in (page_dicts[0].get("candidates") or []) if str(c).strip()]
    if not candidates:
        raise ScannedPDFError(f"No candidate columns extracted for {pdf_name}")

    booths: list[BoothVoteRow] = []
    summaries: dict[str, SummaryVoteRow] = {}
    for p_dict in page_dicts:
        for b in p_dict.get("booths") or []:
            raw_votes = b.get("votes") or []
            if isinstance(raw_votes, dict):
                votes = [_safe_int(raw_votes.get(c, 0), field_name="vote") for c in candidates]
            else:
                votes = [_safe_int(v, field_name="vote") for v in raw_votes]
            if len(votes) != len(candidates):
                raise ScannedPDFError(f"Vote count {len(votes)} != {len(candidates)} candidates")
            booths.append(
                BoothVoteRow(
                    serial_no=str(b.get("serial_no", "")),
                    polling_station=str(b.get("polling_station", "")),
                    candidate_votes=dict(zip(candidates, votes)),
                    total_valid_votes=_safe_int(b.get("total_valid_votes"), field_name="tv"),
                    rejected_votes=_safe_int(b.get("rejected_votes"), field_name="rej"),
                    nota=_safe_int(b.get("nota"), field_name="nota"),
                    total_votes=_safe_int(b.get("total_votes"), field_name="tot"),
                    tendered_votes=_safe_int(b.get("tendered_votes"), field_name="tend"),
                )
            )
        for s in p_dict.get("summaries") or []:
            raw_votes = s.get("votes") or []
            if isinstance(raw_votes, dict):
                votes = [_safe_int(raw_votes.get(c, 0), field_name="sum_vote") for c in candidates]
            else:
                votes = [_safe_int(v, field_name="sum_vote") for v in raw_votes]
            if len(votes) != len(candidates):
                continue
            norm = _normalize_summary_label(str(s.get("label", "")))
            summaries[norm] = SummaryVoteRow(
                label=norm,
                candidate_votes=dict(zip(candidates, votes)),
                total_valid_votes=_safe_int(s.get("total_valid_votes"), field_name="sum_tv"),
                rejected_votes=_safe_int(s.get("rejected_votes"), field_name="sum_rej"),
                nota=_safe_int(s.get("nota"), field_name="sum_nota"),
                total_votes=_safe_int(s.get("total_votes"), field_name="sum_tot"),
                tendered_votes=_safe_int(s.get("tendered_votes"), field_name="sum_tend"),
            )

    if not booths:
        raise ScannedPDFError(f"Extracted 0 booths for {pdf_name}")
    return Form20Constituency(pdf_name, constituency_name, total_electors, candidates, booths, summaries)


def _process_single_pdf(stem: str, url: str, model: str, out_dir: Path) -> dict[str, object]:
    pdf_path = out_dir / f"{stem}.pdf"
    _download_pdf(url, pdf_path)
    doc = pdfium.PdfDocument(str(pdf_path))
    page_dicts: list[dict[str, object]] = []
    non_form20_head = 0
    for idx, page in enumerate(doc):
        pil_img = page.render(scale=1.5).to_pil().convert("RGB")
        p_dict = _ollama_extract_page(pil_img, model)
        if p_dict.get("non_form20"):
            if idx < 2:
                non_form20_head += 1
            if idx == 1 and non_form20_head == 2:
                raise NonForm20PDFError(f"{stem}.pdf flagged non-Form 20 on first 2 pages")
            continue
        page_dicts.append(p_dict)
    if not page_dicts:
        raise NonForm20PDFError(f"{stem}.pdf flagged non-Form 20 on all pages")

    parsed = _parse_page_dicts(f"{stem}.pdf", page_dicts)
    validate_form20_checksums(parsed)
    csv_path, json_path = export_form20_outputs(parsed, out_dir, stem=stem)
    return {"status": "pass", "csv": str(csv_path), "json": str(json_path), "booths": len(parsed.booths)}


def _run_worker(stem: str, url: str, prev_cat: str, model: str) -> None:
    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    utc_now = datetime.now(timezone.utc).isoformat()
    prefix = f"{FORM20_REPO_PREFIX}/"
    with tempfile.TemporaryDirectory(prefix=f"f20_w_{stem}_") as tmp:
        out_dir = Path(tmp)
        ops: list[object] = []
        try:
            res = _process_single_pdf(stem, url, model, out_dir)
            ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{stem}_booths.csv", path_or_fileobj=str(res["csv"])))
            ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{stem}_summary.json", path_or_fileobj=str(res["json"])))
            ops.append(CommitOperationDelete(path_in_repo=f"{prefix}{stem}_error.json"))
            api.create_commit(repo_id=HF_REPO_ID, repo_type="dataset", operations=ops, commit_message=f"GH Ollama PASS {stem} ({model})")
            print(f"PASS {stem} ({res['booths']} booths)")
        except NonForm20PDFError as exc:
            err_path = out_dir / f"{stem}_error.json"
            err_path.write_text(json.dumps({"stem": stem, "url": url, "category": "non_form20", "vlm_attempted": True, "vlm_backend": f"Ollama:{model}", "error": str(exc), "timestamp_utc": utc_now}, indent=2), encoding="utf-8")
            api.create_commit(repo_id=HF_REPO_ID, repo_type="dataset", operations=[CommitOperationAdd(path_in_repo=f"{prefix}{err_path.name}", path_or_fileobj=str(err_path))], commit_message=f"GH Ollama non_form20 {stem}")
            print(f"NON_FORM20 {stem}: {exc}")
        except Exception as exc:  # noqa: BLE001
            err_path = out_dir / f"{stem}_error.json"
            err_path.write_text(json.dumps({"stem": stem, "url": url, "category": prev_cat, "vlm_attempted": True, "vlm_backend": f"Ollama:{model}", "error": f"{type(exc).__name__}: {exc}", "timestamp_utc": utc_now}, indent=2), encoding="utf-8")
            api.create_commit(repo_id=HF_REPO_ID, repo_type="dataset", operations=[CommitOperationAdd(path_in_repo=f"{prefix}{err_path.name}", path_or_fileobj=str(err_path))], commit_message=f"GH Ollama error {stem}")
            print(f"FAIL {stem}: {type(exc).__name__}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sharded GitHub Actions Ollama runner for Maharashtra Form 20.")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--total-shards", type=int, default=20)
    parser.add_argument("--model", type=str, default="gemma4:e2b")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker-pdf", nargs=3, metavar=("STEM", "URL", "PREV_CAT"))
    args = parser.parse_args()

    if args.worker_pdf:
        _run_worker(args.worker_pdf[0], args.worker_pdf[1], args.worker_pdf[2], args.model)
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
    print(f"Shard {args.shard}/{args.total_shards}: {len(shard_items)} items (global queue={len(queue)}, passed={len(passed)}, model={args.model})")

    if args.dry_run:
        return

    for idx, (stem, url, prev_cat) in enumerate(shard_items, start=1):
        if time.monotonic() - start_time >= MAX_SHARD_SECONDS:
            print("Reached 5h shard runtime guard; exiting cleanly.")
            break
        print(f"[{idx}/{len(shard_items)}] Processing {stem}...")
        try:
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--model", args.model, "--worker-pdf", stem, url, prev_cat],
                timeout=MAX_PDF_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            print(f"TIMEOUT {stem} after {MAX_PDF_SECONDS}s (killed cleanly)")


if __name__ == "__main__":
    main()
