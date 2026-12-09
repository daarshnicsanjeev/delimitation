"""Cluster all pending Maharashtra Form 20 error JSONs and inspect failure buckets in detail."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import requests
from huggingface_hub import snapshot_download
from rapidocr_onnxruntime import RapidOCR

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from states.maharashtra import gh_grid_runner as ggr  # noqa: E402

HF_REPO_ID = "daarshnicsanjeev/mh-delimitation-checkpoints"


def _bucket_for(err: str, has_partial: bool, bad_count: int) -> str:
    if has_partial:
        return "partial_le20" if bad_count <= 20 else "partial_gt20"
    if err.strip() == "AssertionError:":
        return "assertion_empty"
    if "OCR text did not match Form 20 header" in err:
        return "header_fail"
    if "flagged non-Form 20" in err:
        return "non_form20_flagged"
    if "missing Form 20 markers" in err:
        return "missing_markers"
    if "cand_sum" in err or "Total Valid Votes" in err:
        return "booth_cand_sum"
    if "is not a Form 20 result sheet" in err or "Polling Station List" in err or "assembly-segment summary" in err:
        return "non_form20_confirmed"
    return "other"


def _load_buckets() -> tuple[dict[str, list[dict]], Counter]:
    dl = Path(
        snapshot_download(
            HF_REPO_ID,
            repo_type="dataset",
            allow_patterns=[
                "maharashtra/form20/*_booths.csv",
                "maharashtra/form20/*_error.json",
                "maharashtra/form20_partial/*_discrepancies.json",
            ],
        )
    )
    f20 = dl / "maharashtra" / "form20"
    f20p = dl / "maharashtra" / "form20_partial"
    passed = {p.name[: -len("_booths.csv")] for p in f20.glob("*_booths.csv")}

    disc_map: dict[str, dict] = {}
    for p in f20p.glob("*_discrepancies.json"):
        stem = p.name[: -len("_discrepancies.json")]
        if stem not in passed:
            disc_map[stem] = json.loads(p.read_text(encoding="utf-8"))

    by_bucket: dict[str, list[dict]] = defaultdict(list)
    sub_counts: Counter = Counter()
    for p in sorted(f20.glob("*_error.json")):
        stem = p.name[: -len("_error.json")]
        if stem in passed:
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        err = str(d.get("error") or d.get("message") or d)
        has_partial = stem in disc_map
        bad_count = len(disc_map[stem].get("bad", [])) if has_partial else 0
        bucket = _bucket_for(err, has_partial, bad_count)
        d["_bad_count"] = bad_count
        by_bucket[bucket].append(d)
        norm = re.sub(r"\d+", "N", err)[:90]
        sub_counts[(bucket, norm)] += 1
    return by_bucket, sub_counts


def _download_pdf(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=60, verify=False)
    resp.raise_for_status()
    dest.write_bytes(resp.content)


def _inspect_assertion_empty(items: list[dict], limit: int, cache_dir: Path) -> None:
    print(f"\n=== Inspecting {min(limit, len(items))}/{len(items)} 'assertion_empty' PDFs ===")
    for d in items[:limit]:
        stem, url = d["stem"], d["url"]
        pdf_path = cache_dir / f"{stem}.pdf"
        try:
            _download_pdf(url, pdf_path)
            with tempfile.TemporaryDirectory(prefix=f"audit_{stem}_") as tmp:
                res = ggr._process_single_pdf(stem, url, Path(tmp), Path(tmp))
                print(f"  {stem}: UNEXPECTED PASS ({res['booths']} booths)")
        except Exception as exc:  # noqa: BLE001
            frames = traceback.extract_tb(exc.__traceback__)
            last_f = frames[-1] if frames else None
            loc = f"{Path(last_f.filename).name}:{last_f.lineno}: {last_f.line}" if last_f else "?"
            print(f"  {stem}: {type(exc).__name__}: {exc} | AT {loc}")


def _inspect_header_fail(items: list[dict], limit: int, cache_dir: Path) -> None:
    print(f"\n=== Inspecting {min(limit, len(items))}/{len(items)} 'header_fail' PDFs ===")
    ocr = RapidOCR()
    for d in items[:limit]:
        stem, url = d["stem"], d["url"]
        pdf_path = cache_dir / f"{stem}.pdf"
        try:
            _download_pdf(url, pdf_path)
            doc = pdfium.PdfDocument(str(pdf_path))
            p0_txt = doc[0].get_textpage().get_text_range().strip().replace("\n", " | ")[:140]
            pil0 = doc[0].render(scale=1.5).to_pil().convert("RGB")
            w, h = pil0.size
            hits: dict[int, str] = {}
            for rot in (0, 90, 180, 270):
                im = pil0.rotate(rot, expand=True) if rot else pil0
                res, _ = ocr(np.array(im))
                txt = " ".join(t for _, t, _ in (res or []))
                if any(k in txt.upper() for k in ("FORM 20", "POLLING", "ELECTOR", "CANDIDATE", "VALID", "TOTAL", "NOTA")):
                    hits[rot] = txt[:120]
            print(f"  {stem}: pages={len(doc)} size={w}x{h} text_layer={p0_txt!r} | ocr_hits={hits}")
        except Exception as exc:  # noqa: BLE001
            print(f"  {stem}: ERR {type(exc).__name__}: {exc}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", choices=["assertion_empty", "header_fail", "non_form20_flagged", "missing_markers"], default=None)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--cache-dir", type=Path, default=Path("C:/tmp/audit_pdfs"))
    args = ap.parse_args()

    by_bucket, sub_counts = _load_buckets()
    print("=== Error Bucket Summary ===")
    for b, items in sorted(by_bucket.items(), key=lambda kv: -len(kv[1])):
        sample = [x["stem"] for x in items[:4]]
        print(f"  {b:22s}: {len(items):4d}  e.g. {sample}")
    print("\n=== Top Sub-Patterns ===")
    for (b, norm), cnt in sub_counts.most_common(15):
        print(f"  {cnt:4d} [{b}] {norm}")

    if args.inspect == "assertion_empty":
        _inspect_assertion_empty(by_bucket.get("assertion_empty", []), args.limit, args.cache_dir)
    elif args.inspect in ("header_fail", "non_form20_flagged", "missing_markers"):
        _inspect_header_fail(by_bucket.get(args.inspect, []), args.limit, args.cache_dir)


if __name__ == "__main__":
    main()
