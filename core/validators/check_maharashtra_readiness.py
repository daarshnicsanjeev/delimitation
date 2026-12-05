"""Readiness check CLI for Maharashtra raw data availability."""

from __future__ import annotations

import argparse

from core.parsers.fetch_maharashtra_sources import (
    DistrictCrawlResult,
    FetchResult,
    run_maharashtra_fetch,
)


def print_availability_report(report: dict[str, object]) -> None:
    """Print a structured availability report for Maharashtra data sources."""
    kaggle_existing: list[dict[str, str]] = report["kaggle_existing"]  # type: ignore[assignment]
    hf_existing: list[str] = report["hf_existing"]  # type: ignore[assignment]
    datameet_results: list[FetchResult] = report["datameet_results"]  # type: ignore[assignment]
    ceo_index: FetchResult = report["ceo_index"]  # type: ignore[assignment]
    district_crawls: list[DistrictCrawlResult] = report["district_crawls"]  # type: ignore[assignment]
    sample_pdfs: list[FetchResult] = report["sample_pdfs"]  # type: ignore[assignment]
    kaggle_upload_msg: str = report["kaggle_upload_msg"]  # type: ignore[assignment]

    print("=== (a) ALREADY IN KAGGLE / HUGGING FACE ===")
    print(f"Kaggle (sanjeevchaodhari/mh-raw-data): {len(kaggle_existing)} file(s)")
    for row in kaggle_existing:
        print(f"  - {row.get('name', '?')} ({row.get('size', '?')} bytes)")
    print(f"Hugging Face (daarshnicsanjeev/mh-delimitation-checkpoints): {len(hf_existing)} file(s)")
    for f in hf_existing:
        print(f"  - {f}")

    print("\n=== (b) AUTO-FETCHED SUCCESSFULLY ===")
    for res in datameet_results:
        if res.ok:
            print(f"  - {res.name}: {res.size_bytes:,} bytes ({res.url})")
    if ceo_index.ok:
        note = f" [{ceo_index.note}]" if ceo_index.note else ""
        print(f"  - CEO Form 20 index: HTTP {ceo_index.status_code}{note}")
    reachable_districts = [d for d in district_crawls if d.ok]
    total_pdfs = sum(len(d.pdf_urls) for d in reachable_districts)
    print(f"  - District Form 20 portals with PDFs: {len(reachable_districts)}/{len(district_crawls)} ({total_pdfs} PDFs discovered)")
    for pdf in sample_pdfs:
        if pdf.ok:
            print(f"  - Sample Form 20 PDF: {pdf.name} ({pdf.size_bytes:,} bytes) from {pdf.url}")
    if kaggle_upload_msg:
        print(f"  - Kaggle dataset upload: {kaggle_upload_msg}")

    print("\n=== (c) REQUIRES MANUAL RETRIEVAL OR ALTERNATIVE SOURCE ===")
    failed_dm = [res for res in datameet_results if not res.ok]
    for res in failed_dm:
        print(f"  - {res.name}: FAILED ({res.note}) -> {res.url}")
    if not ceo_index.ok:
        print(f"  - CEO Form 20 index: FAILED ({ceo_index.note}) -> {ceo_index.url}")
    blocked_districts = [d for d in district_crawls if not d.ok]
    for d in blocked_districts:
        print(f"  - District portal ({d.district_url}): {d.note}")
    failed_pdfs = [p for p in sample_pdfs if not p.ok]
    for p in failed_pdfs:
        print(f"  - Sample PDF ({p.url}): FAILED ({p.note})")
    print("  - 2011 Census PCA (Maharashtra) & AC/PC/Booth geocodes: not yet fetched; add to mh-raw-data before running validation gates.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Maharashtra data readiness and fetch public sources.")
    parser.add_argument("--upload-kaggle", action="store_true", help="Upload fetched files to sanjeevchaodhari/mh-raw-data.")
    parser.add_argument("--sample-pdfs", type=int, default=2, help="Number of sample Form 20 PDFs to test-download.")
    parser.add_argument("--max-districts", type=int, default=15, help="Max district portals to crawl from CEO index.")
    args = parser.parse_args()

    report = run_maharashtra_fetch(
        upload_kaggle=args.upload_kaggle,
        sample_pdf_limit=args.sample_pdfs,
        max_districts=args.max_districts,
    )
    print_availability_report(report)


if __name__ == "__main__":
    main()
