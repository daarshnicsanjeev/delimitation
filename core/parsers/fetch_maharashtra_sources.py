"""Automated fetcher and availability inspector for Maharashtra delimitation data."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import urllib3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urlparse

import requests
from huggingface_hub import HfApi


MAX_RETRIES = 5
DEFAULT_TIMEOUT_S = 30
USER_AGENT = "Mozilla/5.0 (compatible; DelimitationFetcher/1.0)"

KAGGLE_RAW_DATASET = "sanjeevchaodhari/mh-raw-data"
HF_CHECKPOINT_REPO = "daarshnicsanjeev/mh-delimitation-checkpoints"

DATAMEET_MH_FILES = {
    "mh1.geojson": "https://raw.githubusercontent.com/datameet/indian_village_boundaries/master/mh/mh1.geojson",
    "mh2.geojson": "https://raw.githubusercontent.com/datameet/indian_village_boundaries/master/mh/mh2.geojson",
    "mh.csv": "https://raw.githubusercontent.com/datameet/indian_village_boundaries/master/mh/mh.csv",
}

CEO_FORM20_INDEX_URL = "https://ceoelection.maharashtra.gov.in/ceo/Form20-AC-Election-2024.aspx"
EXTRA_FORM20_PORTALS = [
    "https://ceoelection.maharashtra.gov.in/ceo/Form20-PC-Election-2024.aspx",
    "https://pune.gov.in/en/document-category/assembly-election-form-20/",
    "https://mumbaisuburban.gov.in/en/election-2024/",
]

# Suppress warnings only when explicitly falling back for gov.in portals with incomplete CA chains.
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


@dataclass
class FetchResult:
    """Outcome of a single URL fetch or probe."""

    name: str
    url: str
    ok: bool
    status_code: int | None = None
    size_bytes: int = 0
    local_path: Path | None = None
    note: str = ""


@dataclass
class DistrictCrawlResult:
    """Outcome of crawling a district election page for Form 20 PDFs."""

    district_url: str
    ok: bool
    status_code: int | None = None
    pdf_urls: list[str] = field(default_factory=list)
    note: str = ""


def inspect_kaggle_dataset(dataset_id: str = KAGGLE_RAW_DATASET) -> list[dict[str, str]]:
    """List files currently stored in the target Kaggle dataset via Kaggle CLI."""
    proc = subprocess.run(
        ["kaggle", "datasets", "files", dataset_id, "--csv"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"kaggle datasets files failed: {proc.stderr.strip() or proc.stdout.strip()}")

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if len(lines) <= 1:
        return []
    headers = [h.strip() for h in lines[0].split(",")]
    rows: list[dict[str, str]] = []
    for line in lines[1:]:
        parts = [p.strip() for p in line.split(",")]
        rows.append(dict(zip(headers, parts)))
    return rows


def inspect_hf_repo(repo_id: str = HF_CHECKPOINT_REPO) -> list[str]:
    """List files currently stored in the Hugging Face checkpoint dataset."""
    api = HfApi()
    return api.list_repo_files(repo_id=repo_id, repo_type="dataset")


def _request_with_retries(
    url: str,
    *,
    max_retries: int = MAX_RETRIES,
    timeout: int = DEFAULT_TIMEOUT_S,
    stream: bool = False,
    allow_insecure_fallback: bool = False,
) -> tuple[requests.Response | None, str]:
    """Perform GET with bounded retries and optional SSL fallback for gov.in chains."""
    attempts = min(max_retries, MAX_RETRIES)
    verify_ssl = True
    last_err = ""

    for attempt in range(1, attempts + 1):
        try:
            resp = requests.get(
                url,
                timeout=timeout,
                stream=stream,
                verify=verify_ssl,
                headers={"User-Agent": USER_AGENT},
                allow_redirects=True,
            )
            if resp.status_code == 200:
                note = "ssl_verify=False fallback (incomplete CA chain)" if not verify_ssl else ""
                return resp, note
            last_err = f"HTTP {resp.status_code}"
            if 400 <= resp.status_code < 500 and resp.status_code != 429:
                return resp, last_err
        except requests.exceptions.SSLError as exc:
            last_err = f"SSLError: {exc}"
            if allow_insecure_fallback and verify_ssl:
                verify_ssl = False
                continue
            return None, last_err
        except requests.RequestException as exc:
            last_err = f"{type(exc).__name__}: {exc}"

    return None, f"Failed after {attempts} attempts ({last_err})"


def download_file(
    name: str,
    url: str,
    dest_dir: Path,
    *,
    max_retries: int = MAX_RETRIES,
    allow_insecure_fallback: bool = False,
) -> FetchResult:
    """Download a single file into dest_dir with bounded retries."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    resp, note = _request_with_retries(
        url,
        max_retries=max_retries,
        stream=True,
        allow_insecure_fallback=allow_insecure_fallback,
    )
    if resp is None or resp.status_code != 200:
        return FetchResult(
            name=name,
            url=url,
            ok=False,
            status_code=resp.status_code if resp is not None else None,
            note=note,
        )

    out_path = dest_dir / name
    size = 0
    with out_path.open("wb") as fh:
        for chunk in resp.iter_content(chunk_size=1024 * 64):
            if chunk:
                fh.write(chunk)
                size += len(chunk)

    return FetchResult(
        name=name,
        url=url,
        ok=size > 0,
        status_code=resp.status_code,
        size_bytes=size,
        local_path=out_path,
        note=note,
    )


def fetch_datameet_maharashtra(staging_dir: Path) -> list[FetchResult]:
    """Fetch DataMeet Maharashtra village boundaries (mh1.geojson, mh2.geojson, mh.csv)."""
    results: list[FetchResult] = []
    for filename, url in DATAMEET_MH_FILES.items():
        res = download_file(filename, url, staging_dir)
        if res.ok and res.local_path and filename.endswith(".geojson"):
            with res.local_path.open("r", encoding="utf-8") as fh:
                head = fh.read(256).lstrip()
            if not head.startswith("{"):
                res.ok = False
                res.note = "Downloaded file is not valid JSON/GeoJSON"
        results.append(res)
    return results


def discover_form20_links(
    index_url: str = CEO_FORM20_INDEX_URL,
    *,
    max_districts: int = 15,
) -> tuple[FetchResult, list[DistrictCrawlResult]]:
    """Crawl CEO Maharashtra Form 20 index and probe district portals for PDF links."""
    resp, note = _request_with_retries(index_url, allow_insecure_fallback=True)
    if resp is None or resp.status_code != 200:
        return (
            FetchResult(
                name="ceo_form20_index",
                url=index_url,
                ok=False,
                status_code=resp.status_code if resp is not None else None,
                note=note,
            ),
            [],
        )

    index_result = FetchResult(
        name="ceo_form20_index",
        url=index_url,
        ok=True,
        status_code=resp.status_code,
        size_bytes=len(resp.content),
        note=note,
    )

    hrefs = re.findall(r'href=["\']([^"\']+)["\']', resp.text, re.IGNORECASE)
    district_urls: list[str] = []
    seen: set[str] = set()
    for href in hrefs:
        abs_url = urljoin(index_url, href.strip())
        parsed = urlparse(abs_url)
        host = parsed.netloc.lower()
        if not (host.endswith(".gov.in") or host.endswith(".nic.in")):
            continue
        if "ceoelection.maharashtra.gov.in" in host:
            continue
        if any(abs_url.lower().endswith(ext) for ext in (".pdf", ".css", ".js", ".png", ".jpg")):
            continue
        if abs_url not in seen:
            seen.add(abs_url)
            district_urls.append(abs_url)

    crawl_results: list[DistrictCrawlResult] = []
    for dist_url in district_urls[:max_districts]:
        d_resp, d_note = _request_with_retries(dist_url, max_retries=2, allow_insecure_fallback=True)
        if d_resp is None or d_resp.status_code != 200:
            crawl_results.append(
                DistrictCrawlResult(
                    district_url=dist_url,
                    ok=False,
                    status_code=d_resp.status_code if d_resp is not None else None,
                    note=d_note,
                )
            )
            continue

        raw_pdfs = re.findall(r'href=["\']([^"\']+\.pdf(?:\?[^"\']*)?)["\']', d_resp.text, re.IGNORECASE)
        pdfs = list(dict.fromkeys(urljoin(dist_url, p.strip()) for p in raw_pdfs))
        crawl_results.append(
            DistrictCrawlResult(
                district_url=dist_url,
                ok=len(pdfs) > 0,
                status_code=d_resp.status_code,
                pdf_urls=pdfs,
                note=d_note or ("No PDF links found on page" if not pdfs else ""),
            )
        )

    return index_result, crawl_results


def expand_form20_manifest(manifest_path: Path, *, max_pages_per_portal: int = 10) -> dict[str, object]:
    """Crawl CEO AC/PC pages + Pune/Mumbai Suburban portals and append new PDFs to manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing_urls: set[str] = set()
    by_url: dict[str, dict[str, object]] = {}
    for d in manifest.get("districts", []):
        by_url[d["url"]] = d
        existing_urls.update(d.get("pdf_urls", []))

    # Gather all district portals from AC index + extra portals
    _, ac_crawls = discover_form20_links(CEO_FORM20_INDEX_URL, max_districts=60)
    candidate_portals = [d.district_url for d in ac_crawls] + list(EXTRA_FORM20_PORTALS)

    new_urls_total = 0
    visited_pages: set[str] = set()
    for portal_url in dict.fromkeys(candidate_portals):
        queue = [portal_url]
        pages_crawled = 0
        portal_pdfs: list[str] = []
        last_status = None
        last_note = ""

        while queue and pages_crawled < max_pages_per_portal:
            page_url = queue.pop(0)
            if page_url in visited_pages:
                continue
            visited_pages.add(page_url)
            pages_crawled += 1
            resp, note = _request_with_retries(page_url, max_retries=2, timeout=20, allow_insecure_fallback=True)
            if resp is None or resp.status_code != 200:
                last_status = resp.status_code if resp is not None else None
                last_note = note
                continue
            last_status = resp.status_code
            last_note = note
            for pdf_href in re.findall(r'href=["\']([^"\']+\.pdf(?:\?[^"\']*)?)["\']', resp.text, re.IGNORECASE):
                pdf_abs = urljoin(page_url, pdf_href.strip())
                if pdf_abs not in portal_pdfs:
                    portal_pdfs.append(pdf_abs)
            for pg_href in re.findall(r'href=["\']([^"\']+/page/\d+/?[^"\']*)["\']', resp.text, re.IGNORECASE):
                pg_abs = urljoin(page_url, pg_href.strip())
                if pg_abs not in visited_pages and pg_abs not in queue:
                    queue.append(pg_abs)

        added = [u for u in portal_pdfs if u not in existing_urls]
        existing_urls.update(added)
        new_urls_total += len(added)

        if portal_url in by_url:
            entry = by_url[portal_url]
            entry["pdf_urls"] = list(dict.fromkeys(list(entry.get("pdf_urls", [])) + added))
            entry["pdf_count"] = len(entry["pdf_urls"])
            if added:
                entry["ok"] = True
        else:
            manifest.setdefault("districts", []).append(
                {
                    "url": portal_url,
                    "ok": len(portal_pdfs) > 0,
                    "status_code": last_status,
                    "pdf_count": len(portal_pdfs),
                    "pdf_urls": portal_pdfs,
                    "note": last_note,
                }
            )

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"new_urls_added": new_urls_total, "total_unique_urls": len(existing_urls), "total_portals": len(manifest["districts"])}


def probe_district_portals(
    registry_path: Path,
    manifest_path: Path,
    *,
    max_retries: int = 2,
    timeout_s: int = 10,
    max_pages_per_url: int = 5,
) -> dict[str, object]:
    """Probe all 36 district portals with bounded retries, update registry and manifest."""
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing_urls: set[str] = {u for d in manifest.get("districts", []) for u in d.get("pdf_urls", [])}
    by_url: dict[str, dict[str, object]] = {d["url"]: d for d in manifest.get("districts", [])}

    reachable_with_pdfs: list[str] = []
    reachable_empty: list[str] = []
    unreachable: list[str] = []
    total_new_urls = 0

    for entry in registry.get("districts", []):
        dist_name = entry["district"]
        probe_results: list[dict[str, object]] = []
        dist_pdfs: list[str] = []
        any_http_200 = False

        for base_url in entry.get("candidate_urls", []):
            queue = [base_url]
            visited: set[str] = set()
            url_pdfs: list[str] = []
            last_status = None
            last_note = ""

            while queue and len(visited) < max_pages_per_url:
                page_url = queue.pop(0)
                if page_url in visited:
                    continue
                visited.add(page_url)
                resp, note = _request_with_retries(
                    page_url,
                    max_retries=min(max_retries, MAX_RETRIES),
                    timeout=timeout_s,
                    allow_insecure_fallback=True,
                )
                if resp is None or resp.status_code != 200:
                    last_status = resp.status_code if resp is not None else None
                    last_note = note
                    continue
                any_http_200 = True
                last_status = resp.status_code
                last_note = note
                for pdf_href in re.findall(r'href=["\']([^"\']+\.pdf(?:\?[^"\']*)?)["\']', resp.text, re.IGNORECASE):
                    pdf_abs = urljoin(page_url, pdf_href.strip())
                    if pdf_abs not in url_pdfs:
                        url_pdfs.append(pdf_abs)
                for pg_href in re.findall(r'href=["\']([^"\']+/page/\d+/?[^"\']*)["\']', resp.text, re.IGNORECASE):
                    pg_abs = urljoin(page_url, pg_href.strip())
                    if pg_abs not in visited and pg_abs not in queue:
                        queue.append(pg_abs)

            added = [u for u in url_pdfs if u not in existing_urls]
            existing_urls.update(added)
            total_new_urls += len(added)
            dist_pdfs.extend(url_pdfs)

            probe_results.append(
                {
                    "url": base_url,
                    "status_code": last_status,
                    "pdf_count": len(url_pdfs),
                    "new_urls_added": len(added),
                    "note": last_note,
                }
            )
            if url_pdfs:
                if base_url in by_url:
                    m_entry = by_url[base_url]
                    m_entry["pdf_urls"] = list(dict.fromkeys(list(m_entry.get("pdf_urls", [])) + added))
                    m_entry["pdf_count"] = len(m_entry["pdf_urls"])
                    m_entry["ok"] = True
                else:
                    new_m = {
                        "url": base_url,
                        "ok": True,
                        "status_code": last_status,
                        "pdf_count": len(url_pdfs),
                        "pdf_urls": url_pdfs,
                        "note": last_note,
                    }
                    manifest.setdefault("districts", []).append(new_m)
                    by_url[base_url] = new_m

        entry["probe_results"] = probe_results
        entry["total_pdfs_found"] = len(dict.fromkeys(dist_pdfs))
        if entry["total_pdfs_found"] > 0:
            entry["status"] = "reachable_with_pdfs"
            reachable_with_pdfs.append(dist_name)
        elif any_http_200:
            entry["status"] = "reachable_empty"
            reachable_empty.append(dist_name)
        else:
            entry["status"] = "unreachable"
            unreachable.append(dist_name)

    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "total_districts": len(registry.get("districts", [])),
        "reachable_with_pdfs": reachable_with_pdfs,
        "reachable_empty": reachable_empty,
        "unreachable": unreachable,
        "new_urls_added": total_new_urls,
        "manifest_total_unique_urls": len(existing_urls),
    }


def fetch_sample_form20_pdfs(
    crawl_results: Iterable[DistrictCrawlResult],
    staging_dir: Path,
    *,
    limit: int = 2,
) -> list[FetchResult]:
    """Download up to `limit` sample Form 20 PDFs and verify their %PDF header."""
    samples: list[FetchResult] = []
    for dist in crawl_results:
        for pdf_url in dist.pdf_urls:
            if len(samples) >= limit:
                return samples
            filename = Path(urlparse(pdf_url).path).name or f"sample_{len(samples) + 1}.pdf"
            res = download_file(filename, pdf_url, staging_dir, allow_insecure_fallback=True)
            if res.ok and res.local_path:
                with res.local_path.open("rb") as fh:
                    magic = fh.read(5)
                if magic != b"%PDF-":
                    res.ok = False
                    res.note = f"Expected %PDF- header, got {magic!r}"
            samples.append(res)
    return samples


def upload_staging_to_kaggle(
    staging_dir: Path,
    dataset_id: str = KAGGLE_RAW_DATASET,
    version_notes: str = "Add DataMeet Maharashtra GIS and Form 20 sample/manifest",
) -> str:
    """Preserve existing Kaggle dataset files and upload staging_dir as a new version."""
    existing_dir = staging_dir / "_existing"
    existing_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", dataset_id, "-p", str(existing_dir), "--unzip"],
        capture_output=True,
        text=True,
        check=True,
    )
    for item in existing_dir.iterdir():
        target = staging_dir / item.name
        if item.is_file() and not target.exists():
            item.replace(target)
    for item in existing_dir.iterdir():
        if item.exists():
            item.unlink()
    existing_dir.rmdir()

    meta_proc = subprocess.run(
        ["kaggle", "datasets", "metadata", "-p", str(staging_dir), dataset_id],
        capture_output=True,
        text=True,
        check=False,
    )
    meta_path = staging_dir / "dataset-metadata.json"
    if meta_proc.returncode == 0 and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = {
            "title": dataset_id.split("/", 1)[1],
            "licenses": [{"name": "CC0-1.0"}],
        }
    meta["id"] = dataset_id
    meta.setdefault("title", dataset_id.split("/", 1)[1])
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    push_proc = subprocess.run(
        ["kaggle", "datasets", "version", "-p", str(staging_dir), "-m", version_notes, "--dir-mode", "zip"],
        capture_output=True,
        text=True,
        check=False,
    )
    if push_proc.returncode != 0:
        raise RuntimeError(f"kaggle datasets version failed: {push_proc.stderr.strip() or push_proc.stdout.strip()}")
    return push_proc.stdout.strip()


def run_maharashtra_fetch(
    *,
    upload_kaggle: bool = False,
    sample_pdf_limit: int = 2,
    max_districts: int = 15,
) -> dict[str, object]:
    """Run full inspection, DataMeet GIS download, Form 20 crawl, and optional Kaggle upload."""
    kaggle_files = inspect_kaggle_dataset()
    hf_files = inspect_hf_repo()

    with tempfile.TemporaryDirectory(prefix="mh_fetch_") as tmp:
        staging = Path(tmp)
        datameet_results = fetch_datameet_maharashtra(staging)
        ceo_index, district_crawls = discover_form20_links(max_districts=max_districts)
        sample_pdfs = fetch_sample_form20_pdfs(district_crawls, staging, limit=sample_pdf_limit)

        manifest = {
            "ceo_index": {"url": ceo_index.url, "ok": ceo_index.ok, "note": ceo_index.note},
            "districts": [
                {
                    "url": d.district_url,
                    "ok": d.ok,
                    "status_code": d.status_code,
                    "pdf_count": len(d.pdf_urls),
                    "pdf_urls": d.pdf_urls,
                    "note": d.note,
                }
                for d in district_crawls
            ],
        }
        (staging / "maharashtra_form20_manifest.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )

        kaggle_upload_msg = ""
        if upload_kaggle:
            kaggle_upload_msg = upload_staging_to_kaggle(staging)

    return {
        "kaggle_existing": kaggle_files,
        "hf_existing": hf_files,
        "datameet_results": datameet_results,
        "ceo_index": ceo_index,
        "district_crawls": district_crawls,
        "sample_pdfs": sample_pdfs,
        "kaggle_upload_msg": kaggle_upload_msg,
    }
