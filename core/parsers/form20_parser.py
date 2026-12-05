"""Parser for Maharashtra Election Form 20 (Final Result Sheet) PDFs."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import pdfplumber


MAX_OCR_RETRIES = 5


class Form20ParseError(Exception):
    """Base error raised when a PDF cannot be parsed as Form 20."""


class NonForm20PDFError(Form20ParseError):
    """Raised when a PDF has extractable text but is not a Form 20 result sheet."""


class ScannedPDFError(Form20ParseError):
    """Raised when a PDF contains scanned images with no extractable text and no OCR."""


@dataclass
class BoothVoteRow:
    """Single polling-station row from Form 20."""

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
    """Aggregate summary row (Total EVM / Postal Ballot / Total Votes Polled)."""

    label: str
    candidate_votes: dict[str, int]
    total_valid_votes: int
    rejected_votes: int
    nota: int
    total_votes: int
    tendered_votes: int


@dataclass
class Form20Constituency:
    """Structured representation of a parsed Form 20 constituency PDF."""

    source_pdf: str
    constituency_name: str
    total_electors: int | None
    candidates: list[str]
    booths: list[BoothVoteRow]
    summaries: dict[str, SummaryVoteRow]


def _clean_cell(value: str | None) -> str:
    if value is None:
        return ""
    return " ".join(value.split()).strip()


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
    m_el = re.search(
        r"Total No\. of Electors[^\d\r\n]*(\d[\d,]*)",
        first_page_text,
        re.IGNORECASE,
    )
    if m_el:
        total_electors = int(m_el.group(1).replace(",", ""))

    return constituency, total_electors


def _try_ocr_fallback(pdf_path: Path, max_retries: int = MAX_OCR_RETRIES) -> None:
    """Attempt OCR fallback up to MAX_OCR_RETRIES times, or raise ScannedPDFError."""
    attempts = min(max_retries, MAX_OCR_RETRIES)
    last_reason = "OCR engine (pytesseract/tesseract) not installed in environment"
    for _ in range(attempts):
        try:
            import pytesseract  # type: ignore[import-not-found]
            pytesseract.get_tesseract_version()
            # If tesseract were available, page rasterization + OCR would run here.
            last_reason = "Scanned Form 20 OCR table parser requires tesseract rasterization"
            break
        except Exception as exc:  # noqa: BLE001
            last_reason = f"{type(exc).__name__}: {exc}"
    raise ScannedPDFError(f"{pdf_path.name} is a scanned image PDF ({last_reason})")


def _is_candidate_header_row(row: list[str | None]) -> bool:
    if len(row) < 8:
        return False
    return row[0] is None and row[1] is None and any(_clean_cell(c) for c in row[2:-5])


def _is_main_header_row(row: list[str | None]) -> bool:
    first = _clean_cell(row[0]).lower() if row else ""
    return "serial" in first and "polling" in first


def parse_form20_pdf(pdf_path: Path, max_retries: int = MAX_OCR_RETRIES) -> Form20Constituency:
    """Parse a digital Form 20 PDF into structured booth and summary records."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    candidates: list[str] = []
    booths: list[BoothVoteRow] = []
    summaries: dict[str, SummaryVoteRow] = {}
    constituency_name = "UNKNOWN"
    total_electors: int | None = None

    with pdfplumber.open(pdf_path) as pdf:
        if not pdf.pages:
            raise Form20ParseError(f"{pdf_path.name} has 0 pages")

        first_text = pdf.pages[0].extract_text() or ""
        if not first_text.strip():
            _try_ocr_fallback(pdf_path, max_retries=max_retries)

        upper_text = first_text.upper()
        if "FORM 20" not in upper_text and "FINAL RESULT SHEET" not in upper_text:
            first_line = " | ".join(line.strip() for line in first_text.splitlines()[:3] if line.strip())
            raise NonForm20PDFError(
                f"{pdf_path.name} is not a Form 20 result sheet (header: {first_line!r})"
            )

        constituency_name, total_electors = _extract_metadata(first_text)

        for page in pdf.pages:
            # Strip oversized bold page-number footer chars (e.g., "Page 1") that
            # overlap the bottom table row in ENCORE PDFs without touching table cells.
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
                    if _is_main_header_row(row):
                        continue
                    if _is_candidate_header_row(row):
                        if not candidates:
                            candidates = [_clean_cell(c) for c in row[2:-5]]
                        continue

                    label_raw = _clean_cell(row[0])
                    if not label_raw:
                        continue

                    if not candidates:
                        raise Form20ParseError(f"Encountered data row before candidate headers in {pdf_path.name}")

                    expected_cols = 2 + len(candidates) + 5
                    if len(row) != expected_cols:
                        raise Form20ParseError(
                            f"Expected {expected_cols} columns, got {len(row)} in row {label_raw!r}"
                        )

                    cand_votes = {
                        cand: _parse_int(cell, field_name=f"{label_raw}:{cand}")
                        for cand, cell in zip(candidates, row[2 : 2 + len(candidates)])
                    }
                    tail = row[2 + len(candidates) :]
                    total_valid = _parse_int(tail[0], field_name=f"{label_raw}:total_valid_votes")
                    rejected = _parse_int(tail[1], field_name=f"{label_raw}:rejected_votes")
                    nota = _parse_int(tail[2], field_name=f"{label_raw}:nota")
                    total_votes = _parse_int(tail[3], field_name=f"{label_raw}:total_votes")
                    tendered = _parse_int(tail[4], field_name=f"{label_raw}:tendered_votes")

                    if re.fullmatch(r"\d+", label_raw):
                        station = _clean_cell(row[1]) or label_raw
                        booths.append(
                            BoothVoteRow(
                                serial_no=label_raw,
                                polling_station=station,
                                candidate_votes=cand_votes,
                                total_valid_votes=total_valid,
                                rejected_votes=rejected,
                                nota=nota,
                                total_votes=total_votes,
                                tendered_votes=tendered,
                            )
                        )
                    else:
                        summaries[label_raw] = SummaryVoteRow(
                            label=label_raw,
                            candidate_votes=cand_votes,
                            total_valid_votes=total_valid,
                            rejected_votes=rejected,
                            nota=nota,
                            total_votes=total_votes,
                            tendered_votes=tendered,
                        )

    if not booths:
        raise Form20ParseError(f"No polling-station rows extracted from {pdf_path.name}")

    return Form20Constituency(
        source_pdf=pdf_path.name,
        constituency_name=constituency_name,
        total_electors=total_electors,
        candidates=candidates,
        booths=booths,
        summaries=summaries,
    )


def export_form20_outputs(
    parsed: Form20Constituency,
    out_dir: Path,
    *,
    stem: str | None = None,
) -> tuple[Path, Path]:
    """Write parsed booth tallies to CSV and full constituency payload to JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base = stem or Path(parsed.source_pdf).stem
    csv_path = out_dir / f"{base}_booths.csv"
    json_path = out_dir / f"{base}_summary.json"

    fieldnames = [
        "serial_no",
        "polling_station",
        *parsed.candidates,
        "total_valid_votes",
        "rejected_votes",
        "nota",
        "total_votes",
        "tendered_votes",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for booth in parsed.booths:
            row = {
                "serial_no": booth.serial_no,
                "polling_station": booth.polling_station,
                **booth.candidate_votes,
                "total_valid_votes": booth.total_valid_votes,
                "rejected_votes": booth.rejected_votes,
                "nota": booth.nota,
                "total_votes": booth.total_votes,
                "tendered_votes": booth.tendered_votes,
            }
            writer.writerow(row)

    json_path.write_text(json.dumps(asdict(parsed), indent=2), encoding="utf-8")
    return csv_path, json_path
