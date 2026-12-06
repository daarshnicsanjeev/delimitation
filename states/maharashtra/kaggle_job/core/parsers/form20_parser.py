"""Parser for Maharashtra Election Form 20 (Final Result Sheet) PDFs."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import pdfplumber


MAX_OCR_RETRIES = 5
ZERO_TOKENS = {"", "-", "--", "nil", "nill", "na", "n.a."}


class Form20ParseError(Exception):
    """Base error raised when a PDF cannot be parsed as Form 20."""


class NonForm20PDFError(Form20ParseError):
    """Raised when a PDF has extractable text but is not a booth-wise Form 20 result sheet."""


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
    m_el = re.search(
        r"Total No\. of Electors[^\d\r\n]*(\d[\d,]*)",
        first_page_text,
        re.IGNORECASE,
    )
    if m_el:
        total_electors = int(m_el.group(1).replace(",", ""))

    return constituency, total_electors


def ocr_pdf_pages(pdf_path: Path, max_retries: int = MAX_OCR_RETRIES) -> list[str]:
    """Rasterize scanned PDF pages via pypdfium2 and run pytesseract with bounded retries."""
    attempts = min(max_retries, MAX_OCR_RETRIES)
    last_reason = "OCR engine (pytesseract/tesseract) not installed in environment"
    for _ in range(attempts):
        try:
            import pypdfium2 as pdfium  # type: ignore[import-not-found]
            import pytesseract  # type: ignore[import-not-found]

            pytesseract.get_tesseract_version()
            doc = pdfium.PdfDocument(str(pdf_path))
            texts: list[str] = []
            for page in doc:
                bitmap = page.render(scale=2.0)
                pil_img = bitmap.to_pil()
                texts.append(pytesseract.image_to_string(pil_img, config="--psm 6"))
            return texts
        except Exception as exc:  # noqa: BLE001
            last_reason = f"{type(exc).__name__}: {exc}"
    raise ScannedPDFError(f"{pdf_path.name} is a scanned image PDF ({last_reason})")


def _parse_ocr_lines(pdf_path: Path, page_texts: list[str]) -> Form20Constituency:
    """Parse OCR'd text lines into Form20Constituency when tesseract is available."""
    full_text = "\n".join(page_texts)
    upper_text = full_text.upper()
    if "FORM 20" not in upper_text and "FINAL RESULT SHEET" not in upper_text:
        raise ScannedPDFError(f"{pdf_path.name} OCR text did not match Form 20 header")
    constituency_name, total_electors = _extract_metadata(full_text)
    raise ScannedPDFError(
        f"{pdf_path.name} OCR extracted {len(page_texts)} pages for {constituency_name} "
        f"(electors={total_electors}); tabular OCR column alignment required"
    )


def _is_main_header_row(row: list[str | None]) -> bool:
    first = _clean_cell(row[0]).lower() if row else ""
    return ("serial" in first and "polling" in first) or ("name of assembly segment" in first)


def _is_candidate_header_row(row: list[str | None], data_start_col: int) -> bool:
    if len(row) < data_start_col + 6:
        return False
    if _clean_cell(row[0]) != "":
        return False
    cand_slice = row[data_start_col:-5]
    if not any(_clean_cell(c) for c in cand_slice):
        return False
    # Skip candidate index subheader row like ['1', '2', '3', ...]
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


def parse_form20_pdf(
    pdf_path: Path,
    max_retries: int = MAX_OCR_RETRIES,
    *,
    enable_ocr: bool = False,
) -> Form20Constituency:
    """Parse a digital Form 20 PDF into structured booth and summary records."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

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
                ocr_texts = ocr_pdf_pages(pdf_path, max_retries=max_retries)
                return _parse_ocr_lines(pdf_path, ocr_texts)
            raise ScannedPDFError(f"{pdf_path.name} is a scanned image PDF (no extractable text)")

        upper_text = first_text.upper()
        if "FORM 20" not in upper_text and "FINAL RESULT SHEET" not in upper_text:
            first_line = " | ".join(line.strip() for line in first_text.splitlines()[:3] if line.strip())
            raise NonForm20PDFError(
                f"{pdf_path.name} is not a Form 20 result sheet (header: {first_line!r})"
            )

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
                for row in table:
                    if not row or len(row) < 7:
                        continue
                    if _is_main_header_row(row):
                        first_low = _clean_cell(row[0]).lower()
                        if "name of assembly segment" in first_low:
                            saw_segment_summary_only = True
                        table_data_start = 2 if (len(row) > 1 and row[1] is None) else 1
                        continue
                    if _is_candidate_header_row(row, table_data_start):
                        if not candidates:
                            candidates = [_clean_cell(c) for c in row[table_data_start:-5]]
                        continue

                    label_raw = _clean_cell(row[0])
                    if not label_raw:
                        continue
                    # Skip merged banner rows inside tables (e.g. "ANNEXURE - 45 ...")
                    if all(_clean_cell(c) == "" for c in row[1:]):
                        continue
                    if _is_placeholder_row(row, table_data_start):
                        continue
                    if not candidates:
                        raise Form20ParseError(f"Encountered data row before candidate headers in {pdf_path.name}")

                    # Support both 1-column and 2-column polling-station prefixes on summary pages
                    row_data_start = table_data_start
                    if len(row) == 1 + len(candidates) + 5:
                        row_data_start = 1
                    elif len(row) == 2 + len(candidates) + 5:
                        row_data_start = 2
                    else:
                        raise Form20ParseError(
                            f"Column count mismatch in row {label_raw!r}: got {len(row)}, "
                            f"expected {1 + len(candidates) + 5} or {2 + len(candidates) + 5}"
                        )

                    # Skip column-number subheader rows like ['1', '1', '2', '3', '4', ..., '18', '19']
                    if label_raw == "1" and len(candidates) >= 3:
                        first_three = [_clean_cell(c) for c in row[row_data_start : row_data_start + 3]]
                        if first_three == ["2", "3", "4"]:
                            continue

                    cand_votes = {
                        cand: _parse_int(cell, field_name=f"{label_raw}:{cand}")
                        for cand, cell in zip(candidates, row[row_data_start : row_data_start + len(candidates)])
                    }
                    tail = row[row_data_start + len(candidates) :]
                    total_valid = _parse_int(tail[0], field_name=f"{label_raw}:total_valid_votes")
                    rejected = _parse_int(tail[1], field_name=f"{label_raw}:rejected_votes")
                    nota = _parse_int(tail[2], field_name=f"{label_raw}:nota")
                    total_votes = _parse_int(tail[3], field_name=f"{label_raw}:total_votes")
                    tendered = _parse_int(tail[4], field_name=f"{label_raw}:tendered_votes")

                    if re.fullmatch(r"\d+[A-Za-z]?", label_raw):
                        station = _clean_cell(row[1]) if row_data_start == 2 else label_raw
                        booths.append(
                            BoothVoteRow(
                                serial_no=label_raw,
                                polling_station=station or label_raw,
                                candidate_votes=cand_votes,
                                total_valid_votes=total_valid,
                                rejected_votes=rejected,
                                nota=nota,
                                total_votes=total_votes,
                                tendered_votes=tendered,
                            )
                        )
                    else:
                        norm_label = _normalize_summary_label(label_raw)
                        summaries[norm_label] = SummaryVoteRow(
                            label=norm_label,
                            candidate_votes=cand_votes,
                            total_valid_votes=total_valid,
                            rejected_votes=rejected,
                            nota=nota,
                            total_votes=total_votes,
                            tendered_votes=tendered,
                        )

    if not booths:
        if saw_segment_summary_only:
            raise NonForm20PDFError(f"{pdf_path.name} is an assembly-segment summary (not booth-wise Form 20)")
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
