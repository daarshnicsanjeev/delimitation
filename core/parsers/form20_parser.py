"""Parser for Maharashtra Election Form 20 (Final Result Sheet) PDFs."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

import pdfplumber


MAX_OCR_RETRIES = 5
ZERO_TOKENS = {"", "-", "--", "nil", "nill", "na", "n.a."}
WINDOWS_TESSERACT_PATH = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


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


@dataclass
class OcrWord:
    """Single OCR word with pixel bounding box."""

    text: str
    left: int
    top: int
    width: int
    height: int

    @property
    def x_center(self) -> float:
        return self.left + self.width / 2.0

    @property
    def y_center(self) -> float:
        return self.top + self.height / 2.0


def _configure_tesseract(pytesseract_mod: object) -> None:
    if shutil.which("tesseract"):
        return
    if os.name == "nt" and WINDOWS_TESSERACT_PATH.exists():
        pytesseract_mod.pytesseract.tesseract_cmd = str(WINDOWS_TESSERACT_PATH)  # type: ignore[attr-defined]


def _preprocess_ocr_image(pil_img: object) -> object:
    """Convert to grayscale, autocontrast, threshold, and crop outer margins for cleaner OCR."""
    from PIL import ImageOps  # type: ignore[import-not-found]

    gray = pil_img.convert("L")  # type: ignore[attr-defined]
    w, h = gray.size
    cropped = gray.crop((int(w * 0.01), int(h * 0.03), int(w * 0.99), int(h * 0.97)))
    contrasted = ImageOps.autocontrast(cropped, cutoff=1)
    return contrasted.point(lambda px: 0 if px < 165 else 255)


def ocr_pdf_pages(pdf_path: Path, max_retries: int = MAX_OCR_RETRIES) -> list[list[OcrWord]]:
    """Rasterize scanned PDF pages via pypdfium2 and extract word boxes with pytesseract."""
    attempts = min(max_retries, MAX_OCR_RETRIES)
    last_reason = "OCR engine (pytesseract/tesseract) not installed in environment"
    for _ in range(attempts):
        try:
            import pypdfium2 as pdfium  # type: ignore[import-not-found]
            import pytesseract  # type: ignore[import-not-found]

            _configure_tesseract(pytesseract)
            pytesseract.get_tesseract_version()
            doc = pdfium.PdfDocument(str(pdf_path))
            pages_words: list[list[OcrWord]] = []
            for page in doc:
                bitmap = page.render(scale=2.0)
                pil_img = _preprocess_ocr_image(bitmap.to_pil())
                data = pytesseract.image_to_data(
                    pil_img,
                    config="--psm 6",
                    output_type=pytesseract.Output.DICT,
                )
                words: list[OcrWord] = []
                n = len(data["text"])
                for i in range(n):
                    txt = str(data["text"][i]).strip()
                    if not txt:
                        continue
                    words.append(
                        OcrWord(
                            text=txt,
                            left=int(data["left"][i]),
                            top=int(data["top"][i]),
                            width=int(data["width"][i]),
                            height=int(data["height"][i]),
                        )
                    )
                pages_words.append(words)
            return pages_words
        except Exception as exc:  # noqa: BLE001
            last_reason = f"{type(exc).__name__}: {exc}"
    raise ScannedPDFError(f"{pdf_path.name} is a scanned image PDF ({last_reason})")


def _group_ocr_words_into_rows(words: list[OcrWord]) -> list[list[OcrWord]]:
    """Group OCR words into horizontal rows using median word height tolerance."""
    if not words:
        return []
    heights = [w.height for w in words if w.height > 0]
    y_tol = max(8.0, 0.55 * (median(heights) if heights else 16.0))
    sorted_words = sorted(words, key=lambda w: (w.y_center, w.left))
    rows: list[list[OcrWord]] = []
    current_row: list[OcrWord] = [sorted_words[0]]
    current_y = sorted_words[0].y_center

    for w in sorted_words[1:]:
        if abs(w.y_center - current_y) <= y_tol:
            current_row.append(w)
            current_y = sum(x.y_center for x in current_row) / len(current_row)
        else:
            rows.append(sorted(current_row, key=lambda x: x.left))
            current_row = [w]
            current_y = w.y_center
    if current_row:
        rows.append(sorted(current_row, key=lambda x: x.left))
    return rows


def _is_ocr_numeric_token(text: str) -> bool:
    cleaned = text.replace(",", "").strip()
    return cleaned.lower() in ZERO_TOKENS or bool(re.fullmatch(r"\d+", cleaned))


def parse_ocr_word_pages(pdf_path: Path, pages_words: list[list[OcrWord]]) -> Form20Constituency:
    """Align OCR word bounding boxes into Form 20 columns and parse booths/summaries."""
    page_rows = [_group_ocr_words_into_rows(words) for words in pages_words]
    full_text = "\n".join(" ".join(w.text for w in row) for rows in page_rows for row in rows)
    upper_text = full_text.upper()
    if "FORM 20" not in upper_text and "FINAL RESULT SHEET" not in upper_text:
        raise ScannedPDFError(f"{pdf_path.name} OCR text did not match Form 20 header")

    constituency_name, total_electors = _extract_metadata(full_text)

    candidate_booth_rows: list[tuple[str, list[OcrWord]]] = []
    raw_summary_rows: list[tuple[str, list[OcrWord]]] = []
    for rows in page_rows:
        for row in rows:
            if len(row) < 8:
                continue
            row_text = " ".join(w.text for w in row)
            low = row_text.lower()
            if "total" in low and any(k in low for k in ("evm", "postal", "polled")):
                num_words = [w for w in row if _is_ocr_numeric_token(w.text)]
                if len(num_words) >= 7:
                    raw_summary_rows.append((_normalize_summary_label(row_text), num_words))
                continue

            first_tok = row[0].text.strip()
            if re.fullmatch(r"\d+[A-Za-z]?", first_tok):
                rest_nums = [w for w in row[1:] if _is_ocr_numeric_token(w.text)]
                if len(rest_nums) >= 7:
                    candidate_booth_rows.append((first_tok, rest_nums))

    station_xs = [
        rest_nums[0].x_center
        for first_tok, rest_nums in candidate_booth_rows
        if rest_nums[0].text.strip() == first_tok and len(rest_nums) >= 8
    ]
    cand1_xs = [
        rest_nums[1].x_center
        for first_tok, rest_nums in candidate_booth_rows
        if rest_nums[0].text.strip() == first_tok and len(rest_nums) >= 8
    ]
    station_x = median(station_xs) if station_xs else None
    cand1_x = median(cand1_xs) if cand1_xs else None

    raw_booth_rows: list[tuple[str, str, list[OcrWord]]] = []
    for first_tok, rest_nums in candidate_booth_rows:
        is_station_first = rest_nums[0].text.strip() == first_tok and len(rest_nums) >= 8
        if (
            not is_station_first
            and station_x is not None
            and cand1_x is not None
            and len(rest_nums) >= 8
            and abs(rest_nums[0].x_center - station_x) < abs(rest_nums[0].x_center - cand1_x)
        ):
            is_station_first = True
        if is_station_first:
            station_tok = rest_nums[0].text.strip()
            val_words = rest_nums[1:]
        else:
            station_tok = first_tok
            val_words = rest_nums
        if len(val_words) >= 7:
            raw_booth_rows.append((first_tok, station_tok, val_words))

    if not raw_booth_rows:
        raise ScannedPDFError(
            f"{pdf_path.name} OCR extracted {len(pages_words)} pages (ac={constituency_name}); "
            "no aligned booth rows detected"
        )

    width_counts: dict[int, int] = {}
    for _, _, vals in raw_booth_rows:
        width_counts[len(vals)] = width_counts.get(len(vals), 0) + 1
    target_cols = max(width_counts, key=lambda k: width_counts[k])
    if target_cols < 6:
        raise ScannedPDFError(f"{pdf_path.name} OCR detected too few numeric columns ({target_cols})")

    col_xs: list[list[float]] = [[] for _ in range(target_cols)]
    for _, _, vals in raw_booth_rows:
        if len(vals) == target_cols:
            for ci, w in enumerate(vals):
                col_xs[ci].append(w.x_center)
    col_centers = [median(xs) for xs in col_xs if xs]
    if len(col_centers) != target_cols:
        raise ScannedPDFError(f"{pdf_path.name} OCR column centers incomplete")

    num_candidates = target_cols - 5
    candidates = [f"Candidate_{i}" for i in range(1, num_candidates + 1)]

    def _align_values(val_words: list[OcrWord]) -> list[int]:
        slots: list[int | None] = [None] * target_cols
        for w in val_words:
            nearest = min(range(target_cols), key=lambda ci: abs(w.x_center - col_centers[ci]))
            if slots[nearest] is None:
                slots[nearest] = _parse_int(w.text, field_name="ocr_cell")
        return [0 if v is None else v for v in slots]

    booths: list[BoothVoteRow] = []
    for serial_no, station, val_words in raw_booth_rows:
        nums = _align_values(val_words)
        cand_votes = dict(zip(candidates, nums[:num_candidates]))
        tv, rej, nota, tot, tend = nums[num_candidates:]
        booths.append(BoothVoteRow(serial_no, station, cand_votes, tv, rej, nota, tot, tend))

    summaries: dict[str, SummaryVoteRow] = {}
    for label, val_words in raw_summary_rows:
        nums = _align_values(val_words)
        cand_votes = dict(zip(candidates, nums[:num_candidates]))
        tv, rej, nota, tot, tend = nums[num_candidates:]
        summaries[label] = SummaryVoteRow(label, cand_votes, tv, rej, nota, tot, tend)

    return Form20Constituency(
        source_pdf=pdf_path.name,
        constituency_name=constituency_name,
        total_electors=total_electors,
        candidates=candidates,
        booths=booths,
        summaries=summaries,
    )


def _is_main_header_row(row: list[str | None]) -> bool:
    head = " ".join(_clean_cell(c).lower() for c in row[:2])
    return ("polling" in head and ("serial" in head or "sr." in head or "no." in head)) or (
        "assembly segment" in head or "assembly segments" in head
    )


def _is_candidate_header_row(row: list[str | None], data_start_col: int, tail_len: int = 5) -> bool:
    if len(row) < data_start_col + tail_len + 1:
        return False
    if _clean_cell(row[0]) != "":
        return False
    cand_slice = row[data_start_col:-tail_len]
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
    if "evm" in low or "polling station" in low:
        return "Total EVM Votes"
    if "postal" in low:
        return "Total Postal Ballot Votes"
    if low.strip() == "total" or ("total" in low and ("polled" in low or "votes" in low)):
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
                ocr_word_pages = ocr_pdf_pages(pdf_path, max_retries=max_retries)
                return parse_ocr_word_pages(pdf_path, ocr_word_pages)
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
                nota_before_valid = False
                for row in table:
                    if not row or len(row) < 7:
                        continue
                    if _is_main_header_row(row):
                        head_two = " ".join(_clean_cell(c).lower() for c in row[:2])
                        if "assembly segment" in head_two or "assembly segments" in head_two:
                            saw_segment_summary_only = True
                        # Detect 2-col prefix: either col1 is None (merged header) or S.No. + Sr.No.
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
                    if nota_before_valid:
                        nota = _parse_int(tail[0], field_name=f"{label_raw}:nota")
                        total_valid = _parse_int(tail[1], field_name=f"{label_raw}:total_valid_votes")
                        rejected = _parse_int(tail[2], field_name=f"{label_raw}:rejected_votes")
                        total_votes = _parse_int(tail[3], field_name=f"{label_raw}:total_votes")
                        tendered = _parse_int(tail[4], field_name=f"{label_raw}:tendered_votes")
                    else:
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
