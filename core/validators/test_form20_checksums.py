"""Gate 1 (AGENTS.md): Form 20 checksum & integrity validation tests."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from core.parsers.form20_parser import (
    BoothVoteRow,
    Form20Constituency,
    NonForm20PDFError,
    ScannedPDFError,
    SummaryVoteRow,
    export_form20_outputs,
    parse_form20_pdf,
)


RAW_DIR = Path(__file__).resolve().parents[2] / "states" / "maharashtra" / "data" / "raw"
NANDED_FORM20 = RAW_DIR / "nanded_sample.pdf"
THANE_SCANNED = RAW_DIR / "thane_sample.pdf"
AHMEDNAGAR_ENUM_1 = RAW_DIR / "17882425036400.pdf"
AHMEDNAGAR_ENUM_2 = RAW_DIR / "17882426016285.pdf"


def validate_form20_checksums(parsed: Form20Constituency) -> None:
    """Validate Gate 1 checksums, non-negativity, and elector bounds."""
    assert parsed.booths, "Parsed Form 20 must contain at least one booth row"

    for booth in parsed.booths:
        values = [
            *booth.candidate_votes.values(),
            booth.total_valid_votes,
            booth.rejected_votes,
            booth.nota,
            booth.total_votes,
            booth.tendered_votes,
        ]
        for val in values:
            assert isinstance(val, int) and not isinstance(val, bool), f"Malformed vote value: {val!r}"
            assert not math.isnan(val), "NaN vote value encountered"
            assert val >= 0, f"Negative vote count in booth {booth.serial_no}: {val}"

        cand_sum = sum(booth.candidate_votes.values())
        assert cand_sum == booth.total_valid_votes, (
            f"Booth {booth.serial_no}: candidate sum {cand_sum} != Total Valid Votes {booth.total_valid_votes}"
        )
        expected_total = booth.total_valid_votes + booth.rejected_votes + booth.nota
        assert expected_total == booth.total_votes, (
            f"Booth {booth.serial_no}: valid+rejected+nota {expected_total} != Total {booth.total_votes}"
        )
        if parsed.total_electors is not None:
            assert booth.total_votes <= parsed.total_electors, (
                f"Booth {booth.serial_no} votes {booth.total_votes} exceed constituency electors {parsed.total_electors}"
            )

    evm_summary = parsed.summaries.get("Total EVM Votes") or parsed.summaries.get("Total Votes Polled")
    assert evm_summary is not None, "Missing 'Total EVM Votes' or 'Total Votes Polled' summary row"

    for cand in parsed.candidates:
        col_sum = sum(b.candidate_votes[cand] for b in parsed.booths)
        assert col_sum == evm_summary.candidate_votes[cand], (
            f"Candidate {cand!r}: booth sum {col_sum} != Total EVM Votes {evm_summary.candidate_votes[cand]}"
        )

    assert sum(b.total_valid_votes for b in parsed.booths) == evm_summary.total_valid_votes
    assert sum(b.rejected_votes for b in parsed.booths) == evm_summary.rejected_votes
    assert sum(b.nota for b in parsed.booths) == evm_summary.nota
    assert sum(b.total_votes for b in parsed.booths) == evm_summary.total_votes
    assert sum(b.tendered_votes for b in parsed.booths) == evm_summary.tendered_votes

    postal = parsed.summaries.get("Total Postal Ballot Votes")
    polled = parsed.summaries.get("Total Votes Polled")
    if postal is not None and polled is not None:
        for cand in parsed.candidates:
            assert evm_summary.candidate_votes[cand] + postal.candidate_votes[cand] == polled.candidate_votes[cand]
        assert evm_summary.total_valid_votes + postal.total_valid_votes == polled.total_valid_votes
        assert evm_summary.rejected_votes + postal.rejected_votes == polled.rejected_votes
        assert evm_summary.nota + postal.nota == polled.nota
        assert evm_summary.total_votes + postal.total_votes == polled.total_votes
        assert evm_summary.tendered_votes + postal.tendered_votes == polled.tendered_votes

        if parsed.total_electors is not None:
            assert polled.total_votes <= parsed.total_electors, (
                f"Total Votes Polled {polled.total_votes} exceeds electors {parsed.total_electors}"
            )


def test_nanded_form20_checksums_and_export(tmp_path: Path) -> None:
    """Gate 1: real Maharashtra 2024 Form 20 (83-KINWAT) passes with 0 discrepancy."""
    if not NANDED_FORM20.exists():
        pytest.skip(f"Sample Form 20 PDF not present at {NANDED_FORM20}")

    parsed = parse_form20_pdf(NANDED_FORM20)
    validate_form20_checksums(parsed)

    csv_path, json_path = export_form20_outputs(parsed, tmp_path)
    assert csv_path.exists() and csv_path.stat().st_size > 0
    assert json_path.exists() and json_path.stat().st_size > 0


def test_sample_pdf_classification() -> None:
    """Verify non-Form-20 enumeration PDFs and scanned PDFs are classified cleanly."""
    for enum_pdf in (AHMEDNAGAR_ENUM_1, AHMEDNAGAR_ENUM_2):
        if enum_pdf.exists():
            with pytest.raises(NonForm20PDFError):
                parse_form20_pdf(enum_pdf)

    if THANE_SCANNED.exists():
        with pytest.raises(ScannedPDFError):
            parse_form20_pdf(THANE_SCANNED)


def test_gate1_rejects_negative_mismatch_and_excess_electors() -> None:
    """Gate 1 must fail on negative votes, row mismatches, or votes > electors."""
    base_summary = SummaryVoteRow(
        label="Total EVM Votes",
        candidate_votes={"A": 60, "B": 40},
        total_valid_votes=100,
        rejected_votes=0,
        nota=0,
        total_votes=100,
        tendered_votes=0,
    )

    negative_booth = Form20Constituency(
        source_pdf="synthetic.pdf",
        constituency_name="99-TEST",
        total_electors=200,
        candidates=["A", "B"],
        booths=[BoothVoteRow("1", "1", {"A": -1, "B": 101}, 100, 0, 0, 100, 0)],
        summaries={"Total EVM Votes": base_summary},
    )
    with pytest.raises(AssertionError, match="Negative vote count"):
        validate_form20_checksums(negative_booth)

    mismatch_booth = Form20Constituency(
        source_pdf="synthetic.pdf",
        constituency_name="99-TEST",
        total_electors=200,
        candidates=["A", "B"],
        booths=[BoothVoteRow("1", "1", {"A": 60, "B": 39}, 100, 0, 0, 100, 0)],
        summaries={"Total EVM Votes": base_summary},
    )
    with pytest.raises(AssertionError, match="Total Valid Votes"):
        validate_form20_checksums(mismatch_booth)

    excess_electors = Form20Constituency(
        source_pdf="synthetic.pdf",
        constituency_name="99-TEST",
        total_electors=50,
        candidates=["A", "B"],
        booths=[BoothVoteRow("1", "1", {"A": 60, "B": 40}, 100, 0, 0, 100, 0)],
        summaries={"Total EVM Votes": base_summary},
    )
    with pytest.raises(AssertionError, match="exceed constituency electors"):
        validate_form20_checksums(excess_electors)
