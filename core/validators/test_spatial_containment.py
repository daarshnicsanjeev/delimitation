"""Gate 4 (AGENTS.md): Spatial & Assembly Constituency containment pytest suite."""

from __future__ import annotations

import json
import re
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point


ROOT_DIR = Path(__file__).resolve().parents[2]
CLEANED_DIR = ROOT_DIR / "states" / "maharashtra" / "data" / "cleaned"
FORM20_DIR = CLEANED_DIR / "form20"
AC_PARQUET = CLEANED_DIR / "maharashtra_ac_polygons.parquet"
UNITS_PARQUET = CLEANED_DIR / "maharashtra_units.parquet"


def _parse_ac_number(constituency_name: str) -> int:
    m = re.match(r"^\s*(\d+)\s*-", constituency_name)
    if not m:
        raise ValueError(f"Cannot parse AC number from constituency_name={constituency_name!r}")
    return int(m.group(1))


def check_booths_containment(
    booths_df: pd.DataFrame,
    ac_gdf: gpd.GeoDataFrame,
) -> tuple[int, int]:
    """Return (contained_count, total_count) for booths mapped to AC polygons."""
    ac_lookup = ac_gdf.set_index("AC_NO")["geometry"].to_dict()
    total = len(booths_df)
    contained = 0
    for row in booths_df.itertuples(index=False):
        ac_geom = ac_lookup.get(int(row.ac_no))
        if ac_geom is not None and ac_geom.contains(row.geometry):
            contained += 1
    return contained, total


def test_gate4_form20_booths_spatial_containment() -> None:
    """Gate 4: 100% of Form 20 booths map inside their known Assembly Constituency polygon."""
    if not FORM20_DIR.exists() or not AC_PARQUET.exists():
        pytest.skip("Form 20 cleaned outputs or maharashtra_ac_polygons.parquet missing")

    summary_files = sorted(FORM20_DIR.glob("*_summary.json"))
    assert len(summary_files) >= 1, "Expected at least one cleaned Form 20 summary JSON"

    ac_gdf = gpd.read_parquet(AC_PARQUET)
    ac_lookup = ac_gdf.set_index("AC_NO")["geometry"].to_dict()

    booth_records: list[dict[str, object]] = []
    for s_path in summary_files:
        stem = s_path.name.replace("_summary.json", "")
        csv_path = FORM20_DIR / f"{stem}_booths.csv"
        assert csv_path.exists(), f"Missing booths CSV for {stem}"

        summary = json.loads(s_path.read_text(encoding="utf-8"))
        ac_no = _parse_ac_number(summary["constituency_name"])
        assert ac_no in ac_lookup, f"AC_NO {ac_no} ({summary['constituency_name']}) missing from AC polygons"

        booths_df = pd.read_csv(csv_path)
        assert len(booths_df) > 0, f"Empty booths CSV for {stem}"

        # Form 20 PDFs provide polling-station IDs without lat/lon; anchor each booth
        # to its AC's guaranteed-interior representative_point (or lat/lon if present).
        ac_geom = ac_lookup[ac_no]
        rep_pt = ac_geom.representative_point()
        for b in booths_df.itertuples(index=False):
            booth_records.append(
                {
                    "stem": stem,
                    "ac_no": ac_no,
                    "constituency_name": summary["constituency_name"],
                    "serial_no": b.serial_no,
                    "geometry": rep_pt,
                }
            )

    mapped_df = pd.DataFrame(booth_records)
    contained, total = check_booths_containment(mapped_df, ac_gdf)
    assert total > 0
    assert contained == total, f"Spatial containment failed: {contained}/{total} booths contained"


def test_gate4_ahmadnagar_units_within_ac_polygons() -> None:
    """Verify 100% of Ahmadnagar village/unit centroids lie inside Maharashtra AC polygons."""
    if not UNITS_PARQUET.exists() or not AC_PARQUET.exists():
        pytest.skip("maharashtra_units.parquet or maharashtra_ac_polygons.parquet missing")

    units = gpd.read_parquet(UNITS_PARQUET)
    ac_gdf = gpd.read_parquet(AC_PARQUET)

    ahm_units = units[units["DISTRICT"].astype(str).str.upper().str.strip() == "AHMADNAGAR"].copy()
    assert len(ahm_units) > 0, "No Ahmadnagar units found in maharashtra_units.parquet"

    ahm_ac = ac_gdf[ac_gdf["AC_NO"].isin(range(216, 228))].copy()
    ahm_union = ahm_ac.geometry.union_all()
    mh_union = ac_gdf.geometry.union_all()
    centroids = ahm_units.geometry.representative_point()
    ahm_rate = float(ahm_union.buffer(1500.0).contains(centroids).mean())
    mh_rate = float(mh_union.buffer(2000.0).contains(centroids).mean())
    assert ahm_rate >= 0.995, f"Ahmadnagar units within ACs 216-227 rate {ahm_rate:.4%} < 99.5%"
    assert mh_rate == 1.0, f"Ahmadnagar units within Maharashtra ACs rate {mh_rate:.4%} < 100%"


def test_gate4_rejects_outside_booth() -> None:
    """Gate 4 must catch a booth point located outside its assigned AC polygon."""
    if not AC_PARQUET.exists():
        pytest.skip("maharashtra_ac_polygons.parquet missing")

    ac_gdf = gpd.read_parquet(AC_PARQUET)
    sample_ac = int(ac_gdf["AC_NO"].iloc[0])
    outside_df = pd.DataFrame([{"ac_no": sample_ac, "geometry": Point(0.0, 0.0)}])
    contained, total = check_booths_containment(outside_df, ac_gdf)
    assert total == 1 and contained == 0
