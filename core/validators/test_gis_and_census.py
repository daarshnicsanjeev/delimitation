"""Gates 2 and 3 (AGENTS.md): GIS Topology and 2011 Census Join pytest suite."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest

from core.parsers.gis_cleaner import analyze_topology, clean_maharashtra_gis


ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "states" / "maharashtra" / "data" / "raw"
CLEANED_PARQUET = ROOT_DIR / "states" / "maharashtra" / "data" / "cleaned" / "maharashtra_units.parquet"
MH_CROSSWALK_CSV = RAW_DIR / "mh.csv"
MH_DISTRICT_PCA_CSV = RAW_DIR / "mh_census_2011_district_pca.csv"
OFFICIAL_MH_2011_POP = 112_374_333


@pytest.fixture(scope="module")
def cleaned_maharashtra() -> tuple[gpd.GeoDataFrame, object]:
    """Ensure cleaned Maharashtra GeoParquet exists and return (GeoDataFrame, TopologyReport)."""
    if not (RAW_DIR / "mh1.geojson").exists() or not (RAW_DIR / "mh2.geojson").exists():
        pytest.skip("Raw Maharashtra GeoJSON files not present in states/maharashtra/data/raw/")

    if CLEANED_PARQUET.exists():
        gdf = gpd.read_parquet(CLEANED_PARQUET)
        report = analyze_topology(gdf)
        return gdf, report

    return clean_maharashtra_gis(RAW_DIR, CLEANED_PARQUET)


def test_gate2_gis_topology(cleaned_maharashtra: tuple[gpd.GeoDataFrame, object]) -> None:
    """Gate 2: 100% valid polygons, single mainland component, <0.1% overlap."""
    gdf, report = cleaned_maharashtra

    assert len(gdf) > 40_000, f"Unexpectedly low polygon count: {len(gdf)}"
    assert gdf.crs is not None and gdf.crs.is_projected, f"Expected metric projected CRS, got {gdf.crs}"
    assert bool(gdf.geometry.is_valid.all()), "Found invalid polygons after repair"
    assert report.valid_rate == 1.0

    # Mainland must form a single dominant connected component (>99% of polygons).
    assert report.mainland_component_size / report.total_polygons >= 0.99, (
        f"Mainland component fragmented: {report.mainland_component_size}/{report.total_polygons}"
    )
    assert report.overlap_pct < 0.1, (
        f"Polygon overlap {report.overlap_pct:.4f}% exceeds 0.1% threshold"
    )


def test_gate3_census_referential_integrity_and_population() -> None:
    """Gate 3: verify GIS<->mh.csv crosswalk integrity and 2011 Census district totals."""
    if not CLEANED_PARQUET.exists() or not MH_CROSSWALK_CSV.exists():
        pytest.skip("Cleaned parquet or mh.csv missing")

    gdf = gpd.read_parquet(CLEANED_PARQUET)
    cw = pd.read_csv(MH_CROSSWALK_CSV)

    # 1. Referential integrity between GIS CEN_2001 and mh.csv CEN_2001
    gis_codes = set(gdf["CEN_2001"].dropna().astype(str))
    cw_codes = set(cw["CEN_2001"].dropna().astype(str))
    matched = gis_codes & cw_codes
    match_rate = len(matched) / len(gis_codes)
    assert match_rate >= 0.95, f"Low CEN_2001 match rate between GIS and mh.csv: {match_rate:.2%}"

    # 2. Reconcile 2011 Census district PCA totals if district PCA CSV is staged
    if not MH_DISTRICT_PCA_CSV.exists():
        pytest.skip("mh_census_2011_district_pca.csv not present")

    pca = pd.read_csv(MH_DISTRICT_PCA_CSV)
    cw_districts = set(cw["district_code_2011"].dropna().astype(int))
    pca_districts = set(pca["District"].dropna().astype(int))
    assert cw_districts.issubset(pca_districts), (
        f"Unexpected district codes in mh.csv not in 2011 PCA: {cw_districts - pca_districts}"
    )
    # Districts 518 (Mumbai Suburban) and 519 (Mumbai) are 100% urban and absent from village-only mh.csv,
    # though Mumbai is present in the GIS polygons.
    missing_from_village_cw = pca_districts - cw_districts
    assert missing_from_village_cw <= {518, 519}, (
        f"Missing non-Mumbai 2011 district codes in mh.csv: {missing_from_village_cw}"
    )
    assert "MUMBAI" in set(gdf["DISTRICT"].dropna().astype(str).str.upper().str.strip())

    joined_pop = int(pca["TOT_P"].sum())
    ratio = joined_pop / OFFICIAL_MH_2011_POP
    assert 0.995 <= ratio <= 1.00, (
        f"Joined 2011 Census population {joined_pop:,} is outside 99.5%-100% of {OFFICIAL_MH_2011_POP:,} ({ratio:.4%})"
    )

    # 3. Verify granular TOT_P / P_SC / P_ST attached onto maharashtra_units.parquet
    assert {"TOT_P", "P_SC", "P_ST"}.issubset(gdf.columns), "Granular Census columns missing from parquet"
    assert not gdf["TOT_P"].isna().any(), "Found NaN TOT_P values in parquet"
    assert (gdf["TOT_P"] >= 0).all() and (gdf["P_SC"] >= 0).all() and (gdf["P_ST"] >= 0).all()
    parquet_pop = float(gdf["TOT_P"].sum())
    parquet_ratio = parquet_pop / OFFICIAL_MH_2011_POP
    assert 0.995 <= parquet_ratio <= 1.0001, (
        f"Parquet TOT_P {parquet_pop:,.0f} outside 99.5%-100% of {OFFICIAL_MH_2011_POP:,} ({parquet_ratio:.4%})"
    )
