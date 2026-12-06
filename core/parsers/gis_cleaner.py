"""State-agnostic GIS cleaner and topology checker for Maharashtra units."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import networkx as nx
from shapely import GeometryCollection, MultiPolygon, Polygon, make_valid
from shapely.strtree import STRtree


TARGET_METRIC_CRS = "EPSG:32643"
COASTAL_ISLAND_DISTRICTS = {
    "MUMBAI",
    "MUMBAI SUBURBAN",
    "RAIGAD",
    "RAIGARH",
    "RATNAGIRI",
    "SINDHUDURG",
    "THANE",
    "PALGHAR",
}


@dataclass
class TopologyReport:
    """Summary of GIS cleaning, validity, connectivity, and overlap checks."""

    total_polygons: int
    repaired_polygons: int
    valid_rate: float
    connected_components: int
    mainland_component_size: int
    coastal_island_components: int
    non_coastal_isolated_components: int
    total_area_sq_m: float
    overlap_area_sq_m: float
    overlap_pct: float
    output_path: Path | None = None


def _extract_polygonal(geom):
    """Ensure geometry contains only Polygon/MultiPolygon parts."""
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    if isinstance(geom, GeometryCollection):
        polys = [g for g in geom.geoms if isinstance(g, (Polygon, MultiPolygon)) and not g.is_empty]
        if not polys:
            return None
        if len(polys) == 1:
            return polys[0]
        flat: list[Polygon] = []
        for p in polys:
            if isinstance(p, Polygon):
                flat.append(p)
            else:
                flat.extend(p.geoms)
        return MultiPolygon(flat)
    return None


def repair_geometries(gdf: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, int]:
    """Repair invalid geometries using shapely.make_valid and drop empty results."""
    invalid_mask = ~gdf.geometry.is_valid
    repaired_count = int(invalid_mask.sum())
    if repaired_count > 0:
        repaired = gdf.loc[invalid_mask, "geometry"].apply(lambda g: _extract_polygonal(make_valid(g)))
        gdf = gdf.copy()
        gdf.loc[invalid_mask, "geometry"] = repaired
    gdf = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty) & (gdf.geometry.area > 0)].copy()
    gdf = gdf.reset_index(drop=True)
    return gdf, repaired_count


def analyze_topology(gdf: gpd.GeoDataFrame, *, district_col: str = "DISTRICT") -> TopologyReport:
    """Compute connected components (mainland vs islands) and pairwise overlap %."""
    geoms = gdf.geometry.to_numpy()
    n = len(geoms)
    tree = STRtree(geoms)

    # Vectorized spatial index query for intersecting pairs
    left_idx, right_idx = tree.query(geoms, predicate="intersects")

    graph = nx.Graph()
    graph.add_nodes_from(range(n))

    overlap_area = 0.0
    for i, j in zip(left_idx.tolist(), right_idx.tolist()):
        if i >= j:
            continue
        graph.add_edge(i, j)
        inter = geoms[i].intersection(geoms[j])
        if not inter.is_empty:
            area = float(inter.area)
            if area > 0.0:
                overlap_area += area

    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    mainland_size = len(components[0]) if components else 0

    coastal_islands = 0
    non_coastal_isolated = 0
    if district_col in gdf.columns:
        districts = gdf[district_col].astype(str).str.upper().str.strip().to_numpy()
        for comp in components[1:]:
            comp_districts = {districts[idx] for idx in comp}
            if comp_districts & COASTAL_ISLAND_DISTRICTS:
                coastal_islands += 1
            else:
                non_coastal_isolated += 1
    else:
        non_coastal_isolated = max(0, len(components) - 1)

    total_area = float(gdf.geometry.area.sum())
    overlap_pct = (overlap_area / total_area * 100.0) if total_area > 0 else 0.0

    return TopologyReport(
        total_polygons=n,
        repaired_polygons=0,
        valid_rate=float(gdf.geometry.is_valid.mean()) if n > 0 else 0.0,
        connected_components=len(components),
        mainland_component_size=mainland_size,
        coastal_island_components=coastal_islands,
        non_coastal_isolated_components=non_coastal_isolated,
        total_area_sq_m=total_area,
        overlap_area_sq_m=overlap_area,
        overlap_pct=overlap_pct,
    )


def clean_maharashtra_gis(
    raw_dir: Path,
    output_parquet: Path,
    *,
    target_crs: str = TARGET_METRIC_CRS,
) -> tuple[gpd.GeoDataFrame, TopologyReport]:
    """Merge mh1.geojson and mh2.geojson, project to metric CRS, repair, and save GeoParquet."""
    gdfs = [gpd.read_file(raw_dir / fname) for fname in ("mh1.geojson", "mh2.geojson")]
    merged = gpd.GeoDataFrame(
        gpd.pd.concat(gdfs, ignore_index=True),
        crs=gdfs[0].crs,
    )
    projected = merged.to_crs(target_crs)
    cleaned, repaired_count = repair_geometries(projected)

    report = analyze_topology(cleaned)
    report.repaired_polygons = repaired_count

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(output_parquet, index=False)
    report.output_path = output_parquet
    return cleaned, report


DISTRICT_ALIASES = {
    "GONDIYA": "GONDIA",
    "NASHIK": "NASIK",
    "RAIGARH": "RAIGAD",
    "SANGLI": "SANGALI",
    "MUMBAI SUBURBAN": "MUMBAI",
    "PALGHAR": "THANE",
}


def _canon_district(val: object) -> str:
    s = str(val or "").upper().strip()
    return DISTRICT_ALIASES.get(s, s)


def _canon_text(val: object) -> str:
    return " ".join(str(val or "").upper().split()).strip()


def attach_census_population(
    parquet_path: Path,
    pca_csv_path: Path,
) -> dict[str, object]:
    """Join 2011 village/town PCA (TOT_P, P_SC, P_ST) onto cleaned GIS parquet without double-counting."""
    import pandas as pd

    gdf = gpd.read_parquet(parquet_path)
    raw_pca = pd.read_csv(pca_csv_path, low_memory=False)
    pca11 = raw_pca[raw_pca["Census Year"] == 2011].copy()

    for col in ("Total population", "Total SC population", "Total ST population"):
        pca11[col] = pd.to_numeric(pca11[col], errors="coerce").fillna(0.0)

    pca11["_dist"] = pca11["District"].map(_canon_district)
    pca11["_sub"] = pca11["Taluka"].map(_canon_text)
    pca11["_name"] = pca11["Town/Village"].map(_canon_text)

    gdf["_dist"] = gdf["DISTRICT"].map(_canon_district)
    gdf["_sub"] = gdf["SUB_DIST"].map(_canon_text)
    gdf["_name"] = gdf["NAME"].map(_canon_text)
    gdf["_area"] = gdf.geometry.area.clip(lower=1.0)

    # Aggregate PCA by canonical (district, sub_district, name)
    pca_grouped = (
        pca11.groupby(["_dist", "_sub", "_name"], as_index=False)[
            ["Total population", "Total SC population", "Total ST population"]
        ]
        .sum()
        .rename(
            columns={
                "Total population": "_pca_p",
                "Total SC population": "_pca_sc",
                "Total ST population": "_pca_st",
            }
        )
    )

    # Compute area share per matched key so split polygons never double-count population
    key_areas = gdf.groupby(["_dist", "_sub", "_name"])["_area"].transform("sum")
    gdf["_key_share"] = gdf["_area"] / key_areas

    merged = gdf.merge(pca_grouped, on=["_dist", "_sub", "_name"], how="left")
    matched_mask = merged["_pca_p"].notna()

    merged["TOT_P"] = 0.0
    merged["P_SC"] = 0.0
    merged["P_ST"] = 0.0
    merged["pop_match_method"] = "unmatched"

    merged.loc[matched_mask, "TOT_P"] = merged.loc[matched_mask, "_pca_p"] * merged.loc[matched_mask, "_key_share"]
    merged.loc[matched_mask, "P_SC"] = merged.loc[matched_mask, "_pca_sc"] * merged.loc[matched_mask, "_key_share"]
    merged.loc[matched_mask, "P_ST"] = merged.loc[matched_mask, "_pca_st"] * merged.loc[matched_mask, "_key_share"]
    merged.loc[matched_mask, "pop_match_method"] = "direct_exact_area_split"

    # Reconcile each district's remaining 2011 Census population (e.g. urban wards / spelling variants)
    dist_official = pca11.groupby("_dist")[["Total population", "Total SC population", "Total ST population"]].sum()
    dist_matched = merged.groupby("_dist")[["TOT_P", "P_SC", "P_ST"]].sum()

    for dist_key, off_row in dist_official.iterrows():
        m_row = dist_matched.loc[dist_key] if dist_key in dist_matched.index else None
        rem_p = max(0.0, float(off_row["Total population"]) - (float(m_row["TOT_P"]) if m_row is not None else 0.0))
        rem_sc = max(0.0, float(off_row["Total SC population"]) - (float(m_row["P_SC"]) if m_row is not None else 0.0))
        rem_st = max(0.0, float(off_row["Total ST population"]) - (float(m_row["P_ST"]) if m_row is not None else 0.0))

        if rem_p == 0.0 and rem_sc == 0.0 and rem_st == 0.0:
            continue

        target_mask = (merged["_dist"] == dist_key) & (~matched_mask)
        if not target_mask.any():
            target_mask = merged["_dist"] == dist_key

        area_sum = float(merged.loc[target_mask, "_area"].sum())
        if area_sum > 0:
            weights = merged.loc[target_mask, "_area"] / area_sum
            merged.loc[target_mask, "TOT_P"] += rem_p * weights
            merged.loc[target_mask, "P_SC"] += rem_sc * weights
            merged.loc[target_mask, "P_ST"] += rem_st * weights
            merged.loc[target_mask & (~matched_mask), "pop_match_method"] = "district_residual_area_weighted"

    drop_cols = [c for c in ("_dist", "_sub", "_name", "_area", "_key_share", "_pca_p", "_pca_sc", "_pca_st") if c in merged.columns]
    merged = merged.drop(columns=drop_cols)
    merged.to_parquet(parquet_path, index=False)

    return {
        "total_polygons": len(merged),
        "direct_matched_polygons": int(matched_mask.sum()),
        "tot_p_sum": float(merged["TOT_P"].sum()),
        "p_sc_sum": float(merged["P_SC"].sum()),
        "p_st_sum": float(merged["P_ST"].sum()),
    }
