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
