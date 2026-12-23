"""Ingest Chinese administrative boundaries, transit station buffers, and Voronoi tessellations."""

import glob
import math
import os
import tempfile
import time
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyogrio
import shapely
from scipy.spatial import Voronoi
from shapely.geometry import MultiPolygon, Polygon

OUT_DIR = Path(os.environ.get("EXACOVER_POLY_DIR", "./data_out/polygons"))
ADMIN_ZIP = os.environ.get("EXACOVER_ADMIN_ZIP", "./raw_data/admin_boundaries.zip")
NINE_DASH_ZIP = os.environ.get("EXACOVER_NINE_DASH_ZIP", "./raw_data/nine_dash.zip")
METRO_ZIP = os.environ.get("EXACOVER_METRO_ZIP", "./raw_data/metro.zip")
HSR_ZIP = os.environ.get("EXACOVER_HSR_ZIP", "./raw_data/hsr.zip")
BUS_ZIP = os.environ.get("EXACOVER_BUS_ZIP", "./raw_data/bus.zip")


def _decode_zip_name(name: str) -> str:
    try:
        return name.encode("cp437").decode("gbk")
    except Exception:
        return name


def _extract_shp_group(zf: zipfile.ZipFile, shp_member: str, out_dir: str) -> str:
    stem = shp_member[:-4]
    base_name = os.path.basename(_decode_zip_name(stem))
    # Extract matching sidecars under clean ASCII/UTF8 name to avoid cp437 issues
    stem_lower = stem.lower()
    out_stem = os.path.join(out_dir, base_name)
    for member in zf.namelist():
        ml = member.lower()
        if ml.startswith(stem_lower + "."):
            ext = os.path.splitext(member)[1].lower()
            if ext in (".shp", ".dbf", ".shx", ".prj", ".cpg"):
                with open(out_stem + ext, "wb") as dst:
                    dst.write(zf.read(member))
    return out_stem + ".shp"


def _count_vertices(geom) -> int:
    if geom is None or geom.is_empty:
        return 0
    return int(shapely.get_num_coordinates(geom))


def _save_polygon_parquet(gdf: gpd.GeoDataFrame, out_path: Path, name_col: str | None = None, code_col: str | None = None) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    geoms = shapely.make_valid(gdf.geometry.values)
    # Keep only polygonal geometries (extract polygon collections if make_valid produces GeometryCollection)
    cleaned = []
    for g in geoms:
        if g.geom_type in ("Polygon", "MultiPolygon"):
            cleaned.append(g)
        elif g.geom_type == "GeometryCollection":
            polys = [sub for sub in g.geoms if sub.geom_type in ("Polygon", "MultiPolygon") and not sub.is_empty]
            if len(polys) == 1:
                cleaned.append(polys[0])
            elif len(polys) > 1:
                flat = []
                for p in polys:
                    if p.geom_type == "Polygon":
                        flat.append(p)
                    else:
                        flat.extend(p.geoms)
                cleaned.append(MultiPolygon(flat))
            else:
                cleaned.append(Polygon())
        else:
            cleaned.append(Polygon())
    gs = gpd.GeoSeries(cleaned, crs="EPSG:4326")
    keep = ~gs.is_empty & gs.is_valid
    gs = gs[keep].reset_index(drop=True)
    sub = gdf.loc[keep].reset_index(drop=True)

    # Equal-area projection for accurate km^2
    area_km2 = gs.to_crs("EPSG:6933").area.to_numpy() / 1e6
    bounds = shapely.bounds(gs.values)
    n_verts = np.array([_count_vertices(g) for g in gs.values], dtype=np.int32)
    wkb = shapely.to_wkb(gs.values, hex=False, flavor="iso")

    names = sub[name_col].astype(str).tolist() if name_col and name_col in sub.columns else [f"poly_{i}" for i in range(len(gs))]
    codes = sub[code_col].astype(str).tolist() if code_col and code_col in sub.columns else [""] * len(gs)

    table = pa.table({
        "poly_id": pa.array(np.arange(len(gs), dtype=np.int32)),
        "name": pa.array(names, type=pa.string()),
        "code": pa.array(codes, type=pa.string()),
        "minx": pa.array(bounds[:, 0], type=pa.float64()),
        "miny": pa.array(bounds[:, 1], type=pa.float64()),
        "maxx": pa.array(bounds[:, 2], type=pa.float64()),
        "maxy": pa.array(bounds[:, 3], type=pa.float64()),
        "n_vertices": pa.array(n_verts, type=pa.int32()),
        "area_km2": pa.array(area_km2, type=pa.float64()),
        "wkb": pa.array(list(wkb), type=pa.binary()),
    })
    pq.write_table(table, out_path, compression="zstd")
    print(f"Wrote {out_path.name}: {len(gs)} polygons, total_verts={int(n_verts.sum())}, median_verts={int(np.median(n_verts))}")


def _points_to_64gon_buffers(lngs: np.ndarray, lats: np.ndarray, radius_m: float, names: list[str], out_path: Path) -> None:
    """Create vectorized 64-gon metric-radius buffers in WGS84 degrees."""
    n = len(lngs)
    k = 64
    angles = np.linspace(0.0, 2.0 * math.pi, k, endpoint=False)
    cos_a = np.cos(angles)[None, :]  # (1, 64)
    sin_a = np.sin(angles)[None, :]

    # Meters per degree at each latitude (WGS84 ellipsoid approximation)
    lat_rad = np.radians(lats)
    m_per_deg_lat = 111132.92 - 559.82 * np.cos(2 * lat_rad) + 1.175 * np.cos(4 * lat_rad)
    m_per_deg_lon = 111412.84 * np.cos(lat_rad) - 93.5 * np.cos(3 * lat_rad)

    rx = (radius_m / m_per_deg_lon)[:, None]
    ry = (radius_m / m_per_deg_lat)[:, None]
    xs = lngs[:, None] + rx * cos_a
    ys = lats[:, None] + ry * sin_a

    # Close rings
    xs = np.concatenate([xs, xs[:, :1]], axis=1)
    ys = np.concatenate([ys, ys[:, :1]], axis=1)
    coords = np.stack([xs, ys], axis=-1)  # (n, 65, 2)
    polys = shapely.polygons(coords)

    bounds = shapely.bounds(polys)
    n_verts = np.full(n, k + 1, dtype=np.int32)
    area_km2 = np.full(n, math.pi * (radius_m / 1000.0) ** 2, dtype=np.float64)
    wkb = shapely.to_wkb(polys, hex=False, flavor="iso")

    table = pa.table({
        "poly_id": pa.array(np.arange(n, dtype=np.int32)),
        "name": pa.array(names, type=pa.string()),
        "code": pa.array([""] * n, type=pa.string()),
        "minx": pa.array(bounds[:, 0], type=pa.float64()),
        "miny": pa.array(bounds[:, 1], type=pa.float64()),
        "maxx": pa.array(bounds[:, 2], type=pa.float64()),
        "maxy": pa.array(bounds[:, 3], type=pa.float64()),
        "n_vertices": pa.array(n_verts, type=pa.int32()),
        "area_km2": pa.array(area_km2, type=pa.float64()),
        "wkb": pa.array(list(wkb), type=pa.binary()),
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_path, compression="zstd")
    print(f"Wrote {out_path.name}: {n} {radius_m:.0f}m 64-gon buffers")


def ingest_admin():
    t0 = time.perf_counter()
    with zipfile.ZipFile(ADMIN_ZIP) as zf, tempfile.TemporaryDirectory() as td:
        for member in zf.namelist():
            if not member.lower().endswith(".shp"):
                continue
            dname = _decode_zip_name(member)
            shp_path = _extract_shp_group(zf, member, td)
            gdf = pyogrio.read_dataframe(shp_path)
            if "省界" in dname:
                _save_polygon_parquet(gdf, OUT_DIR / "cn_provinces.parquet", "name", "gb")
                # Build unified China boundary for clipping D2
                union_geom = shapely.unary_union(shapely.make_valid(gdf.geometry.values))
                ugdf = gpd.GeoDataFrame({"name": ["China"], "gb": ["156000000"], "geometry": [union_geom]}, crs="EPSG:4326")
                _save_polygon_parquet(ugdf, OUT_DIR / "cn_national_boundary.parquet", "name", "gb")
            elif "市界" in dname:
                _save_polygon_parquet(gdf, OUT_DIR / "cn_cities.parquet", "name", "地级码")
            elif "县界" in dname:
                _save_polygon_parquet(gdf, OUT_DIR / "cn_counties.parquet", "name", "县级码")
    ingest_nine_dash_line()
    print(f"Admin boundaries ingested in {time.perf_counter() - t0:.2f}s")


def ingest_nine_dash_line(out_path: Path = OUT_DIR / "cn_nine_dash_line.parquet") -> None:
    """Ingest official nine-dash line segments from NINE_DASH_ZIP into EPSG:4326 Parquet."""
    with zipfile.ZipFile(NINE_DASH_ZIP) as zf, tempfile.TemporaryDirectory() as td:
        shp_path = None
        for member in zf.namelist():
            if not member.lower().endswith(".shp"):
                continue
            dname = _decode_zip_name(member)
            if "九段线" in dname:
                shp_path = _extract_shp_group(zf, member, td)
                break
        if shp_path is None:
            raise FileNotFoundError(f"Missing 九段线.shp inside {NINE_DASH_ZIP}")
        gdf = pyogrio.read_dataframe(shp_path)

    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")
    geoms = shapely.make_valid(gdf.geometry.values)
    keep_mask = np.array([
        (g is not None) and (not g.is_empty) and (g.geom_type in ("LineString", "MultiLineString"))
        for g in geoms
    ], dtype=bool)
    geoms = geoms[keep_mask]
    sub = gdf.loc[keep_mask].reset_index(drop=True)
    if len(geoms) == 0:
        raise ValueError("No valid LineString/MultiLineString geometries found for nine-dash line")

    bounds = shapely.bounds(geoms)
    wkb = shapely.to_wkb(geoms, hex=False, flavor="iso")
    names = sub["name"].astype(str).tolist() if "name" in sub.columns else ["境界线"] * len(geoms)

    table = pa.table({
        "segment_id": pa.array(np.arange(len(geoms), dtype=np.int32)),
        "name": pa.array(names, type=pa.string()),
        "minx": pa.array(bounds[:, 0], type=pa.float64()),
        "miny": pa.array(bounds[:, 1], type=pa.float64()),
        "maxx": pa.array(bounds[:, 2], type=pa.float64()),
        "maxy": pa.array(bounds[:, 3], type=pa.float64()),
        "wkb": pa.array(list(wkb), type=pa.binary()),
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_path, compression="zstd")
    g_minx, g_miny = float(bounds[:, 0].min()), float(bounds[:, 1].min())
    g_maxx, g_maxy = float(bounds[:, 2].max()), float(bounds[:, 3].max())
    print(f"Wrote {out_path.name}: {len(geoms)} segments spanning ({g_minx:.2f}, {g_miny:.2f}, {g_maxx:.2f}, {g_maxy:.2f})")


def ingest_stations():
    t0 = time.perf_counter()
    rail_x, rail_y, rail_name = [], [], []
    with zipfile.ZipFile(METRO_ZIP) as zf, tempfile.TemporaryDirectory() as td:
        for m in zf.namelist():
            if m.lower().endswith(".shp"):
                dname = _decode_zip_name(m)
                if "站点" in dname:
                    shp = _extract_shp_group(zf, m, td)
                    df = pyogrio.read_dataframe(shp)
                    rail_x.append(df.geometry.x.to_numpy())
                    rail_y.append(df.geometry.y.to_numpy())
                    rail_name.extend(df["NAME"].astype(str).tolist())
    with zipfile.ZipFile(HSR_ZIP) as zf, tempfile.TemporaryDirectory() as td:
        for m in zf.namelist():
            if m.lower().endswith(".shp"):
                dname = _decode_zip_name(m)
                if "站点" in dname:
                    shp = _extract_shp_group(zf, m, td)
                    df = pyogrio.read_dataframe(shp)
                    rail_x.append(df.geometry.x.to_numpy())
                    rail_y.append(df.geometry.y.to_numpy())
                    rail_name.extend(df["title"].astype(str).tolist())

    rx = np.concatenate(rail_x)
    ry = np.concatenate(rail_y)
    # Filter valid China bounds
    valid = np.isfinite(rx) & np.isfinite(ry) & (rx >= 70.0) & (rx <= 140.0) & (ry >= 3.0) & (ry <= 56.0)
    rx, ry = rx[valid], ry[valid]
    rnames = [rail_name[i] for i in np.nonzero(valid)[0]]
    _points_to_64gon_buffers(rx, ry, 500.0, rnames, OUT_DIR / "cn_rail_buffers_500m.parquet")
    _points_to_64gon_buffers(rx, ry, 1000.0, rnames, OUT_DIR / "cn_rail_buffers_1km.parquet")

    # Bus stops from 424 topological net file/point (unique physical stops)
    bus_x, bus_y, bus_names = [], [], []
    with zipfile.ZipFile(BUS_ZIP) as zf, tempfile.TemporaryDirectory() as td:
        pts = [m for m in zf.namelist() if m.startswith("topological net file/point/") and m.lower().endswith(".shp")]
        if not pts:
            pts = [m for m in zf.namelist() if "/stop/" in m and m.lower().endswith(".shp")]
        for idx, m in enumerate(pts):
            sub_td = os.path.join(td, f"c{idx}")
            os.makedirs(sub_td, exist_ok=True)
            shp = _extract_shp_group(zf, m, sub_td)
            df = pyogrio.read_dataframe(shp)
            if len(df) == 0:
                continue
            city = os.path.basename(os.path.dirname(m))
            bus_x.append(df.geometry.x.to_numpy())
            bus_y.append(df.geometry.y.to_numpy())
            col = "stopName" if "stopName" in df.columns else df.columns[0]
            bus_names.extend([f"{city}:{v}" for v in df[col].astype(str).tolist()])

    bx = np.concatenate(bus_x)
    by = np.concatenate(bus_y)
    # Dedupe rounded to ~1m (1e-5 deg)
    valid_b = np.isfinite(bx) & np.isfinite(by) & (bx >= 70.0) & (bx <= 140.0) & (by >= 3.0) & (by <= 56.0)
    bx, by = bx[valid_b], by[valid_b]
    bnames = [bus_names[i] for i in np.nonzero(valid_b)[0]]
    keys = (np.round(bx * 1e5).astype(np.int64) << 32) ^ np.round(by * 1e5).astype(np.int64)
    _, uniq_idx = np.unique(keys, return_index=True)
    uniq_idx.sort()
    bx, by = bx[uniq_idx], by[uniq_idx]
    bnames = [bnames[i] for i in uniq_idx]
    _points_to_64gon_buffers(bx, by, 500.0, bnames, OUT_DIR / "cn_bus_buffers_500m.parquet")
    _points_to_64gon_buffers(bx, by, 1000.0, bnames, OUT_DIR / "cn_bus_buffers_1km.parquet")
    print(f"Station buffers ingested in {time.perf_counter() - t0:.2f}s (rail={len(rx)}, bus={len(bx)})")


def build_voronoi_tessellations(counts=(10_000, 40_000, 100_000), seed: int = 42) -> None:
    """Build bounded Voronoi tessellations inside China boundary for fine-grained scale tests."""
    nat_tbl = pq.read_table(OUT_DIR / "cn_national_boundary.parquet")
    china = shapely.from_wkb(nat_tbl["wkb"][0].as_py())
    # Simplify slightly for clipping speed (0.005 deg ~ 500m) while preserving national extent
    china_prep = shapely.simplify(china, 0.005, preserve_topology=True)
    minx, miny, maxx, maxy = china_prep.bounds
    box_poly = shapely.box(minx - 5.0, miny - 5.0, maxx + 5.0, maxy + 5.0)
    shapely.prepare(china_prep)

    rng = np.random.default_rng(seed)
    for k in counts:
        t0 = time.perf_counter()
        # Rejection sample k seeds inside China polygon
        seeds = []
        need = k
        while len(seeds) < k:
            batch = max(need * 2, 1024)
            xs = rng.uniform(minx, maxx, batch)
            ys = rng.uniform(miny, maxy, batch)
            pts = shapely.points(xs, ys)
            mask = shapely.contains(china_prep, pts)
            idx = np.nonzero(mask)[0]
            if len(idx):
                pts_in = np.column_stack([xs[idx], ys[idx]])
                seeds.append(pts_in[:need])
                need = k - sum(len(s) for s in seeds)
        seed_pts = np.vstack(seeds)[:k]

        # Add far mirror points so all Voronoi regions inside bbox are finite
        far = np.array([
            [minx - 50.0, miny - 50.0],
            [maxx + 50.0, miny - 50.0],
            [maxx + 50.0, maxy + 50.0],
            [minx - 50.0, maxy + 50.0],
            [(minx + maxx) * 0.5, miny - 50.0],
            [(minx + maxx) * 0.5, maxy + 50.0],
            [minx - 50.0, (miny + maxy) * 0.5],
            [maxx + 50.0, (miny + maxy) * 0.5],
        ])
        all_pts = np.vstack([seed_pts, far])
        vor = Voronoi(all_pts)
        polys = []
        for pid in range(k):
            reg = vor.regions[vor.point_region[pid]]
            if not reg or -1 in reg:
                continue
            verts = vor.vertices[reg]
            if len(verts) >= 3:
                p = Polygon(verts)
                if not p.is_valid:
                    p = shapely.make_valid(p)
                polys.append(p)
        # Clip with China boundary in chunks
        clipped = shapely.intersection(np.array(polys, dtype=object), china_prep)
        gdf = gpd.GeoDataFrame({"name": [f"vor_{k}_{i}" for i in range(len(clipped))], "geometry": clipped}, crs="EPSG:4326")
        gdf = gdf[~gdf.geometry.is_empty].reset_index(drop=True)
        _save_polygon_parquet(gdf, OUT_DIR / f"cn_voronoi_{k // 1000}k.parquet", "name", None)
        print(f"Voronoi {k} built in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    ingest_admin()
    ingest_stations()
    build_voronoi_tessellations((10_000, 40_000, 100_000))
