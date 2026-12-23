"""Ingest D2 CN-Bldg (301 nested tile zips) -> China-clipped centroids, equal-area metrics, and volumes."""

import glob
import json
import os
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import duckdb
import geopandas as gpd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyogrio
import shapely

BLDG_ZIP = os.environ.get("EXACOVER_BLDG_ZIP", "./raw_data/cn_buildings.zip")
NAT_BOUNDARY_PQ = Path(os.environ.get("EXACOVER_NAT_BOUNDARY", "./data_out/polygons/cn_national_boundary.parquet"))
OUT_DIR = Path(os.environ.get("EXACOVER_DATA_DIR", "./data_out"))
TMP_DIR = Path(os.environ.get("EXACOVER_TMP_DIR", "./tmp_bldg"))


def _height_bucket(h: np.ndarray) -> np.ndarray:
    """Bucket building height (m): 0:[0,6), 1:[6,12), 2:[12,24), 3:[24,54), 4:[54,100), 5:>=100."""
    bins = np.array([6.0, 12.0, 24.0, 54.0, 100.0], dtype=np.float64)
    return np.digitize(h, bins, right=False).astype(np.int8)


def _tile_bbox_from_name(name: str):
    # e.g. 2292_116.25_38.75_117.5_40.0_beijingCN_hebeiCN_tianjinCN.zip
    parts = os.path.basename(name).split("_")
    if len(parts) >= 5:
        try:
            return float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError:
            return None
    return None


def ingest_buildings(keep_polygon_sample_tiles: bool = False) -> dict:
    t0 = time.perf_counter()
    assert NAT_BOUNDARY_PQ.exists(), "Run data.polygons first to create cn_national_boundary.parquet"
    china = shapely.from_wkb(pq.read_table(NAT_BOUNDARY_PQ)["wkb"][0].as_py())
    shapely.prepare(china)
    c_minx, c_miny, c_maxx, c_maxy = china.bounds

    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    total_raw = 0
    total_china = 0
    tiles_used = 0
    tiles_skipped_bbox = 0
    tiles_skipped_empty = 0
    missing_height = 0

    with zipfile.ZipFile(BLDG_ZIP) as outer_zf:
        tile_zips = sorted([n for n in outer_zf.namelist() if n.endswith(".zip")])
        print(f"Found {len(tile_zips)} nested building tile zips")

        for idx, tz_name in enumerate(tile_zips, 1):
            tb = _tile_bbox_from_name(tz_name)
            if tb is not None:
                minx, miny, maxx, maxy = tb
                if maxx < c_minx or minx > c_maxx or maxy < c_miny or miny > c_maxy:
                    tiles_skipped_bbox += 1
                    continue
                if not shapely.intersects(china, shapely.box(minx, miny, maxx, maxy)):
                    tiles_skipped_bbox += 1
                    continue

            with tempfile.TemporaryDirectory() as td:
                inner_zip_path = outer_zf.extract(tz_name, td)
                with zipfile.ZipFile(inner_zip_path) as izf:
                    izf.extractall(td)
                shps = glob.glob(os.path.join(td, "**", "*.shp"), recursive=True)
                if not shps:
                    tiles_skipped_empty += 1
                    continue
                shp_path = shps[0]
                gdf = pyogrio.read_dataframe(shp_path)
                n_tile = len(gdf)
                total_raw += n_tile
                if n_tile == 0:
                    tiles_skipped_empty += 1
                    continue

                # Compute centroids in WGS84 and filter by China national boundary
                cents = shapely.centroid(gdf.geometry.values)
                in_cn = shapely.contains(china, cents)
                idx_cn = np.nonzero(in_cn)[0]
                if len(idx_cn) == 0:
                    tiles_skipped_empty += 1
                    continue

                sub = gdf.iloc[idx_cn].reset_index(drop=True)
                sub_cents = cents[idx_cn]
                cx = shapely.get_x(sub_cents)
                cy = shapely.get_y(sub_cents)

                # Equal-area footprint area in m^2 (EPSG:6933)
                area_m2 = sub.geometry.to_crs("EPSG:6933").area.to_numpy().astype(np.float64)
                h_col = "Height" if "Height" in sub.columns else next((c for c in sub.columns if "height" in c.lower()), None)
                if h_col is not None:
                    h_raw = sub[h_col].to_numpy(dtype=np.float64, na_value=np.nan)
                    bad_h = ~np.isfinite(h_raw) | (h_raw <= 0.0)
                    missing_height += int(bad_h.sum())
                    h_m = np.where(bad_h, 0.0, h_raw)
                else:
                    missing_height += len(sub)
                    h_m = np.zeros(len(sub), dtype=np.float64)

                vol_m3 = area_m2 * h_m
                h_bucket = _height_bucket(h_m)

                # Fixed-point int64 representations for exact prefix sums:
                # area_cm2 = round(area_m2 * 100), height_mm = round(h_m * 1000), volume_dm3 = round(vol_m3 * 10)
                tbl = pa.table({
                    "x": pa.array(cx, type=pa.float64()),
                    "y": pa.array(cy, type=pa.float64()),
                    "area_m2": pa.array(area_m2, type=pa.float32()),
                    "height_m": pa.array(h_m, type=pa.float32()),
                    "volume_m3": pa.array(vol_m3, type=pa.float64()),
                    "height_bucket": pa.array(h_bucket, type=pa.int8()),
                })
                out_tile = TMP_DIR / f"tile_{idx:04d}.parquet"
                pq.write_table(tbl, out_tile, compression="zstd")
                tiles_used += 1
                total_china += len(sub)

            if idx % 25 == 0 or idx == len(tile_zips):
                print(
                    f"[{idx}/{len(tile_zips)}] tiles_used={tiles_used}, "
                    f"china_bldgs={total_china:,}, elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    # Concatenate per-tile parquet files cleanly into one zstd Parquet via DuckDB
    t1 = time.perf_counter()
    out_pq = (OUT_DIR / "cn_buildings.parquet").as_posix()
    tmp_glob = (TMP_DIR / "*.parquet").as_posix()
    con = duckdb.connect()
    con.execute("SET threads=8")
    con.execute(f"COPY (SELECT * FROM read_parquet('{tmp_glob}')) TO '{out_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    bbox = con.execute("SELECT MIN(x), MIN(y), MAX(x), MAX(y), SUM(volume_m3), AVG(height_m), AVG(area_m2) FROM read_parquet(?)", [out_pq]).fetchone()
    con.close()
    shutil.rmtree(TMP_DIR, ignore_errors=True)

    meta = {
        "n_tile_zips": len(tile_zips),
        "tiles_used": tiles_used,
        "tiles_skipped_bbox": tiles_skipped_bbox,
        "tiles_skipped_empty": tiles_skipped_empty,
        "total_raw_in_scanned_tiles": int(total_raw),
        "total_china_buildings": int(total_china),
        "missing_or_nonpos_height": int(missing_height),
        "bbox_wgs84": {"minx": bbox[0], "miny": bbox[1], "maxx": bbox[2], "maxy": bbox[3]},
        "total_volume_m3": float(bbox[4]),
        "avg_height_m": float(bbox[5]),
        "avg_area_m2": float(bbox[6]),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "concat_s": round(time.perf_counter() - t1, 2),
        "parquet_bytes": os.path.getsize(out_pq),
    }
    with open(OUT_DIR / "cn_buildings_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("CN-Bldg done:", json.dumps(meta, ensure_ascii=False))
    return meta


if __name__ == "__main__":
    ingest_buildings()
