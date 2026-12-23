"""Public ingestion pipeline for D3 NYC Taxi (2009-2010 pickup+dropoff) and NYC polygons (for Colab)."""

import argparse
import json
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import duckdb
import geopandas as gpd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyogrio
import shapely

# NYC bounding box filter (removes (0,0) and GPS outliers outside metro area)
NYC_MINX, NYC_MINY, NYC_MAXX, NYC_MAXY = -74.30, 40.45, -73.65, 40.95

AZURE_CONTAINER_URL = "https://azureopendatastorage.blob.core.windows.net/nyctlc"
CLOUDFRONT_BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"
TAXI_ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"
TRACT_URL = "https://www2.census.gov/geo/tiger/TIGER2020/TRACT/tl_2020_36_tract.zip"
BLOCK_URL = "https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/tl_2020_36_tabblock20.zip"
NYC_COUNTIES = {"005", "047", "061", "081", "085"}
_BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_AZURE_COLS = {
    "sx": "startLon",
    "sy": "startLat",
    "ex": "endLon",
    "ey": "endLat",
    "fare": "fareAmount",
    "dist": "tripDistance",
    "tot": "totalAmount",
    "pass": "passengerCount",
    "pts": "tpepPickupDateTime",
    "dts": "tpepDropoffDateTime",
}

_CF_2009_COLS = {
    "sx": "Start_Lon",
    "sy": "Start_Lat",
    "ex": "End_Lon",
    "ey": "End_Lat",
    "fare": "Fare_Amt",
    "dist": "Trip_Distance",
    "tot": "Total_Amt",
    "pass": "Passenger_Count",
    "pts": "Trip_Pickup_DateTime",
    "dts": "Trip_Dropoff_DateTime",
}

_CF_2010_COLS = {
    "sx": "pickup_longitude",
    "sy": "pickup_latitude",
    "ex": "dropoff_longitude",
    "ey": "dropoff_latitude",
    "fare": "fare_amount",
    "dist": "trip_distance",
    "tot": "total_amount",
    "pass": "passenger_count",
    "pts": "pickup_datetime",
    "dts": "dropoff_datetime",
}


def _download_with_retry(
    url: str,
    dst: Path,
    retries: int = 4,
    headers: dict[str, str] | None = None,
    backoffs: tuple[int, ...] = (10, 30, 60),
) -> Path:
    """Download URL sequentially to temporary file and atomically replace dst with retry/backoff."""
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    req_headers = {"User-Agent": _BROWSER_UA, "Referer": "https://www.nyc.gov/"}
    if headers:
        req_headers.update(headers)
    tmp = dst.with_name(dst.name + ".tmp")
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            tmp.unlink(missing_ok=True)
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.replace(dst)
            return dst
        except Exception as exc:
            last_exc = exc
            tmp.unlink(missing_ok=True)
            should_retry = attempt + 1 < max(1, retries)
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in (403, 408, 429, 500, 502, 503, 504):
                should_retry = False
            if not should_retry:
                break
            wait_s = backoffs[min(attempt, len(backoffs) - 1)]
            print(f"Download attempt {attempt + 1} failed ({exc}); retrying in {wait_s}s...", flush=True)
            time.sleep(wait_s)
    assert last_exc is not None
    raise last_exc


def _download(url: str, dst: Path) -> Path:
    return _download_with_retry(url, dst, retries=3, headers={"User-Agent": "Mozilla/5.0"}, backoffs=(3, 10))


def _save_polys(gdf: gpd.GeoDataFrame, out_path: Path, name_col: str, code_col: str) -> None:
    gdf = gdf.to_crs("EPSG:4326")
    geoms = shapely.make_valid(gdf.geometry.values)
    gs = gpd.GeoSeries(geoms, crs="EPSG:4326")
    keep = ~gs.is_empty & gs.is_valid
    gs = gs[keep].reset_index(drop=True)
    sub = gdf.loc[keep].reset_index(drop=True)
    area_km2 = gs.to_crs("EPSG:6933").area.to_numpy() / 1e6
    bounds = shapely.bounds(gs.values)
    n_verts = np.array([int(shapely.get_num_coordinates(g)) for g in gs.values], dtype=np.int32)
    wkb = shapely.to_wkb(gs.values, hex=False, flavor="iso")
    tbl = pa.table({
        "poly_id": pa.array(np.arange(len(gs), dtype=np.int32)),
        "name": pa.array(sub[name_col].astype(str).tolist(), type=pa.string()),
        "code": pa.array(sub[code_col].astype(str).tolist(), type=pa.string()),
        "minx": pa.array(bounds[:, 0], type=pa.float64()),
        "miny": pa.array(bounds[:, 1], type=pa.float64()),
        "maxx": pa.array(bounds[:, 2], type=pa.float64()),
        "maxy": pa.array(bounds[:, 3], type=pa.float64()),
        "n_vertices": pa.array(n_verts, type=pa.int32()),
        "area_km2": pa.array(area_km2, type=pa.float64()),
        "wkb": pa.array(list(wkb), type=pa.binary()),
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(tbl, out_path, compression="zstd")
    print(f"Wrote {out_path.name}: {len(gs)} polygons")


def ingest_nyc_polygons(out_dir: Path) -> None:
    poly_dir = out_dir / "polygons"
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # 1. Taxi zones (263 polygons)
        tz_zip = _download(TAXI_ZONES_URL, td_p / "taxi_zones.zip")
        with zipfile.ZipFile(tz_zip) as zf:
            zf.extractall(td_p / "tz")
        tz_shp = list((td_p / "tz").rglob("*.shp"))[0]
        _save_polys(pyogrio.read_dataframe(tz_shp), poly_dir / "nyc_taxi_zones.parquet", "zone", "LocationID")

        # 2. NYC 2020 Census Tracts (~2,327 polygons)
        tr_zip = _download(TRACT_URL, td_p / "tracts.zip")
        with zipfile.ZipFile(tr_zip) as zf:
            zf.extractall(td_p / "tr")
        tr_shp = list((td_p / "tr").rglob("*.shp"))[0]
        tr_df = pyogrio.read_dataframe(tr_shp)
        tr_nyc = tr_df[tr_df["COUNTYFP"].isin(NYC_COUNTIES)].reset_index(drop=True)
        _save_polys(tr_nyc, poly_dir / "nyc_tracts.parquet", "NAMELSAD", "GEOID")

        # 3. NYC 2020 Census Blocks (~38k polygons)
        bl_zip = _download(BLOCK_URL, td_p / "blocks.zip")
        with zipfile.ZipFile(bl_zip) as zf:
            zf.extractall(td_p / "bl")
        bl_shp = list((td_p / "bl").rglob("*.shp"))[0]
        bl_df = pyogrio.read_dataframe(bl_shp)
        col_c = "COUNTYFP20" if "COUNTYFP20" in bl_df.columns else "COUNTYFP"
        col_n = "NAME20" if "NAME20" in bl_df.columns else "NAME"
        col_g = "GEOID20" if "GEOID20" in bl_df.columns else "GEOID"
        bl_nyc = bl_df[bl_df[col_c].isin(NYC_COUNTIES)].reset_index(drop=True)
        _save_polys(bl_nyc, poly_dir / "nyc_blocks.parquet", col_n, col_g)


def _list_azure_month_blobs(year: int, month: int, retries: int = 4) -> list[str]:
    """List official Azure Open Datasets Parquet blobs for yellow taxi (year, month)."""
    prefix = f"yellow/puYear={year}/puMonth={month}/"
    backoffs = (5, 15, 30)
    blobs: list[str] = []
    marker = ""
    while True:
        q = f"restype=container&comp=list&prefix={urllib.parse.quote(prefix, safe='/=')}"
        if marker:
            q += f"&marker={urllib.parse.quote(marker, safe='')}"
        list_url = f"{AZURE_CONTAINER_URL}?{q}"

        xml_bytes: bytes | None = None
        last_exc: Exception | None = None
        for attempt in range(max(1, retries)):
            try:
                req = urllib.request.Request(list_url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    xml_bytes = resp.read()
                break
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= max(1, retries):
                    break
                wait_s = backoffs[min(attempt, len(backoffs) - 1)]
                print(f"Azure list {year}-{month:02d} attempt {attempt + 1} failed ({exc}); retrying in {wait_s}s...", flush=True)
                time.sleep(wait_s)
        if xml_bytes is None:
            assert last_exc is not None
            raise last_exc

        root = ET.fromstring(xml_bytes)
        for el in root.findall(".//Blob/Name"):
            if el.text and el.text.endswith(".parquet"):
                blobs.append(f"{AZURE_CONTAINER_URL}/{el.text}")
        nm_el = root.find("NextMarker")
        marker = nm_el.text.strip() if (nm_el is not None and nm_el.text) else ""
        if not marker:
            break

    if not blobs:
        raise RuntimeError(f"No Azure Parquet blobs found under {prefix}")
    return blobs


def _sql_read_parquet(paths: list[str]) -> str:
    escaped = ", ".join("'" + p.replace("'", "''") + "'" for p in paths)
    return f"read_parquet([{escaped}])"


def _build_month_sql(
    src_expr: str,
    cols: dict[str, str],
    year: int,
    month: int,
    include_dropoff: bool = True,
) -> str:
    ym_int = year * 100 + month
    pass_expr = f"""CAST(
        CASE
            WHEN isfinite(CAST({cols['pass']} AS DOUBLE))
            THEN LEAST(GREATEST(CAST({cols['pass']} AS DOUBLE), 0.0), 127.0)
            ELSE 1.0
        END AS TINYINT
    )"""
    attr_filters = f"""
        isfinite(CAST(COALESCE({cols['fare']}, 0.0) AS DOUBLE))
        AND COALESCE({cols['fare']}, 0.0) BETWEEN 0.0 AND 1000.0
        AND isfinite(CAST(COALESCE({cols['dist']}, 0.0) AS DOUBLE))
        AND COALESCE({cols['dist']}, 0.0) BETWEEN 0.0 AND 500.0
        AND isfinite(CAST(COALESCE({cols['tot']}, 0.0) AS DOUBLE))
        AND COALESCE({cols['tot']}, 0.0) BETWEEN 0.0 AND 2000.0
    """
    pick_box = f"""(
        isfinite(CAST({cols['sx']} AS DOUBLE)) AND isfinite(CAST({cols['sy']} AS DOUBLE))
        AND {cols['sx']} BETWEEN {NYC_MINX} AND {NYC_MAXX}
        AND {cols['sy']} BETWEEN {NYC_MINY} AND {NYC_MAXY}
    )"""
    if not include_dropoff:
        return f"""
            SELECT CAST({cols['sx']} AS DOUBLE) AS x,
                   CAST({cols['sy']} AS DOUBLE) AS y,
                   CAST(COALESCE({cols['fare']}, 0.0) AS DOUBLE) AS fare_amount,
                   CAST(COALESCE({cols['dist']}, 0.0) AS DOUBLE) AS trip_distance,
                   CAST(COALESCE({cols['tot']}, 0.0) AS DOUBLE) AS total_amount,
                   {pass_expr} AS passenger_count,
                   CAST(EXTRACT(HOUR FROM TRY_CAST({cols['pts']} AS TIMESTAMP)) AS TINYINT) AS hour_bucket,
                   CAST({ym_int} AS INT) AS ym
            FROM {src_expr}
            WHERE TRY_CAST({cols['pts']} AS TIMESTAMP) IS NOT NULL
              AND {pick_box}
              AND {attr_filters}
        """

    drop_box = f"""(
        isfinite(CAST({cols['ex']} AS DOUBLE)) AND isfinite(CAST({cols['ey']} AS DOUBLE))
        AND {cols['ex']} BETWEEN {NYC_MINX} AND {NYC_MAXX}
        AND {cols['ey']} BETWEEN {NYC_MINY} AND {NYC_MAXY}
    )"""
    return f"""
        WITH raw AS (
            SELECT CAST({cols['sx']} AS DOUBLE) AS sx,
                   CAST({cols['sy']} AS DOUBLE) AS sy,
                   CAST({cols['ex']} AS DOUBLE) AS ex,
                   CAST({cols['ey']} AS DOUBLE) AS ey,
                   CAST(COALESCE({cols['fare']}, 0.0) AS DOUBLE) AS fare_amount,
                   CAST(COALESCE({cols['dist']}, 0.0) AS DOUBLE) AS trip_distance,
                   CAST(COALESCE({cols['tot']}, 0.0) AS DOUBLE) AS total_amount,
                   {pass_expr} AS passenger_count,
                   TRY_CAST({cols['pts']} AS TIMESTAMP) AS pts,
                   TRY_CAST({cols['dts']} AS TIMESTAMP) AS dts
            FROM {src_expr}
            WHERE {attr_filters}
              AND ({pick_box} OR {drop_box})
        ),
        unpacked AS (
            SELECT UNNEST([
                {{'x': sx, 'y': sy, 'ts': pts}},
                {{'x': ex, 'y': ey, 'ts': dts}}
            ]) AS pt,
            fare_amount, trip_distance, total_amount, passenger_count
            FROM raw
        )
        SELECT CAST(pt.x AS DOUBLE) AS x,
               CAST(pt.y AS DOUBLE) AS y,
               fare_amount, trip_distance, total_amount, passenger_count,
               CAST(EXTRACT(HOUR FROM pt.ts) AS TINYINT) AS hour_bucket,
               CAST({ym_int} AS INT) AS ym
        FROM unpacked
        WHERE pt.ts IS NOT NULL
          AND isfinite(pt.x) AND isfinite(pt.y)
          AND pt.x BETWEEN {NYC_MINX} AND {NYC_MAXX}
          AND pt.y BETWEEN {NYC_MINY} AND {NYC_MAXY}
    """


def _build_azure_month_sql(urls: list[str], year: int, month: int, include_dropoff: bool = True) -> str:
    return _build_month_sql(_sql_read_parquet(urls), _AZURE_COLS, year, month, include_dropoff=include_dropoff)


def _build_cloudfront_month_sql(local_path: str, year: int, month: int, include_dropoff: bool = True) -> str:
    cols = _CF_2009_COLS if year == 2009 else _CF_2010_COLS
    return _build_month_sql(_sql_read_parquet([local_path]), cols, year, month, include_dropoff=include_dropoff)


def ingest_nyc_taxi(out_dir: Path, years=(2009, 2010), include_dropoff: bool = True, source: str = "auto") -> dict:
    """Ingest monthly NYC Yellow Taxi Parquet (Azure Open Datasets primary + CloudFront fallback)."""
    if source not in ("auto", "azure", "cloudfront"):
        raise ValueError(f"Unsupported source '{source}'; expected auto, azure, or cloudfront")

    t0 = time.perf_counter()
    pts_dir = out_dir / "nyc_taxi_parts"
    pts_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute("SET threads=8")

    total_rows = 0
    sources_used: dict[str, int] = {}
    for yr in years:
        for mo in range(1, 13):
            ym = f"{yr}-{mo:02d}"
            out_part = pts_dir / f"nyc_{ym}.parquet"
            if out_part.exists() and out_part.stat().st_size > 0:
                cnt = con.execute("SELECT COUNT(*) FROM read_parquet(?)", [out_part.as_posix()]).fetchone()[0]
                total_rows += cnt
                print(f"SKIP existing {ym}: {cnt:,} points (cum={total_rows:,})", flush=True)
                continue

            tmp_part = out_part.with_suffix(".parquet.tmp")
            used_src = None

            if source in ("auto", "azure"):
                az_backoffs = (5, 15, 30)
                for attempt in range(len(az_backoffs)):
                    try:
                        tmp_part.unlink(missing_ok=True)
                        blobs = _list_azure_month_blobs(yr, mo, retries=3)
                        q = _build_azure_month_sql(blobs, yr, mo, include_dropoff=include_dropoff)
                        con.execute(f"COPY ({q}) TO '{tmp_part.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
                        tmp_part.replace(out_part)
                        used_src = "azure"
                        break
                    except Exception as exc:
                        tmp_part.unlink(missing_ok=True)
                        if attempt + 1 < len(az_backoffs):
                            wait_s = az_backoffs[attempt]
                            print(f"Azure {ym} attempt {attempt + 1} failed ({exc}); retrying in {wait_s}s...", flush=True)
                            time.sleep(wait_s)
                        elif source == "azure":
                            raise
                        else:
                            print(f"Azure {ym} exhausted ({exc}); falling back to sequential CloudFront...", flush=True)

            if used_src is None:
                cf_url = f"{CLOUDFRONT_BASE_URL}/yellow_tripdata_{ym}.parquet"
                raw_tmp = pts_dir / f"_raw_{ym}.parquet"
                try:
                    tmp_part.unlink(missing_ok=True)
                    _download_with_retry(cf_url, raw_tmp)
                    q = _build_cloudfront_month_sql(raw_tmp.as_posix(), yr, mo, include_dropoff=include_dropoff)
                    con.execute(f"COPY ({q}) TO '{tmp_part.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
                    tmp_part.replace(out_part)
                    used_src = "cloudfront"
                finally:
                    raw_tmp.unlink(missing_ok=True)
                    tmp_part.unlink(missing_ok=True)

            sources_used[used_src] = sources_used.get(used_src, 0) + 1
            cnt = con.execute("SELECT COUNT(*) FROM read_parquet(?)", [out_part.as_posix()]).fetchone()[0]
            total_rows += cnt
            print(f"Ingested {ym} [{used_src}]: {cnt:,} points (cum={total_rows:,}, {time.perf_counter()-t0:.1f}s)", flush=True)

    meta = {
        "years": list(years),
        "include_dropoff": include_dropoff,
        "source": source,
        "sources_used": sources_used,
        "total_points": int(total_rows),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    with open(out_dir / "nyc_taxi_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def merge_nyc_parquet(out_dir: Path) -> Path:
    """Merge monthly NYC Taxi partitions into a single ZSTD-compressed Parquet file."""
    out_path = out_dir / "nyc_taxi.parquet"
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"SKIP merge (exists): {out_path}", flush=True)
        return out_path
    parts_glob = (out_dir / "nyc_taxi_parts" / "nyc_*.parquet").as_posix()
    tmp_out = out_dir / "nyc_taxi.parquet.tmp"
    if tmp_out.exists():
        tmp_out.unlink()
    con = duckdb.connect()
    con.execute("SET threads=8")
    con.execute(f"COPY (SELECT * FROM read_parquet('{parts_glob}')) TO '{tmp_out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    tmp_out.replace(out_path)
    cnt = con.execute("SELECT COUNT(*) FROM read_parquet(?)", [out_path.as_posix()]).fetchone()[0]
    con.close()
    print(f"Merged {out_path.name}: {cnt:,} rows ({out_path.stat().st_size / (1024 ** 3):.2f} GiB)", flush=True)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/content/data_out", help="Output directory for polygons and NYC Taxi Parquet")
    ap.add_argument("--years", default="2009,2010", help="Comma-separated years (e.g. 2009 or 2009,2010)")
    ap.add_argument("--source", choices=["auto", "azure", "cloudfront"], default="auto", help="Data source for NYC Taxi Parquet")
    ap.add_argument("--no-dropoff", action="store_true", help="Ingest pickups only")
    ap.add_argument("--skip-polygons", action="store_true", help="Skip downloading NYC polygons")
    ap.add_argument("--merge", action="store_true", help="Merge monthly parts into nyc_taxi.parquet")
    args = ap.parse_args()

    out = Path(args.out_dir)
    if not args.skip_polygons:
        ingest_nyc_polygons(out)
    years_tuple = tuple(int(y.strip()) for y in args.years.split(",") if y.strip())
    ingest_nyc_taxi(out, years=years_tuple, include_dropoff=not args.no_dropoff, source=args.source)
    if args.merge:
        merge_nyc_parquet(out)
