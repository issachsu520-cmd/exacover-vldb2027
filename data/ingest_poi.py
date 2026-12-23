"""Ingest D1 CN-POI (67 GB18030 CSVs) -> WGS84 Parquet with global _id deduplication."""

import csv
import glob
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data.crs_utils import gcj02_to_wgs84_array

csv.field_size_limit(10 * 1024 * 1024)

POI_GLOB = os.environ.get("EXACOVER_POI_GLOB", "./raw_data/poi/*.csv")
OUT_DIR = Path(os.environ.get("EXACOVER_DATA_DIR", "./data_out"))
TMP_DIR = OUT_DIR / "_tmp_poi"
EPOCH_2000 = date(2000, 1, 1)


def _parse_days(s: str) -> int:
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        try:
            y = int(s[0:4])
            m = int(s[5:7])
            d = int(s[8:10])
            return (date(y, m, d) - EPOCH_2000).days
        except Exception:
            return 0
    return 0


def _parse_csv_line(line: str) -> list[str] | None:
    line = line.rstrip("\r\n")
    if not line:
        return None
    parts = line.split(",")
    # Fast path when no quoted commas and exact standard 10-12 columns
    if 10 <= len(parts) <= 12 and ("，" in parts[7] or parts[7].replace(".", "", 1).isdigit()):
        return parts
    if '"' in line:
        try:
            row = next(csv.reader([line]))
            if len(row) >= 10:
                return row
        except csv.Error:
            pass
    parts_noq = line.replace('"', "").split(",")
    return parts_noq if len(parts_noq) >= 10 else parts


def _process_one_csv(csv_path: str) -> dict:
    stem = Path(csv_path).stem
    out_pq = TMP_DIR / f"{stem}.parquet"
    ids, lngs, lats, cats, adcodes, pub_days, text_lens = [], [], [], [], [], [], []
    n_raw = 0
    n_bad = 0

    with open(csv_path, "r", encoding="gb18030", errors="replace", newline="") as f:
        header = next(f, None)
        for line in f:
            row = _parse_csv_line(line)
            if row is None:
                continue
            n_raw += 1
            if len(row) < 10:
                n_bad += 1
                continue
            loc = row[7].strip().strip('"')
            if not loc:
                n_bad += 1
                continue
            if "，" in loc:
                parts = loc.split("，")
            else:
                parts = loc.split(",")
            if len(parts) != 2:
                n_bad += 1
                continue
            try:
                gx = float(parts[0])
                gy = float(parts[1])
            except ValueError:
                n_bad += 1
                continue
            if not (70.0 <= gx <= 140.0 and 3.0 <= gy <= 56.0):
                n_bad += 1
                continue
            pid = row[8].strip().strip('"')
            if not pid:
                n_bad += 1
                continue
            ad_s = row[3].strip().strip('"')
            try:
                ad = int(ad_s) if ad_s else 0
            except ValueError:
                ad = 0
            cat_top = row[9].strip().strip('"').split(";")[0].strip() if row[9] else "Unknown"
            if not cat_top:
                cat_top = "Unknown"
            pdays = _parse_days(row[2].strip().strip('"'))
            tlen = len(row[6]) + len(row[0])

            ids.append(pid)
            lngs.append(gx)
            lats.append(gy)
            cats.append(cat_top)
            adcodes.append(ad)
            pub_days.append(pdays)
            text_lens.append(tlen)

    if ids:
        gx_arr = np.asarray(lngs, dtype=np.float64)
        gy_arr = np.asarray(lats, dtype=np.float64)
        wx_arr, wy_arr = gcj02_to_wgs84_array(gx_arr, gy_arr, 1e-7)
        tbl = pa.table({
            "_id": pa.array(ids, type=pa.string()),
            "x": pa.array(wx_arr, type=pa.float64()),
            "y": pa.array(wy_arr, type=pa.float64()),
            "cat_top": pa.array(cats, type=pa.string()),
            "adcode": pa.array(adcodes, type=pa.int32()),
            "pub_days": pa.array(pub_days, type=pa.int32()),
            "text_len": pa.array(text_lens, type=pa.int32()),
        })
        pq.write_table(tbl, out_pq, compression="zstd")

    return {"file": stem, "n_raw": n_raw, "n_valid": len(ids), "n_bad": n_bad}


def ingest_poi(max_workers: int = 4) -> dict:
    t0 = time.perf_counter()
    files = sorted(glob.glob(POI_GLOB))
    assert files, f"No POI CSVs found at {POI_GLOB}"
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    # Warm up Numba JIT before forking/spawning workers
    _ = gcj02_to_wgs84_array(np.array([116.4]), np.array([39.9]), 1e-7)

    stats = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_process_one_csv, f): f for f in files}
        for i, fut in enumerate(as_completed(futs), 1):
            st = fut.result()
            stats.append(st)
            if i % 10 == 0 or i == len(files):
                print(f"Parsed {i}/{len(files)} POI CSVs ({time.perf_counter()-t0:.1f}s)")

    n_raw = sum(s["n_raw"] for s in stats)
    n_valid = sum(s["n_valid"] for s in stats)
    n_bad = sum(s["n_bad"] for s in stats)
    print(f"CSV parse complete: raw={n_raw:,}, valid={n_valid:,}, bad={n_bad:,} in {time.perf_counter()-t0:.1f}s")

    # Deduplicate on _id and encode categories via DuckDB
    t1 = time.perf_counter()
    duck_tmp = OUT_DIR / "_duck_tmp"
    duck_tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='40GB'")
    con.execute("SET threads=8")
    con.execute(f"SET temp_directory='{duck_tmp.as_posix()}'")

    tmp_glob = (TMP_DIR / "*.parquet").as_posix()
    con.execute(f"""
        CREATE TEMP TABLE dedup AS
        SELECT
            _id,
            first(x) AS x,
            first(y) AS y,
            first(cat_top) AS cat_top,
            first(adcode) AS adcode,
            first(pub_days) AS pub_days,
            first(text_len) AS text_len
        FROM read_parquet('{tmp_glob}')
        GROUP BY _id
    """)
    n_dedup = con.execute("SELECT COUNT(*) FROM dedup").fetchone()[0]
    cats = con.execute("SELECT cat_top, COUNT(*) AS cnt FROM dedup GROUP BY cat_top ORDER BY cnt DESC").fetchall()
    cat_map = {c: idx for idx, (c, _) in enumerate(cats)}

    # Create category mapping table
    con.execute("CREATE TEMP TABLE cat_lut (cat_top VARCHAR, cat_id SMALLINT)")
    con.executemany("INSERT INTO cat_lut VALUES (?, ?)", [(c, i) for c, i in cat_map.items()])

    out_pq = (OUT_DIR / "cn_poi.parquet").as_posix()
    con.execute(f"""
        COPY (
            SELECT d.x, d.y, c.cat_id, d.adcode, d.pub_days, d.text_len
            FROM dedup d
            JOIN cat_lut c ON d.cat_top = c.cat_top
        ) TO '{out_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    bbox = con.execute("SELECT MIN(x), MIN(y), MAX(x), MAX(y) FROM dedup").fetchone()
    con.close()

    shutil.rmtree(TMP_DIR, ignore_errors=True)
    shutil.rmtree(duck_tmp, ignore_errors=True)

    meta = {
        "n_files": len(files),
        "n_raw": n_raw,
        "n_valid_pre_dedup": n_valid,
        "n_bad_skipped": n_bad,
        "n_dedup": int(n_dedup),
        "n_categories": len(cat_map),
        "categories": [{"cat_id": idx, "name": c, "count": int(cnt)} for idx, (c, cnt) in enumerate(cats)],
        "bbox_wgs84": {"minx": bbox[0], "miny": bbox[1], "maxx": bbox[2], "maxy": bbox[3]},
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "dedup_s": round(time.perf_counter() - t1, 2),
        "parquet_bytes": os.path.getsize(out_pq),
    }
    with open(OUT_DIR / "cn_poi_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("CN-POI done:", json.dumps({k: v for k, v in meta.items() if k != "categories"}, ensure_ascii=False))
    return meta


if __name__ == "__main__":
    ingest_poi()
