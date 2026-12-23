"""Baseline: DuckDB Spatial (ST_Intersects using DuckDB's SPATIAL_JOIN operator)."""

import os
import tempfile
import time
from pathlib import Path
import duckdb
import numpy as np


class DuckDBSpatialBaseline:
    def __init__(
        self,
        threads: int = 8,
        memory_limit: str = "12GB",
        temp_dir: str | Path | None = None,
    ):
        if temp_dir is None:
            temp_dir = os.path.join(tempfile.gettempdir(), "exacover_duck_tmp")
        self.con = duckdb.connect()
        self.con.execute("INSTALL spatial; LOAD spatial;")
        self.con.execute(f"SET threads={int(threads)}")
        self.con.execute(f"SET memory_limit='{memory_limit}'")
        if temp_dir:
            td = Path(temp_dir)
            td.mkdir(parents=True, exist_ok=True)
            self.con.execute(f"SET temp_directory='{td.as_posix()}'")

    def load_points(self, xs: np.ndarray, ys: np.ndarray, attrs: dict[str, np.ndarray]) -> float:
        import pyarrow as pa
        t0 = time.perf_counter()
        cols = {"x": pa.array(xs, type=pa.float64()), "y": pa.array(ys, type=pa.float64())}
        for k, v in attrs.items():
            cols[k] = pa.array(v)
        tbl = pa.table(cols)
        self.con.register("_pts_arrow", tbl)
        attr_sql = "".join(f", {k}" for k in attrs.keys())
        self.con.execute(f"""
            CREATE OR REPLACE TEMP TABLE pts AS
            SELECT ST_Point(x, y) AS geom {attr_sql}
            FROM _pts_arrow
        """)
        self.con.unregister("_pts_arrow")
        return (time.perf_counter() - t0) * 1000.0

    def query(self, polygons_wkb: list[bytes], attr_names: list[str] = ()) -> dict:
        import pyarrow as pa
        t_load0 = time.perf_counter()
        poly_tbl = pa.table({
            "poly_id": pa.array(np.arange(len(polygons_wkb), dtype=np.int32)),
            "wkb": pa.array(polygons_wkb, type=pa.binary()),
        })
        self.con.register("_polys_arrow", poly_tbl)
        self.con.execute("""
            CREATE OR REPLACE TEMP TABLE polys AS
            SELECT poly_id, ST_GeomFromWKB(wkb) AS geom FROM _polys_arrow
        """)
        self.con.unregister("_polys_arrow")
        poly_load_ms = (time.perf_counter() - t_load0) * 1000.0

        agg_parts = ["COUNT(*) AS cnt"]
        for a in attr_names:
            agg_parts.append(f"SUM({a}) AS sum_{a}")
            agg_parts.append(f"AVG({a}) AS avg_{a}")
        agg_sql = ", ".join(agg_parts)

        t_q0 = time.perf_counter()
        rows = self.con.execute(f"""
            SELECT p.poly_id, {agg_sql}
            FROM polys p
            JOIN pts d ON ST_Intersects(p.geom, d.geom)
            GROUP BY p.poly_id
        """).fetchall()
        query_ms = (time.perf_counter() - t_q0) * 1000.0

        n = len(polygons_wkb)
        counts = np.zeros(n, dtype=np.int64)
        sums = {a: np.zeros(n, dtype=np.float64) for a in attr_names}
        avgs = {a: np.full(n, np.nan, dtype=np.float64) for a in attr_names}
        for r in rows:
            pid = int(r[0])
            counts[pid] = int(r[1])
            for idx, a in enumerate(attr_names):
                sums[a][pid] = float(r[2 + 2 * idx] or 0.0)
                avgs[a][pid] = float(r[3 + 2 * idx]) if r[3 + 2 * idx] is not None else np.nan
        return {
            "counts": counts,
            "sums": sums,
            "avgs": avgs,
            "poly_load_ms": poly_load_ms,
            "query_ms": query_ms,
        }

    def close(self):
        self.con.close()
