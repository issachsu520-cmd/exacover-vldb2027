"""Baseline: Shapely 2 STRtree / GeoPandas spatial join + aggregation (exact CPU ground truth)."""

import time
import numpy as np
import shapely


def run_geopandas_sjoin(
    polygons: list,
    xs: np.ndarray,
    ys: np.ndarray,
    attrs: dict[str, np.ndarray] = (),
    include_tree_build: bool = False,
) -> dict:
    """Build STRtree over points (timed separately) and run exact polygon-point intersects join + aggregation."""
    t_build0 = time.perf_counter()
    pts = shapely.points(xs, ys)
    tree = shapely.STRtree(pts)
    build_ms = (time.perf_counter() - t_build0) * 1000.0

    t_q0 = time.perf_counter()
    poly_arr = np.asarray(polygons, dtype=object)
    # Vectorized bulk STRtree query: returns (poly_idx, pt_idx) pairs
    p_idx, pt_idx = tree.query(poly_arr, predicate="intersects")
    n_polys = len(polygons)
    counts = np.bincount(p_idx, minlength=n_polys).astype(np.int64)
    sums = {}
    avgs = {}
    for name, arr in dict(attrs).items():
        s = np.bincount(p_idx, weights=arr[pt_idx], minlength=n_polys).astype(np.float64)
        sums[name] = s
        avgs[name] = np.where(counts > 0, s / np.maximum(counts, 1), np.nan)
    query_ms = (time.perf_counter() - t_q0) * 1000.0

    return {
        "counts": counts,
        "sums": sums,
        "avgs": avgs,
        "build_ms": build_ms,
        "query_ms": query_ms,
        "total_ms": (build_ms + query_ms) if include_tree_build else query_ms,
        "n_pairs": int(len(p_idx)),
    }
