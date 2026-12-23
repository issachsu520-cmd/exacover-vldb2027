"""Verification tests for baselines (NaiveGPU, GPUQuadtreePIP, GeoBlocks, RasterJoin, DuckDB, GeoPandas)."""

import numpy as np

from baselines.duckdb_spatial import DuckDBSpatialBaseline
from baselines.geoblocks import GeoBlocksBaseline
from baselines.geopandas_sjoin import run_geopandas_sjoin
from baselines.gpu_quadtree_pip import GPUQuadtreePIPBaseline
from baselines.naive_gpu import NaiveGPUBaseline
from baselines.rasterjoin import RasterJoinBaseline
from exacover.cover_batch import prepare_polygons
from tests.test_exactness import _shapely_ground_truth, test_dataset  # noqa: F401


def test_exact_baselines_match_truth(test_dataset):
    index, polygons, xs, ys, val_a, val_b, _ = test_dataset
    polyset = prepare_polygons(polygons)
    gt_cnt, gt_sa, _, _ = _shapely_ground_truth(polygons, xs, ys, val_a, val_b)

    gp = run_geopandas_sjoin(polygons, xs, ys, {"val_a": val_a})
    assert np.array_equal(gp["counts"], gt_cnt)
    assert np.allclose(gp["sums"]["val_a"], gt_sa, rtol=1e-12, atol=1e-6)

    wkbs = [p.wkb for p in polygons]
    db = DuckDBSpatialBaseline(threads=4, memory_limit="4GB")
    db.load_points(xs, ys, {"val_a": val_a})
    dbr = db.query(wkbs, ["val_a"])
    db.close()
    assert np.all(np.abs(dbr["counts"] - gt_cnt) <= 1)

    ng = NaiveGPUBaseline(grid_res=128, gpu_budget_bytes=2 << 30)
    ng.build(xs, ys, {"val_a": val_a}, bbox=index.bbox)
    ngr = ng.query(polygons)
    ngr_ps = ng.query(polyset)
    assert np.all(np.abs(ngr["counts"] - gt_cnt) <= 1)
    assert np.array_equal(ngr["counts"], ngr_ps["counts"])

    # Chunked streaming naive GPU
    ng_stream = NaiveGPUBaseline(grid_res=128, gpu_budget_bytes=1 << 20)
    ng_stream.build(xs, ys, {"val_a": val_a}, bbox=index.bbox)
    assert not ng_stream.resident
    ngsr = ng_stream.query(polyset)
    assert np.array_equal(ngsr["counts"], ngr["counts"])

    # Adaptive Morton Point-Quadtree GPU baseline (resident + chunked streaming)
    qt = GPUQuadtreePIPBaseline(leaf_capacity=512, max_depth=14, gpu_budget_bytes=2 << 30)
    qt.build(xs, ys, {"val_a": val_a}, bbox=index.bbox)
    assert qt.resident
    qtr = qt.query(polygons)
    qtr_ps = qt.query(polyset)
    assert np.array_equal(qtr["counts"], ngr["counts"])
    assert np.array_equal(qtr_ps["counts"], ngr["counts"])

    qt_stream = GPUQuadtreePIPBaseline(leaf_capacity=512, max_depth=14, gpu_budget_bytes=1 << 20)
    qt_stream.build(xs, ys, {"val_a": val_a}, bbox=index.bbox)
    assert not qt_stream.resident
    qtsr = qt_stream.query(polyset)
    assert np.array_equal(qtsr["counts"], ngr["counts"])


def test_approximate_baselines_run_and_report(test_dataset):
    index, polygons, xs, ys, val_a, _, _ = test_dataset
    polyset = prepare_polygons(polygons)
    gt_cnt, _, _, _ = _shapely_ground_truth(polygons, xs, ys, val_a, val_a)

    gb = GeoBlocksBaseline(block_level=9)
    gb.build(xs, ys, {"val_a": val_a}, bbox=index.bbox)
    gbr = gb.query(polygons)
    gbr_ps = gb.query(polyset)
    assert gbr["approximate"] is True
    assert np.all(gbr["counts"] >= 0)
    assert gbr["counts"][0] > 0 and gt_cnt[0] > 0
    assert np.array_equal(gbr["counts"], gbr_ps["counts"])

    rj = RasterJoinBaseline(resolution=512)
    rj.build(xs, ys, {"val_a": val_a}, bbox=index.bbox)
    rjr = rj.query(polygons)
    rjr_ps = rj.query(polyset)
    assert rjr["approximate"] is True
    assert rjr["counts"][0] > 0
    assert np.array_equal(rjr["counts"], rjr_ps["counts"])
