"""Unit tests for division-free exact orientation parity, CPU/GPU bitwise agreement, and v4 CostParams calibration."""

from pathlib import Path
import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import shapely
from shapely.geometry import Polygon

from baselines.naive_gpu import NaiveGPUBaseline
from exacover.costmodel import CostParams, calibrate_cost_model
from exacover.cover import extract_polygon_edges, pip_exact_halfopen
from exacover.engine import ExaCoverEngine
from exacover.layout import build_index_from_arrays


def test_division_free_parity_synthetic_edge_and_near_edge(tmp_path: Path):
    """Exactness across concave+hole polygons, vertices, exact edge midpoints, and 1e-12 near-edge points."""
    ext = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (5.0, 6.0), (0.0, 10.0), (0.0, 0.0)]
    hole = [(3.0, 1.5), (7.0, 1.5), (7.0, 4.5), (3.0, 4.5), (3.0, 1.5)]
    poly_concave_hole = Polygon(ext, [hole])
    poly_slanted = Polygon([(1.25, 1.5), (8.75, 3.0), (6.25, 9.0), (1.25, 1.5)])
    polys = [poly_concave_hole, poly_slanted]

    rng = np.random.default_rng(123)
    pts_x = [rng.uniform(-0.5, 10.5, 10_000)]
    pts_y = [rng.uniform(-0.5, 10.5, 10_000)]
    for poly in polys:
        coords = shapely.get_coordinates(poly)
        pts_x.append(coords[:, 0])
        pts_y.append(coords[:, 1])
        mids = 0.5 * (coords[:-1] + coords[1:])
        pts_x.append(mids[:, 0])
        pts_y.append(mids[:, 1])
        for eps in (-1e-12, 1e-12):
            pts_x.append(mids[:, 0] + eps)
            pts_y.append(mids[:, 1])
            pts_x.append(mids[:, 0])
            pts_y.append(mids[:, 1] + eps)

    xs = np.concatenate(pts_x).astype(np.float64)
    ys = np.concatenate(pts_y).astype(np.float64)
    vals = np.ones(len(xs), dtype=np.int64)
    pids = np.zeros(len(xs), dtype=np.int32)

    # 1. Direct pip_exact_halfopen vs Shapely intersects
    for poly in polys:
        edges = extract_polygon_edges(poly)
        sh_mask = shapely.intersects(poly, shapely.points(xs, ys))
        half_mask = np.array([pip_exact_halfopen(float(px), float(py), edges) for px, py in zip(xs, ys)], dtype=bool)
        assert np.array_equal(half_mask, sh_mask)

    # 2. ExaCover CPU, GPU, Hybrid and Naive-GPU all agree with zero count difference
    idx = build_index_from_arrays(tmp_path / "idx", xs, ys, {"v": (vals, 1)}, part_ids=pids)
    cp = CostParams(c_int=0.007, c_split=0.25, c_pip=0.0005, c_cell=0.40, cover_threads=2)
    tree = shapely.STRtree(shapely.points(xs, ys))
    p_idx, _ = tree.query(np.asarray(polys, dtype=object), predicate="intersects")
    gt_shapely = np.bincount(p_idx, minlength=len(polys)).astype(np.int64)

    res_cpu = ExaCoverEngine(idx, cost_params=cp, enable_gpu=False).aggregate(polys, attrs=["v"], backend="cpu")
    res_gpu = ExaCoverEngine(idx, cost_params=cp, gpu_budget_bytes=256 << 20, enable_gpu=True).aggregate(
        polys, attrs=["v"], backend="gpu"
    )
    res_hyb = ExaCoverEngine(idx, cost_params=cp, gpu_budget_bytes=16 << 20, enable_gpu=True).aggregate(
        polys, attrs=["v"], backend="hybrid"
    )
    ng = NaiveGPUBaseline(grid_res=64, gpu_budget_bytes=256 << 20)
    ng.build(xs, ys, {"v": vals.astype(np.float64)}, bbox=idx.bbox)
    res_ng = ng.query(polys)

    assert np.array_equal(res_cpu.counts, gt_shapely)
    assert np.array_equal(res_gpu.counts, gt_shapely)
    assert np.array_equal(res_hyb.counts, gt_shapely)
    assert np.array_equal(res_ng["counts"], gt_shapely)

    # 3. Sub-ULP +-1e-15 offsets on non-dyadic edges: CPU, GPU, Hybrid, and Naive-GPU stay bitwise identical
    poly_nd = Polygon([(1.1, 1.3), (8.7, 2.9), (6.3, 9.1), (1.1, 1.3)])
    c_nd = shapely.get_coordinates(poly_nd)
    m_nd = 0.5 * (c_nd[:-1] + c_nd[1:])
    x_sub = np.concatenate([m_nd[:, 0], m_nd[:, 0] - 1e-15, m_nd[:, 0] + 1e-15]).astype(np.float64)
    y_sub = np.concatenate([m_nd[:, 1], m_nd[:, 1], m_nd[:, 1]]).astype(np.float64)
    v_sub = np.ones(len(x_sub), dtype=np.int64)
    idx_sub = build_index_from_arrays(tmp_path / "idx_sub", x_sub, y_sub, {"v": (v_sub, 1)})
    rc_s = ExaCoverEngine(idx_sub, cost_params=cp, enable_gpu=False).aggregate([poly_nd], attrs=["v"], backend="cpu")
    rg_s = ExaCoverEngine(idx_sub, cost_params=cp, gpu_budget_bytes=64 << 20, enable_gpu=True).aggregate(
        [poly_nd], attrs=["v"], backend="gpu"
    )
    rh_s = ExaCoverEngine(idx_sub, cost_params=cp, gpu_budget_bytes=16 << 20, enable_gpu=True).aggregate(
        [poly_nd], attrs=["v"], backend="hybrid"
    )
    ng_s = NaiveGPUBaseline(grid_res=32, gpu_budget_bytes=64 << 20)
    ng_s.build(x_sub, y_sub, {"v": v_sub.astype(np.float64)}, bbox=idx_sub.bbox)
    rn_s = ng_s.query([poly_nd])
    assert np.array_equal(rc_s.counts, rg_s.counts)
    assert np.array_equal(rc_s.counts, rh_s.counts)
    assert np.array_equal(rc_s.counts, rn_s["counts"])


def test_nyc_tracts_vertices_and_midpoints_exactness(tmp_path: Path):
    """Verify zero count diff on first 30 NYC Census Tracts across vertices, edge midpoints, and 5-dec points."""
    tracts_pq = Path(__file__).resolve().parents[1] / "data_out" / "polygons" / "nyc_tracts.parquet"
    if not tracts_pq.exists():
        pytest.skip("nyc_tracts.parquet not present locally")

    tbl = pq.read_table(tracts_pq, columns=["wkb"])
    polys = [shapely.from_wkb(w) for w in tbl["wkb"].to_pylist()[:30]]

    rng = np.random.default_rng(7)
    x_rand = np.round(rng.uniform(-74.05, -73.85, 50_000), 5)
    y_rand = np.round(rng.uniform(40.65, 40.85, 50_000), 5)
    vx, vy = [x_rand], [y_rand]
    for p in polys:
        c = shapely.get_coordinates(p)
        vx.append(c[:, 0])
        vy.append(c[:, 1])
        if len(c) > 1:
            m = 0.5 * (c[:-1] + c[1:])
            vx.append(m[:, 0])
            vy.append(m[:, 1])
    xs = np.concatenate(vx).astype(np.float64)
    ys = np.concatenate(vy).astype(np.float64)
    vals = np.ones(len(xs), dtype=np.int64)
    pids = np.zeros(len(xs), dtype=np.int32)

    tree = shapely.STRtree(shapely.points(xs, ys))
    p_idx, _ = tree.query(np.asarray(polys, dtype=object), predicate="intersects")
    gt_shapely = np.bincount(p_idx, minlength=len(polys)).astype(np.int64)

    idx = build_index_from_arrays(tmp_path / "nyc_idx", xs, ys, {"v": (vals, 1)}, part_ids=pids)
    cp = CostParams(c_int=0.007, c_split=0.35, c_pip=0.0005, c_cell=0.50, cover_threads=4)
    res_cpu = ExaCoverEngine(idx, cost_params=cp, enable_gpu=False).aggregate(polys, attrs=["v"], backend="cpu")
    res_gpu = ExaCoverEngine(idx, cost_params=cp, gpu_budget_bytes=256 << 20, enable_gpu=True).aggregate(
        polys, attrs=["v"], backend="gpu"
    )
    res_hyb = ExaCoverEngine(idx, cost_params=cp, gpu_budget_bytes=16 << 20, enable_gpu=True).aggregate(
        polys, attrs=["v"], backend="hybrid"
    )
    ng = NaiveGPUBaseline(grid_res=128, gpu_budget_bytes=256 << 20)
    ng.build(xs, ys, {"v": vals.astype(np.float64)}, bbox=idx.bbox)
    res_ng = ng.query(polys)

    assert np.array_equal(res_cpu.counts, gt_shapely)
    assert np.array_equal(res_gpu.counts, gt_shapely)
    assert np.array_equal(res_hyb.counts, gt_shapely)
    assert np.array_equal(res_ng["counts"], gt_shapely)


def test_v5_cost_model_partition_aware_and_legacy_load(tmp_path: Path):
    """Ensure v5 calibration measures positive partition-aware, per-point, and OOC constants and loads legacy JSON."""
    cp_cpu = calibrate_cost_model(use_gpu=False)
    assert cp_cpu.c_int > 0.0
    assert cp_cpu.c_split > 0.0
    assert cp_cpu.c_split_base > 0.0
    assert cp_cpu.c_split_part > 0.0
    assert cp_cpu.c_poly_base > 0.0
    assert cp_cpu.c_poly_part > 0.0
    assert cp_cpu.c_cell > 0.0
    assert cp_cpu.c_cell_part > 0.0
    assert cp_cpu.c_pip_cpu > 0.0
    assert cp_cpu.c_cell_cpu > 0.0
    assert cp_cpu.c_pt_cpu > 0.0
    assert cp_cpu.c_pip > 0.0
    assert cp_cpu.cover_threads >= 1

    cp_gpu = calibrate_cost_model(use_gpu=True)
    assert cp_gpu.c_pt_gpu > 0.0
    assert cp_gpu.c_pt > 0.0
    assert cp_gpu.ooc_bytes_per_s > 0.0

    saved = tmp_path / "cost_v5.json"
    cp_gpu.save(saved)
    loaded = CostParams.load(saved)
    assert loaded.to_dict() == cp_gpu.to_dict()

    # Verify backwards compatibility with legacy v3/v4 JSON lacking new v5 fields
    legacy_p = tmp_path / "cost_v3.json"
    legacy_p.write_text(
        json.dumps({"c_int": 0.007, "c_split": 0.07, "c_pip": 0.00046, "c_cell": 0.05, "cover_threads": 12}),
        encoding="utf-8",
    )
    leg = CostParams.load(legacy_p)
    assert leg.c_split_eff == pytest.approx(0.07)
    assert leg.c_split_base == 0.0
    assert leg.c_split_part == 0.0
    assert leg.c_cell_part == 0.0
    assert leg.c_pip_cpu == 0.0
    assert leg.c_cell_cpu == 0.0
    assert leg.c_pt == 0.0
    assert leg.c_pt_gpu == 0.0
    assert leg.c_pt_cpu == 0.0
    assert leg.ooc_bytes_per_s == 0.0
    assert leg.c_poly_base == 0.0
    assert leg.c_poly_part == 0.0
