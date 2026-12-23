"""Verification tests for vectorized polygon preparation and batched GIL-free shared DP covering."""

import numpy as np
import pytest

import exacover.cover_batch as cb
from exacover.costmodel import CostParams
from exacover.cover import extract_polygon_edges
from exacover.cover_batch import prepare_polygons
from exacover.engine import ExaCoverEngine
from tests.test_exactness import _shapely_ground_truth, test_dataset  # noqa: F401


def _sorted_edges(edges: np.ndarray) -> np.ndarray:
    if len(edges) == 0:
        return edges
    order = np.lexsort((edges[:, 3], edges[:, 2], edges[:, 1], edges[:, 0]))
    return edges[order]


def test_prepare_polygons_matches_extract_polygon_edges(test_dataset):
    _, polygons, _, _, _, _, _ = test_dataset
    ps = prepare_polygons(polygons)
    assert ps.n_polys == len(polygons)
    for pid, g in enumerate(polygons):
        ref = _sorted_edges(extract_polygon_edges(g))
        es = int(ps.poly_edge_off[pid])
        ee = int(ps.poly_edge_off[pid + 1])
        got = _sorted_edges(ps.edges_all[es:ee])
        assert np.array_equal(got, ref), f"Mismatch in polygon {pid} edges"


@pytest.mark.parametrize("backend,budget", [
    ("cpu", 2 << 30),
    ("gpu", 2 << 30),
    ("hybrid", 256 * 1024),
    ("gpu", 256 * 1024),
])
def test_cover_batch_shared_dp_exactness(test_dataset, backend, budget):
    index, polygons, xs, ys, val_a, val_b, _ = test_dataset
    gt_cnt, gt_sa, gt_sb, gt_stda = _shapely_ground_truth(polygons, xs, ys, val_a, val_b)
    cp = CostParams(c_int=0.05, c_split=0.2, c_pip=0.001, c_cell=1.5, c_split_raw=1.6, cover_threads=8)
    engine = ExaCoverEngine(index, cost_params=cp, gpu_budget_bytes=budget, enable_gpu=(backend != "cpu"))
    res = engine.aggregate(polygons, attrs=["val_a", "val_b"], sq_attrs=["val_a"], backend=backend, covering_mode="dp")

    assert res.stats["cover_threads"] == 8
    diff_cnt = np.abs(res.counts - gt_cnt)
    assert np.all(diff_cnt <= 1)
    exact_mask = (res.counts == gt_cnt) & (gt_cnt > 0)
    assert np.allclose(res.sums["val_a"][exact_mask], gt_sa[exact_mask], rtol=1e-12, atol=1e-6)
    assert np.all(np.round(res.sums["val_b"][exact_mask]).astype(np.int64) == gt_sb[exact_mask].astype(np.int64))
    assert np.allclose(res.stddevs["val_a"][exact_mask], gt_stda[exact_mask], rtol=1e-6, atol=1e-4)


def test_cover_batch_overflow_retry(test_dataset, monkeypatch):
    index, polygons, _, _, _, _, _ = test_dataset
    cp = CostParams(c_int=0.05, c_split=0.2, c_pip=0.001, c_cell=1.5, c_split_raw=1.6, cover_threads=4)
    eng_ref = ExaCoverEngine(index, cost_params=cp, gpu_budget_bytes=(2 << 30), enable_gpu=True)
    res_ref = eng_ref.aggregate(polygons, attrs=["val_a"], sq_attrs=["val_a"], backend="gpu", covering_mode="dp")

    monkeypatch.setattr(cb, "DEFAULT_CAP_ITEMS", 16)
    monkeypatch.setattr(cb, "DEFAULT_CAP_EDGES", 64)
    eng_ovf = ExaCoverEngine(index, cost_params=cp, gpu_budget_bytes=(2 << 30), enable_gpu=True)
    res_ovf = eng_ovf.aggregate(polygons, attrs=["val_a"], sq_attrs=["val_a"], backend="gpu", covering_mode="dp")

    assert np.array_equal(res_ref.counts, res_ovf.counts)
    assert np.allclose(res_ref.sums["val_a"], res_ovf.sums["val_a"], equal_nan=True)
    assert np.allclose(res_ref.stddevs["val_a"], res_ovf.stddevs["val_a"], equal_nan=True)


def test_cover_batch_partition_subset(test_dataset):
    index, polygons, xs, ys, val_a, val_b, part_ids = test_dataset
    mask = (part_ids == 0) | (part_ids == 2)
    gt_cnt, gt_sa, _, _ = _shapely_ground_truth(polygons, xs[mask], ys[mask], val_a[mask], val_b[mask])
    cp = CostParams(c_int=0.05, c_split=0.2, c_pip=0.001, c_cell=1.5, c_split_raw=1.6, cover_threads=4)
    engine = ExaCoverEngine(index, cost_params=cp, gpu_budget_bytes=(2 << 30), enable_gpu=True)
    res = engine.aggregate(polygons, attrs=["val_a"], part_ids=[0, 2], backend="gpu", covering_mode="dp")
    assert np.all(np.abs(res.counts - gt_cnt) <= 1)
    exact_mask = (res.counts == gt_cnt) & (gt_cnt > 0)
    assert np.allclose(res.sums["val_a"][exact_mask], gt_sa[exact_mask], rtol=1e-12, atol=1e-6)


def test_calibrate_cost_model_cpu_positive():
    from exacover.costmodel import calibrate_cost_model

    cp = calibrate_cost_model(use_gpu=False)
    assert cp.c_int > 0.0
    assert cp.c_split > 0.0
    assert cp.c_split_eff > 0.0
    assert cp.c_pip > 0.0
    assert cp.c_cell > 0.0
    assert cp.cpu_pts_per_s > 0.0
    assert "diff_c_cell" in cp.calib_note


@pytest.mark.parametrize("covering_mode", ["dp", "fixed", "max_cells"])
def test_covering_modes_cpu_exact(test_dataset, covering_mode: str):
    index, polygons, xs, ys, val_a, val_b, _ = test_dataset
    gt_cnt, gt_sa, gt_sb, gt_stda = _shapely_ground_truth(polygons, xs, ys, val_a, val_b)
    cp = CostParams(c_int=0.05, c_split=0.2, c_pip=0.001, c_cell=1.5, c_split_raw=0.8, cover_threads=4)
    engine = ExaCoverEngine(index, cost_params=cp, enable_gpu=False)
    res = engine.aggregate(
        polygons,
        attrs=["val_a", "val_b"],
        sq_attrs=["val_a"],
        backend="cpu",
        covering_mode=covering_mode,
        fixed_depth=7,
        max_cells=32,
    )
    assert np.all(np.abs(res.counts - gt_cnt) <= 1)
    exact_mask = (res.counts == gt_cnt) & (gt_cnt > 0)
    assert np.allclose(res.sums["val_a"][exact_mask], gt_sa[exact_mask], rtol=1e-12, atol=1e-6)
    assert np.all(np.round(res.sums["val_b"][exact_mask]).astype(np.int64) == gt_sb[exact_mask].astype(np.int64))
    assert np.allclose(res.stddevs["val_a"][exact_mask], gt_stda[exact_mask], rtol=1e-6, atol=1e-4)
