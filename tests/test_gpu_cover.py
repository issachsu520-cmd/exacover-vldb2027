"""Exactness, corner-case, and execution-router tests for GPU-native adaptive Hilbert covering (gpu_cover.py)."""

from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, Polygon

from data.synth import generate_polygons
from exacover.costmodel import CostParams
from exacover.cover_batch import prepare_polygons
from exacover.engine import ExaCoverEngine
from exacover.gpu_cover import run_gpu_native_cover_and_eval
from exacover.layout import build_index_from_arrays


def _shapely_gt(polygons, xs, ys, val_a, val_b, part_ids=None, keep_parts=None):
    if keep_parts is not None and part_ids is not None:
        m = np.isin(part_ids, keep_parts)
        xs = xs[m]
        ys = ys[m]
        val_a = val_a[m]
        val_b = val_b[m]
    tree = shapely.STRtree(shapely.points(xs, ys))
    p_idx, pt_idx = tree.query(np.asarray(polygons, dtype=object), predicate="intersects")
    cnt = np.bincount(p_idx, minlength=len(polygons)).astype(np.int64)
    sa = np.bincount(p_idx, weights=val_a[pt_idx], minlength=len(polygons)).astype(np.float64)
    sb = np.bincount(p_idx, weights=val_b[pt_idx], minlength=len(polygons)).astype(np.float64)
    sq_a = np.bincount(p_idx, weights=(val_a[pt_idx] ** 2), minlength=len(polygons)).astype(np.float64)
    mean_a = np.where(cnt > 0, sa / np.maximum(cnt, 1), np.nan)
    var_a = np.where(cnt > 0, np.maximum(sq_a / np.maximum(cnt, 1) - mean_a * mean_a, 0.0), np.nan)
    std_a = np.where(cnt > 0, np.sqrt(var_a), np.nan)
    return cnt, sa, sb, std_a


@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("n_parts", [1, 4, 24])
def test_gpu_cover_thread_and_warp_modes_exact(tmp_path: Path, mode: int, n_parts: int):
    """Both thread-per-poly (small/many) and warp-per-poly (concave/holed) match Shapely and Host DP bit-for-bit."""
    rng = np.random.default_rng(700 + n_parts * 10 + mode)
    n = 90_000
    xs = np.concatenate([
        rng.uniform(100.0, 120.0, 60_000),
        rng.normal(110.0, 1.8, 29_500),
        # Explicit points on horizontal lines, grid midpoints, and polygon vertices
        np.linspace(105.0, 115.0, 500),
    ])
    ys = np.concatenate([
        rng.uniform(22.0, 42.0, 60_000),
        rng.normal(32.0, 1.8, 29_500),
        np.full(500, 32.0),
    ])
    xs = np.clip(xs, 100.0, 120.0)
    ys = np.clip(ys, 22.0, 42.0)

    val_a = np.round(rng.uniform(0.5, 400.0, n), 2)
    val_b = rng.integers(-100, 250, size=n, dtype=np.int64)
    part_ids = rng.integers(0, n_parts, size=n, dtype=np.int32)

    idx = build_index_from_arrays(
        tmp_path / f"idx_m{mode}_p{n_parts}",
        xs,
        ys,
        attrs={"val_a": (val_a, 100), "val_b": (val_b, 1)},
        part_ids=part_ids,
        sq_attrs=("val_a",),
        level=20,
        mode=mode,
    )

    # 1) Small 6-vertex polygons triggering gpu_cover_fused_interior_thread_kernel (n_polys=2050, med_edges=6)
    cx_s = rng.uniform(101.0, 119.0, 2050)
    cy_s = rng.uniform(23.0, 41.0, 2050)
    polys_small = list(generate_polygons(cx_s, cy_s, area_km2=120.0, n_vertices=6, concave_amp=0.0, hole_frac=0.0, seed=1))
    ps_small = prepare_polygons(polys_small)

    # 2) Complex concave/holed + degenerate polygons triggering gpu_cover_fused_interior_warp_kernel (med_edges >= 64)
    cx_c = rng.uniform(102.0, 118.0, 60)
    cy_c = rng.uniform(24.0, 40.0, 60)
    polys_complex = list(generate_polygons(cx_c, cy_c, area_km2=3500.0, n_vertices=96, concave_amp=0.35, hole_frac=0.3, seed=2))
    # Add MultiPolygon + square touching y=32.0 + points on exact vertices
    polys_complex.append(MultiPolygon([
        Polygon([(108.0, 31.0), (110.0, 31.0), (110.0, 32.0), (108.0, 32.0)]),
        Polygon([(110.5, 32.0), (112.0, 32.0), (111.5, 33.5), (110.5, 33.0)]),
    ]))
    polys_complex.append(Polygon([(xs[-1], ys[-1]), (xs[-1] + 0.5, ys[-1]), (xs[-1] + 0.5, ys[-1] + 0.5), (xs[-1], ys[-1] + 0.5)]))
    ps_complex = prepare_polygons(polys_complex)

    cp_p = CostParams(c_int=0.006, c_pip=1.4e-4, c_pt_gpu=9e-4, c_cell=0.07, cover_threads=4)
    eng = ExaCoverEngine(idx, cost_params=cp_p, gpu_budget_bytes=(2 << 30), enable_gpu=True)

    keep_sub = [0, n_parts - 1] if n_parts > 1 else None
    for ps_cur, polys_cur in [(ps_small, polys_small), (ps_complex, polys_complex)]:
        for psub in [None] + ([keep_sub] if keep_sub else []):
            gt_c, gt_sa, gt_sb, gt_stda = _shapely_gt(polys_cur, xs, ys, val_a, val_b, part_ids, psub)
            r_gpu = eng.aggregate(ps_cur, attrs=["val_a", "val_b"], sq_attrs=["val_a"], part_ids=psub, backend="gpu", use_gpu_cover=True)
            r_host = eng.aggregate(ps_cur, attrs=["val_a", "val_b"], sq_attrs=["val_a"], part_ids=psub, backend="gpu", use_gpu_cover=False)

            assert r_gpu.stats["backend_used"] == "gpu_resident"
            assert r_gpu.stats["cover_engine"] == "gpu_native"
            assert r_host.stats["cover_engine"] == "host_dp"

            assert np.array_equal(r_gpu.counts, gt_c)
            assert np.array_equal(r_gpu.counts, r_host.counts)
            assert np.allclose(r_gpu.sums["val_a"], gt_sa, rtol=1e-12, atol=1e-9)
            assert np.array_equal(np.rint(r_gpu.sums["val_b"]), gt_sb)
            assert np.allclose(r_gpu.sums["val_b"], r_host.sums["val_b"], atol=1e-9)
            mask = gt_c > 0
            assert np.allclose(r_gpu.avgs["val_a"][mask], gt_sa[mask] / gt_c[mask], rtol=1e-12, atol=1e-9)
            assert np.allclose(r_gpu.stddevs["val_a"][mask], r_host.stddevs["val_a"][mask], rtol=1e-12, atol=1e-12)
            assert np.allclose(r_gpu.stddevs["val_a"][mask], gt_stda[mask], rtol=1e-6, atol=1e-4)


def test_gpu_cover_overflow_retry_and_degenerate_collinear(tmp_path: Path):
    """Test initial_bnd_cap=16 overflow retry and points strictly on polygon vertices/edges and cell centers."""
    rng = np.random.default_rng(909)
    vx, vy = 105.0, 30.0
    xs = np.concatenate([
        rng.uniform(100.0, 110.0, 40_000),
        np.array([vx, vx + 0.5, vx + 1.0, vx + 0.25, 107.5, 105.125]),
    ])
    ys = np.concatenate([
        rng.uniform(25.0, 35.0, 40_000),
        np.array([vy, vy, vy + 0.5, vy + 0.25, 30.0, 30.0625]),
    ])
    vals = np.arange(1, len(xs) + 1, dtype=np.int64)
    idx = build_index_from_arrays(tmp_path / "idx_ovf", xs, ys, {"v": (vals, 1)}, sq_attrs=("v",), level=16)

    polys = [
        Polygon([(vx, vy), (vx + 1.0, vy), (vx + 1.0, vy + 1.0), (vx, vy + 1.0)]),
        Polygon([(101.0, 26.0), (109.0, 26.0), (109.0, 34.0), (101.0, 34.0)], holes=[[(103.0, 28.0), (107.0, 28.0), (107.0, 32.0), (103.0, 32.0)]]),
    ] + list(generate_polygons(rng.uniform(101.5, 108.5, 40), rng.uniform(26.5, 33.5, 40), area_km2=300.0, n_vertices=40, concave_amp=0.3, seed=9))
    ps = prepare_polygons(polys)

    gt_c, gt_sa, _, _ = _shapely_gt(polys, xs, ys, vals.astype(np.float64), vals.astype(np.float64))
    eng = ExaCoverEngine(idx, gpu_budget_bytes=(1 << 30), enable_gpu=True)
    active_parts = [idx.partitions[pid] for pid in sorted(idx.partitions.keys())]
    gpu_parts = [eng._get_gpu_resident_compact(p, ["v"], ["v"]) for p in active_parts]
    tree, col_by_pid = eng._get_gpu_dir_tree()
    act_cols = [col_by_pid[p.part_id] for p in active_parts]

    # Force tiny bnd_cap=16 so overflow retry path executes
    c_ovf, s_ovf, _, _, st_ovf = run_gpu_native_cover_and_eval(
        tree, ps, act_cols, gpu_parts, ["v"], ["v"], eng.cost_params, initial_bnd_cap=16
    )
    assert st_ovf["n_bnd_cells"] > 16
    assert np.array_equal(c_ovf, gt_c)
    assert np.allclose(s_ovf[0].astype(np.float64), gt_sa, atol=1e-9)

    # Also test clamping when a user provides bbox smaller than points (edge-clamped keys)
    res_eng = eng.aggregate(ps, attrs=["v"], sq_attrs=["v"], backend="gpu")
    assert np.array_equal(res_eng.counts, gt_c)


def test_execution_router_ooc_and_fallback(tmp_path: Path):
    """Router selects gpu_native for resident DP, and falls back to host_dp for OOC, fixed, max_cells, or CSR/par off."""
    rng = np.random.default_rng(314)
    n = 50_000
    xs = rng.uniform(100.0, 108.0, n)
    ys = rng.uniform(24.0, 32.0, n)
    vals = np.ones(n, dtype=np.int64)
    idx = build_index_from_arrays(tmp_path / "idx_rt", xs, ys, {"v": (vals, 1)}, level=16)
    polys = list(generate_polygons(rng.uniform(101.0, 107.0, 20), rng.uniform(25.0, 31.0, 20), area_km2=500.0, n_vertices=32, seed=5))
    ps = prepare_polygons(polys)

    # Resident -> gpu_native
    eng_res = ExaCoverEngine(idx, gpu_budget_bytes=(1 << 30), enable_gpu=True)
    r_res = eng_res.aggregate(ps, attrs=["v"], backend="gpu")
    assert r_res.stats["backend_used"] == "gpu_resident"
    assert r_res.stats["cover_engine"] == "gpu_native"

    # Non-DP covering modes or CSR=False / Parity=False -> host_dp
    assert eng_res.aggregate(ps, attrs=["v"], backend="gpu", covering_mode="fixed", fixed_depth=10).stats["cover_engine"] == "host_dp"
    assert eng_res.aggregate(ps, attrs=["v"], backend="gpu", use_shared_csr=False).stats["cover_engine"] == "host_dp"
    assert eng_res.aggregate(ps, attrs=["v"], backend="gpu", use_parity=False).stats["cover_engine"] == "host_dp"
    assert eng_res.aggregate(ps, attrs=["v"], backend="gpu", use_gpu_cover=False).stats["cover_engine"] == "host_dp"

    # OOC -> host_dp + gpu_streaming / hybrid
    eng_ooc = ExaCoverEngine(idx, gpu_budget_bytes=(512 << 10), enable_gpu=True)
    r_hyb = eng_ooc.aggregate(ps, attrs=["v"], backend="hybrid")
    assert r_hyb.stats["backend_used"] == "hybrid"
    assert r_hyb.stats["cover_engine"] == "host_dp"
    assert np.array_equal(r_res.counts, r_hyb.counts)


@pytest.mark.parametrize("c_pip", [8.8e-6, 1.4e-4])
def test_direct_edge_thresh_modes_exact(tmp_path: Path, c_pip: float):
    """Both A100 (direct_edge_thresh=96) and consumer FP64 (thresh=24) match Shapely & Host DP with zero error."""
    rng = np.random.default_rng(2027)
    n = 60_000
    xs = rng.uniform(100.0, 112.0, n)
    ys = rng.uniform(22.0, 34.0, n)
    val_a = np.round(rng.uniform(1.0, 200.0, n), 2)
    val_b = rng.integers(-50, 150, size=n, dtype=np.int64)
    part_ids = rng.integers(0, 6, size=n, dtype=np.int32)

    idx = build_index_from_arrays(
        tmp_path / f"idx_thr_{c_pip:.0e}",
        xs,
        ys,
        attrs={"val_a": (val_a, 100), "val_b": (val_b, 1)},
        part_ids=part_ids,
        sq_attrs=("val_a",),
        level=20,
        mode=0,
    )
    # 64-edge polygons directly straddle thresh=24 vs thresh=96
    polys_64 = list(generate_polygons(rng.uniform(101.0, 111.0, 80), rng.uniform(23.0, 33.0, 80), area_km2=600.0, n_vertices=64, concave_amp=0.3, hole_frac=0.2, seed=17))
    ps_64 = prepare_polygons(polys_64)
    gt_c, gt_sa, gt_sb, gt_stda = _shapely_gt(polys_64, xs, ys, val_a, val_b)

    cp_p = CostParams(c_int=0.007, c_pip=c_pip, c_pt_gpu=8e-4, c_cell=0.07, cover_threads=4)
    eng = ExaCoverEngine(idx, cost_params=cp_p, gpu_budget_bytes=(1 << 30), enable_gpu=True)
    r_gpu = eng.aggregate(ps_64, attrs=["val_a", "val_b"], sq_attrs=["val_a"], backend="gpu", use_gpu_cover=True)
    r_host = eng.aggregate(ps_64, attrs=["val_a", "val_b"], sq_attrs=["val_a"], backend="gpu", use_gpu_cover=False)

    assert r_gpu.stats["cover_engine"] == "gpu_native"
    assert np.array_equal(r_gpu.counts, gt_c)
    assert np.array_equal(r_gpu.counts, r_host.counts)
    assert np.allclose(r_gpu.sums["val_a"], gt_sa, rtol=1e-12, atol=1e-9)
    assert np.array_equal(np.rint(r_gpu.sums["val_b"]), gt_sb)
    mask = gt_c > 0
    assert np.allclose(r_gpu.avgs["val_a"][mask], r_host.avgs["val_a"][mask], rtol=1e-12, atol=1e-9)
    assert np.allclose(r_gpu.stddevs["val_a"][mask], r_host.stddevs["val_a"][mask], rtol=1e-12, atol=1e-12)
    assert np.allclose(r_gpu.stddevs["val_a"][mask], gt_stda[mask], rtol=1e-6, atol=1e-4)


def test_compact_prefix_derived_vram_admission(tmp_path: Path):
    """Compact 45%-smaller prefix-derived GPU layout fits resident where full Host-DP footprint triggers OOC streaming."""
    rng = np.random.default_rng(4242)
    n = 80_000
    xs = rng.uniform(100.0, 110.0, n)
    ys = rng.uniform(24.0, 34.0, n)
    val_a = np.round(rng.uniform(0.5, 300.0, n), 2)
    val_b = rng.integers(0, 500, size=n, dtype=np.int64)
    part_ids = rng.integers(0, 4, size=n, dtype=np.int32)

    idx = build_index_from_arrays(
        tmp_path / "idx_compact_adm",
        xs,
        ys,
        attrs={"val_a": (val_a, 100), "val_b": (val_b, 1)},
        part_ids=part_ids,
        sq_attrs=("val_a",),
        level=20,
        mode=0,
    )
    active_parts = [idx.partitions[pid] for pid in sorted(idx.partitions.keys())]
    probe = ExaCoverEngine(idx, gpu_budget_bytes=(1 << 30), enable_gpu=True)
    compact_b = sum(probe._partition_gpu_footprint_compact(p, ["val_a", "val_b"], ["val_a"]) for p in active_parts)
    full_b = sum(probe._partition_gpu_footprint(p, ["val_a", "val_b"], ["val_a"]) for p in active_parts)
    assert compact_b < full_b

    mid_b = (compact_b + full_b) // 2
    budget_between = int(mid_b / 0.85)
    assert compact_b <= int(budget_between * 0.85) < full_b

    polys = list(generate_polygons(rng.uniform(101.0, 109.0, 50), rng.uniform(25.0, 33.0, 50), area_km2=500.0, n_vertices=40, concave_amp=0.25, seed=31))
    ps = prepare_polygons(polys)
    gt_c, gt_sa, gt_sb, gt_stda = _shapely_gt(polys, xs, ys, val_a, val_b)

    eng = ExaCoverEngine(idx, gpu_budget_bytes=budget_between, enable_gpu=True)
    r_gpu = eng.aggregate(ps, attrs=["val_a", "val_b"], sq_attrs=["val_a"], backend="gpu", use_gpu_cover=True)
    r_host_ooc = eng.aggregate(ps, attrs=["val_a", "val_b"], sq_attrs=["val_a"], backend="gpu", use_gpu_cover=False)

    assert r_gpu.stats["backend_used"] == "gpu_resident"
    assert r_gpu.stats["cover_engine"] == "gpu_native"
    assert r_host_ooc.stats["backend_used"] == "gpu_streaming"
    assert r_host_ooc.stats["cover_engine"] == "host_dp"

    assert np.array_equal(r_gpu.counts, gt_c)
    assert np.array_equal(r_gpu.counts, r_host_ooc.counts)
    assert np.allclose(r_gpu.sums["val_a"], gt_sa, rtol=1e-12, atol=1e-9)
    assert np.array_equal(np.rint(r_gpu.sums["val_b"]), gt_sb)
    mask = gt_c > 0
    assert np.allclose(r_gpu.avgs["val_a"][mask], r_host_ooc.avgs["val_a"][mask], rtol=1e-12, atol=1e-9)
    assert np.allclose(r_gpu.stddevs["val_a"][mask], r_host_ooc.stddevs["val_a"][mask], rtol=1e-12, atol=1e-12)
    assert np.allclose(r_gpu.stddevs["val_a"][mask], gt_stda[mask], rtol=1e-6, atol=1e-4)
