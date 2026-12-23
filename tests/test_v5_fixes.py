"""Regression tests for all v5 fixes: Shared-CSR timing bug, no hidden poly cache, OOC DP + hybrid share, compiled max_cells."""

import inspect
from pathlib import Path

import numpy as np
import pytest
import shapely

from data.synth import generate_polygons
from exacover.costmodel import CostParams
from exacover.cover_batch import (
    build_partition_prefix_dir,
    build_partition_typed_lists,
    cover_batch,
    prepare_polygons,
)
from exacover.encode import cell_key_range
from exacover.engine import ExaCoverEngine, _batch_bounds, _batch_bounds_dir, _run_batch_bounds_dir
from exacover.layout import build_index_from_arrays


def test_shared_csr_no_np_unique_timing_bug(tmp_path: Path):
    """Fatal #1 regression: no np.unique in aggregate(), csr0 and csr1 match exact counts identically."""
    src = inspect.getsource(ExaCoverEngine.aggregate)
    assert "np.unique" not in src

    rng = np.random.default_rng(11)
    n = 100_000
    xs = rng.uniform(100.0, 110.0, n)
    ys = rng.uniform(25.0, 35.0, n)
    vals = rng.integers(1, 100, size=n, dtype=np.int64)
    idx = build_index_from_arrays(tmp_path / "idx_csr", xs, ys, {"v": (vals, 1)}, level=16)
    cx = rng.uniform(102.0, 108.0, 40)
    cy = rng.uniform(27.0, 33.0, 40)
    polys = list(generate_polygons(cx, cy, area_km2=1500.0, n_vertices=32, seed=11))
    ps = prepare_polygons(polys)

    cp = CostParams(c_int=0.01, c_split=0.2, c_pip=1e-4, c_pt_gpu=0.001, c_cell=0.4, cover_threads=4)
    eng = ExaCoverEngine(idx, cost_params=cp, gpu_budget_bytes=(1 << 30), enable_gpu=True)
    r1 = eng.aggregate(ps, attrs=["v"], backend="gpu", use_shared_csr=True)
    r0 = eng.aggregate(ps, attrs=["v"], backend="gpu", use_shared_csr=False)

    assert np.array_equal(r1.counts, r0.counts)
    assert np.allclose(r1.sums["v"], r0.sums["v"])
    # Both timers together reflect real work cleanly
    sum_phases = r0.timings_ms["cover_ms"] + r0.timings_ms["interior_ms"] + r0.timings_ms["boundary_ms"]
    assert sum_phases <= r0.timings_ms["total_ms"] * 1.05


def test_no_hidden_polygon_id_cache(tmp_path: Path):
    """Fatal #2 regression: ExaCoverEngine must not cache prepared polygons by id(polygons)."""
    rng = np.random.default_rng(22)
    n = 30_000
    xs = rng.uniform(100.0, 105.0, n)
    ys = rng.uniform(25.0, 30.0, n)
    vals = np.ones(n, dtype=np.int64)
    idx = build_index_from_arrays(tmp_path / "idx_nc", xs, ys, {"v": (vals, 1)}, level=14)
    polys = list(generate_polygons(rng.uniform(101.0, 104.0, 16), rng.uniform(26.0, 29.0, 16), area_km2=400.0, n_vertices=24, seed=22))
    ps = prepare_polygons(polys)

    eng = ExaCoverEngine(idx, gpu_budget_bytes=(1 << 30), enable_gpu=True)
    assert not hasattr(eng, "_poly_cache")
    r_list = eng.aggregate(polys, attrs=["v"], backend="gpu")
    r_ps = eng.aggregate(ps, attrs=["v"], backend="gpu")
    assert np.array_equal(r_list.counts, r_ps.counts)


def test_ooc_dp_reduces_boundary_points_and_adapts_hybrid_share(tmp_path: Path):
    """Major #3 regression: out-of-core budget activates PCIe H2D cost, cutting boundary points and adapting hybrid_gpu_share."""
    rng = np.random.default_rng(33)
    n = 400_000
    xs = rng.uniform(100.0, 110.0, n)
    ys = rng.uniform(25.0, 35.0, n)
    vals = np.ones(n, dtype=np.int64)
    idx = build_index_from_arrays(tmp_path / "idx_ooc", xs, ys, {"v": (vals, 1)}, level=16)

    cx = rng.uniform(101.0, 109.0, 48)
    cy = rng.uniform(26.0, 34.0, 48)
    polys = list(generate_polygons(cx, cy, area_km2=4000.0, n_vertices=48, seed=33))
    ps = prepare_polygons(polys)

    # Index row footprint = 400_000 * 40 B = 16 MB; set OOC budget to 2 MB and resident budget to 256 MB
    cp = CostParams(
        c_int=0.01,
        c_split=0.20,
        c_split_base=0.15,
        c_split_part=0.05,
        c_pip=1.5e-5,
        c_cell=0.15,
        c_cell_part=0.02,
        c_pt=0.001,
        c_pt_gpu=0.001,
        c_pt_cpu=0.025,
        c_pip_cpu=0.0018,
        c_cell_cpu=0.20,
        ooc_bytes_per_s=2.0 * (1024 ** 3),  # 2 GiB/s -> c_h2d_pt ~ 0.0149 us/pt >> c_pt_gpu=0.001
        cpu_pts_per_s=25_000_000.0,
        gpu_pts_per_s=1_000_000_000.0,
        cover_threads=4,
    )

    eng_res = ExaCoverEngine(idx, cost_params=cp, gpu_budget_bytes=(256 << 20), enable_gpu=True)
    res_gpu = eng_res.aggregate(ps, attrs=["v"], backend="gpu")

    eng_ooc = ExaCoverEngine(idx, cost_params=cp, gpu_budget_bytes=(2 << 20), enable_gpu=True)
    res_str = eng_ooc.aggregate(ps, attrs=["v"], backend="gpu")
    res_hyb = eng_ooc.aggregate(ps, attrs=["v"], backend="hybrid")

    assert res_gpu.stats["backend_used"] == "gpu_resident"
    assert res_str.stats["backend_used"] == "gpu_streaming"
    assert res_hyb.stats["backend_used"] == "hybrid"

    assert np.array_equal(res_gpu.counts, res_str.counts)
    assert np.array_equal(res_gpu.counts, res_hyb.counts)

    # OOC DP MUST produce strictly fewer boundary points than HBM-resident DP
    assert res_str.stats["n_unique_bnd_points"] < res_gpu.stats["n_unique_bnd_points"]
    assert res_str.stats["nodes_visited"] > res_gpu.stats["nodes_visited"]

    # Hybrid share must adapt to OOC bandwidth (not ~0.975 HBM rate!)
    hbm_ratio = cp.gpu_pts_per_s / (cp.gpu_pts_per_s + cp.cpu_pts_per_s)
    share = res_hyb.stats["hybrid_gpu_share"]
    assert share is not None
    assert 0.15 <= share < hbm_ratio - 0.05


def test_compiled_max_cells_exactness(tmp_path: Path):
    """Major #4 regression: compiled cover_max_cells_batch matches Shapely exact counts."""
    rng = np.random.default_rng(44)
    n = 60_000
    xs = rng.uniform(100.0, 108.0, n)
    ys = rng.uniform(24.0, 32.0, n)
    vals = rng.integers(1, 50, size=n, dtype=np.int64)
    idx = build_index_from_arrays(tmp_path / "idx_mc", xs, ys, {"v": (vals, 1)}, level=16)

    polys = list(generate_polygons(rng.uniform(101.0, 107.0, 20), rng.uniform(25.0, 31.0, 20), area_km2=600.0, n_vertices=32, seed=44))
    ps = prepare_polygons(polys)
    tree = shapely.STRtree(shapely.points(xs, ys))
    p_idx, _ = tree.query(np.asarray(polys, dtype=object), predicate="intersects")
    gt_cnt = np.bincount(p_idx, minlength=len(polys)).astype(np.int64)

    eng = ExaCoverEngine(idx, gpu_budget_bytes=(256 << 20), enable_gpu=True)
    for mc in (16, 64):
        res_g = eng.aggregate(ps, attrs=["v"], backend="gpu", covering_mode="max_cells", max_cells=mc)
        res_c = eng.aggregate(ps, attrs=["v"], backend="cpu", covering_mode="max_cells", max_cells=mc)
        assert np.array_equal(res_g.counts, gt_cnt)
        assert np.array_equal(res_c.counts, gt_cnt)


@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("level", [20, 6])
def test_l8_prefix_dir_and_hilbert_ordering_exactness(tmp_path: Path, mode: int, level: int):
    """L8PrefixDir + SFC polygon ordering (>=256 polys) must match _batch_bounds and Shapely bit-for-bit."""
    rng = np.random.default_rng(100 + level * 10 + mode)
    n = 80_000
    xs = rng.uniform(100.0, 108.0, n)
    ys = rng.uniform(24.0, 32.0, n)
    vals = rng.integers(1, 50, size=n, dtype=np.int64)
    part_ids = rng.integers(0, 4, size=n, dtype=np.int64)
    idx = build_index_from_arrays(
        tmp_path / f"idx_dir_m{mode}_l{level}",
        xs, ys, {"v": (vals, 1)},
        part_ids=part_ids,
        level=level,
        mode=mode,
        fence_stride=128,
    )

    n_polys = 320  # >= 256 triggers SFC polygon ordering in cover_batch / cover_max_cells_batch
    cx = rng.uniform(100.5, 107.5, n_polys)
    cy = rng.uniform(24.5, 31.5, n_polys)
    polys = list(generate_polygons(cx, cy, area_km2=180.0, n_vertices=20, seed=55))
    ps = prepare_polygons(polys)

    tree = shapely.STRtree(shapely.points(xs, ys))
    p_idx, _ = tree.query(np.asarray(polys, dtype=object), predicate="intersects")
    gt_cnt = np.bincount(p_idx, minlength=n_polys).astype(np.int64)

    active_parts = [idx.partitions[p] for p in sorted(idx.partitions.keys())]
    kl, fl = build_partition_typed_lists(active_parts)
    pref_dir, eff_dir = build_partition_prefix_dir(kl, fl, 128, level=level, dir_level=8)
    assert eff_dir == min(8, level)
    shift_dir = 2 * (level - eff_dir)
    low_mask = np.uint64((1 << shift_dir) - 1) if shift_dir > 0 else np.uint64(0)

    # Check _batch_bounds_dir == _batch_bounds across depths <= dir_level and > dir_level
    los, his = [], []
    for d in (0, min(4, level), eff_dir, min(level, eff_dir + 2)):
        sc = 1 << d
        for _ in range(32):
            lo, hi = cell_key_range(d, int(rng.integers(0, sc)), int(rng.integers(0, sc)), level, mode)
            los.append(lo)
            his.append(hi)
    los_a = np.array(los, dtype=np.uint64)
    his_a = np.array(his, dtype=np.uint64)
    for pi_idx, part in enumerate(active_parts):
        a0 = np.empty(len(los_a), dtype=np.int64)
        a1 = np.empty(len(los_a), dtype=np.int64)
        b0 = np.empty(len(los_a), dtype=np.int64)
        b1 = np.empty(len(los_a), dtype=np.int64)
        _batch_bounds(part.keys, part.fence_keys, part.fence_stride, los_a, his_a, a0, a1)
        _batch_bounds_dir(part.keys, pref_dir[pi_idx], shift_dir, low_mask, los_a, his_a, b0, b1)
        assert np.array_equal(a0, b0)
        assert np.array_equal(a1, b1)

    cp = CostParams(c_int=0.01, c_split=0.08, c_pip=1e-4, c_pt_gpu=0.002, c_pt_cpu=0.01, c_cell=0.15, cover_threads=4)
    eng = ExaCoverEngine(idx, cost_params=cp, gpu_budget_bytes=(256 << 20), enable_gpu=True)
    for cov_m in ("dp", "fixed", "max_cells"):
        r_g = eng.aggregate(ps, attrs=["v"], backend="gpu", covering_mode=cov_m, max_depth=min(12, level), fixed_depth=min(8, level), max_cells=32)
        r_c = eng.aggregate(ps, attrs=["v"], backend="cpu", covering_mode=cov_m, max_depth=min(12, level), fixed_depth=min(8, level), max_cells=32)
        assert np.array_equal(r_g.counts, gt_cnt), f"GPU count mismatch m={mode}, l={level}, cov={cov_m}"
        assert np.array_equal(r_c.counts, gt_cnt), f"CPU count mismatch m={mode}, l={level}, cov={cov_m}"

    # Opt-in Hilbert polygon ordering in cover_batch / cover_max_cells_batch must preserve exactness
    fc_sfc = cover_batch(
        ps, kl, fl, stride=128, bbox=idx.bbox, level=level, mode=mode,
        max_depth=min(12, level), cp=cp, n_threads=4, pref_dir=pref_dir, dir_level=eff_dir, order_polys_sfc=True,
    )
    fc_nat = cover_batch(
        ps, kl, fl, stride=128, bbox=idx.bbox, level=level, mode=mode,
        max_depth=min(12, level), cp=cp, n_threads=4, pref_dir=pref_dir, dir_level=eff_dir, order_polys_sfc=False,
    )
    assert np.sum(fc_sfc.int_hi - fc_sfc.int_lo) == np.sum(fc_nat.int_hi - fc_nat.int_lo)


def test_run_batch_bounds_dir_parallel_threshold_and_c_int_cpu(tmp_path: Path):
    """v5.2 regression: _run_batch_bounds_dir matches _batch_bounds below & above 2048 threshold, and CostParams stores c_int_cpu."""
    rng = np.random.default_rng(77)
    n = 40_000
    xs = rng.uniform(100.0, 108.0, n)
    ys = rng.uniform(24.0, 32.0, n)
    vals = np.ones(n, dtype=np.int64)
    idx = build_index_from_arrays(tmp_path / "idx_thr", xs, ys, {"v": (vals, 1)}, level=16, mode=0, fence_stride=128)
    part = idx.partitions[0]
    kl, fl = build_partition_typed_lists([part])
    pref_dir, eff_dir = build_partition_prefix_dir(kl, fl, 128, level=16, dir_level=8)
    shift_dir = 2 * (16 - eff_dir)
    low_mask = np.uint64((1 << shift_dir) - 1)

    for m in (500, 4_096):
        c_lo = rng.integers(0, (1 << 32) - (1 << 16), size=m, dtype=np.uint64)
        c_hi = c_lo + np.uint64(1 << 16)
        ref0 = np.empty(m, dtype=np.int64)
        ref1 = np.empty(m, dtype=np.int64)
        out0 = np.empty(m, dtype=np.int64)
        out1 = np.empty(m, dtype=np.int64)
        _batch_bounds(part.keys, part.fence_keys, part.fence_stride, c_lo, c_hi, ref0, ref1)
        _run_batch_bounds_dir(part.keys, pref_dir[0], shift_dir, low_mask, c_lo, c_hi, out0, out1)
        assert np.array_equal(out0, ref0)
        assert np.array_equal(out1, ref1)

    cp = CostParams(c_int=0.004, c_int_cpu=0.055)
    cp_path = tmp_path / "cp_v52.json"
    cp.save(cp_path)
    cp2 = CostParams.load(cp_path)
    assert abs(cp2.c_int - 0.004) < 1e-12
    assert abs(cp2.c_int_cpu - 0.055) < 1e-12
