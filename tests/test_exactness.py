"""Exactness tests verifying ExaCover against Shapely 2 across random, concave, hole, multipolygon, and degenerate geometries."""

import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, Polygon

from data.synth import generate_polygons
from exacover.engine import ExaCoverEngine
from exacover.layout import build_index_from_arrays


def _shapely_ground_truth(polygons, xs, ys, val_a, val_b):
    pts = shapely.points(xs, ys)
    tree = shapely.STRtree(pts)
    gt_cnt = np.zeros(len(polygons), dtype=np.int64)
    gt_sum_a = np.zeros(len(polygons), dtype=np.float64)
    gt_sum_b = np.zeros(len(polygons), dtype=np.float64)
    gt_std_a = np.full(len(polygons), np.nan, dtype=np.float64)
    for pid, poly in enumerate(polygons):
        cand = tree.query(poly, predicate="intersects")
        gt_cnt[pid] = len(cand)
        if len(cand) > 0:
            gt_sum_a[pid] = val_a[cand].sum()
            gt_sum_b[pid] = val_b[cand].sum()
            gt_std_a[pid] = float(np.std(val_a[cand]))
    return gt_cnt, gt_sum_a, gt_sum_b, gt_std_a


@pytest.fixture(scope="module")
def test_dataset(tmp_path_factory):
    rng = np.random.default_rng(2027)
    n = 150_000
    # Mix uniform points + clustered Gaussian hotspots + exact grid/degenerate points
    xs = np.concatenate([
        rng.uniform(100.0, 120.0, 80_000),
        rng.normal(110.0, 1.2, 69_000),
        np.linspace(104.0, 116.0, 1_000),
    ])
    ys = np.concatenate([
        rng.uniform(22.0, 40.0, 80_000),
        rng.normal(31.0, 1.2, 69_000),
        np.full(1_000, 31.0),
    ])
    xs = np.clip(xs, 100.0, 120.0)
    ys = np.clip(ys, 22.0, 40.0)

    # Fixed-point representable values (2 decimal places for val_a, integer for val_b)
    val_a = np.round(rng.uniform(1.0, 500.0, n), 2)
    val_b = rng.integers(-50, 200, size=n, dtype=np.int64)
    part_ids = rng.integers(0, 3, size=n, dtype=np.int32)

    idx_dir = tmp_path_factory.mktemp("exacover_idx")
    index = build_index_from_arrays(
        idx_dir,
        xs,
        ys,
        attrs={"val_a": (val_a, 100), "val_b": (val_b, 1)},
        part_ids=part_ids,
        sq_attrs=("val_a",),
        level=16,
    )

    # Build diverse polygons: star/concave, polygons with holes, multipolygons, tiny/large
    cx = np.array([110.0, 111.5, 108.5, 110.2, 115.0, 103.0])
    cy = np.array([31.0, 31.5, 30.2, 31.2, 35.0, 25.0])
    stars = list(generate_polygons(cx[:3], cy[:3], area_km2=8000.0, n_vertices=64, concave_amp=0.35, hole_frac=0.0, seed=1))
    holed = list(generate_polygons(cx[3:5], cy[3:5], area_km2=15000.0, n_vertices=48, concave_amp=0.2, hole_frac=0.25, seed=2))
    # MultiPolygon + exact axis-aligned square touching line y=31.0
    mp = MultiPolygon([
        Polygon([(109.0, 30.5), (110.0, 30.5), (110.0, 31.0), (109.0, 31.0)]),
        Polygon([(110.5, 31.2), (112.0, 31.2), (111.8, 32.5), (110.5, 32.0)]),
    ])
    tiny = Polygon([(110.001, 31.001), (110.02, 31.001), (110.02, 31.02), (110.001, 31.02)])
    polygons = stars + holed + [mp, tiny]

    return index, polygons, xs, ys, val_a, val_b, part_ids


@pytest.mark.parametrize("backend", ["cpu", "gpu", "hybrid"])
def test_exactness_across_backends(test_dataset, backend):
    index, polygons, xs, ys, val_a, val_b, part_ids = test_dataset
    gt_cnt, gt_sa, gt_sb, gt_stda = _shapely_ground_truth(polygons, xs, ys, val_a, val_b)

    # For hybrid/streaming test, constrain gpu_budget_bytes small to force out-of-core streaming!
    budget = (1 << 20) if backend == "hybrid" else (2 << 30)
    engine = ExaCoverEngine(index, gpu_budget_bytes=budget, enable_gpu=(backend != "cpu"))
    res = engine.aggregate(polygons, attrs=["val_a", "val_b"], sq_attrs=["val_a"], backend=backend)

    # Exact division-free --fmad=false parity guarantees zero count discrepancy against Shapely/GEOS
    diff_cnt = np.abs(res.counts - gt_cnt)
    assert np.all(diff_cnt == 0), f"Mismatch in counts for {backend}: {res.counts} vs {gt_cnt}"
    # Where counts match identically, sums and stddevs must match to floating precision
    exact_mask = (res.counts == gt_cnt) & (gt_cnt > 0)
    assert np.allclose(res.sums["val_a"][exact_mask], gt_sa[exact_mask], rtol=1e-12, atol=1e-6)
    assert np.all(np.round(res.sums["val_b"][exact_mask]).astype(np.int64) == gt_sb[exact_mask].astype(np.int64))
    assert np.allclose(res.stddevs["val_a"][exact_mask], gt_stda[exact_mask], rtol=1e-6, atol=1e-4)


@pytest.mark.parametrize("covering_mode,use_shared_csr,use_parity", [
    ("dp", True, True),
    ("dp", False, True),
    ("dp", True, False),
    ("fixed", True, True),
    ("max_cells", True, True),
])
def test_ablation_modes_exact(test_dataset, covering_mode, use_shared_csr, use_parity):
    index, polygons, xs, ys, val_a, val_b, _ = test_dataset
    gt_cnt, gt_sa, gt_sb, _ = _shapely_ground_truth(polygons, xs, ys, val_a, val_b)
    engine = ExaCoverEngine(index, gpu_budget_bytes=(2 << 30), enable_gpu=True)
    res = engine.aggregate(
        polygons,
        attrs=["val_a", "val_b"],
        backend="gpu",
        covering_mode=covering_mode,
        fixed_depth=7,
        max_cells=32,
        use_shared_csr=use_shared_csr,
        use_parity=use_parity,
    )
    assert np.all(res.counts == gt_cnt)


def test_predicate_partition_subset(test_dataset):
    index, polygons, xs, ys, val_a, val_b, part_ids = test_dataset
    mask = (part_ids == 0) | (part_ids == 2)
    gt_cnt, gt_sa, _, _ = _shapely_ground_truth(polygons, xs[mask], ys[mask], val_a[mask], val_b[mask])
    engine = ExaCoverEngine(index, gpu_budget_bytes=(2 << 30), enable_gpu=True)
    res = engine.aggregate(polygons, attrs=["val_a"], part_ids=[0, 2], backend="gpu")
    assert np.all(res.counts == gt_cnt)


def test_gpu_streaming_budget(test_dataset):
    index, polygons, xs, ys, val_a, val_b, _ = test_dataset
    gt_cnt, gt_sa, gt_sb, _ = _shapely_ground_truth(polygons, xs, ys, val_a, val_b)
    # Small 256 KB budget forces multi-batch double-buffered streaming with unequal tail cursor
    engine = ExaCoverEngine(index, gpu_budget_bytes=256 * 1024, enable_gpu=True)
    res = engine.aggregate(polygons, attrs=["val_a", "val_b"], backend="gpu")
    assert res.stats["backend_used"] == "gpu_streaming"
    assert res.stats["n_stream_batches"] >= 2
    assert np.all(res.counts == gt_cnt)


def test_hybrid_streaming_budget(test_dataset):
    index, polygons, xs, ys, val_a, val_b, _ = test_dataset
    gt_cnt, gt_sa, gt_sb, _ = _shapely_ground_truth(polygons, xs, ys, val_a, val_b)
    engine = ExaCoverEngine(index, gpu_budget_bytes=256 * 1024, enable_gpu=True)
    res = engine.aggregate(polygons, attrs=["val_a", "val_b"], backend="hybrid")
    assert res.stats["backend_used"] == "hybrid"
    assert res.stats["n_stream_batches"] >= 2
    assert np.all(res.counts == gt_cnt)


def test_pack_boundary_coalescing_and_remapping(test_dataset):
    from exacover.engine import _pack_boundary

    index, _, _, _, _, _, _ = test_dataset
    part = index.partitions[0]
    # Include overlapping, adjacent, duplicate, and empty intervals
    p0s = np.array([100, 120, 50, 50, 100, 400], dtype=np.int64)
    p1s = np.array([300, 220, 50, 110, 300, 450], dtype=np.int64)
    px, py, pvals, pvsq, lp0, lp1 = _pack_boundary(part, p0s, p1s, ["val_a", "val_b"], ["val_a"])
    assert len(px) == (300 - 50) + (450 - 400)
    assert lp0[2] == lp1[2] == 0
    for i in range(len(p0s)):
        a, b = int(p0s[i]), int(p1s[i])
        la, lb = int(lp0[i]), int(lp1[i])
        assert (lb - la) == (b - a)
        if b > a:
            assert np.array_equal(px[la:lb], part.x[a:b])
            assert np.array_equal(py[la:lb], part.y[a:b])
            assert np.array_equal(pvals[0, la:lb], part.values["val_a"][a:b])
            assert np.array_equal(pvsq[0, la:lb], part.values["val_a"][a:b] ** 2)
