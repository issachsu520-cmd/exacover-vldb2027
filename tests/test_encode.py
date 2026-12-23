import numpy as np
import pytest
from exacover.encode import (
    xy_to_hilbert_one,
    hilbert_to_xy_one,
    xy_to_morton_one,
    cell_key_range,
    cell_key_range_and_ori,
    child_hilbert_step,
    coords_to_keys,
)


@pytest.mark.parametrize("level", [2, 4, 6])
def test_hilbert_bijection_and_quadtree_intervals(level: int):
    n = 1 << level
    seen = set()
    for ix in range(n):
        for iy in range(n):
            h = int(xy_to_hilbert_one(ix, iy, level))
            assert 0 <= h < n * n
            assert h not in seen
            seen.add(h)
            rx, ry = hilbert_to_xy_one(h, level)
            assert (rx, ry) == (ix, iy)

    # Check quadtree cell containment across all depths
    for depth in range(level + 1):
        side = 1 << depth
        shift = level - depth
        for cx in range(side):
            for cy in range(side):
                lo, hi = cell_key_range(depth, cx, cy, level, mode=0)
                lo_m, hi_m = cell_key_range(depth, cx, cy, level, mode=1)
                assert hi - lo == (1 << (2 * shift))
                assert hi_m - lo_m == (1 << (2 * shift))
                for dx in range(1 << shift):
                    for dy in range(1 << shift):
                        ix = (cx << shift) + dx
                        iy = (cy << shift) + dy
                        h = int(xy_to_hilbert_one(ix, iy, level))
                        m = int(xy_to_morton_one(ix, iy))
                        assert lo <= h < hi
                        assert lo_m <= m < hi_m


def test_coords_to_keys_ordering():
    xs = np.array([0.0, 0.999, 0.1, 0.9], dtype=np.float64)
    ys = np.array([0.0, 0.999, 0.1, 0.9], dtype=np.float64)
    kh = coords_to_keys(xs, ys, 0.0, 0.0, 1.0, 1.0, level=20, mode=0)
    km = coords_to_keys(xs, ys, 0.0, 0.0, 1.0, 1.0, level=20, mode=1)
    assert kh.dtype == np.uint64
    assert km.dtype == np.uint64
    assert kh[0] == 0
    assert km[0] == 0
    assert kh[2] < kh[1]


@pytest.mark.parametrize("mode", [0, 1])
def test_cell_key_range_and_ori_exhaustive_and_random(mode: int):
    level = 20
    # Exhaustive check for d = 0..5
    for d in range(6):
        side = 1 << d
        q_span = 1 << (2 * (level - d - 1))
        for cx in range(side):
            for cy in range(side):
                lo, hi, ori = cell_key_range_and_ori(d, cx, cy, level, mode)
                ref_lo, ref_hi = cell_key_range(d, cx, cy, level, mode)
                assert lo == ref_lo
                assert hi == ref_hi
                for dx in (0, 1):
                    for dy in (0, 1):
                        q, c_ori = child_hilbert_step(ori, dx, dy, mode)
                        c_lo = lo + q * q_span
                        c_hi = c_lo + q_span
                        exp_lo, exp_hi, exp_ori = cell_key_range_and_ori(
                            d + 1, (cx << 1) + dx, (cy << 1) + dy, level, mode
                        )
                        ref_clo, ref_chi = cell_key_range(d + 1, (cx << 1) + dx, (cy << 1) + dy, level, mode)
                        assert c_lo == exp_lo == ref_clo
                        assert c_hi == exp_hi == ref_chi
                        assert c_ori == exp_ori

    # 10,000 random samples across d = 6..20
    rng = np.random.default_rng(12345 + mode)
    depths = rng.integers(6, 21, size=10_000)
    for d_np in depths:
        d = int(d_np)
        side = 1 << d
        cx = int(rng.integers(0, side))
        cy = int(rng.integers(0, side))
        lo, hi, ori = cell_key_range_and_ori(d, cx, cy, level, mode)
        ref_lo, ref_hi = cell_key_range(d, cx, cy, level, mode)
        assert lo == ref_lo
        assert hi == ref_hi
        if d < level:
            q_span = 1 << (2 * (level - d - 1))
            dx = int(rng.integers(0, 2))
            dy = int(rng.integers(0, 2))
            q, c_ori = child_hilbert_step(ori, dx, dy, mode)
            c_lo = lo + q * q_span
            c_hi = c_lo + q_span
            exp_lo, exp_hi, exp_ori = cell_key_range_and_ori(
                d + 1, (cx << 1) + dx, (cy << 1) + dy, level, mode
            )
            assert c_lo == exp_lo
            assert c_hi == exp_hi
            assert c_ori == exp_ori
