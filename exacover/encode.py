"""Vectorized 2D spatial encoding (Hilbert & Morton/Z-order) and quadtree-interval mapping."""

import numpy as np
from numba import njit, prange, uint64, int64

DEFAULT_LEVEL = 20  # 2^20 x 2^20 grid -> 40-bit key in uint64


@njit(inline="always", nogil=True)
def _rot(n: int64, x: int64, y: int64, rx: int64, ry: int64) -> tuple[int64, int64]:
    if ry == 0:
        if rx == 1:
            x = n - 1 - x
            y = n - 1 - y
        x, y = y, x
    return x, y


@njit(inline="always", nogil=True)
def xy_to_hilbert_one(ix: int64, iy: int64, level: int64 = DEFAULT_LEVEL) -> uint64:
    """Convert integer grid coords (ix, iy) in [0, 2^level) to Hilbert index."""
    d = uint64(0)
    s = int64(1) << (level - 1)
    x = ix
    y = iy
    while s > 0:
        rx = 1 if (x & s) > 0 else 0
        ry = 1 if (y & s) > 0 else 0
        d += uint64(s) * uint64(s) * uint64((3 * rx) ^ ry)
        x, y = _rot(s, x, y, rx, ry)
        s >>= 1
    return d


@njit(inline="always")
def hilbert_to_xy_one(d: uint64, level: int64 = DEFAULT_LEVEL) -> tuple[int64, int64]:
    """Inverse mapping from Hilbert index d to integer grid coords (ix, iy)."""
    n = int64(1) << level
    t = d
    x = int64(0)
    y = int64(0)
    s = int64(1)
    while s < n:
        rx = int64(1) & int64(t // 2)
        ry = int64(1) & (int64(t) ^ rx)
        x, y = _rot(s, x, y, rx, ry)
        x += s * rx
        y += s * ry
        t //= 4
        s *= 2
    return x, y


@njit(inline="always", nogil=True)
def _part1by1(n: uint64) -> uint64:
    n &= uint64(0xFFFFFFFF)
    n = (n | (n << uint64(16))) & uint64(0x0000FFFF0000FFFF)
    n = (n | (n << uint64(8))) & uint64(0x00FF00FF00FF00FF)
    n = (n | (n << uint64(4))) & uint64(0x0F0F0F0F0F0F0F0F)
    n = (n | (n << uint64(2))) & uint64(0x3333333333333333)
    n = (n | (n << uint64(1))) & uint64(0x5555555555555555)
    return n


@njit(inline="always", nogil=True)
def xy_to_morton_one(ix: int64, iy: int64) -> uint64:
    """Bit-interleaved Morton / Z-order code for (ix, iy)."""
    return _part1by1(uint64(ix)) | (_part1by1(uint64(iy)) << uint64(1))


@njit(inline="always", nogil=True)
def cell_key_range(depth: int64, cx: int64, cy: int64, level: int64 = DEFAULT_LEVEL, mode: int64 = 0) -> tuple[uint64, uint64]:
    """Return half-open key interval [lo, hi) for quadtree cell (depth, cx, cy). mode: 0=Hilbert, 1=Morton."""
    shift = level - depth
    ix = cx << shift
    iy = cy << shift
    if mode == 0:
        h = xy_to_hilbert_one(ix, iy, level)
    else:
        h = xy_to_morton_one(ix, iy)
    span_bits = uint64(2 * shift)
    lo = (h >> span_bits) << span_bits
    hi = lo + (uint64(1) << span_bits)
    return lo, hi


@njit(inline="always", nogil=True)
def cell_key_range_and_ori(
    depth: int64,
    cx: int64,
    cy: int64,
    level: int64 = DEFAULT_LEVEL,
    mode: int64 = 0,
) -> tuple[uint64, uint64, int64]:
    """Return (lo, hi, ori) for quadtree cell (depth, cx, cy); ori encodes Hilbert top-down Klein-4 state."""
    if mode != 0:
        lo, hi = cell_key_range(depth, cx, cy, level, mode)
        return lo, hi, int64(0)
    ori = int64(0)
    d_val = uint64(0)
    for k in range(depth):
        bit = depth - 1 - k
        dx = (cx >> bit) & int64(1)
        dy = (cy >> bit) & int64(1)
        if ori == 0:
            tx, ty = dx, dy
        elif ori == 1:
            tx, ty = dy, dx
        elif ori == 2:
            tx, ty = 1 - dy, 1 - dx
        else:
            tx, ty = 1 - dx, 1 - dy
        q = (3 * tx) ^ ty
        d_val = (d_val << uint64(2)) | uint64(q)
        if ty == 0:
            if tx == 0:
                ori ^= int64(1)
            else:
                ori ^= int64(2)
    span_bits = uint64(2 * (level - depth))
    lo = d_val << span_bits
    hi = lo + (uint64(1) << span_bits)
    return lo, hi, ori


@njit(inline="always", nogil=True)
def child_hilbert_step(ori: int64, dx: int64, dy: int64, mode: int64) -> tuple[int64, int64]:
    """Map child offset (dx, dy) in {0,1}^2 from parent orientation to (quadrant_index, child_ori) in O(1)."""
    if mode != 0:
        return dx | (dy << 1), int64(0)
    if ori == 0:
        tx, ty = dx, dy
    elif ori == 1:
        tx, ty = dy, dx
    elif ori == 2:
        tx, ty = 1 - dy, 1 - dx
    else:
        tx, ty = 1 - dx, 1 - dy
    q = (3 * tx) ^ ty
    if ty == 1:
        c_ori = ori
    elif tx == 0:
        c_ori = ori ^ int64(1)
    else:
        c_ori = ori ^ int64(2)
    return q, c_ori


@njit(parallel=True)
def coords_to_keys(
    xs: np.ndarray,
    ys: np.ndarray,
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    level: int64 = DEFAULT_LEVEL,
    mode: int64 = 0,
) -> np.ndarray:
    """Encode float64 (xs, ys) inside domain bbox to uint64 Hilbert (mode=0) or Morton (mode=1) keys."""
    n = xs.shape[0]
    keys = np.empty(n, dtype=np.uint64)
    grid_n = int64(1) << level
    inv_dx = float(grid_n) / (maxx - minx)
    inv_dy = float(grid_n) / (maxy - miny)
    max_idx = grid_n - 1
    for i in prange(n):
        ix = int64((xs[i] - minx) * inv_dx)
        iy = int64((ys[i] - miny) * inv_dy)
        if ix < 0:
            ix = 0
        elif ix > max_idx:
            ix = max_idx
        if iy < 0:
            iy = 0
        elif iy > max_idx:
            iy = max_idx
        if mode == 0:
            keys[i] = xy_to_hilbert_one(ix, iy, level)
        else:
            keys[i] = xy_to_morton_one(ix, iy)
    return keys
