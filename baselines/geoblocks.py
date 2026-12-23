"""Baseline: GeoBlocks (EDBT 2021) CSR-indexed Numba-parallel reimplementation — APPROXIMATE fixed-level cell aggregates."""

import math
import time
import numpy as np
from numba import njit, prange, uint64

from exacover.cover_batch import PreparedPolySet, poly_intersects_box_njit, prepare_polygons
from exacover.encode import coords_to_keys, hilbert_to_xy_one


@njit(inline="always", nogil=True)
def _compact1by1(n: uint64) -> int:
    n &= uint64(0x5555555555555555)
    n = (n ^ (n >> uint64(1))) & uint64(0x3333333333333333)
    n = (n ^ (n >> uint64(2))) & uint64(0x0F0F0F0F0F0F0F0F)
    n = (n ^ (n >> uint64(4))) & uint64(0x00FF00FF00FF00FF)
    n = (n ^ (n >> uint64(8))) & uint64(0x0000FFFF0000FFFF)
    n = (n ^ (n >> uint64(16))) & uint64(0x00000000FFFFFFFF)
    return int(n)


@njit(parallel=True)
def _decode_keys_xy_njit(cell_keys: np.ndarray, block_level: int, mode: int) -> tuple[np.ndarray, np.ndarray]:
    n = cell_keys.shape[0]
    gxs = np.empty(n, dtype=np.int32)
    gys = np.empty(n, dtype=np.int32)
    for i in prange(n):
        k = cell_keys[i]
        if mode == 0:
            x, y = hilbert_to_xy_one(k, block_level)
        else:
            x = _compact1by1(k)
            y = _compact1by1(k >> uint64(1))
        gxs[i] = x
        gys[i] = y
    return gxs, gys


@njit(inline="always", nogil=True)
def _lower_bound_i32(arr: np.ndarray, lo: int, hi: int, val: int) -> int:
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(parallel=True)
def _geoblocks_query_njit(
    bounds: np.ndarray,
    edges_all: np.ndarray,
    poly_edge_off: np.ndarray,
    minx: float,
    miny: float,
    cw: float,
    ch: float,
    side: int,
    block_gx: np.ndarray,
    row_off: np.ndarray,
    block_counts: np.ndarray,
    block_sums_mat: np.ndarray,  # (n_attrs, n_blocks)
    out_counts: np.ndarray,
    out_sums_mat: np.ndarray,    # (n_attrs, n_polys)
    out_matched: np.ndarray,
) -> None:
    n_polys = bounds.shape[0]
    n_attrs = block_sums_mat.shape[0]
    for pid in prange(n_polys):
        es = int(poly_edge_off[pid])
        ee = int(poly_edge_off[pid + 1])
        if ee <= es:
            continue
        bx0 = bounds[pid, 0]
        by0 = bounds[pid, 1]
        bx1 = bounds[pid, 2]
        by1 = bounds[pid, 3]
        if not (bx0 <= bx1 and by0 <= by1):
            continue
        cx0 = int(math.floor((bx0 - minx) / cw))
        cx1 = int(math.floor((bx1 - minx) / cw))
        cy0 = int(math.floor((by0 - miny) / ch))
        cy1 = int(math.floor((by1 - miny) / ch))
        if cx0 < 0:
            cx0 = 0
        elif cx0 >= side:
            cx0 = side - 1
        if cx1 < 0:
            cx1 = 0
        elif cx1 >= side:
            cx1 = side - 1
        if cy0 < 0:
            cy0 = 0
        elif cy0 >= side:
            cy0 = side - 1
        if cy1 < 0:
            cy1 = 0
        elif cy1 >= side:
            cy1 = side - 1

        c_tot = 0
        matched = 0
        for gy in range(cy0, cy1 + 1):
            rs = int(row_off[gy])
            re = int(row_off[gy + 1])
            if rs >= re:
                continue
            j = _lower_bound_i32(block_gx, rs, re, cx0)
            y0 = miny + gy * ch
            y1 = y0 + ch
            while j < re:
                gx = int(block_gx[j])
                if gx > cx1:
                    break
                x0 = minx + gx * cw
                if poly_intersects_box_njit(edges_all, es, ee, x0, y0, x0 + cw, y1):
                    c_tot += block_counts[j]
                    for a in range(n_attrs):
                        out_sums_mat[a, pid] += block_sums_mat[a, j]
                    matched += 1
                j += 1
        out_counts[pid] = c_tot
        out_matched[pid] = matched


class GeoBlocksBaseline:
    """
    APPROXIMATE spatial aggregation baseline reproducing GeoBlocks (Winter et al., EDBT 2021):
    - Pre-aggregates (count, sum) at a fixed spatial grid level, omitting empty cells.
    - Indexes non-empty blocks in row-major CSR and covers polygons with fixed-level cells in parallel Numba.
    """

    APPROXIMATE = True

    def __init__(self, block_level: int = 12, mode: int = 0):
        self.block_level = int(block_level)
        self.mode = int(mode)
        self.bbox = None
        self.grid_side = 1 << self.block_level
        self.cell_keys = None
        self.cell_counts = None
        self.cell_sums = {}
        self.attr_names = []
        self.block_gx = None
        self.row_off = None
        self.block_counts = None
        self.block_sums_mat = None

    def build(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        attrs: dict[str, np.ndarray],
        bbox: tuple[float, float, float, float] | None = None,
    ) -> float:
        t0 = time.perf_counter()
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        if bbox is None:
            minx, miny = float(xs.min()), float(ys.min())
            maxx, maxy = float(xs.max()), float(ys.max())
            bbox = (minx - 1e-4, miny - 1e-4, maxx + 1e-4, maxy + 1e-4)
        self.bbox = bbox
        minx, miny, maxx, maxy = bbox

        keys = coords_to_keys(xs, ys, minx, miny, maxx, maxy, level=self.block_level, mode=self.mode)
        order = np.argsort(keys, kind="mergesort")
        skeys = keys[order]
        del keys

        self.attr_names = list(attrs.keys())
        if len(skeys) == 0:
            del order, skeys
            self.cell_keys = np.empty(0, dtype=np.uint64)
            self.cell_counts = np.empty(0, dtype=np.int64)
            self.cell_sums = {a: np.empty(0, dtype=np.float64) for a in self.attr_names}
            self.block_gx = np.empty(0, dtype=np.int32)
            self.row_off = np.zeros(self.grid_side + 1, dtype=np.int64)
            self.block_counts = np.empty(0, dtype=np.int64)
            self.block_sums_mat = np.empty((len(self.attr_names), 0), dtype=np.float64)
            return (time.perf_counter() - t0) * 1000.0

        diff = np.empty(len(skeys), dtype=bool)
        diff[0] = True
        diff[1:] = skeys[1:] != skeys[:-1]
        starts = np.nonzero(diff)[0]
        del diff
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = len(skeys)

        cell_keys = np.ascontiguousarray(skeys[starts], dtype=np.uint64)
        del skeys
        cell_counts = (ends - starts).astype(np.int64)
        cell_sums = {}
        for a, arr in attrs.items():
            sarr = np.asarray(arr, dtype=np.float64)[order]
            csum = np.empty(len(sarr) + 1, dtype=np.float64)
            csum[0] = 0.0
            np.cumsum(sarr, dtype=np.float64, out=csum[1:])
            del sarr
            cell_sums[a] = np.ascontiguousarray(csum[ends] - csum[starts])
            del csum
        del order, starts, ends

        # Build row-major (gy, gx) CSR index of non-empty blocks
        gxs, gys = _decode_keys_xy_njit(cell_keys, self.block_level, self.mode)
        rc_order = np.lexsort((gxs, gys))
        self.cell_keys = cell_keys
        self.cell_counts = cell_counts
        self.cell_sums = cell_sums
        self.block_gx = np.ascontiguousarray(gxs[rc_order], dtype=np.int32)
        s_gys = gys[rc_order]
        row_cnts = np.bincount(s_gys, minlength=self.grid_side).astype(np.int64)
        self.row_off = np.empty(self.grid_side + 1, dtype=np.int64)
        self.row_off[0] = 0
        np.cumsum(row_cnts, out=self.row_off[1:])
        self.block_counts = np.ascontiguousarray(cell_counts[rc_order], dtype=np.int64)
        self.block_sums_mat = (
            np.ascontiguousarray(np.vstack([cell_sums[a][rc_order] for a in self.attr_names]), dtype=np.float64)
            if self.attr_names
            else np.empty((0, len(cell_counts)), dtype=np.float64)
        )

        return (time.perf_counter() - t0) * 1000.0

    def query(self, polygons: list | PreparedPolySet) -> dict:
        t0 = time.perf_counter()
        polyset = polygons if isinstance(polygons, PreparedPolySet) else prepare_polygons(polygons)
        n_polys = polyset.n_polys
        n_attrs = len(self.attr_names)
        counts = np.zeros(n_polys, dtype=np.int64)
        sums_mat = np.zeros((n_attrs, n_polys), dtype=np.float64)

        if n_polys == 0 or self.cell_keys is None or len(self.cell_keys) == 0:
            sums = {a: np.zeros(n_polys, dtype=np.float64) for a in self.attr_names}
            avgs = {a: np.full(n_polys, np.nan, dtype=np.float64) for a in self.attr_names}
            return {
                "approximate": True,
                "counts": counts,
                "sums": sums,
                "avgs": avgs,
                "query_ms": (time.perf_counter() - t0) * 1000.0,
                "stats": {
                    "block_level": self.block_level,
                    "n_nonempty_blocks": 0 if self.cell_keys is None else int(len(self.cell_keys)),
                    "cells_matched": 0,
                },
            }

        minx, miny, maxx, maxy = self.bbox
        side = self.grid_side
        cw = max(maxx - minx, 1e-12) / side
        ch = max(maxy - miny, 1e-12) / side

        matched_arr = np.zeros(n_polys, dtype=np.int64)
        _geoblocks_query_njit(
            polyset.bounds,
            polyset.edges_all,
            polyset.poly_edge_off,
            minx, miny, cw, ch, side,
            self.block_gx,
            self.row_off,
            self.block_counts,
            self.block_sums_mat,
            counts,
            sums_mat,
            matched_arr,
        )

        sums = {a: sums_mat[i] for i, a in enumerate(self.attr_names)}
        avgs = {a: np.where(counts > 0, sums[a] / np.maximum(counts, 1), np.nan) for a in self.attr_names}
        return {
            "approximate": True,
            "counts": counts,
            "sums": sums,
            "avgs": avgs,
            "query_ms": (time.perf_counter() - t0) * 1000.0,
            "stats": {
                "block_level": self.block_level,
                "n_nonempty_blocks": int(len(self.cell_keys)),
                "cells_matched": int(matched_arr.sum()),
            },
        }
