"""Baseline: Naive GPU spatial aggregation (uniform grid + compiled candidate search + GPU PIP, no prefix sums or DP covering)."""

import math
import time
import numpy as np
import cupy as cp
from numba import njit, prange

from exacover.cover_batch import PreparedPolySet, poly_intersects_box_njit, prepare_polygons

_NAIVE_GPU_SRC = r'''
extern "C" {

__device__ __forceinline__ int pip_full_device(
    double px, double py,
    double rx, double ry,
    const double4* __restrict__ edges,
    int n_edges
) {
    double dx = px - rx;
    double dy = py - ry;
    int crossings = 0;
    bool non_zero_seg = (dx != 0.0 || dy != 0.0);
    for (int k = 0; k < n_edges; ++k) {
        double4 e = edges[k];
        double ax = e.x, ay = e.y, bx = e.z, by = e.w;
        double ex = bx - ax;
        double ey = by - ay;
        double or_p = ex * (py - ay) - ey * (px - ax);
        double minx = ax < bx ? ax : bx;
        double maxx = ax > bx ? ax : bx;
        double miny = ay < by ? ay : by;
        double maxy = ay > by ? ay : by;
        if (px >= minx && px <= maxx && py >= miny && py <= maxy) {
            if (or_p == 0.0) return 1;
        }
        if (!non_zero_seg) continue;
        double sa = dx * (ay - ry) - dy * (ax - rx);
        double sb = dx * (by - ry) - dy * (bx - rx);
        if (sa > 0.0 && sb <= 0.0) {
            double or_r = ex * (ry - ay) - ey * (rx - ax);
            if (or_r < 0.0 && or_p > 0.0) crossings ^= 1;
        } else if (sa <= 0.0 && sb > 0.0) {
            double or_r = ex * (ry - ay) - ey * (rx - ax);
            if (or_r > 0.0 && or_p < 0.0) crossings ^= 1;
        }
    }
    return crossings;
}

__global__ void naive_gpu_pip_kernel(
    long long n_pts_total,
    const double* __restrict__ xs,
    const double* __restrict__ ys,
    const double* __restrict__ vals,     // (n_attrs, n_pts_total)
    int n_attrs,
    const long long* __restrict__ tile_p0,
    const long long* __restrict__ tile_p1,
    const int* __restrict__ tile_poly,
    const double* __restrict__ poly_rx,
    const double* __restrict__ poly_ry,
    const int* __restrict__ poly_e_start,
    const int* __restrict__ poly_e_len,
    const double4* __restrict__ edges,
    int n_polys,
    int n_tiles,
    unsigned long long* __restrict__ out_counts,
    double* __restrict__ out_sums
) {
    int tid = blockIdx.x;
    if (tid >= n_tiles) return;
    long long p0 = tile_p0[tid];
    long long p1 = tile_p1[tid];
    long long pi = p0 + (long long)threadIdx.x;
    bool active = (pi < p1);

    int pid = tile_poly[tid];
    double rx = poly_rx[pid];
    double ry = poly_ry[pid];
    int es = poly_e_start[pid];
    int el = poly_e_len[pid];

    int hit = 0;
    if (active) {
        hit = pip_full_device(xs[pi], ys[pi], rx, ry, edges + es, el);
    }

    __shared__ unsigned long long s_cnt[256];
    __shared__ double s_val[256];

    s_cnt[threadIdx.x] = (unsigned long long)hit;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_cnt[threadIdx.x] += s_cnt[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0 && s_cnt[0] > 0) {
        atomicAdd(&out_counts[pid], s_cnt[0]);
    }
    __syncthreads();

    if (s_cnt[0] == 0) return;

    for (int a = 0; a < n_attrs; ++a) {
        double v = (active && hit) ? vals[(long long)a * n_pts_total + pi] : 0.0;
        s_val[threadIdx.x] = v;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) s_val[threadIdx.x] += s_val[threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0 && s_val[0] != 0.0) {
            atomicAdd(&out_sums[(long long)a * n_polys + pid], s_val[0]);
        }
        __syncthreads();
    }
}

} // extern "C"
'''

_MOD = None


def _get_kernel():
    global _MOD
    if _MOD is None:
        _MOD = cp.RawModule(code=_NAIVE_GPU_SRC, options=("--fmad=false",))
    return _MOD.get_function("naive_gpu_pip_kernel")


@njit(parallel=True)
def _naive_count_cands(
    bounds: np.ndarray,
    edges_all: np.ndarray,
    poly_edge_off: np.ndarray,
    cell_p0: np.ndarray,
    cell_p1: np.ndarray,
    minx: float,
    miny: float,
    cw: float,
    ch: float,
    r: int,
    out_cnt: np.ndarray,
    out_rx: np.ndarray,
    out_ry: np.ndarray,
) -> None:
    n_polys = bounds.shape[0]
    for pid in prange(n_polys):
        es = int(poly_edge_off[pid])
        ee = int(poly_edge_off[pid + 1])
        if ee <= es:
            out_cnt[pid] = 0
            continue
        bx0 = bounds[pid, 0]
        by0 = bounds[pid, 1]
        bx1 = bounds[pid, 2]
        by1 = bounds[pid, 3]
        if not (bx0 <= bx1 and by0 <= by1):
            out_cnt[pid] = 0
            continue
        out_rx[pid] = bx0 - 1.0
        out_ry[pid] = by0 - 1.0
        gx0 = int(math.floor((bx0 - minx) / cw))
        gx1 = int(math.floor((bx1 - minx) / cw))
        gy0 = int(math.floor((by0 - miny) / ch))
        gy1 = int(math.floor((by1 - miny) / ch))
        if gx0 < 0:
            gx0 = 0
        elif gx0 >= r:
            gx0 = r - 1
        if gx1 < 0:
            gx1 = 0
        elif gx1 >= r:
            gx1 = r - 1
        if gy0 < 0:
            gy0 = 0
        elif gy0 >= r:
            gy0 = r - 1
        if gy1 < 0:
            gy1 = 0
        elif gy1 >= r:
            gy1 = r - 1
        cnt = 0
        for gy in range(gy0, gy1 + 1):
            y0 = miny + gy * ch
            y1 = y0 + ch
            row_off = gy * r
            for gx in range(gx0, gx1 + 1):
                cid = row_off + gx
                if cell_p1[cid] > cell_p0[cid]:
                    x0 = minx + gx * cw
                    if poly_intersects_box_njit(edges_all, es, ee, x0, y0, x0 + cw, y1):
                        cnt += 1
        out_cnt[pid] = cnt


@njit(parallel=True)
def _naive_fill_cands(
    bounds: np.ndarray,
    edges_all: np.ndarray,
    poly_edge_off: np.ndarray,
    cell_p0: np.ndarray,
    cell_p1: np.ndarray,
    minx: float,
    miny: float,
    cw: float,
    ch: float,
    r: int,
    offsets: np.ndarray,
    out_p0: np.ndarray,
    out_p1: np.ndarray,
    out_poly: np.ndarray,
) -> None:
    n_polys = bounds.shape[0]
    for pid in prange(n_polys):
        pos = int(offsets[pid])
        end_pos = int(offsets[pid + 1])
        if end_pos <= pos:
            continue
        es = int(poly_edge_off[pid])
        ee = int(poly_edge_off[pid + 1])
        bx0 = bounds[pid, 0]
        by0 = bounds[pid, 1]
        bx1 = bounds[pid, 2]
        by1 = bounds[pid, 3]
        gx0 = int(math.floor((bx0 - minx) / cw))
        gx1 = int(math.floor((bx1 - minx) / cw))
        gy0 = int(math.floor((by0 - miny) / ch))
        gy1 = int(math.floor((by1 - miny) / ch))
        if gx0 < 0:
            gx0 = 0
        elif gx0 >= r:
            gx0 = r - 1
        if gx1 < 0:
            gx1 = 0
        elif gx1 >= r:
            gx1 = r - 1
        if gy0 < 0:
            gy0 = 0
        elif gy0 >= r:
            gy0 = r - 1
        if gy1 < 0:
            gy1 = 0
        elif gy1 >= r:
            gy1 = r - 1
        for gy in range(gy0, gy1 + 1):
            y0 = miny + gy * ch
            y1 = y0 + ch
            row_off = gy * r
            for gx in range(gx0, gx1 + 1):
                cid = row_off + gx
                p0 = cell_p0[cid]
                p1 = cell_p1[cid]
                if p1 > p0:
                    x0 = minx + gx * cw
                    if poly_intersects_box_njit(edges_all, es, ee, x0, y0, x0 + cw, y1):
                        out_p0[pos] = p0
                        out_p1[pos] = p1
                        out_poly[pos] = pid
                        pos += 1


@njit(nogil=True)
def _pack_coords_njit(
    sx: np.ndarray,
    sy: np.ndarray,
    cp0: np.ndarray,
    cp1: np.ndarray,
    start_i: int,
    end_j: int,
    px: np.ndarray,
    py: np.ndarray,
    lp0: np.ndarray,
    lp1: np.ndarray,
) -> None:
    cur = 0
    m = end_j - start_i
    for k in range(m):
        a0 = cp0[start_i + k]
        a1 = cp1[start_i + k]
        ln = a1 - a0
        for t in range(ln):
            px[cur + t] = sx[a0 + t]
            py[cur + t] = sy[a0 + t]
        lp0[k] = cur
        lp1[k] = cur + ln
        cur += ln


@njit(nogil=True)
def _pack_attr_f64_njit(
    src_col: np.ndarray,
    cp0: np.ndarray,
    cp1: np.ndarray,
    start_i: int,
    end_j: int,
    out_row: np.ndarray,
) -> None:
    cur = 0
    for idx in range(start_i, end_j):
        a0 = cp0[idx]
        a1 = cp1[idx]
        ln = a1 - a0
        for t in range(ln):
            out_row[cur + t] = float(src_col[a0 + t])
        cur += ln


class NaiveGPUBaseline:
    """
    Uniform-grid GPU PIP baseline without prefix sums, DP covering, or shared CSR parity.
    Supports both GPU-resident mode and chunked out-of-core execution if N exceeds VRAM budget.
    """

    def __init__(self, grid_res: int = 512, gpu_budget_bytes: int = 8 << 30):
        self.grid_res = int(grid_res)
        self.gpu_budget_bytes = int(gpu_budget_bytes)
        self.bbox = None
        self.sx = None
        self.sy = None
        self.svals = {}
        self.attr_names = []
        self.cell_p0 = None
        self.cell_p1 = None
        self.d_xs = None
        self.d_ys = None
        self.d_vals = None
        self.resident = False

    def build(self, xs: np.ndarray, ys: np.ndarray, attrs: dict[str, np.ndarray], bbox: tuple[float, float, float, float] | None = None) -> float:
        t0 = time.perf_counter()
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        n_pts = len(xs)
        if bbox is None:
            minx, miny = float(xs.min()), float(ys.min())
            maxx, maxy = float(xs.max()), float(ys.max())
            bbox = (minx - 1e-4, miny - 1e-4, maxx + 1e-4, maxy + 1e-4)
        self.bbox = bbox
        minx, miny, maxx, maxy = bbox
        r = self.grid_res
        gx = np.clip(((xs - minx) / max(maxx - minx, 1e-12) * r).astype(np.int64), 0, r - 1)
        gy = np.clip(((ys - miny) / max(maxy - miny, 1e-12) * r).astype(np.int64), 0, r - 1)
        cids = gy * r + gx
        del gx, gy
        order = np.argsort(cids, kind="mergesort")
        scids = cids[order]
        del cids

        counts = np.bincount(scids, minlength=r * r).astype(np.int64)
        del scids
        ends = np.cumsum(counts)
        del counts
        starts = np.empty_like(ends)
        starts[0] = 0
        starts[1:] = ends[:-1]
        self.cell_p0 = starts
        self.cell_p1 = ends

        self.attr_names = list(attrs.keys())
        need = (16 + 8 * len(self.attr_names)) * n_pts
        if need <= int(self.gpu_budget_bytes * 0.85) and n_pts > 0:
            sx_tmp = np.ascontiguousarray(xs[order], dtype=np.float64)
            self.d_xs = cp.asarray(sx_tmp)
            del sx_tmp
            sy_tmp = np.ascontiguousarray(ys[order], dtype=np.float64)
            self.d_ys = cp.asarray(sy_tmp)
            del sy_tmp
            if self.attr_names:
                self.d_vals = cp.empty((len(self.attr_names), n_pts), dtype=cp.float64)
                for ai, a in enumerate(self.attr_names):
                    v_tmp = np.ascontiguousarray(attrs[a][order], dtype=np.float64)
                    self.d_vals[ai] = cp.asarray(v_tmp)
                    del v_tmp
            else:
                self.d_vals = cp.zeros((1, 1), dtype=cp.float64)
            self.sx = None
            self.sy = None
            self.svals = {}
            self.resident = True
        else:
            self.sx = np.ascontiguousarray(xs[order], dtype=np.float64)
            self.sy = np.ascontiguousarray(ys[order], dtype=np.float64)
            self.svals = {k: np.ascontiguousarray(v[order]) for k, v in attrs.items()}
            self.d_xs = None
            self.d_ys = None
            self.d_vals = None
            self.resident = False
        del order
        return (time.perf_counter() - t0) * 1000.0

    def query(self, polygons: list | PreparedPolySet, tile_size: int = 256) -> dict:
        ker = _get_kernel()
        t0 = time.perf_counter()
        polyset = polygons if isinstance(polygons, PreparedPolySet) else prepare_polygons(polygons)
        n_polys = polyset.n_polys
        minx, miny, maxx, maxy = self.bbox
        r = self.grid_res
        cw = max(maxx - minx, 1e-12) / r
        ch = max(maxy - miny, 1e-12) / r

        e_starts = polyset.poly_edge_off[:-1].astype(np.int32, copy=False)
        e_lens = np.diff(polyset.poly_edge_off).astype(np.int32, copy=False)
        rx = np.full(n_polys, minx - 10.0, dtype=np.float64)
        ry = np.full(n_polys, miny - 10.0, dtype=np.float64)
        cnt_arr = np.zeros(n_polys, dtype=np.int64)

        _naive_count_cands(
            polyset.bounds,
            polyset.edges_all,
            polyset.poly_edge_off,
            self.cell_p0,
            self.cell_p1,
            minx, miny, cw, ch, r,
            cnt_arr, rx, ry,
        )
        offsets = np.zeros(n_polys + 1, dtype=np.int64)
        np.cumsum(cnt_arr, out=offsets[1:])
        tot_cands = int(offsets[n_polys])

        n_attrs = len(self.attr_names)
        if tot_cands == 0:
            return {
                "counts": np.zeros(n_polys, dtype=np.int64),
                "sums": {a: np.zeros(n_polys, dtype=np.float64) for a in self.attr_names},
                "avgs": {a: np.full(n_polys, np.nan, dtype=np.float64) for a in self.attr_names},
                "query_ms": (time.perf_counter() - t0) * 1000.0,
                "stats": {"n_cand_points": 0, "n_cand_cells": 0, "resident": self.resident},
            }

        cp0 = np.empty(tot_cands, dtype=np.int64)
        cp1 = np.empty(tot_cands, dtype=np.int64)
        cpoly = np.empty(tot_cands, dtype=np.int32)
        _naive_fill_cands(
            polyset.bounds,
            polyset.edges_all,
            polyset.poly_edge_off,
            self.cell_p0,
            self.cell_p1,
            minx, miny, cw, ch, r,
            offsets, cp0, cp1, cpoly,
        )
        n_cand_pts = int((cp1 - cp0).sum())

        d_edges = cp.asarray(np.ascontiguousarray(polyset.edges_all, dtype=np.float64)) if len(polyset.edges_all) > 0 else cp.empty((0, 4), dtype=np.float64)
        d_rx = cp.asarray(rx)
        d_ry = cp.asarray(ry)
        d_es = cp.asarray(e_starts)
        d_el = cp.asarray(e_lens)
        d_counts = cp.zeros(n_polys, dtype=cp.uint64)
        d_sums = cp.zeros((max(n_attrs, 1), n_polys), dtype=cp.float64)

        if self.resident:
            tp0, tp1, tpoly = self._make_tiles(cp0, cp1, cpoly, tile_size)
            nt = len(tp0)
            if nt > 0:
                d_tp0 = cp.asarray(tp0)
                d_tp1 = cp.asarray(tp1)
                d_tpoly = cp.asarray(tpoly)
                ker(
                    (nt,),
                    (256,),
                    (
                        np.int64(len(self.d_xs)),
                        self.d_xs,
                        self.d_ys,
                        self.d_vals,
                        np.int32(n_attrs),
                        d_tp0,
                        d_tp1,
                        d_tpoly,
                        d_rx,
                        d_ry,
                        d_es,
                        d_el,
                        d_edges,
                        np.int32(n_polys),
                        np.int32(nt),
                        d_counts,
                        d_sums,
                    ),
                )
                cp.cuda.Stream.null.synchronize()
        else:
            per_pt = 16 + 8 * n_attrs
            max_pts = max(min(int(self.gpu_budget_bytes * 0.4) // per_pt, 4_000_000), 65536)
            i = 0
            while i < len(cp0):
                b_pts = 0
                j = i
                while j < len(cp0):
                    ln = int(cp1[j] - cp0[j])
                    if b_pts + ln > max_pts and j > i:
                        break
                    b_pts += ln
                    j += 1
                    if b_pts >= max_pts:
                        break
                px = np.empty(b_pts, dtype=np.float64)
                py = np.empty(b_pts, dtype=np.float64)
                pv = np.empty((max(n_attrs, 1), b_pts), dtype=np.float64)
                lp0 = np.empty(j - i, dtype=np.int64)
                lp1 = np.empty(j - i, dtype=np.int64)
                _pack_coords_njit(self.sx, self.sy, cp0, cp1, i, j, px, py, lp0, lp1)
                for ai, an in enumerate(self.attr_names):
                    _pack_attr_f64_njit(self.svals[an], cp0, cp1, i, j, pv[ai])
                tp0, tp1, tpoly = self._make_tiles(lp0, lp1, cpoly[i:j], tile_size)
                nt = len(tp0)
                if nt > 0:
                    d_px = cp.asarray(px)
                    d_py = cp.asarray(py)
                    d_pv = cp.asarray(pv)
                    d_tp0 = cp.asarray(tp0)
                    d_tp1 = cp.asarray(tp1)
                    d_tpoly = cp.asarray(tpoly)
                    ker(
                        (nt,),
                        (256,),
                        (
                            np.int64(b_pts),
                            d_px,
                            d_py,
                            d_pv,
                            np.int32(n_attrs),
                            d_tp0,
                            d_tp1,
                            d_tpoly,
                            d_rx,
                            d_ry,
                            d_es,
                            d_el,
                            d_edges,
                            np.int32(n_polys),
                            np.int32(nt),
                            d_counts,
                            d_sums,
                        ),
                    )
                    cp.cuda.Stream.null.synchronize()
                i = j

        counts = d_counts.get().astype(np.int64)
        sums_arr = d_sums.get()
        sums = {a: sums_arr[i] for i, a in enumerate(self.attr_names)}
        avgs = {a: np.where(counts > 0, sums[a] / np.maximum(counts, 1), np.nan) for a in self.attr_names}
        return {
            "counts": counts,
            "sums": sums,
            "avgs": avgs,
            "query_ms": (time.perf_counter() - t0) * 1000.0,
            "stats": {
                "n_cand_points": n_cand_pts,
                "n_cand_cells": len(cp0),
                "resident": self.resident,
            },
        }

    @staticmethod
    def _make_tiles(cp0: np.ndarray, cp1: np.ndarray, cpoly: np.ndarray, tile_size: int):
        if len(cp0) == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int32),
            )
        lengths = cp1 - cp0
        n_t = (lengths + tile_size - 1) // tile_size
        tot = int(n_t.sum())
        if tot == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int32),
            )
        idx = np.repeat(np.arange(len(cp0), dtype=np.int64), n_t)
        offsets = np.cumsum(n_t) - n_t
        t_in = np.arange(tot, dtype=np.int64) - np.repeat(offsets, n_t)
        tp0 = cp0[idx] + t_in * tile_size
        tp1 = np.minimum(tp0 + tile_size, cp1[idx])
        tpoly = cpoly[idx].astype(np.int32, copy=False)
        return tp0, tp1, tpoly
