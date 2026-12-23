"""Baseline: Exact Adaptive Morton Point-Quadtree + GPU PIP (cuSpatial algorithmic equivalent on compute GPUs)."""

import time
import numpy as np
import cupy as cp
from numba import njit, prange

from baselines.naive_gpu import NaiveGPUBaseline, _get_kernel, _pack_attr_f64_njit, _pack_coords_njit
from exacover.cover_batch import PreparedPolySet, poly_intersects_box_njit, prepare_polygons
from exacover.encode import coords_to_keys
from exacover.layout import _lower_bound


@njit(nogil=True)
def _build_morton_quadtree_njit(
    skeys: np.ndarray,
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    level: int,
    leaf_capacity: int,
    max_depth: int,
    cap_nodes: int,
    node_x0: np.ndarray,
    node_y0: np.ndarray,
    node_x1: np.ndarray,
    node_y1: np.ndarray,
    node_p0: np.ndarray,
    node_p1: np.ndarray,
    node_is_leaf: np.ndarray,
    node_ch: np.ndarray,
) -> int:
    """Build compact adaptive point-quadtree over Morton-sorted keys. Returns n_nodes or -1 on overflow."""
    n_pts = skeys.shape[0]
    if n_pts == 0:
        return 0
    if cap_nodes < 8:
        return -1

    st_nid = np.empty(cap_nodes, dtype=np.int32)
    st_d = np.empty(cap_nodes, dtype=np.int32)
    st_lo = np.empty(cap_nodes, dtype=np.uint64)
    st_hi = np.empty(cap_nodes, dtype=np.uint64)

    node_x0[0] = minx
    node_y0[0] = miny
    node_x1[0] = maxx
    node_y1[0] = maxy
    node_p0[0] = 0
    node_p1[0] = n_pts
    node_is_leaf[0] = 0
    for q in range(4):
        node_ch[0, q] = -1

    st_nid[0] = 0
    st_d[0] = 0
    st_lo[0] = np.uint64(0)
    st_hi[0] = np.uint64(1) << np.uint64(2 * level)
    sp = 1
    n_nodes = 1

    while sp > 0:
        sp -= 1
        nid = int(st_nid[sp])
        d = int(st_d[sp])
        lo_k = st_lo[sp]
        hi_k = st_hi[sp]
        p0 = int(node_p0[nid])
        p1 = int(node_p1[nid])
        if (p1 - p0) <= leaf_capacity or d >= max_depth or (hi_k - lo_k) < np.uint64(4):
            node_is_leaf[nid] = 1
            continue

        q_span = (hi_k - lo_k) >> np.uint64(2)
        k1 = lo_k + q_span
        k2 = k1 + q_span
        k3 = k2 + q_span
        m2 = _lower_bound(skeys, p0, p1, k2)
        m1 = _lower_bound(skeys, p0, m2, k1)
        m3 = _lower_bound(skeys, m2, p1, k3)

        x0 = node_x0[nid]
        y0 = node_y0[nid]
        x1 = node_x1[nid]
        y1 = node_y1[nid]
        mx = 0.5 * (x0 + x1)
        my = 0.5 * (y0 + y1)

        bounds_p0 = (p0, m1, m2, m3)
        bounds_p1 = (m1, m2, m3, p1)
        for q in range(4):
            qp0 = bounds_p0[q]
            qp1 = bounds_p1[q]
            if qp1 <= qp0:
                continue
            if n_nodes >= cap_nodes:
                return -1
            cnid = n_nodes
            n_nodes += 1
            node_ch[nid, q] = cnid
            dx = q & 1
            dy = (q >> 1) & 1
            node_x0[cnid] = x0 if dx == 0 else mx
            node_x1[cnid] = mx if dx == 0 else x1
            node_y0[cnid] = y0 if dy == 0 else my
            node_y1[cnid] = my if dy == 0 else y1
            node_p0[cnid] = qp0
            node_p1[cnid] = qp1
            node_is_leaf[cnid] = 0
            for cq in range(4):
                node_ch[cnid, cq] = -1
            c_lo = lo_k + np.uint64(q) * q_span
            st_nid[sp] = cnid
            st_d[sp] = d + 1
            st_lo[sp] = c_lo
            st_hi[sp] = c_lo + q_span
            sp += 1

    return n_nodes


@njit(parallel=True)
def _qt_count_cands(
    bounds: np.ndarray,
    edges_all: np.ndarray,
    poly_edge_off: np.ndarray,
    n_tree_nodes: int,
    node_x0: np.ndarray,
    node_y0: np.ndarray,
    node_x1: np.ndarray,
    node_y1: np.ndarray,
    node_is_leaf: np.ndarray,
    node_ch: np.ndarray,
    out_cnt: np.ndarray,
    out_rx: np.ndarray,
    out_ry: np.ndarray,
) -> None:
    n_polys = bounds.shape[0]
    for pid in prange(n_polys):
        es = int(poly_edge_off[pid])
        ee = int(poly_edge_off[pid + 1])
        if ee <= es or n_tree_nodes == 0:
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
        if bx1 < node_x0[0] or bx0 > node_x1[0] or by1 < node_y0[0] or by0 > node_y1[0]:
            out_cnt[pid] = 0
            continue

        st = np.empty(128, dtype=np.int32)
        st[0] = 0
        sp = 1
        cnt = 0
        while sp > 0:
            sp -= 1
            nid = st[sp]
            if node_is_leaf[nid] != 0:
                if poly_intersects_box_njit(edges_all, es, ee, node_x0[nid], node_y0[nid], node_x1[nid], node_y1[nid]):
                    cnt += 1
            else:
                for q in range(4):
                    ch = node_ch[nid, q]
                    if ch >= 0:
                        if not (bx1 < node_x0[ch] or bx0 > node_x1[ch] or by1 < node_y0[ch] or by0 > node_y1[ch]):
                            st[sp] = ch
                            sp += 1
        out_cnt[pid] = cnt


@njit(parallel=True)
def _qt_fill_cands(
    bounds: np.ndarray,
    edges_all: np.ndarray,
    poly_edge_off: np.ndarray,
    n_tree_nodes: int,
    node_x0: np.ndarray,
    node_y0: np.ndarray,
    node_x1: np.ndarray,
    node_y1: np.ndarray,
    node_p0: np.ndarray,
    node_p1: np.ndarray,
    node_is_leaf: np.ndarray,
    node_ch: np.ndarray,
    offsets: np.ndarray,
    out_p0: np.ndarray,
    out_p1: np.ndarray,
    out_poly: np.ndarray,
) -> None:
    n_polys = bounds.shape[0]
    for pid in prange(n_polys):
        pos = int(offsets[pid])
        end_pos = int(offsets[pid + 1])
        if end_pos <= pos or n_tree_nodes == 0:
            continue
        es = int(poly_edge_off[pid])
        ee = int(poly_edge_off[pid + 1])
        bx0 = bounds[pid, 0]
        by0 = bounds[pid, 1]
        bx1 = bounds[pid, 2]
        by1 = bounds[pid, 3]

        st = np.empty(128, dtype=np.int32)
        st[0] = 0
        sp = 1
        while sp > 0:
            sp -= 1
            nid = st[sp]
            if node_is_leaf[nid] != 0:
                if poly_intersects_box_njit(edges_all, es, ee, node_x0[nid], node_y0[nid], node_x1[nid], node_y1[nid]):
                    out_p0[pos] = node_p0[nid]
                    out_p1[pos] = node_p1[nid]
                    out_poly[pos] = pid
                    pos += 1
            else:
                for q in range(4):
                    ch = node_ch[nid, q]
                    if ch >= 0:
                        if not (bx1 < node_x0[ch] or bx0 > node_x1[ch] or by1 < node_y0[ch] or by0 > node_y1[ch]):
                            st[sp] = ch
                            sp += 1


class GPUQuadtreePIPBaseline:
    """
    Exact Adaptive Morton Point-Quadtree + GPU PIP baseline (cuSpatial point-quadtree PIP equivalent
    running on compute GPUs with --fmad=false, without $O(1)$ interior prefix sums or Shared-CSR).
    """

    def __init__(self, leaf_capacity: int = 2048, max_depth: int = 15, gpu_budget_bytes: int = 8 << 30):
        self.leaf_capacity = int(leaf_capacity)
        self.max_depth = int(max_depth)
        self.gpu_budget_bytes = int(gpu_budget_bytes)
        self.bbox = None
        self.attr_names = []
        self.n_tree_nodes = 0
        self.node_x0 = None
        self.node_y0 = None
        self.node_x1 = None
        self.node_y1 = None
        self.node_p0 = None
        self.node_p1 = None
        self.node_is_leaf = None
        self.node_ch = None
        self.sx = None
        self.sy = None
        self.svals = {}
        self.d_xs = None
        self.d_ys = None
        self.d_vals = None
        self.resident = False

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
        n_pts = len(xs)
        if bbox is None:
            minx, miny = float(xs.min()), float(ys.min())
            maxx, maxy = float(xs.max()), float(ys.max())
            bbox = (minx - 1e-4, miny - 1e-4, maxx + 1e-4, maxy + 1e-4)
        self.bbox = bbox
        minx, miny, maxx, maxy = bbox

        level = 20
        keys = coords_to_keys(xs, ys, minx, miny, maxx, maxy, level=level, mode=1)
        order = np.argsort(keys, kind="mergesort")
        skeys = np.ascontiguousarray(keys[order], dtype=np.uint64)
        del keys

        cap_nodes = max(1024, (n_pts // max(self.leaf_capacity // 4, 1)) + 1024)
        while True:
            nx0 = np.empty(cap_nodes, dtype=np.float64)
            ny0 = np.empty(cap_nodes, dtype=np.float64)
            nx1 = np.empty(cap_nodes, dtype=np.float64)
            ny1 = np.empty(cap_nodes, dtype=np.float64)
            np0 = np.empty(cap_nodes, dtype=np.int64)
            np1 = np.empty(cap_nodes, dtype=np.int64)
            nleaf = np.empty(cap_nodes, dtype=np.int8)
            nch = np.full((cap_nodes, 4), -1, dtype=np.int32)
            n_nodes = _build_morton_quadtree_njit(
                skeys, minx, miny, maxx, maxy, level,
                self.leaf_capacity, self.max_depth, cap_nodes,
                nx0, ny0, nx1, ny1, np0, np1, nleaf, nch,
            )
            if n_nodes >= 0:
                break
            cap_nodes *= 2
        del skeys

        self.n_tree_nodes = int(n_nodes)
        self.node_x0 = np.ascontiguousarray(nx0[:n_nodes])
        self.node_y0 = np.ascontiguousarray(ny0[:n_nodes])
        self.node_x1 = np.ascontiguousarray(nx1[:n_nodes])
        self.node_y1 = np.ascontiguousarray(ny1[:n_nodes])
        self.node_p0 = np.ascontiguousarray(np0[:n_nodes])
        self.node_p1 = np.ascontiguousarray(np1[:n_nodes])
        self.node_is_leaf = np.ascontiguousarray(nleaf[:n_nodes])
        self.node_ch = np.ascontiguousarray(nch[:n_nodes])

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
        minx, miny, _, _ = self.bbox

        e_starts = polyset.poly_edge_off[:-1].astype(np.int32, copy=False)
        e_lens = np.diff(polyset.poly_edge_off).astype(np.int32, copy=False)
        rx = np.full(n_polys, minx - 10.0, dtype=np.float64)
        ry = np.full(n_polys, miny - 10.0, dtype=np.float64)
        cnt_arr = np.zeros(n_polys, dtype=np.int64)
        n_attrs = len(self.attr_names)

        if self.n_tree_nodes == 0 or n_polys == 0:
            return {
                "counts": np.zeros(n_polys, dtype=np.int64),
                "sums": {a: np.zeros(n_polys, dtype=np.float64) for a in self.attr_names},
                "avgs": {a: np.full(n_polys, np.nan, dtype=np.float64) for a in self.attr_names},
                "query_ms": (time.perf_counter() - t0) * 1000.0,
                "stats": {"n_cand_points": 0, "n_cand_leaves": 0, "n_tree_nodes": self.n_tree_nodes, "resident": self.resident},
            }

        _qt_count_cands(
            polyset.bounds,
            polyset.edges_all,
            polyset.poly_edge_off,
            self.n_tree_nodes,
            self.node_x0,
            self.node_y0,
            self.node_x1,
            self.node_y1,
            self.node_is_leaf,
            self.node_ch,
            cnt_arr,
            rx,
            ry,
        )
        offsets = np.zeros(n_polys + 1, dtype=np.int64)
        np.cumsum(cnt_arr, out=offsets[1:])
        tot_cands = int(offsets[n_polys])

        if tot_cands == 0:
            return {
                "counts": np.zeros(n_polys, dtype=np.int64),
                "sums": {a: np.zeros(n_polys, dtype=np.float64) for a in self.attr_names},
                "avgs": {a: np.full(n_polys, np.nan, dtype=np.float64) for a in self.attr_names},
                "query_ms": (time.perf_counter() - t0) * 1000.0,
                "stats": {"n_cand_points": 0, "n_cand_leaves": 0, "n_tree_nodes": self.n_tree_nodes, "resident": self.resident},
            }

        cp0 = np.empty(tot_cands, dtype=np.int64)
        cp1 = np.empty(tot_cands, dtype=np.int64)
        cpoly = np.empty(tot_cands, dtype=np.int32)
        _qt_fill_cands(
            polyset.bounds,
            polyset.edges_all,
            polyset.poly_edge_off,
            self.n_tree_nodes,
            self.node_x0,
            self.node_y0,
            self.node_x1,
            self.node_y1,
            self.node_p0,
            self.node_p1,
            self.node_is_leaf,
            self.node_ch,
            offsets,
            cp0,
            cp1,
            cpoly,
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
            tp0, tp1, tpoly = NaiveGPUBaseline._make_tiles(cp0, cp1, cpoly, tile_size)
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
                tp0, tp1, tpoly = NaiveGPUBaseline._make_tiles(lp0, lp1, cpoly[i:j], tile_size)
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
                "n_cand_leaves": len(cp0),
                "n_tree_nodes": self.n_tree_nodes,
                "resident": self.resident,
            },
        }
