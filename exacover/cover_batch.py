"""Vectorized polygon preparation and GIL-free parallel Numba DP covering shared across partitions."""

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import shapely
from numba import njit, prange, types
from numba.typed import List as NumbaList

from exacover.costmodel import CostParams
from exacover.cover import (
    _seg_intersects_aabb,
    pip_exact_halfopen,
)
from exacover.encode import DEFAULT_LEVEL, cell_key_range, cell_key_range_and_ori, child_hilbert_step, coords_to_keys
from exacover.layout import _lower_bound, fence_searchsorted

# Module-level initial scratch capacities (overridable in unit tests for overflow-retry tests)
DEFAULT_CAP_ITEMS = 65536
DEFAULT_CAP_EDGES = 1 << 20


@dataclass
class PreparedPolySet:
    n_polys: int
    edges_all: np.ndarray       # shape (E, 4) float64, grouped by polygon
    poly_edge_off: np.ndarray   # shape (n_polys + 1,) int64
    bounds: np.ndarray          # shape (n_polys, 4) float64 [minx, miny, maxx, maxy]


@dataclass
class FlatCovering:
    int_lo: np.ndarray          # (N_int,) uint64
    int_hi: np.ndarray          # (N_int,) uint64
    int_poly: np.ndarray        # (N_int,) int32
    b_lo: np.ndarray            # (N_bnd,) uint64
    b_hi: np.ndarray            # (N_bnd,) uint64
    b_poly: np.ndarray          # (N_bnd,) int32
    b_rx: np.ndarray            # (N_bnd,) float64
    b_ry: np.ndarray            # (N_bnd,) float64
    b_rin: np.ndarray           # (N_bnd,) int32
    b_es: np.ndarray            # (N_bnd,) int32
    b_el: np.ndarray            # (N_bnd,) int32
    b_edges: np.ndarray         # (M_edges, 4) float64
    nodes_visited: int
    pred_cost_sum: float
    raw_interior_cells: int


def prepare_polygons(polygons: list) -> PreparedPolySet:
    """Vectorized Shapely 2 ring-edge extraction grouped by polygon ID."""
    n_polys = len(polygons)
    if n_polys == 0:
        return PreparedPolySet(
            0,
            np.empty((0, 4), dtype=np.float64),
            np.zeros(1, dtype=np.int64),
            np.empty((0, 4), dtype=np.float64),
        )
    geoms = np.asarray(polygons, dtype=object)
    bounds = shapely.bounds(geoms)

    parts, pidx = shapely.get_parts(geoms, return_index=True)
    if len(parts) == 0:
        return PreparedPolySet(
            n_polys,
            np.empty((0, 4), dtype=np.float64),
            np.zeros(n_polys + 1, dtype=np.int64),
            bounds,
        )
    rings, ridx = shapely.get_rings(parts, return_index=True)
    if len(rings) == 0:
        return PreparedPolySet(
            n_polys,
            np.empty((0, 4), dtype=np.float64),
            np.zeros(n_polys + 1, dtype=np.int64),
            bounds,
        )
    coords, cidx = shapely.get_coordinates(rings, return_index=True)
    if len(coords) < 2:
        return PreparedPolySet(
            n_polys,
            np.empty((0, 4), dtype=np.float64),
            np.zeros(n_polys + 1, dtype=np.int64),
            bounds,
        )

    same_ring = cidx[:-1] == cidx[1:]
    x0 = coords[:-1, 0]
    y0 = coords[:-1, 1]
    x1 = coords[1:, 0]
    y1 = coords[1:, 1]
    nondeg = (x0 != x1) | (y0 != y1)
    keep = same_ring & nondeg
    if not np.any(keep):
        return PreparedPolySet(
            n_polys,
            np.empty((0, 4), dtype=np.float64),
            np.zeros(n_polys + 1, dtype=np.int64),
            bounds,
        )

    ring_ids = cidx[:-1][keep]
    edge_poly = pidx[ridx[ring_ids]]
    edges_all = np.ascontiguousarray(
        np.column_stack([x0[keep], y0[keep], x1[keep], y1[keep]]),
        dtype=np.float64,
    )
    if len(edge_poly) > 1 and np.any(edge_poly[1:] < edge_poly[:-1]):
        ord_e = np.argsort(edge_poly, kind="mergesort")
        edge_poly = edge_poly[ord_e]
        edges_all = np.ascontiguousarray(edges_all[ord_e])

    counts = np.bincount(edge_poly, minlength=n_polys).astype(np.int64)
    poly_edge_off = np.empty(n_polys + 1, dtype=np.int64)
    poly_edge_off[0] = 0
    np.cumsum(counts, out=poly_edge_off[1:])
    return PreparedPolySet(
        n_polys=n_polys,
        edges_all=edges_all,
        poly_edge_off=poly_edge_off,
        bounds=bounds,
    )


@njit(nogil=True, inline="always")
def poly_intersects_box_njit(
    edges: np.ndarray,
    es: int,
    ee: int,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> bool:
    """Return True iff polygon edges[es:ee] intersect or cover closed box [x0, x1] x [y0, y1]."""
    if ee <= es:
        return False
    for i in range(es, ee):
        if _seg_intersects_aabb(
            edges[i, 0], edges[i, 1], edges[i, 2], edges[i, 3],
            x0, y0, x1, y1,
        ):
            return True
    mx = 0.5 * (x0 + x1)
    my = 0.5 * (y0 + y1)
    return pip_exact_halfopen(mx, my, edges[es:ee]) == 1


@njit(nogil=True, inline="always")
def _min_dist2_stack(
    px: float,
    py: float,
    poly_edges: np.ndarray,
    edge_stack: np.ndarray,
    e_start: int,
    e_len: int,
) -> float:
    best = 1e300
    for k in range(e_start, e_start + e_len):
        eid = edge_stack[k]
        ax = poly_edges[eid, 0]
        ay = poly_edges[eid, 1]
        bx = poly_edges[eid, 2]
        by = poly_edges[eid, 3]
        dx = bx - ax
        dy = by - ay
        l2 = dx * dx + dy * dy
        if l2 == 0.0:
            t = 0.0
        else:
            t = ((px - ax) * dx + (py - ay) * dy) / l2
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
        qx = ax + t * dx
        qy = ay + t * dy
        d2 = (px - qx) * (px - qx) + (py - qy) * (py - qy)
        if d2 < best:
            best = d2
    return best


@njit(nogil=True, inline="always")
def _parity_from_ref_local(
    qx: float,
    qy: float,
    rx: float,
    ry: float,
    r_in: int,
    par_safe: int,
    poly_edges: np.ndarray,
    edge_stack: np.ndarray,
    e_start: int,
    e_len: int,
) -> int:
    if par_safe == 0:
        return -1
    dx = qx - rx
    dy = qy - ry
    d2 = dx * dx + dy * dy
    if d2 == 0.0:
        return r_in
    if d2 <= 1e-28:
        return -1
    crossings = 0
    for i in range(e_start, e_start + e_len):
        eid = edge_stack[i]
        ax = poly_edges[eid, 0]
        ay = poly_edges[eid, 1]
        bx = poly_edges[eid, 2]
        by = poly_edges[eid, 3]
        ex = bx - ax
        ey = by - ay
        el2 = ex * ex + ey * ey
        or_p = ex * (qy - ay) - ey * (qx - ax)
        minx = ax if ax < bx else bx
        maxx = bx if ax < bx else ax
        miny = ay if ay < by else by
        maxy = by if ay < by else ay
        if minx - 1e-12 <= qx <= maxx + 1e-12 and miny - 1e-12 <= qy <= maxy + 1e-12:
            if or_p * or_p <= 1e-24 * el2:
                return -1
        adx = ax - rx
        ady = ay - ry
        da2 = adx * adx + ady * ady
        bdx = bx - rx
        bdy = by - ry
        db2 = bdx * bdx + bdy * bdy
        sa = dx * ady - dy * adx
        sb = dx * bdy - dy * bdx
        if da2 <= 1e-24 or db2 <= 1e-24:
            return -1
        if sa * sa <= 1e-24 * d2 * da2 or sb * sb <= 1e-24 * d2 * db2:
            return -1
        if (sa > 0.0) != (sb > 0.0):
            or_r = ex * (ry - ay) - ey * (rx - ax)
            if or_p * or_p <= 1e-24 * el2 or or_r * or_r <= 1e-24 * el2:
                return -1
            if sa > 0.0 and sb <= 0.0:
                if or_r < 0.0 and or_p > 0.0:
                    crossings ^= 1
            elif sa <= 0.0 and sb > 0.0:
                if or_r > 0.0 and or_p < 0.0:
                    crossings ^= 1
    return r_in ^ crossings


@njit(nogil=True, inline="always")
def _pick_root_ref(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    poly_edges: np.ndarray,
) -> tuple[float, float, int, int]:
    dx = x1 - x0
    dy = y1 - y0
    cxs = (x0 + 0.5 * dx, x0 + 0.137 * dx, x0 + 0.731 * dx, x0, x1, x0, x1)
    cys = (y0 + 0.5 * dy, y0 + 0.293 * dy, y0 + 0.619 * dy, y0, y0, y1, y1)
    n_pe = poly_edges.shape[0]
    best_rx = x0
    best_ry = y0
    best_d2 = -1.0
    for k in range(7):
        rx = cxs[k]
        ry = cys[k]
        d2 = 1e300
        for i in range(n_pe):
            ax = poly_edges[i, 0]
            ay = poly_edges[i, 1]
            bx = poly_edges[i, 2]
            by = poly_edges[i, 3]
            ex = bx - ax
            ey = by - ay
            l2 = ex * ex + ey * ey
            if l2 == 0.0:
                t = 0.0
            else:
                t = ((rx - ax) * ex + (ry - ay) * ey) / l2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
            qx = ax + t * ex
            qy = ay + t * ey
            sd2 = (rx - qx) * (rx - qx) + (ry - qy) * (ry - qy)
            if sd2 < d2:
                d2 = sd2
        if d2 > 1e-24:
            return rx, ry, pip_exact_halfopen(rx, ry, poly_edges), 1
        if d2 > best_d2:
            best_d2 = d2
            best_rx = rx
            best_ry = ry
    safe = 1 if best_d2 > 1e-24 else 0
    return best_rx, best_ry, pip_exact_halfopen(best_rx, best_ry, poly_edges), safe


@njit(nogil=True, inline="always")
def _pick_ref_point_local(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    poly_edges: np.ndarray,
    edge_stack: np.ndarray,
    e_start: int,
    e_len: int,
    par_rx: float,
    par_ry: float,
    par_rin: int,
    par_safe: int,
    par_e_start: int,
    par_e_len: int,
) -> tuple[float, float, int, int]:
    dx = x1 - x0
    dy = y1 - y0
    cxs = (x0 + 0.5 * dx, x0 + 0.137 * dx, x0 + 0.731 * dx, x0, x1, x0, x1)
    cys = (y0 + 0.5 * dy, y0 + 0.293 * dy, y0 + 0.619 * dy, y0, y0, y1, y1)
    best_rx = cxs[0]
    best_ry = cys[0]
    best_d2 = -1.0
    for k in range(7):
        rx = cxs[k]
        ry = cys[k]
        d2 = _min_dist2_stack(rx, ry, poly_edges, edge_stack, e_start, e_len)
        if d2 > 1e-24:
            if d2 > best_d2:
                best_d2 = d2
                best_rx = rx
                best_ry = ry
            r_in = _parity_from_ref_local(
                rx, ry, par_rx, par_ry, par_rin, par_safe, poly_edges, edge_stack, par_e_start, par_e_len
            )
            if r_in >= 0:
                return rx, ry, r_in, 1
        elif d2 > best_d2:
            best_d2 = d2
            best_rx = rx
            best_ry = ry
    safe = 1 if best_d2 > 1e-24 else 0
    return best_rx, best_ry, pip_exact_halfopen(best_rx, best_ry, poly_edges), safe


@njit(nogil=True)
def _fill_dir_row(
    keys: np.ndarray,
    fence: np.ndarray,
    stride: int,
    n_buckets: int,
    shift_dir: int,
    row_out: np.ndarray,
) -> None:
    nk = keys.shape[0]
    row_out[0] = 0
    row_out[n_buckets] = nk
    if nk == 0:
        for c in range(1, n_buckets):
            row_out[c] = 0
        return
    nf = fence.shape[0]
    cur_f = 0
    prev_pos = 0
    for c in range(1, n_buckets):
        t = np.uint64(c) << np.uint64(shift_dir)
        while cur_f < nf and fence[cur_f] < t:
            cur_f += 1
        block = cur_f - 1 if cur_f > 0 else 0
        lo = block * stride
        if prev_pos > lo:
            lo = prev_pos
        hi = cur_f * stride if cur_f < nf else nk
        if hi > nk:
            hi = nk
        if lo >= hi:
            prev_pos = hi
        else:
            prev_pos = _lower_bound(keys, lo, hi, t)
        row_out[c] = prev_pos


def build_partition_prefix_dir(
    keys_list,
    fence_list,
    stride: int,
    level: int = DEFAULT_LEVEL,
    dir_level: int = 8,
) -> tuple[np.ndarray, int]:
    """Build exact O(1) prefix boundary offsets at coarse quadtree level `min(dir_level, level)`."""
    eff_dir = max(0, min(int(dir_level), int(level)))
    n_buckets = 1 << (2 * eff_dir)
    shift_dir = 2 * (int(level) - eff_dir)
    n_p = len(keys_list)
    pref_dir = np.empty((n_p, n_buckets + 1), dtype=np.int64)
    for p in range(n_p):
        _fill_dir_row(keys_list[p], fence_list[p], int(stride), n_buckets, shift_dir, pref_dir[p])
    return pref_dir, eff_dir


@njit(nogil=True)
def _dp_multi_recurse(
    depth: int,
    stack_d: int,
    ori: int,
    cx: int,
    cy: int,
    lo_key: np.uint64,
    hi_key: np.uint64,
    cnt: int,
    n_act: int,
    pe_start: int,
    pe_len: int,
    par_rx: float,
    par_ry: float,
    par_rin: int,
    par_safe: int,
    p_minx: float,
    p_miny: float,
    p_maxx: float,
    p_maxy: float,
    poly_edges: np.ndarray,
    keys_list,
    pref_dir: np.ndarray,
    dir_level: int,
    shift_dir: int,
    dom_minx: float,
    dom_miny: float,
    dom_maxx: float,
    dom_maxy: float,
    level: int,
    mode: int,
    eff_max_depth: int,
    c_int: float,
    c_split: float,
    c_pt: float,
    c_pip: float,
    c_cell: float,
    c_split_part: float,
    c_cell_part: float,
    cap_items: int,
    cap_edges: int,
    stack_cap: int,
    edge_stack: np.ndarray,
    act_pid: np.ndarray,    # shape (max_d+3, n_parts) int32
    act_a0: np.ndarray,     # shape (max_d+3, n_parts) int64
    act_a1: np.ndarray,     # shape (max_d+3, n_parts) int64
    q_mid: np.ndarray,      # shape (max_d+3, n_parts, 5) int64
    out_kind: np.ndarray,
    out_depth: np.ndarray,
    out_cx: np.ndarray,
    out_cy: np.ndarray,
    out_lo: np.ndarray,
    out_hi: np.ndarray,
    out_rx: np.ndarray,
    out_ry: np.ndarray,
    out_rin: np.ndarray,
    out_eidx_start: np.ndarray,
    out_eidx_len: np.ndarray,
    edge_pool: np.ndarray,
    pool_ptr: np.ndarray,   # [n_items, n_epool, overflow_flag]
) -> tuple[float, int]:
    if pool_ptr[2] != 0 or cnt == 0:
        return 0.0, 1

    scale = 1 << depth
    w = (dom_maxx - dom_minx) / scale
    h = (dom_maxy - dom_miny) / scale
    x0 = dom_minx + cx * w
    x1 = x0 + w
    y0 = dom_miny + cy * h
    y1 = y0 + h

    if x1 < p_minx - 1e-11 or x0 > p_maxx + 1e-11 or y1 < p_miny - 1e-11 or y0 > p_maxy + 1e-11:
        return 0.0, 1

    # Filter edges in-place onto edge_stack[local_start : local_start + n_edges] (zero heap allocation!)
    local_start = pe_start + pe_len
    if local_start + pe_len > stack_cap:
        pool_ptr[2] = 1
        return 0.0, 1
    n_edges = 0
    for i in range(pe_start, pe_start + pe_len):
        eid = edge_stack[i]
        if _seg_intersects_aabb(
            poly_edges[eid, 0], poly_edges[eid, 1], poly_edges[eid, 2], poly_edges[eid, 3],
            x0, y0, x1, y1,
        ):
            edge_stack[local_start + n_edges] = eid
            n_edges += 1

    if n_edges == 0:
        mx = 0.5 * (x0 + x1)
        my = 0.5 * (y0 + y1)
        inside = _parity_from_ref_local(
            mx, my, par_rx, par_ry, par_rin, par_safe, poly_edges, edge_stack, pe_start, pe_len
        )
        if inside < 0:
            inside = pip_exact_halfopen(mx, my, poly_edges)
        if inside == 0:
            return 0.0, 1
        idx = int(pool_ptr[0])
        if idx >= cap_items:
            pool_ptr[2] = 1
            return 0.0, 1
        out_kind[idx] = 0
        out_depth[idx] = depth
        out_cx[idx] = cx
        out_cy[idx] = cy
        out_lo[idx] = lo_key
        out_hi[idx] = hi_key
        out_rx[idx] = 0.0
        out_ry[idx] = 0.0
        out_rin[idx] = 0
        out_eidx_start[idx] = 0
        out_eidx_len[idx] = 0
        pool_ptr[0] = idx + 1
        return c_int * float(n_act), 1

    if stack_d == 0:
        cur_rx, cur_ry, cur_rin, cur_safe = par_rx, par_ry, par_rin, par_safe
    else:
        cur_rx, cur_ry, cur_rin, cur_safe = _pick_ref_point_local(
            x0, y0, x1, y1,
            poly_edges, edge_stack, local_start, n_edges,
            par_rx, par_ry, par_rin, par_safe, pe_start, pe_len,
        )

    node_split_cost = c_split + float(n_act) * c_split_part
    node_cell_cost = c_cell + float(n_act) * c_cell_part
    scan_cost = float(cnt) * (c_pt + c_pip * float(n_edges))
    leaf_cost = scan_cost + node_cell_cost
    if depth >= eff_max_depth or scan_cost <= node_split_cost:
        idx = int(pool_ptr[0])
        ep = int(pool_ptr[1])
        if idx >= cap_items or ep + n_edges > cap_edges:
            pool_ptr[2] = 1
            return 0.0, 1
        out_kind[idx] = 1
        out_depth[idx] = depth
        out_cx[idx] = cx
        out_cy[idx] = cy
        out_lo[idx] = lo_key
        out_hi[idx] = hi_key
        out_rx[idx] = cur_rx
        out_ry[idx] = cur_ry
        out_rin[idx] = cur_rin
        out_eidx_start[idx] = ep
        out_eidx_len[idx] = n_edges
        for k in range(n_edges):
            edge_pool[ep + k] = edge_stack[local_start + k]
        pool_ptr[0] = idx + 1
        pool_ptr[1] = ep + n_edges
        return leaf_cost, 1

    q_span = (hi_key - lo_key) >> np.uint64(2)
    k1 = lo_key + q_span
    k2 = k1 + q_span
    k3 = k2 + q_span

    save_items = int(pool_ptr[0])
    save_ep = int(pool_ptr[1])
    children_cost = node_split_cost
    visited = 1

    if depth < dir_level:
        b1 = int(k1 >> np.uint64(shift_dir))
        b2 = int(k2 >> np.uint64(shift_dir))
        b3 = int(k3 >> np.uint64(shift_dir))
        for i in range(n_act):
            pid_p = act_pid[stack_d, i]
            q_mid[stack_d, i, 0] = act_a0[stack_d, i]
            q_mid[stack_d, i, 4] = act_a1[stack_d, i]
            q_mid[stack_d, i, 1] = pref_dir[pid_p, b1]
            q_mid[stack_d, i, 2] = pref_dir[pid_p, b2]
            q_mid[stack_d, i, 3] = pref_dir[pid_p, b3]
    else:
        for i in range(n_act):
            pid_p = act_pid[stack_d, i]
            a0 = act_a0[stack_d, i]
            a4 = act_a1[stack_d, i]
            q_mid[stack_d, i, 0] = a0
            q_mid[stack_d, i, 4] = a4
            ks = keys_list[pid_p]
            m2 = _lower_bound(ks, a0, a4, k2)
            m1 = _lower_bound(ks, a0, m2, k1)
            m3 = _lower_bound(ks, m2, a4, k3)
            q_mid[stack_d, i, 1] = m1
            q_mid[stack_d, i, 2] = m2
            q_mid[stack_d, i, 3] = m3

    pruned = False
    for child_i in range(4):
        dx = child_i >> 1
        dy = child_i & 1
        q, c_ori = child_hilbert_step(ori, dx, dy, mode)
        c_cx = (cx << 1) + dx
        c_cy = (cy << 1) + dy
        c_lo = lo_key + np.uint64(q) * q_span
        c_hi = c_lo + q_span
        c_cnt = 0
        c_n_act = 0
        for i in range(n_act):
            s_q = q_mid[stack_d, i, q]
            e_q = q_mid[stack_d, i, q + 1]
            diff = e_q - s_q
            if diff > 0:
                act_pid[stack_d + 1, c_n_act] = act_pid[stack_d, i]
                act_a0[stack_d + 1, c_n_act] = s_q
                act_a1[stack_d + 1, c_n_act] = e_q
                c_n_act += 1
                c_cnt += diff
        if c_cnt == 0:
            visited += 1
            continue
        cc, v = _dp_multi_recurse(
            depth + 1,
            stack_d + 1,
            c_ori,
            c_cx,
            c_cy,
            c_lo,
            c_hi,
            c_cnt,
            c_n_act,
            local_start,
            n_edges,
            cur_rx,
            cur_ry,
            cur_rin,
            cur_safe,
            p_minx,
            p_miny,
            p_maxx,
            p_maxy,
            poly_edges,
            keys_list,
            pref_dir,
            dir_level,
            shift_dir,
            dom_minx,
            dom_miny,
            dom_maxx,
            dom_maxy,
            level,
            mode,
            eff_max_depth,
            c_int,
            c_split,
            c_pt,
            c_pip,
            c_cell,
            c_split_part,
            c_cell_part,
            cap_items,
            cap_edges,
            stack_cap,
            edge_stack,
            act_pid,
            act_a0,
            act_a1,
            q_mid,
            out_kind,
            out_depth,
            out_cx,
            out_cy,
            out_lo,
            out_hi,
            out_rx,
            out_ry,
            out_rin,
            out_eidx_start,
            out_eidx_len,
            edge_pool,
            pool_ptr,
        )
        visited += v
        if pool_ptr[2] != 0:
            return 0.0, visited
        children_cost += cc
        if children_cost >= leaf_cost:
            pruned = True
            break

    if pruned or leaf_cost <= children_cost:
        if save_items >= cap_items or save_ep + n_edges > cap_edges:
            pool_ptr[2] = 1
            return 0.0, visited
        pool_ptr[0] = save_items + 1
        pool_ptr[1] = save_ep + n_edges
        out_kind[save_items] = 1
        out_depth[save_items] = depth
        out_cx[save_items] = cx
        out_cy[save_items] = cy
        out_lo[save_items] = lo_key
        out_hi[save_items] = hi_key
        out_rx[save_items] = cur_rx
        out_ry[save_items] = cur_ry
        out_rin[save_items] = cur_rin
        out_eidx_start[save_items] = save_ep
        out_eidx_len[save_items] = n_edges
        for k in range(n_edges):
            edge_pool[save_ep + k] = edge_stack[local_start + k]
        return leaf_cost, visited

    return children_cost, visited


@njit(nogil=True)
def _cover_one(
    p_minx: float,
    p_miny: float,
    p_maxx: float,
    p_maxy: float,
    poly_edges: np.ndarray,
    keys_list,
    pref_dir: np.ndarray,
    dir_level: int,
    shift_dir: int,
    dom_minx: float,
    dom_miny: float,
    dom_maxx: float,
    dom_maxy: float,
    level: int,
    mode: int,
    max_depth: int,
    c_int: float,
    c_split: float,
    c_pt: float,
    c_pip: float,
    c_cell: float,
    c_split_part: float,
    c_cell_part: float,
    cap_items: int,
    cap_edges: int,
    stack_cap: int,
    edge_stack: np.ndarray,
    act_pid: np.ndarray,
    act_a0: np.ndarray,
    act_a1: np.ndarray,
    q_mid: np.ndarray,
    out_kind: np.ndarray,
    out_depth: np.ndarray,
    out_cx: np.ndarray,
    out_cy: np.ndarray,
    out_lo: np.ndarray,
    out_hi: np.ndarray,
    out_rx: np.ndarray,
    out_ry: np.ndarray,
    out_rin: np.ndarray,
    out_eidx_start: np.ndarray,
    out_eidx_len: np.ndarray,
    edge_pool: np.ndarray,
    pool_ptr: np.ndarray,
    tmp_int_lo: np.ndarray,
    tmp_int_hi: np.ndarray,
    res_int_lo: np.ndarray,
    res_int_hi: np.ndarray,
    res_b_lo: np.ndarray,
    res_b_hi: np.ndarray,
    res_b_rx: np.ndarray,
    res_b_ry: np.ndarray,
    res_b_rin: np.ndarray,
    res_b_el: np.ndarray,
    res_b_edges: np.ndarray,
) -> tuple[int, int, int, int, float, int, int]:
    """
    Cover a single polygon across all selected partitions in Numba without Python GIL.
    Returns (n_int, n_bnd, n_edge_out, nodes_visited, pred_cost, raw_int_cells, overflow_flag).
    """
    n_pe = poly_edges.shape[0]
    n_p = len(keys_list)
    if n_pe == 0 or n_p == 0:
        return 0, 0, 0, 0, 0.0, 0, 0
    if p_maxx < dom_minx or p_minx > dom_maxx or p_maxy < dom_miny or p_miny > dom_maxy:
        return 0, 0, 0, 0, 0.0, 0, 0

    eff_max_depth = max_depth if max_depth < level else level
    start_depth = 0
    start_cx = 0
    start_cy = 0
    dx_dom = dom_maxx - dom_minx
    dy_dom = dom_maxy - dom_miny
    c0 = p_minx if p_minx > dom_minx else dom_minx
    c1 = p_maxx if p_maxx < dom_maxx else dom_maxx
    r0 = p_miny if p_miny > dom_miny else dom_miny
    r1 = p_maxy if p_maxy < dom_maxy else dom_maxy
    for d in range(1, eff_max_depth + 1):
        scale = 1 << d
        cw = dx_dom / scale
        ch = dy_dom / scale
        ix0 = int(math.floor((c0 - dom_minx) / cw))
        ix1 = int(math.floor((c1 - dom_minx - 1e-15) / cw))
        iy0 = int(math.floor((r0 - dom_miny) / ch))
        iy1 = int(math.floor((r1 - dom_miny - 1e-15) / ch))
        if 0 <= ix0 and ix0 == ix1 and ix1 < scale and 0 <= iy0 and iy0 == iy1 and iy1 < scale:
            start_depth = d
            start_cx = ix0
            start_cy = iy0
        else:
            break

    if n_pe > stack_cap:
        return 0, 0, 0, 0, 0.0, 0, 1
    for i in range(n_pe):
        edge_stack[i] = i

    root_lo, root_hi, root_ori = cell_key_range_and_ori(start_depth, start_cx, start_cy, level, mode)
    root_cnt = 0
    root_n_act = 0
    if start_depth <= dir_level:
        c_lo = int(root_lo >> np.uint64(shift_dir))
        c_hi = int(root_hi >> np.uint64(shift_dir))
        for p in range(n_p):
            a0 = pref_dir[p, c_lo]
            a1 = pref_dir[p, c_hi]
            if a1 > a0:
                act_pid[0, root_n_act] = p
                act_a0[0, root_n_act] = a0
                act_a1[0, root_n_act] = a1
                root_n_act += 1
                root_cnt += a1 - a0
    else:
        c_b = int(root_lo >> np.uint64(shift_dir))
        for p in range(n_p):
            b0 = pref_dir[p, c_b]
            b1 = pref_dir[p, c_b + 1]
            if b1 > b0:
                ks = keys_list[p]
                a0 = _lower_bound(ks, b0, b1, root_lo)
                a1 = _lower_bound(ks, a0, b1, root_hi)
                if a1 > a0:
                    act_pid[0, root_n_act] = p
                    act_a0[0, root_n_act] = a0
                    act_a1[0, root_n_act] = a1
                    root_n_act += 1
                    root_cnt += a1 - a0

    if root_cnt == 0:
        return 0, 0, 0, 1, 0.0, 0, 0

    r_sc = 1 << start_depth
    r_cw = dx_dom / r_sc
    r_ch = dy_dom / r_sc
    rx0 = dom_minx + start_cx * r_cw
    rx1 = rx0 + r_cw
    ry0 = dom_miny + start_cy * r_ch
    ry1 = ry0 + r_ch
    if rx0 < p_minx - 1e-11 or ry0 < p_miny - 1e-11:
        root_rx = rx0
        root_ry = ry0
        root_rin = 0
        root_safe = 1
    elif rx1 > p_maxx + 1e-11:
        root_rx = rx1
        root_ry = ry0
        root_rin = 0
        root_safe = 1
    elif ry1 > p_maxy + 1e-11:
        root_rx = rx0
        root_ry = ry1
        root_rin = 0
        root_safe = 1
    else:
        root_rx, root_ry, root_rin, root_safe = _pick_root_ref(rx0, ry0, rx1, ry1, poly_edges)

    pool_ptr[0] = 0
    pool_ptr[1] = 0
    pool_ptr[2] = 0

    pred_cost, visited = _dp_multi_recurse(
        start_depth,
        0,
        root_ori,
        start_cx,
        start_cy,
        root_lo,
        root_hi,
        root_cnt,
        root_n_act,
        0,
        n_pe,
        root_rx,
        root_ry,
        root_rin,
        root_safe,
        p_minx,
        p_miny,
        p_maxx,
        p_maxy,
        poly_edges,
        keys_list,
        pref_dir,
        dir_level,
        shift_dir,
        dom_minx,
        dom_miny,
        dom_maxx,
        dom_maxy,
        level,
        mode,
        eff_max_depth,
        c_int,
        c_split,
        c_pt,
        c_pip,
        c_cell,
        c_split_part,
        c_cell_part,
        cap_items,
        cap_edges,
        stack_cap,
        edge_stack,
        act_pid,
        act_a0,
        act_a1,
        q_mid,
        out_kind,
        out_depth,
        out_cx,
        out_cy,
        out_lo,
        out_hi,
        out_rx,
        out_ry,
        out_rin,
        out_eidx_start,
        out_eidx_len,
        edge_pool,
        pool_ptr,
    )
    if pool_ptr[2] != 0:
        return 0, 0, 0, visited, 0.0, 0, 1

    n_items = int(pool_ptr[0])
    n_raw_int = 0
    n_bnd = 0
    ep_out = 0

    for idx in range(n_items):
        if out_kind[idx] == 0:
            tmp_int_lo[n_raw_int] = out_lo[idx]
            tmp_int_hi[n_raw_int] = out_hi[idx]
            n_raw_int += 1
        else:
            es = int(out_eidx_start[idx])
            el = int(out_eidx_len[idx])
            if ep_out + el > cap_edges or n_bnd >= cap_items:
                return 0, 0, 0, visited, 0.0, 0, 1
            res_b_lo[n_bnd] = out_lo[idx]
            res_b_hi[n_bnd] = out_hi[idx]
            res_b_rx[n_bnd] = out_rx[idx]
            res_b_ry[n_bnd] = out_ry[idx]
            res_b_rin[n_bnd] = out_rin[idx]
            res_b_el[n_bnd] = el
            for k in range(el):
                eid = edge_pool[es + k]
                res_b_edges[ep_out + k, 0] = poly_edges[eid, 0]
                res_b_edges[ep_out + k, 1] = poly_edges[eid, 1]
                res_b_edges[ep_out + k, 2] = poly_edges[eid, 2]
                res_b_edges[ep_out + k, 3] = poly_edges[eid, 3]
            ep_out += el
            n_bnd += 1

    n_int = 0
    if n_raw_int > 0:
        ord_i = np.argsort(tmp_int_lo[:n_raw_int])
        cur_lo = tmp_int_lo[ord_i[0]]
        cur_hi = tmp_int_hi[ord_i[0]]
        for k in range(1, n_raw_int):
            lo_k = tmp_int_lo[ord_i[k]]
            hi_k = tmp_int_hi[ord_i[k]]
            if lo_k <= cur_hi:
                if hi_k > cur_hi:
                    cur_hi = hi_k
            else:
                res_int_lo[n_int] = cur_lo
                res_int_hi[n_int] = cur_hi
                n_int += 1
                cur_lo = lo_k
                cur_hi = hi_k
        res_int_lo[n_int] = cur_lo
        res_int_hi[n_int] = cur_hi
        n_int += 1

    return n_int, n_bnd, ep_out, visited, pred_cost, n_raw_int, 0


@njit(nogil=True)
def _cover_chunk(
    p_start: int,
    p_end: int,
    poly_order: np.ndarray,
    edges_all: np.ndarray,
    poly_edge_off: np.ndarray,
    bounds: np.ndarray,
    keys_list,
    pref_dir: np.ndarray,
    dir_level: int,
    shift_dir: int,
    dom_minx: float,
    dom_miny: float,
    dom_maxx: float,
    dom_maxy: float,
    level: int,
    mode: int,
    max_depth: int,
    c_int: float,
    c_split: float,
    c_pt: float,
    c_pip: float,
    c_cell: float,
    c_split_part: float,
    c_cell_part: float,
    cap_items: int,
    cap_edges: int,
    stack_cap: int,
    edge_stack: np.ndarray,
    act_pid: np.ndarray,
    act_a0: np.ndarray,
    act_a1: np.ndarray,
    q_mid: np.ndarray,
    out_kind: np.ndarray,
    out_depth: np.ndarray,
    out_cx: np.ndarray,
    out_cy: np.ndarray,
    out_lo: np.ndarray,
    out_hi: np.ndarray,
    out_rx: np.ndarray,
    out_ry: np.ndarray,
    out_rin: np.ndarray,
    out_eidx_start: np.ndarray,
    out_eidx_len: np.ndarray,
    edge_pool: np.ndarray,
    pool_ptr: np.ndarray,
    tmp_int_lo: np.ndarray,
    tmp_int_hi: np.ndarray,
    res_int_lo: np.ndarray,
    res_int_hi: np.ndarray,
    res_b_lo: np.ndarray,
    res_b_hi: np.ndarray,
    res_b_rx: np.ndarray,
    res_b_ry: np.ndarray,
    res_b_rin: np.ndarray,
    res_b_el: np.ndarray,
    res_b_edges: np.ndarray,
    out_cap_i: int,
    out_cap_b: int,
    out_cap_e: int,
    c_int_lo: np.ndarray,
    c_int_hi: np.ndarray,
    c_int_poly: np.ndarray,
    c_b_lo: np.ndarray,
    c_b_hi: np.ndarray,
    c_b_poly: np.ndarray,
    c_b_rx: np.ndarray,
    c_b_ry: np.ndarray,
    c_b_rin: np.ndarray,
    c_b_el: np.ndarray,
    c_b_edges: np.ndarray,
) -> tuple[int, int, int, int, int, float, int, int]:
    cur_i = 0
    cur_b = 0
    cur_e = 0
    nodes_sum = 0
    cost_sum = 0.0
    raw_int_sum = 0
    for pos in range(p_start, p_end):
        pid = int(poly_order[pos])
        es = int(poly_edge_off[pid])
        ee = int(poly_edge_off[pid + 1])
        if ee <= es:
            continue
        p_edges = edges_all[es:ee]
        n_int, n_bnd, n_eout, vis, pcost, r_int, ovf = _cover_one(
            bounds[pid, 0], bounds[pid, 1], bounds[pid, 2], bounds[pid, 3],
            p_edges,
            keys_list, pref_dir, dir_level, shift_dir,
            dom_minx, dom_miny, dom_maxx, dom_maxy,
            level, mode, max_depth,
            c_int, c_split, c_pt, c_pip, c_cell, c_split_part, c_cell_part,
            cap_items, cap_edges, stack_cap,
            edge_stack, act_pid, act_a0, act_a1, q_mid,
            out_kind, out_depth, out_cx, out_cy,
            out_lo, out_hi, out_rx, out_ry, out_rin,
            out_eidx_start, out_eidx_len,
            edge_pool, pool_ptr,
            tmp_int_lo, tmp_int_hi,
            res_int_lo, res_int_hi,
            res_b_lo, res_b_hi, res_b_rx, res_b_ry,
            res_b_rin, res_b_el, res_b_edges,
        )
        if ovf != 0:
            return pos, cur_i, cur_b, cur_e, nodes_sum, cost_sum, raw_int_sum, 1
        if cur_i + n_int > out_cap_i or cur_b + n_bnd > out_cap_b or cur_e + n_eout > out_cap_e:
            return pos, cur_i, cur_b, cur_e, nodes_sum, cost_sum, raw_int_sum, 2

        nodes_sum += vis
        cost_sum += pcost
        raw_int_sum += r_int
        for k in range(n_int):
            c_int_lo[cur_i + k] = res_int_lo[k]
            c_int_hi[cur_i + k] = res_int_hi[k]
            c_int_poly[cur_i + k] = pid
        cur_i += n_int
        for k in range(n_bnd):
            c_b_lo[cur_b + k] = res_b_lo[k]
            c_b_hi[cur_b + k] = res_b_hi[k]
            c_b_poly[cur_b + k] = pid
            c_b_rx[cur_b + k] = res_b_rx[k]
            c_b_ry[cur_b + k] = res_b_ry[k]
            c_b_rin[cur_b + k] = res_b_rin[k]
            c_b_el[cur_b + k] = res_b_el[k]
        cur_b += n_bnd
        for k in range(n_eout):
            c_b_edges[cur_e + k, 0] = res_b_edges[k, 0]
            c_b_edges[cur_e + k, 1] = res_b_edges[k, 1]
            c_b_edges[cur_e + k, 2] = res_b_edges[k, 2]
            c_b_edges[cur_e + k, 3] = res_b_edges[k, 3]
        cur_e += n_eout
    return p_end, cur_i, cur_b, cur_e, nodes_sum, cost_sum, raw_int_sum, 0


class _WorkerScratch:
    def __init__(self, cap_items: int, cap_edges: int, n_parts: int, max_depth: int):
        self.n_parts = max(1, int(n_parts))
        self.max_depth = int(max_depth)
        self.hp_d = None
        self.realloc(cap_items, cap_edges)
        self.grow_chunk_out(max(int(cap_items), 16), max(int(cap_items), 16), max(int(cap_edges), 64))

    def realloc(self, cap_items: int, cap_edges: int) -> None:
        self.cap_items = int(cap_items)
        self.cap_edges = int(cap_edges)
        self.stack_cap = int(cap_edges)
        d_rows = self.max_depth + 3
        self.edge_stack = np.empty(self.stack_cap, dtype=np.int32)
        self.act_pid = np.empty((d_rows, self.n_parts), dtype=np.int32)
        self.act_a0 = np.empty((d_rows, self.n_parts), dtype=np.int64)
        self.act_a1 = np.empty((d_rows, self.n_parts), dtype=np.int64)
        self.q_mid = np.empty((d_rows, self.n_parts, 5), dtype=np.int64)
        self.out_kind = np.empty(self.cap_items, dtype=np.int8)
        self.out_depth = np.empty(self.cap_items, dtype=np.int32)
        self.out_cx = np.empty(self.cap_items, dtype=np.int64)
        self.out_cy = np.empty(self.cap_items, dtype=np.int64)
        self.out_lo = np.empty(self.cap_items, dtype=np.uint64)
        self.out_hi = np.empty(self.cap_items, dtype=np.uint64)
        self.out_rx = np.empty(self.cap_items, dtype=np.float64)
        self.out_ry = np.empty(self.cap_items, dtype=np.float64)
        self.out_rin = np.empty(self.cap_items, dtype=np.int32)
        self.out_eidx_start = np.empty(self.cap_items, dtype=np.int64)
        self.out_eidx_len = np.empty(self.cap_items, dtype=np.int32)
        self.edge_pool = np.empty(self.cap_edges, dtype=np.int32)
        self.pool_ptr = np.zeros(3, dtype=np.int64)
        self.tmp_int_lo = np.empty(self.cap_items, dtype=np.uint64)
        self.tmp_int_hi = np.empty(self.cap_items, dtype=np.uint64)
        self.res_int_lo = np.empty(self.cap_items, dtype=np.uint64)
        self.res_int_hi = np.empty(self.cap_items, dtype=np.uint64)
        self.res_b_lo = np.empty(self.cap_items, dtype=np.uint64)
        self.res_b_hi = np.empty(self.cap_items, dtype=np.uint64)
        self.res_b_rx = np.empty(self.cap_items, dtype=np.float64)
        self.res_b_ry = np.empty(self.cap_items, dtype=np.float64)
        self.res_b_rin = np.empty(self.cap_items, dtype=np.int32)
        self.res_b_el = np.empty(self.cap_items, dtype=np.int32)
        self.res_b_edges = np.empty((self.cap_edges, 4), dtype=np.float64)
        if getattr(self, "hp_d", None) is not None:
            self._alloc_mc_heap()

    def _alloc_mc_heap(self) -> None:
        self.hp_d = np.empty(self.cap_items, dtype=np.int32)
        self.hp_cx = np.empty(self.cap_items, dtype=np.int64)
        self.hp_cy = np.empty(self.cap_items, dtype=np.int64)
        self.hp_es = np.empty(self.cap_items, dtype=np.int64)
        self.hp_el = np.empty(self.cap_items, dtype=np.int32)
        self.hp_rx = np.empty(self.cap_items, dtype=np.float64)
        self.hp_ry = np.empty(self.cap_items, dtype=np.float64)
        self.hp_rin = np.empty(self.cap_items, dtype=np.int32)
        self.hp_safe = np.empty(self.cap_items, dtype=np.int8)
        self.hp_seq = np.empty(self.cap_items, dtype=np.int64)
        self.ch_kind = np.empty(4, dtype=np.int8)
        self.ch_d = np.empty(4, dtype=np.int32)
        self.ch_cx = np.empty(4, dtype=np.int64)
        self.ch_cy = np.empty(4, dtype=np.int64)
        self.ch_es = np.empty(4, dtype=np.int64)
        self.ch_el = np.empty(4, dtype=np.int32)
        self.ch_rx = np.empty(4, dtype=np.float64)
        self.ch_ry = np.empty(4, dtype=np.float64)
        self.ch_rin = np.empty(4, dtype=np.int32)
        self.ch_safe = np.empty(4, dtype=np.int8)

    def ensure_mc(self) -> None:
        if getattr(self, "hp_d", None) is None:
            self._alloc_mc_heap()

    def grow_chunk_out(self, cap_i: int, cap_b: int, cap_e: int) -> None:
        self.chunk_cap_i = int(cap_i)
        self.chunk_cap_b = int(cap_b)
        self.chunk_cap_e = int(cap_e)
        self.c_int_lo = np.empty(self.chunk_cap_i, dtype=np.uint64)
        self.c_int_hi = np.empty(self.chunk_cap_i, dtype=np.uint64)
        self.c_int_poly = np.empty(self.chunk_cap_i, dtype=np.int32)
        self.c_b_lo = np.empty(self.chunk_cap_b, dtype=np.uint64)
        self.c_b_hi = np.empty(self.chunk_cap_b, dtype=np.uint64)
        self.c_b_poly = np.empty(self.chunk_cap_b, dtype=np.int32)
        self.c_b_rx = np.empty(self.chunk_cap_b, dtype=np.float64)
        self.c_b_ry = np.empty(self.chunk_cap_b, dtype=np.float64)
        self.c_b_rin = np.empty(self.chunk_cap_b, dtype=np.int32)
        self.c_b_el = np.empty(self.chunk_cap_b, dtype=np.int32)
        self.c_b_edges = np.empty((self.chunk_cap_e, 4), dtype=np.float64)


_SCRATCH_POOL: dict[tuple[int, int], list[_WorkerScratch]] = {}


def _acquire_worker_scratches(
    count: int,
    init_cap_i: int,
    init_cap_e: int,
    n_parts: int,
    max_depth: int,
) -> list[_WorkerScratch]:
    use_pool = (init_cap_i == 65536 and init_cap_e == (1 << 20))
    if not use_pool:
        return [_WorkerScratch(init_cap_i, init_cap_e, n_parts, max_depth) for _ in range(count)]
    key = (n_parts, max_depth)
    pool = _SCRATCH_POOL.setdefault(key, [])
    out: list[_WorkerScratch] = []
    while len(out) < count and pool:
        out.append(pool.pop())
    while len(out) < count:
        out.append(_WorkerScratch(init_cap_i, init_cap_e, n_parts, max_depth))
    return out


def _release_worker_scratches(
    sc_list: list[_WorkerScratch],
    init_cap_i: int,
    init_cap_e: int,
    n_parts: int,
    max_depth: int,
) -> None:
    if init_cap_i == 65536 and init_cap_e == (1 << 20):
        pool = _SCRATCH_POOL.setdefault((n_parts, max_depth), [])
        for sc in sc_list:
            if len(pool) >= 16:
                break
            pool.append(sc)


def build_partition_typed_lists(parts: list):
    """Wrap active partition keys and fence_keys into numba.typed.List objects."""
    ro_u64 = types.Array(types.uint64, 1, "C", readonly=True)
    kl = NumbaList.empty_list(ro_u64)
    fl = NumbaList.empty_list(ro_u64)
    for part in parts:
        if part.n_rows > 0:
            kl.append(np.ascontiguousarray(part.keys, dtype=np.uint64))
            fl.append(np.ascontiguousarray(part.fence_keys, dtype=np.uint64))
    return kl, fl


def _order_polys_sfc(
    polyset: PreparedPolySet,
    dom_minx: float,
    dom_miny: float,
    dom_maxx: float,
    dom_maxy: float,
    level: int,
    mode: int,
) -> np.ndarray:
    n_polys = polyset.n_polys
    if n_polys < 256:
        return np.arange(n_polys, dtype=np.int32)
    bnds = polyset.bounds
    valid_b = np.all(np.isfinite(bnds), axis=1) & (bnds[:, 0] <= bnds[:, 2]) & (bnds[:, 1] <= bnds[:, 3])
    cx = np.where(valid_b, 0.5 * (bnds[:, 0] + bnds[:, 2]), dom_minx)
    cy = np.where(valid_b, 0.5 * (bnds[:, 1] + bnds[:, 3]), dom_miny)
    ord_lvl = min(16, int(level))
    pkeys = coords_to_keys(cx, cy, dom_minx, dom_miny, dom_maxx, dom_maxy, level=ord_lvl, mode=mode)
    return np.argsort(pkeys, kind="mergesort").astype(np.int32)


def cover_batch(
    polyset: PreparedPolySet,
    keys_list,
    fence_list,
    stride: int,
    bbox: tuple[float, float, float, float],
    level: int = DEFAULT_LEVEL,
    mode: int = 0,
    max_depth: int = 16,
    cp: CostParams | None = None,
    n_threads: int = 8,
    pref_dir: np.ndarray | None = None,
    dir_level: int = 8,
    order_polys_sfc: bool = False,
) -> FlatCovering:
    """Compute DP-optimal quadtree covering in parallel across polygons using GIL-free Numba kernels."""
    if cp is None:
        cp = CostParams()
    n_polys = polyset.n_polys
    n_parts = len(keys_list)
    if n_polys == 0 or n_parts == 0:
        return FlatCovering(
            int_lo=np.empty(0, dtype=np.uint64),
            int_hi=np.empty(0, dtype=np.uint64),
            int_poly=np.empty(0, dtype=np.int32),
            b_lo=np.empty(0, dtype=np.uint64),
            b_hi=np.empty(0, dtype=np.uint64),
            b_poly=np.empty(0, dtype=np.int32),
            b_rx=np.empty(0, dtype=np.float64),
            b_ry=np.empty(0, dtype=np.float64),
            b_rin=np.empty(0, dtype=np.int32),
            b_es=np.empty(0, dtype=np.int32),
            b_el=np.empty(0, dtype=np.int32),
            b_edges=np.empty((0, 4), dtype=np.float64),
            nodes_visited=0,
            pred_cost_sum=0.0,
            raw_interior_cells=0,
        )

    dom_minx, dom_miny, dom_maxx, dom_maxy = bbox
    c_int = float(cp.c_int)
    c_split_eff = float(cp.c_split_eff)
    if getattr(cp, "c_split_part", 0.0) > 0.0:
        c_split_part = float(cp.c_split_part)
        c_split_base = (
            float(cp.c_split_base)
            if getattr(cp, "c_split_base", 0.0) > 0.0
            else max(c_split_eff - c_split_part, 0.0)
        )
    else:
        c_split_base = c_split_eff
        c_split_part = 0.0
    c_pip = float(cp.c_pip)
    c_pt = float(getattr(cp, "c_pt", 0.0))
    c_cell = float(cp.c_cell)
    c_cell_part = float(cp.c_cell_part) if getattr(cp, "c_cell_part", 0.0) > 0.0 else 0.0
    c_poly_base = float(getattr(cp, "c_poly_base", 0.0))
    c_poly_part = float(getattr(cp, "c_poly_part", 0.0))

    if pref_dir is None:
        pref_dir, eff_dir = build_partition_prefix_dir(keys_list, fence_list, stride, level=level, dir_level=dir_level)
    else:
        eff_dir = max(0, min(int(dir_level), int(level)))
    shift_dir = 2 * (int(level) - eff_dir)
    if order_polys_sfc:
        poly_order = _order_polys_sfc(polyset, dom_minx, dom_miny, dom_maxx, dom_maxy, level, mode)
    else:
        poly_order = np.arange(n_polys, dtype=np.int32)

    def _run_chunk(p_start: int, p_end: int, scratch: _WorkerScratch):
        il_list, ih_list, ip_list = [], [], []
        bl_list, bh_list, bp_list = [], [], []
        brx_list, bry_list, brin_list, bel_list, bed_list = [], [], [], [], []
        nodes_sum = 0
        cost_sum = 0.0
        raw_int_sum = 0

        cur_pid = p_start
        ovf1_streak = 0
        while cur_pid < p_end:
            next_pid, cur_i, cur_b, cur_e, ns, cs, ri, ovf_code = _cover_chunk(
                cur_pid, p_end, poly_order,
                polyset.edges_all, polyset.poly_edge_off, polyset.bounds,
                keys_list, pref_dir, eff_dir, shift_dir,
                dom_minx, dom_miny, dom_maxx, dom_maxy,
                level, mode, max_depth,
                c_int, c_split_base, c_pt, c_pip, c_cell, c_split_part, c_cell_part,
                scratch.cap_items, scratch.cap_edges, scratch.stack_cap,
                scratch.edge_stack, scratch.act_pid, scratch.act_a0, scratch.act_a1, scratch.q_mid,
                scratch.out_kind, scratch.out_depth, scratch.out_cx, scratch.out_cy,
                scratch.out_lo, scratch.out_hi, scratch.out_rx, scratch.out_ry, scratch.out_rin,
                scratch.out_eidx_start, scratch.out_eidx_len,
                scratch.edge_pool, scratch.pool_ptr,
                scratch.tmp_int_lo, scratch.tmp_int_hi,
                scratch.res_int_lo, scratch.res_int_hi,
                scratch.res_b_lo, scratch.res_b_hi, scratch.res_b_rx, scratch.res_b_ry,
                scratch.res_b_rin, scratch.res_b_el, scratch.res_b_edges,
                scratch.chunk_cap_i, scratch.chunk_cap_b, scratch.chunk_cap_e,
                scratch.c_int_lo, scratch.c_int_hi, scratch.c_int_poly,
                scratch.c_b_lo, scratch.c_b_hi, scratch.c_b_poly,
                scratch.c_b_rx, scratch.c_b_ry, scratch.c_b_rin, scratch.c_b_el, scratch.c_b_edges,
            )
            nodes_sum += int(ns)
            cost_sum += float(cs)
            raw_int_sum += int(ri)
            if cur_i > 0:
                il_list.append(scratch.c_int_lo[:cur_i].copy())
                ih_list.append(scratch.c_int_hi[:cur_i].copy())
                ip_list.append(scratch.c_int_poly[:cur_i].copy())
            if cur_b > 0:
                bl_list.append(scratch.c_b_lo[:cur_b].copy())
                bh_list.append(scratch.c_b_hi[:cur_b].copy())
                bp_list.append(scratch.c_b_poly[:cur_b].copy())
                brx_list.append(scratch.c_b_rx[:cur_b].copy())
                bry_list.append(scratch.c_b_ry[:cur_b].copy())
                brin_list.append(scratch.c_b_rin[:cur_b].copy())
                bel_list.append(scratch.c_b_el[:cur_b].copy())
            if cur_e > 0:
                bed_list.append(scratch.c_b_edges[:cur_e].copy())

            if ovf_code == 0:
                break
            elif ovf_code == 1:
                if next_pid == cur_pid:
                    ovf1_streak += 1
                    if ovf1_streak >= 16:
                        raise RuntimeError(
                            f"cover_batch scratch capacity overflow after retries on polygon {next_pid} "
                            f"(cap_items={scratch.cap_items}, cap_edges={scratch.cap_edges})"
                        )
                else:
                    ovf1_streak = 0
                scratch.realloc(scratch.cap_items * 2, scratch.cap_edges * 2)
            else:
                if (
                    (cur_i == 0 and cur_b == 0 and cur_e == 0)
                    or scratch.chunk_cap_i < scratch.cap_items
                    or scratch.chunk_cap_b < scratch.cap_items
                    or scratch.chunk_cap_e < scratch.cap_edges
                ):
                    scratch.grow_chunk_out(
                        max(scratch.chunk_cap_i * 2, scratch.cap_items),
                        max(scratch.chunk_cap_b * 2, scratch.cap_items),
                        max(scratch.chunk_cap_e * 2, scratch.cap_edges),
                    )
                ovf1_streak = 0
            cur_pid = next_pid

        return (
            il_list, ih_list, ip_list,
            bl_list, bh_list, bp_list,
            brx_list, bry_list, brin_list, bel_list, bed_list,
            nodes_sum, cost_sum, raw_int_sum,
        )

    init_cap_i = int(DEFAULT_CAP_ITEMS)
    init_cap_e = int(DEFAULT_CAP_EDGES)
    n_req_threads = max(1, int(n_threads))
    chunk_size = max(16, min(512, (n_polys + n_req_threads * 16 - 1) // (n_req_threads * 16)))
    ranges = [(s, min(n_polys, s + chunk_size)) for s in range(0, n_polys, chunk_size)]
    eff_threads = max(1, min(n_req_threads, len(ranges)))

    # Warm up Numba compilation on main thread before spawning parallel workers
    scratches = _acquire_worker_scratches(eff_threads, init_cap_i, init_cap_e, n_parts, max_depth)
    try:
        warm_scratch = scratches[0]
        _ = _cover_chunk(
            0, 0, np.empty(0, dtype=np.int32),
            np.empty((0, 4), dtype=np.float64),
            np.zeros(1, dtype=np.int64),
            np.zeros((0, 4), dtype=np.float64),
            keys_list, pref_dir, eff_dir, shift_dir,
            dom_minx, dom_miny, dom_maxx, dom_maxy,
            level, mode, max_depth,
            c_int, c_split_base, c_pt, c_pip, c_cell, c_split_part, c_cell_part,
            warm_scratch.cap_items, warm_scratch.cap_edges, warm_scratch.stack_cap,
            warm_scratch.edge_stack, warm_scratch.act_pid, warm_scratch.act_a0, warm_scratch.act_a1, warm_scratch.q_mid,
            warm_scratch.out_kind, warm_scratch.out_depth, warm_scratch.out_cx, warm_scratch.out_cy,
            warm_scratch.out_lo, warm_scratch.out_hi, warm_scratch.out_rx, warm_scratch.out_ry, warm_scratch.out_rin,
            warm_scratch.out_eidx_start, warm_scratch.out_eidx_len,
            warm_scratch.edge_pool, warm_scratch.pool_ptr,
            warm_scratch.tmp_int_lo, warm_scratch.tmp_int_hi,
            warm_scratch.res_int_lo, warm_scratch.res_int_hi,
            warm_scratch.res_b_lo, warm_scratch.res_b_hi, warm_scratch.res_b_rx, warm_scratch.res_b_ry,
            warm_scratch.res_b_rin, warm_scratch.res_b_el, warm_scratch.res_b_edges,
            warm_scratch.chunk_cap_i, warm_scratch.chunk_cap_b, warm_scratch.chunk_cap_e,
            warm_scratch.c_int_lo, warm_scratch.c_int_hi, warm_scratch.c_int_poly,
            warm_scratch.c_b_lo, warm_scratch.c_b_hi, warm_scratch.c_b_poly,
            warm_scratch.c_b_rx, warm_scratch.c_b_ry, warm_scratch.c_b_rin,
            warm_scratch.c_b_el, warm_scratch.c_b_edges,
        )

        if eff_threads == 1:
            chunk_results = [_run_chunk(s, e, warm_scratch) for s, e in ranges]
        else:
            import queue
            scratch_q: queue.SimpleQueue[_WorkerScratch] = queue.SimpleQueue()
            for sc in scratches:
                scratch_q.put(sc)

            def _worker(se: tuple[int, int]):
                sc = scratch_q.get()
                try:
                    return _run_chunk(se[0], se[1], sc)
                finally:
                    scratch_q.put(sc)

            with ThreadPoolExecutor(max_workers=eff_threads) as pool:
                chunk_results = list(pool.map(_worker, ranges))
    finally:
        _release_worker_scratches(scratches, init_cap_i, init_cap_e, n_parts, max_depth)

    all_il, all_ih, all_ip = [], [], []
    all_bl, all_bh, all_bp = [], [], []
    all_brx, all_bry, all_brin, all_bel, all_bed = [], [], [], [], []
    total_nodes = 0
    total_cost = 0.0
    total_raw_int = 0

    for res in chunk_results:
        il, ih, ip, bl, bh, bp, brx, bry, brin, bel, bed, ns, cs, ri = res
        all_il.extend(il)
        all_ih.extend(ih)
        all_ip.extend(ip)
        all_bl.extend(bl)
        all_bh.extend(bh)
        all_bp.extend(bp)
        all_brx.extend(brx)
        all_bry.extend(bry)
        all_brin.extend(brin)
        all_bel.extend(bel)
        all_bed.extend(bed)
        total_nodes += ns
        total_cost += cs
        total_raw_int += ri

    int_lo = np.concatenate(all_il) if all_il else np.empty(0, dtype=np.uint64)
    int_hi = np.concatenate(all_ih) if all_ih else np.empty(0, dtype=np.uint64)
    int_poly = np.concatenate(all_ip) if all_ip else np.empty(0, dtype=np.int32)
    b_lo = np.concatenate(all_bl) if all_bl else np.empty(0, dtype=np.uint64)
    b_hi = np.concatenate(all_bh) if all_bh else np.empty(0, dtype=np.uint64)
    b_poly = np.concatenate(all_bp) if all_bp else np.empty(0, dtype=np.int32)
    b_rx = np.concatenate(all_brx) if all_brx else np.empty(0, dtype=np.float64)
    b_ry = np.concatenate(all_bry) if all_bry else np.empty(0, dtype=np.float64)
    b_rin = np.concatenate(all_brin) if all_brin else np.empty(0, dtype=np.int32)
    b_el = np.concatenate(all_bel) if all_bel else np.empty(0, dtype=np.int32)
    b_edges = np.ascontiguousarray(np.vstack(all_bed), dtype=np.float64) if all_bed else np.empty((0, 4), dtype=np.float64)
    if len(b_el) > 0:
        b_es = np.empty(len(b_el), dtype=np.int32)
        b_es[0] = 0
        if len(b_el) > 1:
            np.cumsum(b_el[:-1], out=b_es[1:])
    else:
        b_es = np.empty(0, dtype=np.int32)

    if c_poly_base > 0.0:
        total_cost += float(n_polys) * (c_poly_base + float(n_parts) * c_poly_part)

    return FlatCovering(
        int_lo=int_lo,
        int_hi=int_hi,
        int_poly=int_poly,
        b_lo=b_lo,
        b_hi=b_hi,
        b_poly=b_poly,
        b_rx=b_rx,
        b_ry=b_ry,
        b_rin=b_rin,
        b_es=b_es,
        b_el=b_el,
        b_edges=b_edges,
        nodes_visited=total_nodes,
        pred_cost_sum=total_cost,
        raw_interior_cells=total_raw_int,
    )


@njit(nogil=True, inline="always")
def _hp_less(hp_d: np.ndarray, hp_seq: np.ndarray, a: int, b: int) -> bool:
    return (hp_d[a] < hp_d[b]) or (hp_d[a] == hp_d[b] and hp_seq[a] < hp_seq[b])


@njit(nogil=True, inline="always")
def _hp_swap(
    hp_d: np.ndarray,
    hp_cx: np.ndarray,
    hp_cy: np.ndarray,
    hp_es: np.ndarray,
    hp_el: np.ndarray,
    hp_rx: np.ndarray,
    hp_ry: np.ndarray,
    hp_rin: np.ndarray,
    hp_safe: np.ndarray,
    hp_seq: np.ndarray,
    a: int,
    b: int,
) -> None:
    hp_d[a], hp_d[b] = hp_d[b], hp_d[a]
    hp_cx[a], hp_cx[b] = hp_cx[b], hp_cx[a]
    hp_cy[a], hp_cy[b] = hp_cy[b], hp_cy[a]
    hp_es[a], hp_es[b] = hp_es[b], hp_es[a]
    hp_el[a], hp_el[b] = hp_el[b], hp_el[a]
    hp_rx[a], hp_rx[b] = hp_rx[b], hp_rx[a]
    hp_ry[a], hp_ry[b] = hp_ry[b], hp_ry[a]
    hp_rin[a], hp_rin[b] = hp_rin[b], hp_rin[a]
    hp_safe[a], hp_safe[b] = hp_safe[b], hp_safe[a]
    hp_seq[a], hp_seq[b] = hp_seq[b], hp_seq[a]


@njit(nogil=True)
def _max_cells_one(
    p_minx: float,
    p_miny: float,
    p_maxx: float,
    p_maxy: float,
    poly_edges: np.ndarray,
    keys_list,
    pref_dir: np.ndarray,
    dir_level: int,
    shift_dir: int,
    dom_minx: float,
    dom_miny: float,
    dom_maxx: float,
    dom_maxy: float,
    level: int,
    mode: int,
    max_cells: int,
    max_depth: int,
    cap_items: int,
    cap_edges: int,
    hp_d: np.ndarray,
    hp_cx: np.ndarray,
    hp_cy: np.ndarray,
    hp_es: np.ndarray,
    hp_el: np.ndarray,
    hp_rx: np.ndarray,
    hp_ry: np.ndarray,
    hp_rin: np.ndarray,
    hp_safe: np.ndarray,
    hp_seq: np.ndarray,
    ch_kind: np.ndarray,
    ch_d: np.ndarray,
    ch_cx: np.ndarray,
    ch_cy: np.ndarray,
    ch_es: np.ndarray,
    ch_el: np.ndarray,
    ch_rx: np.ndarray,
    ch_ry: np.ndarray,
    ch_rin: np.ndarray,
    ch_safe: np.ndarray,
    out_kind: np.ndarray,
    out_depth: np.ndarray,
    out_cx: np.ndarray,
    out_cy: np.ndarray,
    out_rx: np.ndarray,
    out_ry: np.ndarray,
    out_rin: np.ndarray,
    out_eidx_start: np.ndarray,
    out_eidx_len: np.ndarray,
    edge_pool: np.ndarray,
    tmp_int_lo: np.ndarray,
    tmp_int_hi: np.ndarray,
    res_int_lo: np.ndarray,
    res_int_hi: np.ndarray,
    res_b_lo: np.ndarray,
    res_b_hi: np.ndarray,
    res_b_rx: np.ndarray,
    res_b_ry: np.ndarray,
    res_b_rin: np.ndarray,
    res_b_el: np.ndarray,
    res_b_edges: np.ndarray,
) -> tuple[int, int, int, int, int, int]:
    """Compiled S2-style max-cells quadtree covering for one polygon across partitions."""
    n_pe = poly_edges.shape[0]
    n_p = len(keys_list)
    if n_pe == 0 or n_p == 0:
        return 0, 0, 0, 0, 0, 0
    if p_maxx < dom_minx or p_minx > dom_maxx or p_maxy < dom_miny or p_miny > dom_maxy:
        return 0, 0, 0, 0, 0, 0

    eff_max_depth = max_depth if max_depth < level else level
    dx_dom = dom_maxx - dom_minx
    dy_dom = dom_maxy - dom_miny

    if n_pe > cap_edges or cap_items < 8:
        return 0, 0, 0, 0, 0, 1

    r_el = 0
    for i in range(n_pe):
        if _seg_intersects_aabb(
            poly_edges[i, 0], poly_edges[i, 1], poly_edges[i, 2], poly_edges[i, 3],
            dom_minx, dom_miny, dom_maxx, dom_maxy,
        ):
            edge_pool[r_el] = i
            r_el += 1
    ep = r_el
    visited = 1
    n_leaves = 0

    if r_el == 0:
        inside = pip_exact_halfopen(0.5 * (dom_minx + dom_maxx), 0.5 * (dom_miny + dom_maxy), poly_edges)
        if inside == 0:
            return 0, 0, 0, visited, 0, 0
        out_kind[0] = 0
        out_depth[0] = 0
        out_cx[0] = 0
        out_cy[0] = 0
        out_rx[0] = 0.0
        out_ry[0] = 0.0
        out_rin[0] = 0
        out_eidx_start[0] = 0
        out_eidx_len[0] = 0
        n_leaves = 1
        heap_sz = 0
    else:
        r_rx, r_ry, r_rin, r_safe = _pick_root_ref(dom_minx, dom_miny, dom_maxx, dom_maxy, poly_edges)
        hp_d[0] = 0
        hp_cx[0] = 0
        hp_cy[0] = 0
        hp_es[0] = 0
        hp_el[0] = r_el
        hp_rx[0] = r_rx
        hp_ry[0] = r_ry
        hp_rin[0] = r_rin
        hp_safe[0] = np.int8(r_safe)
        hp_seq[0] = 0
        heap_sz = 1
        seq = 1

        while heap_sz > 0 and (heap_sz + n_leaves) < max_cells:
            d = int(hp_d[0])
            cx = int(hp_cx[0])
            cy = int(hp_cy[0])
            es = int(hp_es[0])
            el = int(hp_el[0])
            rx = float(hp_rx[0])
            ry = float(hp_ry[0])
            rin = int(hp_rin[0])
            safe = int(hp_safe[0])

            heap_sz -= 1
            if heap_sz > 0:
                hp_d[0] = hp_d[heap_sz]
                hp_cx[0] = hp_cx[heap_sz]
                hp_cy[0] = hp_cy[heap_sz]
                hp_es[0] = hp_es[heap_sz]
                hp_el[0] = hp_el[heap_sz]
                hp_rx[0] = hp_rx[heap_sz]
                hp_ry[0] = hp_ry[heap_sz]
                hp_rin[0] = hp_rin[heap_sz]
                hp_safe[0] = hp_safe[heap_sz]
                hp_seq[0] = hp_seq[heap_sz]
                idx_h = 0
                while True:
                    l_ch = (idx_h << 1) + 1
                    if l_ch >= heap_sz:
                        break
                    r_ch = l_ch + 1
                    best_ch = l_ch
                    if r_ch < heap_sz and _hp_less(hp_d, hp_seq, r_ch, l_ch):
                        best_ch = r_ch
                    if _hp_less(hp_d, hp_seq, best_ch, idx_h):
                        _hp_swap(hp_d, hp_cx, hp_cy, hp_es, hp_el, hp_rx, hp_ry, hp_rin, hp_safe, hp_seq, idx_h, best_ch)
                        idx_h = best_ch
                    else:
                        break

            if d >= eff_max_depth:
                if n_leaves >= cap_items:
                    return 0, 0, 0, visited, 0, 1
                out_kind[n_leaves] = 1
                out_depth[n_leaves] = d
                out_cx[n_leaves] = cx
                out_cy[n_leaves] = cy
                out_rx[n_leaves] = rx
                out_ry[n_leaves] = ry
                out_rin[n_leaves] = rin
                out_eidx_start[n_leaves] = es
                out_eidx_len[n_leaves] = el
                n_leaves += 1
                continue

            cd = d + 1
            sc = 1 << cd
            cw = dx_dom / sc
            ch_h = dy_dom / sc
            n_ch = 0
            for dx in range(2):
                ccx = (cx << 1) + dx
                x0 = dom_minx + ccx * cw
                x1 = x0 + cw
                for dy in range(2):
                    ccy = (cy << 1) + dy
                    y0 = dom_miny + ccy * ch_h
                    y1 = y0 + ch_h
                    visited += 1
                    if x1 < p_minx - 1e-11 or x0 > p_maxx + 1e-11 or y1 < p_miny - 1e-11 or y0 > p_maxy + 1e-11:
                        continue
                    if ep + el > cap_edges:
                        return 0, 0, 0, visited, 0, 1
                    c_el = 0
                    for k in range(es, es + el):
                        eid = edge_pool[k]
                        if _seg_intersects_aabb(
                            poly_edges[eid, 0], poly_edges[eid, 1], poly_edges[eid, 2], poly_edges[eid, 3],
                            x0, y0, x1, y1,
                        ):
                            edge_pool[ep + c_el] = eid
                            c_el += 1
                    if c_el == 0:
                        mx = 0.5 * (x0 + x1)
                        my = 0.5 * (y0 + y1)
                        ins = _parity_from_ref_local(mx, my, rx, ry, rin, safe, poly_edges, edge_pool, es, el)
                        if ins < 0:
                            ins = pip_exact_halfopen(mx, my, poly_edges)
                        if ins == 1:
                            ch_kind[n_ch] = 0
                            ch_d[n_ch] = cd
                            ch_cx[n_ch] = ccx
                            ch_cy[n_ch] = ccy
                            ch_es[n_ch] = 0
                            ch_el[n_ch] = 0
                            ch_rx[n_ch] = 0.0
                            ch_ry[n_ch] = 0.0
                            ch_rin[n_ch] = 0
                            ch_safe[n_ch] = 0
                            n_ch += 1
                    else:
                        c_es = ep
                        ep += c_el
                        crx, cry, crin, csafe = _pick_ref_point_local(
                            x0, y0, x1, y1,
                            poly_edges, edge_pool, c_es, c_el,
                            rx, ry, rin, safe, es, el,
                        )
                        ch_kind[n_ch] = 1
                        ch_d[n_ch] = cd
                        ch_cx[n_ch] = ccx
                        ch_cy[n_ch] = ccy
                        ch_es[n_ch] = c_es
                        ch_el[n_ch] = c_el
                        ch_rx[n_ch] = crx
                        ch_ry[n_ch] = cry
                        ch_rin[n_ch] = crin
                        ch_safe[n_ch] = np.int8(csafe)
                        n_ch += 1

            if heap_sz + n_leaves + n_ch > max_cells:
                if n_leaves >= cap_items:
                    return 0, 0, 0, visited, 0, 1
                out_kind[n_leaves] = 1
                out_depth[n_leaves] = d
                out_cx[n_leaves] = cx
                out_cy[n_leaves] = cy
                out_rx[n_leaves] = rx
                out_ry[n_leaves] = ry
                out_rin[n_leaves] = rin
                out_eidx_start[n_leaves] = es
                out_eidx_len[n_leaves] = el
                n_leaves += 1
                break

            for k in range(n_ch):
                if ch_kind[k] == 0:
                    if n_leaves >= cap_items:
                        return 0, 0, 0, visited, 0, 1
                    out_kind[n_leaves] = 0
                    out_depth[n_leaves] = ch_d[k]
                    out_cx[n_leaves] = ch_cx[k]
                    out_cy[n_leaves] = ch_cy[k]
                    out_rx[n_leaves] = 0.0
                    out_ry[n_leaves] = 0.0
                    out_rin[n_leaves] = 0
                    out_eidx_start[n_leaves] = 0
                    out_eidx_len[n_leaves] = 0
                    n_leaves += 1
                else:
                    if heap_sz >= cap_items:
                        return 0, 0, 0, visited, 0, 1
                    pos_h = heap_sz
                    heap_sz += 1
                    hp_d[pos_h] = ch_d[k]
                    hp_cx[pos_h] = ch_cx[k]
                    hp_cy[pos_h] = ch_cy[k]
                    hp_es[pos_h] = ch_es[k]
                    hp_el[pos_h] = ch_el[k]
                    hp_rx[pos_h] = ch_rx[k]
                    hp_ry[pos_h] = ch_ry[k]
                    hp_rin[pos_h] = ch_rin[k]
                    hp_safe[pos_h] = ch_safe[k]
                    hp_seq[pos_h] = seq
                    seq += 1
                    while pos_h > 0:
                        par_h = (pos_h - 1) >> 1
                        if _hp_less(hp_d, hp_seq, pos_h, par_h):
                            _hp_swap(hp_d, hp_cx, hp_cy, hp_es, hp_el, hp_rx, hp_ry, hp_rin, hp_safe, hp_seq, pos_h, par_h)
                            pos_h = par_h
                        else:
                            break

        for k in range(heap_sz):
            if n_leaves >= cap_items:
                return 0, 0, 0, visited, 0, 1
            out_kind[n_leaves] = 1
            out_depth[n_leaves] = hp_d[k]
            out_cx[n_leaves] = hp_cx[k]
            out_cy[n_leaves] = hp_cy[k]
            out_rx[n_leaves] = hp_rx[k]
            out_ry[n_leaves] = hp_ry[k]
            out_rin[n_leaves] = hp_rin[k]
            out_eidx_start[n_leaves] = hp_es[k]
            out_eidx_len[n_leaves] = hp_el[k]
            n_leaves += 1

    n_raw_int = 0
    n_bnd = 0
    ep_out = 0
    for idx in range(n_leaves):
        d_i = int(out_depth[idx])
        lo_k, hi_k = cell_key_range(d_i, out_cx[idx], out_cy[idx], level, mode)
        has_pts = False
        if d_i <= dir_level:
            c_lo = int(lo_k >> np.uint64(shift_dir))
            c_hi = int(hi_k >> np.uint64(shift_dir))
            for p in range(n_p):
                if pref_dir[p, c_hi] > pref_dir[p, c_lo]:
                    has_pts = True
                    break
        else:
            c_b = int(lo_k >> np.uint64(shift_dir))
            for p in range(n_p):
                b0 = pref_dir[p, c_b]
                b1 = pref_dir[p, c_b + 1]
                if b1 > b0:
                    ks = keys_list[p]
                    p0 = _lower_bound(ks, b0, b1, lo_k)
                    p1 = _lower_bound(ks, p0, b1, hi_k)
                    if p1 > p0:
                        has_pts = True
                        break
        if not has_pts:
            continue
        if out_kind[idx] == 0:
            tmp_int_lo[n_raw_int] = lo_k
            tmp_int_hi[n_raw_int] = hi_k
            n_raw_int += 1
        else:
            es = int(out_eidx_start[idx])
            el = int(out_eidx_len[idx])
            if ep_out + el > cap_edges or n_bnd >= cap_items:
                return 0, 0, 0, visited, 0, 1
            res_b_lo[n_bnd] = lo_k
            res_b_hi[n_bnd] = hi_k
            res_b_rx[n_bnd] = out_rx[idx]
            res_b_ry[n_bnd] = out_ry[idx]
            res_b_rin[n_bnd] = out_rin[idx]
            res_b_el[n_bnd] = el
            for k in range(el):
                eid = edge_pool[es + k]
                res_b_edges[ep_out + k, 0] = poly_edges[eid, 0]
                res_b_edges[ep_out + k, 1] = poly_edges[eid, 1]
                res_b_edges[ep_out + k, 2] = poly_edges[eid, 2]
                res_b_edges[ep_out + k, 3] = poly_edges[eid, 3]
            ep_out += el
            n_bnd += 1

    n_int = 0
    if n_raw_int > 0:
        ord_i = np.argsort(tmp_int_lo[:n_raw_int])
        cur_lo = tmp_int_lo[ord_i[0]]
        cur_hi = tmp_int_hi[ord_i[0]]
        for k in range(1, n_raw_int):
            lo_k = tmp_int_lo[ord_i[k]]
            hi_k = tmp_int_hi[ord_i[k]]
            if lo_k <= cur_hi:
                if hi_k > cur_hi:
                    cur_hi = hi_k
            else:
                res_int_lo[n_int] = cur_lo
                res_int_hi[n_int] = cur_hi
                n_int += 1
                cur_lo = lo_k
                cur_hi = hi_k
        res_int_lo[n_int] = cur_lo
        res_int_hi[n_int] = cur_hi
        n_int += 1

    return n_int, n_bnd, ep_out, visited, n_raw_int, 0


@njit(nogil=True)
def _max_cells_chunk(
    p_start: int,
    p_end: int,
    poly_order: np.ndarray,
    edges_all: np.ndarray,
    poly_edge_off: np.ndarray,
    bounds: np.ndarray,
    keys_list,
    pref_dir: np.ndarray,
    dir_level: int,
    shift_dir: int,
    dom_minx: float,
    dom_miny: float,
    dom_maxx: float,
    dom_maxy: float,
    level: int,
    mode: int,
    max_cells: int,
    max_depth: int,
    cap_items: int,
    cap_edges: int,
    hp_d: np.ndarray,
    hp_cx: np.ndarray,
    hp_cy: np.ndarray,
    hp_es: np.ndarray,
    hp_el: np.ndarray,
    hp_rx: np.ndarray,
    hp_ry: np.ndarray,
    hp_rin: np.ndarray,
    hp_safe: np.ndarray,
    hp_seq: np.ndarray,
    ch_kind: np.ndarray,
    ch_d: np.ndarray,
    ch_cx: np.ndarray,
    ch_cy: np.ndarray,
    ch_es: np.ndarray,
    ch_el: np.ndarray,
    ch_rx: np.ndarray,
    ch_ry: np.ndarray,
    ch_rin: np.ndarray,
    ch_safe: np.ndarray,
    out_kind: np.ndarray,
    out_depth: np.ndarray,
    out_cx: np.ndarray,
    out_cy: np.ndarray,
    out_rx: np.ndarray,
    out_ry: np.ndarray,
    out_rin: np.ndarray,
    out_eidx_start: np.ndarray,
    out_eidx_len: np.ndarray,
    edge_pool: np.ndarray,
    tmp_int_lo: np.ndarray,
    tmp_int_hi: np.ndarray,
    res_int_lo: np.ndarray,
    res_int_hi: np.ndarray,
    res_b_lo: np.ndarray,
    res_b_hi: np.ndarray,
    res_b_rx: np.ndarray,
    res_b_ry: np.ndarray,
    res_b_rin: np.ndarray,
    res_b_el: np.ndarray,
    res_b_edges: np.ndarray,
    out_cap_i: int,
    out_cap_b: int,
    out_cap_e: int,
    c_int_lo: np.ndarray,
    c_int_hi: np.ndarray,
    c_int_poly: np.ndarray,
    c_b_lo: np.ndarray,
    c_b_hi: np.ndarray,
    c_b_poly: np.ndarray,
    c_b_rx: np.ndarray,
    c_b_ry: np.ndarray,
    c_b_rin: np.ndarray,
    c_b_el: np.ndarray,
    c_b_edges: np.ndarray,
) -> tuple[int, int, int, int, int, int, int]:
    cur_i = 0
    cur_b = 0
    cur_e = 0
    nodes_sum = 0
    raw_int_sum = 0
    for pos in range(p_start, p_end):
        pid = int(poly_order[pos])
        es = int(poly_edge_off[pid])
        ee = int(poly_edge_off[pid + 1])
        if ee <= es:
            continue
        p_edges = edges_all[es:ee]
        n_int, n_bnd, n_eout, vis, r_int, ovf = _max_cells_one(
            bounds[pid, 0], bounds[pid, 1], bounds[pid, 2], bounds[pid, 3],
            p_edges,
            keys_list, pref_dir, dir_level, shift_dir,
            dom_minx, dom_miny, dom_maxx, dom_maxy,
            level, mode, max_cells, max_depth,
            cap_items, cap_edges,
            hp_d, hp_cx, hp_cy, hp_es, hp_el, hp_rx, hp_ry, hp_rin, hp_safe, hp_seq,
            ch_kind, ch_d, ch_cx, ch_cy, ch_es, ch_el, ch_rx, ch_ry, ch_rin, ch_safe,
            out_kind, out_depth, out_cx, out_cy, out_rx, out_ry, out_rin,
            out_eidx_start, out_eidx_len, edge_pool,
            tmp_int_lo, tmp_int_hi, res_int_lo, res_int_hi,
            res_b_lo, res_b_hi, res_b_rx, res_b_ry, res_b_rin, res_b_el, res_b_edges,
        )
        if ovf != 0:
            return pos, cur_i, cur_b, cur_e, nodes_sum, raw_int_sum, 1
        if cur_i + n_int > out_cap_i or cur_b + n_bnd > out_cap_b or cur_e + n_eout > out_cap_e:
            return pos, cur_i, cur_b, cur_e, nodes_sum, raw_int_sum, 2

        nodes_sum += vis
        raw_int_sum += r_int
        for k in range(n_int):
            c_int_lo[cur_i + k] = res_int_lo[k]
            c_int_hi[cur_i + k] = res_int_hi[k]
            c_int_poly[cur_i + k] = pid
        cur_i += n_int
        for k in range(n_bnd):
            c_b_lo[cur_b + k] = res_b_lo[k]
            c_b_hi[cur_b + k] = res_b_hi[k]
            c_b_poly[cur_b + k] = pid
            c_b_rx[cur_b + k] = res_b_rx[k]
            c_b_ry[cur_b + k] = res_b_ry[k]
            c_b_rin[cur_b + k] = res_b_rin[k]
            c_b_el[cur_b + k] = res_b_el[k]
        cur_b += n_bnd
        for k in range(n_eout):
            c_b_edges[cur_e + k, 0] = res_b_edges[k, 0]
            c_b_edges[cur_e + k, 1] = res_b_edges[k, 1]
            c_b_edges[cur_e + k, 2] = res_b_edges[k, 2]
            c_b_edges[cur_e + k, 3] = res_b_edges[k, 3]
        cur_e += n_eout
    return p_end, cur_i, cur_b, cur_e, nodes_sum, raw_int_sum, 0


def cover_max_cells_batch(
    polyset: PreparedPolySet,
    keys_list,
    fence_list,
    stride: int,
    bbox: tuple[float, float, float, float],
    level: int = DEFAULT_LEVEL,
    mode: int = 0,
    max_cells: int = 64,
    max_depth: int = 16,
    n_threads: int = 8,
    pref_dir: np.ndarray | None = None,
    dir_level: int = 8,
    order_polys_sfc: bool = False,
) -> FlatCovering:
    """Compute S2-style max-cells quadtree covering in parallel using GIL-free Numba kernels."""
    n_polys = polyset.n_polys
    n_parts = len(keys_list)
    if n_polys == 0 or n_parts == 0:
        return FlatCovering(
            int_lo=np.empty(0, dtype=np.uint64),
            int_hi=np.empty(0, dtype=np.uint64),
            int_poly=np.empty(0, dtype=np.int32),
            b_lo=np.empty(0, dtype=np.uint64),
            b_hi=np.empty(0, dtype=np.uint64),
            b_poly=np.empty(0, dtype=np.int32),
            b_rx=np.empty(0, dtype=np.float64),
            b_ry=np.empty(0, dtype=np.float64),
            b_rin=np.empty(0, dtype=np.int32),
            b_es=np.empty(0, dtype=np.int32),
            b_el=np.empty(0, dtype=np.int32),
            b_edges=np.empty((0, 4), dtype=np.float64),
            nodes_visited=0,
            pred_cost_sum=0.0,
            raw_interior_cells=0,
        )

    dom_minx, dom_miny, dom_maxx, dom_maxy = bbox

    if pref_dir is None:
        pref_dir, eff_dir = build_partition_prefix_dir(keys_list, fence_list, stride, level=level, dir_level=dir_level)
    else:
        eff_dir = max(0, min(int(dir_level), int(level)))
    shift_dir = 2 * (int(level) - eff_dir)
    if order_polys_sfc:
        poly_order = _order_polys_sfc(polyset, dom_minx, dom_miny, dom_maxx, dom_maxy, level, mode)
    else:
        poly_order = np.arange(n_polys, dtype=np.int32)

    def _run_chunk(p_start: int, p_end: int, scratch: _WorkerScratch):
        scratch.ensure_mc()
        il_list, ih_list, ip_list = [], [], []
        bl_list, bh_list, bp_list = [], [], []
        brx_list, bry_list, brin_list, bel_list, bed_list = [], [], [], [], []
        nodes_sum = 0
        raw_int_sum = 0

        cur_pid = p_start
        ovf1_streak = 0
        while cur_pid < p_end:
            next_pid, cur_i, cur_b, cur_e, ns, ri, ovf_code = _max_cells_chunk(
                cur_pid, p_end, poly_order,
                polyset.edges_all, polyset.poly_edge_off, polyset.bounds,
                keys_list, pref_dir, eff_dir, shift_dir,
                dom_minx, dom_miny, dom_maxx, dom_maxy,
                level, mode, int(max_cells), int(max_depth),
                scratch.cap_items, scratch.cap_edges,
                scratch.hp_d, scratch.hp_cx, scratch.hp_cy, scratch.hp_es, scratch.hp_el,
                scratch.hp_rx, scratch.hp_ry, scratch.hp_rin, scratch.hp_safe, scratch.hp_seq,
                scratch.ch_kind, scratch.ch_d, scratch.ch_cx, scratch.ch_cy, scratch.ch_es,
                scratch.ch_el, scratch.ch_rx, scratch.ch_ry, scratch.ch_rin, scratch.ch_safe,
                scratch.out_kind, scratch.out_depth, scratch.out_cx, scratch.out_cy,
                scratch.out_rx, scratch.out_ry, scratch.out_rin,
                scratch.out_eidx_start, scratch.out_eidx_len, scratch.edge_pool,
                scratch.tmp_int_lo, scratch.tmp_int_hi, scratch.res_int_lo, scratch.res_int_hi,
                scratch.res_b_lo, scratch.res_b_hi, scratch.res_b_rx, scratch.res_b_ry,
                scratch.res_b_rin, scratch.res_b_el, scratch.res_b_edges,
                scratch.chunk_cap_i, scratch.chunk_cap_b, scratch.chunk_cap_e,
                scratch.c_int_lo, scratch.c_int_hi, scratch.c_int_poly,
                scratch.c_b_lo, scratch.c_b_hi, scratch.c_b_poly,
                scratch.c_b_rx, scratch.c_b_ry, scratch.c_b_rin, scratch.c_b_el, scratch.c_b_edges,
            )
            nodes_sum += int(ns)
            raw_int_sum += int(ri)
            if cur_i > 0:
                il_list.append(scratch.c_int_lo[:cur_i].copy())
                ih_list.append(scratch.c_int_hi[:cur_i].copy())
                ip_list.append(scratch.c_int_poly[:cur_i].copy())
            if cur_b > 0:
                bl_list.append(scratch.c_b_lo[:cur_b].copy())
                bh_list.append(scratch.c_b_hi[:cur_b].copy())
                bp_list.append(scratch.c_b_poly[:cur_b].copy())
                brx_list.append(scratch.c_b_rx[:cur_b].copy())
                bry_list.append(scratch.c_b_ry[:cur_b].copy())
                brin_list.append(scratch.c_b_rin[:cur_b].copy())
                bel_list.append(scratch.c_b_el[:cur_b].copy())
            if cur_e > 0:
                bed_list.append(scratch.c_b_edges[:cur_e].copy())

            if ovf_code == 0:
                break
            elif ovf_code == 1:
                if next_pid == cur_pid:
                    ovf1_streak += 1
                    if ovf1_streak >= 16:
                        raise RuntimeError(
                            f"cover_max_cells_batch overflow on polygon {next_pid}"
                        )
                else:
                    ovf1_streak = 0
                scratch.realloc(scratch.cap_items * 2, scratch.cap_edges * 2)
            else:
                if (
                    (cur_i == 0 and cur_b == 0 and cur_e == 0)
                    or scratch.chunk_cap_i < scratch.cap_items
                    or scratch.chunk_cap_b < scratch.cap_items
                    or scratch.chunk_cap_e < scratch.cap_edges
                ):
                    scratch.grow_chunk_out(
                        max(scratch.chunk_cap_i * 2, scratch.cap_items),
                        max(scratch.chunk_cap_b * 2, scratch.cap_items),
                        max(scratch.chunk_cap_e * 2, scratch.cap_edges),
                    )
                ovf1_streak = 0
            cur_pid = next_pid

        return (
            il_list, ih_list, ip_list,
            bl_list, bh_list, bp_list,
            brx_list, bry_list, brin_list, bel_list, bed_list,
            nodes_sum, raw_int_sum,
        )

    init_cap_i = int(DEFAULT_CAP_ITEMS)
    init_cap_e = int(DEFAULT_CAP_EDGES)
    n_req_threads = max(1, int(n_threads))
    chunk_size = max(16, min(512, (n_polys + n_req_threads * 16 - 1) // (n_req_threads * 16)))
    ranges = [(s, min(n_polys, s + chunk_size)) for s in range(0, n_polys, chunk_size)]
    eff_threads = max(1, min(n_req_threads, len(ranges)))

    scratches = _acquire_worker_scratches(eff_threads, init_cap_i, init_cap_e, n_parts, max_depth)
    try:
        warm_scratch = scratches[0]
        warm_scratch.ensure_mc()
        _ = _max_cells_chunk(
            0, 0, np.empty(0, dtype=np.int32),
            np.empty((0, 4), dtype=np.float64),
            np.zeros(1, dtype=np.int64),
            np.zeros((0, 4), dtype=np.float64),
            keys_list, pref_dir, eff_dir, shift_dir,
            dom_minx, dom_miny, dom_maxx, dom_maxy,
            level, mode, int(max_cells), int(max_depth),
            warm_scratch.cap_items, warm_scratch.cap_edges,
            warm_scratch.hp_d, warm_scratch.hp_cx, warm_scratch.hp_cy, warm_scratch.hp_es, warm_scratch.hp_el,
            warm_scratch.hp_rx, warm_scratch.hp_ry, warm_scratch.hp_rin, warm_scratch.hp_safe, warm_scratch.hp_seq,
            warm_scratch.ch_kind, warm_scratch.ch_d, warm_scratch.ch_cx, warm_scratch.ch_cy, warm_scratch.ch_es,
            warm_scratch.ch_el, warm_scratch.ch_rx, warm_scratch.ch_ry, warm_scratch.ch_rin, warm_scratch.ch_safe,
            warm_scratch.out_kind, warm_scratch.out_depth, warm_scratch.out_cx, warm_scratch.out_cy,
            warm_scratch.out_rx, warm_scratch.out_ry, warm_scratch.out_rin,
            warm_scratch.out_eidx_start, warm_scratch.out_eidx_len, warm_scratch.edge_pool,
            warm_scratch.tmp_int_lo, warm_scratch.tmp_int_hi, warm_scratch.res_int_lo, warm_scratch.res_int_hi,
            warm_scratch.res_b_lo, warm_scratch.res_b_hi, warm_scratch.res_b_rx, warm_scratch.res_b_ry,
            warm_scratch.res_b_rin, warm_scratch.res_b_el, warm_scratch.res_b_edges,
            warm_scratch.chunk_cap_i, warm_scratch.chunk_cap_b, warm_scratch.chunk_cap_e,
            warm_scratch.c_int_lo, warm_scratch.c_int_hi, warm_scratch.c_int_poly,
            warm_scratch.c_b_lo, warm_scratch.c_b_hi, warm_scratch.c_b_poly,
            warm_scratch.c_b_rx, warm_scratch.c_b_ry, warm_scratch.c_b_rin, warm_scratch.c_b_el, warm_scratch.c_b_edges,
        )

        if eff_threads == 1:
            chunk_results = [_run_chunk(s, e, warm_scratch) for s, e in ranges]
        else:
            import queue
            scratch_q: queue.SimpleQueue[_WorkerScratch] = queue.SimpleQueue()
            for sc in scratches:
                scratch_q.put(sc)

            def _worker(se: tuple[int, int]):
                sc = scratch_q.get()
                try:
                    return _run_chunk(se[0], se[1], sc)
                finally:
                    scratch_q.put(sc)

            with ThreadPoolExecutor(max_workers=eff_threads) as pool:
                chunk_results = list(pool.map(_worker, ranges))
    finally:
        _release_worker_scratches(scratches, init_cap_i, init_cap_e, n_parts, max_depth)

    all_il, all_ih, all_ip = [], [], []
    all_bl, all_bh, all_bp = [], [], []
    all_brx, all_bry, all_brin, all_bel, all_bed = [], [], [], [], []
    total_nodes = 0
    total_raw_int = 0

    for res in chunk_results:
        il, ih, ip, bl, bh, bp, brx, bry, brin, bel, bed, ns, ri = res
        all_il.extend(il)
        all_ih.extend(ih)
        all_ip.extend(ip)
        all_bl.extend(bl)
        all_bh.extend(bh)
        all_bp.extend(bp)
        all_brx.extend(brx)
        all_bry.extend(bry)
        all_brin.extend(brin)
        all_bel.extend(bel)
        all_bed.extend(bed)
        total_nodes += ns
        total_raw_int += ri

    int_lo = np.concatenate(all_il) if all_il else np.empty(0, dtype=np.uint64)
    int_hi = np.concatenate(all_ih) if all_ih else np.empty(0, dtype=np.uint64)
    int_poly = np.concatenate(all_ip) if all_ip else np.empty(0, dtype=np.int32)
    b_lo = np.concatenate(all_bl) if all_bl else np.empty(0, dtype=np.uint64)
    b_hi = np.concatenate(all_bh) if all_bh else np.empty(0, dtype=np.uint64)
    b_poly = np.concatenate(all_bp) if all_bp else np.empty(0, dtype=np.int32)
    b_rx = np.concatenate(all_brx) if all_brx else np.empty(0, dtype=np.float64)
    b_ry = np.concatenate(all_bry) if all_bry else np.empty(0, dtype=np.float64)
    b_rin = np.concatenate(all_brin) if all_brin else np.empty(0, dtype=np.int32)
    b_el = np.concatenate(all_bel) if all_bel else np.empty(0, dtype=np.int32)
    b_edges = np.ascontiguousarray(np.vstack(all_bed), dtype=np.float64) if all_bed else np.empty((0, 4), dtype=np.float64)
    if len(b_el) > 0:
        b_es = np.empty(len(b_el), dtype=np.int32)
        b_es[0] = 0
        if len(b_el) > 1:
            np.cumsum(b_el[:-1], out=b_es[1:])
    else:
        b_es = np.empty(0, dtype=np.int32)

    return FlatCovering(
        int_lo=int_lo,
        int_hi=int_hi,
        int_poly=int_poly,
        b_lo=b_lo,
        b_hi=b_hi,
        b_poly=b_poly,
        b_rx=b_rx,
        b_ry=b_ry,
        b_rin=b_rin,
        b_es=b_es,
        b_el=b_el,
        b_edges=b_edges,
        nodes_visited=total_nodes,
        pred_cost_sum=0.0,
        raw_interior_cells=total_raw_int,
    )
