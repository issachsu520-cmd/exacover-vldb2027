"""Data-aware optimal quadtree covering (DP) and baselines (fixed-level, max-cells) + local-edge parity precomputation."""

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
import shapely

from exacover.encode import cell_key_range, DEFAULT_LEVEL
from exacover.layout import fence_searchsorted


@dataclass
class BoundaryCellTask:
    poly_id: int
    depth: int
    cx: int
    cy: int
    lo_key: int
    hi_key: int
    point_count: int
    ref_x: float
    ref_y: float
    ref_inside: int  # 1 if reference point inside polygon, 0 if outside
    edges: np.ndarray  # shape (e, 4) float64: (x0, y0, x1, y1)


@dataclass
class CoveringPlan:
    poly_id: int
    interior_intervals: np.ndarray  # shape (k, 2) uint64 [lo_key, hi_key)
    boundary_cells: list[BoundaryCellTask]
    predicted_cost: float
    nodes_visited: int
    raw_interior_cells: int
    merged_interior_intervals: int


def extract_polygon_edges(geom) -> np.ndarray:
    """Extract all boundary ring segments (x0, y0, x1, y1) from a Polygon or MultiPolygon."""
    if geom is None or geom.is_empty:
        return np.empty((0, 4), dtype=np.float64)
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    segs = []
    for p in polys:
        if p.geom_type != "Polygon" or p.is_empty:
            continue
        rings = [np.asarray(p.exterior.coords, dtype=np.float64)]
        for hole in p.interiors:
            rings.append(np.asarray(hole.coords, dtype=np.float64))
        for r in rings:
            if len(r) < 2:
                continue
            # Ensure closed
            if r[0, 0] != r[-1, 0] or r[0, 1] != r[-1, 1]:
                r = np.vstack([r, r[:1]])
            e = np.column_stack([r[:-1, 0], r[:-1, 1], r[1:, 0], r[1:, 1]])
            # Drop zero-length edges
            keep = (e[:, 0] != e[:, 2]) | (e[:, 1] != e[:, 3])
            if np.any(keep):
                segs.append(e[keep])
    if not segs:
        return np.empty((0, 4), dtype=np.float64)
    return np.ascontiguousarray(np.vstack(segs), dtype=np.float64)


@njit(inline="always", nogil=True)
def _seg_intersects_aabb(ax: float, ay: float, bx: float, by: float, x0: float, y0: float, x1: float, y1: float) -> bool:
    """Exact Liang-Barsky segment-vs-closed-AABB intersection with tiny 1e-11 guard for float rounding."""
    eps = 1e-11
    x0 -= eps
    y0 -= eps
    x1 += eps
    y1 += eps
    minx = ax if ax < bx else bx
    maxx = bx if ax < bx else ax
    if maxx < x0 or minx > x1:
        return False
    miny = ay if ay < by else by
    maxy = by if ay < by else ay
    if maxy < y0 or miny > y1:
        return False

    dx = bx - ax
    dy = by - ay
    t0 = 0.0
    t1 = 1.0

    # Clip against 4 half-planes
    for p, q in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)):
        if p == 0.0:
            if q < 0.0:
                return False
        else:
            t = q / p
            if p < 0.0:
                if t > t1:
                    return False
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return False
                if t < t1:
                    t1 = t
    return t0 <= t1


@njit(nogil=True)
def filter_edges_aabb(edges: np.ndarray, idx_list: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """Return subset of edge indices from idx_list intersecting closed box [x0, x1] x [y0, y1]."""
    n = idx_list.shape[0]
    out = np.empty(n, dtype=np.int32)
    cnt = 0
    for i in range(n):
        eid = idx_list[i]
        if _seg_intersects_aabb(edges[eid, 0], edges[eid, 1], edges[eid, 2], edges[eid, 3], x0, y0, x1, y1):
            out[cnt] = eid
            cnt += 1
    return out[:cnt]


@njit(nogil=True)
def pip_exact_halfopen(px: float, py: float, edges: np.ndarray) -> int:
    """Exact deterministic point-in-polygon: returns 1 if strictly inside or on edge, 0 if outside."""
    inside = 0
    n = edges.shape[0]
    for i in range(n):
        ax = edges[i, 0]
        ay = edges[i, 1]
        bx = edges[i, 2]
        by = edges[i, 3]
        ex = bx - ax
        ey = by - ay
        cross = ex * (py - ay) - ey * (px - ax)
        # On-segment check (exact collinearity within bounding box)
        minx = ax if ax < bx else bx
        maxx = bx if ax < bx else ax
        miny = ay if ay < by else by
        maxy = by if ay < by else ay
        if minx <= px <= maxx and miny <= py <= maxy:
            if cross == 0.0:
                return 1
        # Exact division-free half-open crossing rule along +x ray
        if (ay > py) != (by > py):
            if (by > ay and cross > 0.0) or (ay > by and cross < 0.0):
                inside ^= 1
    return inside


@njit(nogil=True)
def _min_dist2_to_edges(px: float, py: float, edges: np.ndarray, idx_list: np.ndarray) -> float:
    best = 1e300
    for k in range(idx_list.shape[0]):
        eid = idx_list[k]
        ax, ay, bx, by = edges[eid, 0], edges[eid, 1], edges[eid, 2], edges[eid, 3]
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


def _choose_ref_point(x0: float, y0: float, x1: float, y1: float, all_edges: np.ndarray, local_idx: np.ndarray) -> tuple[float, float, int]:
    """Choose a reference point strictly off polygon edges inside cell [x0, x1] x [y0, y1]."""
    dx = x1 - x0
    dy = y1 - y0
    candidates = [
        (x0, y0),
        (x1, y0),
        (x0, y1),
        (x1, y1),
        (x0 + 0.5 * dx, y0 + 0.5 * dy),
        (x0 + 0.137 * dx, y0 + 0.293 * dy),
        (x0 + 0.731 * dx, y0 + 0.619 * dy),
    ]
    best_pt = candidates[0]
    best_d2 = -1.0
    for rx, ry in candidates:
        d2 = float(_min_dist2_to_edges(rx, ry, all_edges, local_idx))
        if d2 > 1e-24:
            return rx, ry, int(pip_exact_halfopen(rx, ry, all_edges))
        if d2 > best_d2:
            best_d2 = d2
            best_pt = (rx, ry)
    rx, ry = best_pt
    return rx, ry, int(pip_exact_halfopen(rx, ry, all_edges))


@njit
def _dp_cover_recurse(
    depth: int,
    cx: int,
    cy: int,
    parent_edge_idx: np.ndarray,
    all_edges: np.ndarray,
    keys: np.ndarray,
    fence_keys: np.ndarray,
    dom_minx: float,
    dom_miny: float,
    dom_maxx: float,
    dom_maxy: float,
    level: int,
    mode: int,
    max_depth: int,
    c_int: float,
    c_split: float,
    c_pip: float,
    c_cell: float,
    fence_stride: int,
    out_kind: np.ndarray,      # 0 = interior, 1 = boundary
    out_depth: np.ndarray,
    out_cx: np.ndarray,
    out_cy: np.ndarray,
    out_lo: np.ndarray,
    out_hi: np.ndarray,
    out_cnt: np.ndarray,
    out_eidx_start: np.ndarray,
    out_eidx_len: np.ndarray,
    edge_pool: np.ndarray,
    pool_ptr: np.ndarray,       # shape (1,) int64: [n_items, n_edge_pool] -> shape (2,)
) -> tuple[float, int, int]:
    """
    Returns (opt_cost, start_pos_in_out_arrays, end_pos_in_out_arrays) in a post-order scratch buffer?
    To avoid exponential allocation, we record chosen subtree leaves sequentially and roll back pool_ptr if parent leaf wins!
    """
    # Compute cell box at depth
    scale = 1 << depth
    w = (dom_maxx - dom_minx) / scale
    h = (dom_maxy - dom_miny) / scale
    x0 = dom_minx + cx * w
    x1 = x0 + w
    y0 = dom_miny + cy * h
    y1 = y0 + h

    lo_key, hi_key = cell_key_range(depth, cx, cy, level, mode)
    p0 = fence_searchsorted(keys, fence_keys, lo_key, fence_stride)
    p1 = fence_searchsorted(keys, fence_keys, hi_key, fence_stride)
    cnt = p1 - p0

    if cnt == 0:
        return 0.0, int(pool_ptr[0]), 1

    local_idx = filter_edges_aabb(all_edges, parent_edge_idx, x0, y0, x1, y1)
    n_edges = local_idx.shape[0]

    if n_edges == 0:
        # Uniform cell: check center
        inside = pip_exact_halfopen(0.5 * (x0 + x1), 0.5 * (y0 + y1), all_edges)
        if inside == 0:
            return 0.0, int(pool_ptr[0]), 1
        idx = int(pool_ptr[0])
        out_kind[idx] = 0
        out_depth[idx] = depth
        out_cx[idx] = cx
        out_cy[idx] = cy
        out_lo[idx] = lo_key
        out_hi[idx] = hi_key
        out_cnt[idx] = cnt
        out_eidx_start[idx] = 0
        out_eidx_len[idx] = 0
        pool_ptr[0] = idx + 1
        return c_int, idx, 1

    pip_cost = c_pip * float(cnt) * float(n_edges)
    leaf_cost = pip_cost + c_cell
    if depth >= max_depth or pip_cost <= c_split:
        idx = int(pool_ptr[0])
        ep = int(pool_ptr[1])
        out_kind[idx] = 1
        out_depth[idx] = depth
        out_cx[idx] = cx
        out_cy[idx] = cy
        out_lo[idx] = lo_key
        out_hi[idx] = hi_key
        out_cnt[idx] = cnt
        out_eidx_start[idx] = ep
        out_eidx_len[idx] = n_edges
        for k in range(n_edges):
            edge_pool[ep + k] = local_idx[k]
        pool_ptr[0] = idx + 1
        pool_ptr[1] = ep + n_edges
        return leaf_cost, idx, 1

    # Try splitting into 4 children
    save_items = int(pool_ptr[0])
    save_ep = int(pool_ptr[1])
    children_cost = c_split
    visited = 1
    for dx in range(2):
        for dy in range(2):
            cc, _, v = _dp_cover_recurse(
                depth + 1,
                (cx << 1) + dx,
                (cy << 1) + dy,
                local_idx,
                all_edges,
                keys,
                fence_keys,
                dom_minx,
                dom_miny,
                dom_maxx,
                dom_maxy,
                level,
                mode,
                max_depth,
                c_int,
                c_split,
                c_pip,
                c_cell,
                fence_stride,
                out_kind,
                out_depth,
                out_cx,
                out_cy,
                out_lo,
                out_hi,
                out_cnt,
                out_eidx_start,
                out_eidx_len,
                edge_pool,
                pool_ptr,
            )
            children_cost += cc
            visited += v

    if leaf_cost <= children_cost:
        # Roll back children emissions and emit self as boundary leaf
        pool_ptr[0] = save_items
        pool_ptr[1] = save_ep
        idx = save_items
        ep = save_ep
        out_kind[idx] = 1
        out_depth[idx] = depth
        out_cx[idx] = cx
        out_cy[idx] = cy
        out_lo[idx] = lo_key
        out_hi[idx] = hi_key
        out_cnt[idx] = cnt
        out_eidx_start[idx] = ep
        out_eidx_len[idx] = n_edges
        for k in range(n_edges):
            edge_pool[ep + k] = local_idx[k]
        pool_ptr[0] = idx + 1
        pool_ptr[1] = ep + n_edges
        return leaf_cost, idx, visited

    return children_cost, save_items, visited


def merge_interior_intervals(los: np.ndarray, his: np.ndarray) -> np.ndarray:
    """Sort and coalesce adjacent/overlapping half-open key intervals [lo, hi)."""
    if len(los) == 0:
        return np.empty((0, 2), dtype=np.uint64)
    order = np.argsort(los)
    s_lo = los[order]
    s_hi = his[order]
    merged_lo = [int(s_lo[0])]
    merged_hi = [int(s_hi[0])]
    for i in range(1, len(s_lo)):
        lo_i = int(s_lo[i])
        hi_i = int(s_hi[i])
        if lo_i <= merged_hi[-1]:
            if hi_i > merged_hi[-1]:
                merged_hi[-1] = hi_i
        else:
            merged_lo.append(lo_i)
            merged_hi.append(hi_i)
    return np.column_stack([
        np.asarray(merged_lo, dtype=np.uint64),
        np.asarray(merged_hi, dtype=np.uint64),
    ])


def compute_optimal_covering(
    poly_id: int,
    geom,
    keys: np.ndarray,
    fence_keys: np.ndarray,
    dom_bbox: tuple[float, float, float, float],
    level: int = DEFAULT_LEVEL,
    mode: int = 0,
    max_depth: int = 16,
    c_int: float = 1.0,
    c_split: float = 1.5,
    c_pip: float = 0.04,
    c_cell: float = 2.0,
    fence_stride: int = 1024,
) -> CoveringPlan:
    """Compute data-aware DP-optimal quadtree covering for a polygon against a sorted partition."""
    all_edges = extract_polygon_edges(geom)
    if len(all_edges) == 0 or len(keys) == 0:
        return CoveringPlan(poly_id, np.empty((0, 2), dtype=np.uint64), [], 0.0, 0, 0, 0)

    dom_minx, dom_miny, dom_maxx, dom_maxy = dom_bbox
    p_minx, p_miny, p_maxx, p_maxy = geom.bounds
    if p_maxx < dom_minx or p_minx > dom_maxx or p_maxy < dom_miny or p_miny > dom_maxy:
        return CoveringPlan(poly_id, np.empty((0, 2), dtype=np.uint64), [], 0.0, 0, 0, 0)

    # Start at the tightest quadtree ancestor containing polygon's bbox to prune high levels immediately
    start_depth = 0
    start_cx = 0
    start_cy = 0
    dx_dom = dom_maxx - dom_minx
    dy_dom = dom_maxy - dom_miny
    for d in range(1, max_depth + 1):
        scale = 1 << d
        cw = dx_dom / scale
        ch = dy_dom / scale
        ix0 = int(math.floor((max(p_minx, dom_minx) - dom_minx) / cw))
        ix1 = int(math.floor((min(p_maxx, dom_maxx) - dom_minx - 1e-15) / cw))
        iy0 = int(math.floor((max(p_miny, dom_miny) - dom_miny) / ch))
        iy1 = int(math.floor((min(p_maxy, dom_maxy) - dom_miny - 1e-15) / ch))
        if 0 <= ix0 == ix1 < scale and 0 <= iy0 == iy1 < scale:
            start_depth = d
            start_cx = ix0
            start_cy = iy0
        else:
            break

    max_items = 262144
    max_epool = max(len(all_edges) * 4096, 524288)
    out_kind = np.empty(max_items, dtype=np.int8)
    out_depth = np.empty(max_items, dtype=np.int32)
    out_cx = np.empty(max_items, dtype=np.int64)
    out_cy = np.empty(max_items, dtype=np.int64)
    out_lo = np.empty(max_items, dtype=np.uint64)
    out_hi = np.empty(max_items, dtype=np.uint64)
    out_cnt = np.empty(max_items, dtype=np.int64)
    out_eidx_start = np.empty(max_items, dtype=np.int64)
    out_eidx_len = np.empty(max_items, dtype=np.int32)
    edge_pool = np.empty(max_epool, dtype=np.int32)
    pool_ptr = np.zeros(2, dtype=np.int64)

    init_idx = np.arange(len(all_edges), dtype=np.int32)
    opt_cost, _, visited = _dp_cover_recurse(
        start_depth,
        start_cx,
        start_cy,
        init_idx,
        all_edges,
        keys,
        fence_keys,
        dom_minx,
        dom_miny,
        dom_maxx,
        dom_maxy,
        level,
        mode,
        max_depth,
        c_int,
        c_split,
        c_pip,
        c_cell,
        fence_stride,
        out_kind,
        out_depth,
        out_cx,
        out_cy,
        out_lo,
        out_hi,
        out_cnt,
        out_eidx_start,
        out_eidx_len,
        edge_pool,
        pool_ptr,
    )

    n_items = int(pool_ptr[0])
    kinds = out_kind[:n_items]
    int_mask = kinds == 0
    raw_int = int(int_mask.sum())
    merged_intervals = merge_interior_intervals(out_lo[:n_items][int_mask], out_hi[:n_items][int_mask])

    boundary_cells: list[BoundaryCellTask] = []
    bnd_indices = np.nonzero(kinds == 1)[0]
    for idx in bnd_indices:
        d = int(out_depth[idx])
        cx = int(out_cx[idx])
        cy = int(out_cy[idx])
        sc = 1 << d
        cw = dx_dom / sc
        ch = dy_dom / sc
        x0 = dom_minx + cx * cw
        x1 = x0 + cw
        y0 = dom_miny + cy * ch
        y1 = y0 + ch
        es = int(out_eidx_start[idx])
        el = int(out_eidx_len[idx])
        lidx = edge_pool[es : es + el]
        rx, ry, r_in = _choose_ref_point(x0, y0, x1, y1, all_edges, lidx)
        boundary_cells.append(
            BoundaryCellTask(
                poly_id=poly_id,
                depth=d,
                cx=cx,
                cy=cy,
                lo_key=int(out_lo[idx]),
                hi_key=int(out_hi[idx]),
                point_count=int(out_cnt[idx]),
                ref_x=rx,
                ref_y=ry,
                ref_inside=r_in,
                edges=np.ascontiguousarray(all_edges[lidx], dtype=np.float64),
            )
        )

    return CoveringPlan(
        poly_id=poly_id,
        interior_intervals=merged_intervals,
        boundary_cells=boundary_cells,
        predicted_cost=float(opt_cost),
        nodes_visited=int(visited),
        raw_interior_cells=raw_int,
        merged_interior_intervals=len(merged_intervals),
    )


def compute_fixed_level_covering(
    poly_id: int,
    geom,
    keys: np.ndarray,
    fence_keys: np.ndarray,
    dom_bbox: tuple[float, float, float, float],
    fixed_depth: int,
    level: int = DEFAULT_LEVEL,
    mode: int = 0,
    fence_stride: int = 1024,
) -> CoveringPlan:
    """Data-oblivious fixed-level quadtree covering (for E6 ablation)."""
    return compute_optimal_covering(
        poly_id,
        geom,
        keys,
        fence_keys,
        dom_bbox,
        level=level,
        mode=mode,
        max_depth=fixed_depth,
        c_int=0.0,
        c_split=0.0,
        c_pip=1e9,  # force split down to fixed_depth whenever edges exist
        c_cell=0.0,
        fence_stride=fence_stride,
    )


def compute_max_cells_covering(
    poly_id: int,
    geom,
    keys: np.ndarray,
    fence_keys: np.ndarray,
    dom_bbox: tuple[float, float, float, float],
    max_cells: int = 64,
    level: int = DEFAULT_LEVEL,
    mode: int = 0,
    max_depth: int = 16,
    fence_stride: int = 1024,
) -> CoveringPlan:
    """S2 RegionCoverer-style data-oblivious area-priority max-cells covering (for E6 ablation)."""
    import heapq

    all_edges = extract_polygon_edges(geom)
    if len(all_edges) == 0 or len(keys) == 0:
        return CoveringPlan(poly_id, np.empty((0, 2), dtype=np.uint64), [], 0.0, 0, 0, 0)

    dom_minx, dom_miny, dom_maxx, dom_maxy = dom_bbox
    dx_dom = dom_maxx - dom_minx
    dy_dom = dom_maxy - dom_miny
    init_idx = np.arange(len(all_edges), dtype=np.int32)

    # Priority queue ordered by negative cell area / depth (split largest boundary cells first)
    def _make_node(d: int, cx: int, cy: int, p_idx: np.ndarray):
        sc = 1 << d
        cw = dx_dom / sc
        ch = dy_dom / sc
        x0, x1 = dom_minx + cx * cw, dom_minx + (cx + 1) * cw
        y0, y1 = dom_miny + cy * ch, dom_miny + (cy + 1) * ch
        lidx = filter_edges_aabb(all_edges, p_idx, x0, y0, x1, y1)
        if len(lidx) == 0:
            inside = pip_exact_halfopen(0.5 * (x0 + x1), 0.5 * (y0 + y1), all_edges)
            return ("INT" if inside else "OUT"), d, cx, cy, lidx, cw * ch
        return "BND", d, cx, cy, lidx, cw * ch

    root = _make_node(0, 0, 0, init_idx)
    visited = 1
    if root[0] == "OUT":
        return CoveringPlan(poly_id, np.empty((0, 2), dtype=np.uint64), [], 0.0, 1, 0, 0)
    if root[0] == "INT":
        lo, hi = cell_key_range(0, 0, 0, level, mode)
        return CoveringPlan(poly_id, np.array([[lo, hi]], dtype=np.uint64), [], 1.0, 1, 1, 1)

    heap = [(-root[5], 0, 0, 0, root[4])]
    leaves = []
    while heap and (len(heap) + len(leaves)) < max_cells:
        neg_area, d, cx, cy, lidx = heapq.heappop(heap)
        if d >= max_depth:
            leaves.append(("BND", d, cx, cy, lidx))
            continue
        children = []
        for dx in range(2):
            for dy in range(2):
                ch_node = _make_node(d + 1, (cx << 1) + dx, (cy << 1) + dy, lidx)
                visited += 1
                if ch_node[0] != "OUT":
                    children.append(ch_node)
        if len(heap) + len(leaves) + len(children) > max_cells:
            leaves.append(("BND", d, cx, cy, lidx))
            break
        for kind, cd, ccx, ccy, clidx, carea in children:
            if kind == "INT":
                leaves.append(("INT", cd, ccx, ccy, clidx))
            else:
                heapq.heappush(heap, (-carea, cd, ccx, ccy, clidx))

    for _, d, cx, cy, lidx in heap:
        leaves.append(("BND", d, cx, cy, lidx))

    int_los, int_his = [], []
    bcells: list[BoundaryCellTask] = []
    for kind, d, cx, cy, lidx in leaves:
        lo_k, hi_k = cell_key_range(d, cx, cy, level, mode)
        p0 = int(fence_searchsorted(keys, fence_keys, lo_k, fence_stride))
        p1 = int(fence_searchsorted(keys, fence_keys, hi_k, fence_stride))
        cnt = p1 - p0
        if cnt == 0:
            continue
        if kind == "INT":
            int_los.append(lo_k)
            int_his.append(hi_k)
        else:
            sc = 1 << d
            cw = dx_dom / sc
            ch = dy_dom / sc
            x0, y0 = dom_minx + cx * cw, dom_miny + cy * ch
            rx, ry, r_in = _choose_ref_point(x0, y0, x0 + cw, y0 + ch, all_edges, lidx)
            bcells.append(
                BoundaryCellTask(
                    poly_id=poly_id,
                    depth=d,
                    cx=cx,
                    cy=cy,
                    lo_key=int(lo_k),
                    hi_key=int(hi_k),
                    point_count=cnt,
                    ref_x=rx,
                    ref_y=ry,
                    ref_inside=r_in,
                    edges=np.ascontiguousarray(all_edges[lidx], dtype=np.float64),
                )
            )

    merged = merge_interior_intervals(np.asarray(int_los, dtype=np.uint64), np.asarray(int_his, dtype=np.uint64))
    return CoveringPlan(poly_id, merged, bcells, 0.0, visited, len(int_los), len(merged))
