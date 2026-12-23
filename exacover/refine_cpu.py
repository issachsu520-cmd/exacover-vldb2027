"""Numba-parallel CPU boundary refinement using local-edge parity trick and shared cell schedules."""

import numpy as np
from numba import njit, prange

from exacover.cover import BoundaryCellTask, CoveringPlan
from exacover.layout import ExaCoverPartition, fence_searchsorted


@njit(inline="always")
def _point_in_poly_parity(
    px: float,
    py: float,
    rx: float,
    ry: float,
    ref_in: int,
    edges: np.ndarray,
    e_start: int,
    e_len: int,
) -> int:
    """
    Exact point-in-polygon via local-edge parity from reference point (rx, ry).
    Tests segment (rx, ry) -> (px, py) against cell-local edges [e_start : e_start + e_len].
    Returns 1 if inside or strictly on an edge, 0 otherwise.
    """
    dx = px - rx
    dy = py - ry
    crossings = 0
    for k in range(e_start, e_start + e_len):
        ax = edges[k, 0]
        ay = edges[k, 1]
        bx = edges[k, 2]
        by = edges[k, 3]
        ex = bx - ax
        ey = by - ay
        or_p = ex * (py - ay) - ey * (px - ax)

        # Exact on-segment check
        minx = ax if ax < bx else bx
        maxx = bx if ax < bx else ax
        miny = ay if ay < by else by
        maxy = by if ay < by else ay
        if minx <= px <= maxx and miny <= py <= maxy:
            if or_p == 0.0:
                return 1

        if dx == 0.0 and dy == 0.0:
            continue

        # Division-free signed-area orientation test relative to r -> p and e = b - a
        sa = dx * (ay - ry) - dy * (ax - rx)
        sb = dx * (by - ry) - dy * (bx - rx)
        if sa > 0.0 and sb <= 0.0:
            or_r = ex * (ry - ay) - ey * (rx - ax)
            if or_r < 0.0 and or_p > 0.0:
                crossings ^= 1
        elif sa <= 0.0 and sb > 0.0:
            or_r = ex * (ry - ay) - ey * (rx - ax)
            if or_r > 0.0 and or_p < 0.0:
                crossings ^= 1
    return ref_in ^ crossings


@njit(parallel=True)
def refine_cells_cpu_batch(
    xs: np.ndarray,
    ys: np.ndarray,
    vals: np.ndarray,        # shape (n_attrs, n_points) int64
    vals_sq: np.ndarray,     # shape (n_sq_attrs, n_points) int64
    task_p_start: np.ndarray,
    task_p_end: np.ndarray,
    task_poly_id: np.ndarray,
    task_rx: np.ndarray,
    task_ry: np.ndarray,
    task_ref_in: np.ndarray,
    task_e_start: np.ndarray,
    task_e_len: np.ndarray,
    edges: np.ndarray,
    n_polys: int,
    out_counts: np.ndarray,      # shape (n_polys,) int64
    out_sums: np.ndarray,        # shape (n_attrs, n_polys) int64
    out_sq_sums: np.ndarray,     # shape (n_sq_attrs, n_polys) int64
) -> None:
    """Evaluate boundary cell tasks in parallel across tasks (atomics avoided by per-task accumulators or thread-local buffers? Use per-task outputs then reduce!)."""
    n_tasks = task_p_start.shape[0]
    n_attrs = vals.shape[0]
    n_sq = vals_sq.shape[0]

    t_counts = np.zeros(n_tasks, dtype=np.int64)
    t_sums = np.zeros((n_attrs, n_tasks), dtype=np.int64)
    t_sq = np.zeros((n_sq, n_tasks), dtype=np.int64)

    for ti in prange(n_tasks):
        p0 = task_p_start[ti]
        p1 = task_p_end[ti]
        rx = task_rx[ti]
        ry = task_ry[ti]
        r_in = task_ref_in[ti]
        es = task_e_start[ti]
        el = task_e_len[ti]
        c = 0
        for pi in range(p0, p1):
            if _point_in_poly_parity(xs[pi], ys[pi], rx, ry, r_in, edges, es, el) == 1:
                c += 1
                for a in range(n_attrs):
                    t_sums[a, ti] += vals[a, pi]
                for s in range(n_sq):
                    t_sq[s, ti] += vals_sq[s, pi]
        t_counts[ti] = c

    for ti in range(n_tasks):
        pid = task_poly_id[ti]
        out_counts[pid] += t_counts[ti]
        for a in range(n_attrs):
            out_sums[a, pid] += t_sums[a, ti]
        for s in range(n_sq):
            out_sq_sums[s, pid] += t_sq[s, ti]
