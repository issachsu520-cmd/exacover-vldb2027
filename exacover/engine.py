"""ExaCover query engine: covering planner, interior prefix aggregation, GPU/CPU/hybrid boundary refinement, and out-of-core execution."""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from numba import njit, prange, types, uint64
from numba.typed import List as NumbaList

from exacover.costmodel import CostParams
from exacover.cover import (
    CoveringPlan,
    compute_fixed_level_covering,
    compute_max_cells_covering,
    compute_optimal_covering,
)
from exacover.cover_batch import (
    FlatCovering,
    PreparedPolySet,
    build_partition_prefix_dir,
    build_partition_typed_lists,
    cover_batch,
    cover_max_cells_batch,
    prepare_polygons,
)
from exacover.layout import ExaCoverIndex, ExaCoverPartition, _lower_bound, fence_searchsorted
from exacover.refine_cpu import refine_cells_cpu_batch


@njit(parallel=True)
def _interior_cpu_batch(
    keys: np.ndarray,
    fence_keys: np.ndarray,
    fence_stride: int,
    int_lo: np.ndarray,
    int_hi: np.ndarray,
    int_poly: np.ndarray,
    pre_vals: list,
    pre_sq: list,
    n_polys: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pass


@njit(nogil=True)
def _coalesce_segments_njit(sp0: np.ndarray, sp1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    n = sp0.shape[0]
    seg_s = np.empty(n, dtype=np.int64)
    seg_e = np.empty(n, dtype=np.int64)
    seg_out = np.empty(n, dtype=np.int64)
    n_seg = 1
    seg_s[0] = sp0[0]
    seg_e[0] = sp1[0]
    for k in range(1, n):
        s = sp0[k]
        e = sp1[k]
        if s <= seg_e[n_seg - 1]:
            if e > seg_e[n_seg - 1]:
                seg_e[n_seg - 1] = e
        else:
            seg_s[n_seg] = s
            seg_e[n_seg] = e
            n_seg += 1
    cur = 0
    for i in range(n_seg):
        seg_out[i] = cur
        cur += seg_e[i] - seg_s[i]
    return seg_s, seg_e, seg_out, n_seg, cur


@njit(nogil=True)
def _copy_and_remap_njit(
    x: np.ndarray,
    y: np.ndarray,
    vals_list,
    sq_src_list,
    n_attrs: int,
    n_sq: int,
    seg_s: np.ndarray,
    seg_e: np.ndarray,
    seg_out: np.ndarray,
    n_seg: int,
    px: np.ndarray,
    py: np.ndarray,
    pvals: np.ndarray,
    pvsq: np.ndarray,
    nz0: np.ndarray,
    nz1: np.ndarray,
    lp0_nz: np.ndarray,
    lp1_nz: np.ndarray,
) -> None:
    for i in range(n_seg):
        s = seg_s[i]
        e = seg_e[i]
        os_ = seg_out[i]
        ln = e - s
        for t in range(ln):
            px[os_ + t] = x[s + t]
            py[os_ + t] = y[s + t]
        for ai in range(n_attrs):
            va = vals_list[ai]
            for t in range(ln):
                pvals[ai, os_ + t] = va[s + t]
        for qi in range(n_sq):
            vq = sq_src_list[qi]
            for t in range(ln):
                v = vq[s + t]
                pvsq[qi, os_ + t] = v * v

    m = nz0.shape[0]
    for j in range(m):
        p0 = nz0[j]
        lo = 0
        hi = n_seg
        while lo < hi:
            mid = (lo + hi) >> 1
            if seg_s[mid] <= p0:
                lo = mid + 1
            else:
                hi = mid
        idx_s = lo - 1
        shift = seg_out[idx_s] - seg_s[idx_s]
        lp0_nz[j] = p0 + shift
        lp1_nz[j] = nz1[j] + shift


def _pack_boundary(
    part: ExaCoverPartition,
    p0s: np.ndarray,
    p1s: np.ndarray,
    attrs: list[str],
    sq_attrs: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Coalesce [p0, p1) intervals and gather only boundary rows into contiguous arrays via Numba."""
    m = len(p0s)
    n_attrs = len(attrs)
    n_sq = len(sq_attrs)
    if m == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty((n_attrs, 0), dtype=np.int64),
            np.empty((n_sq, 0), dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )
    mask = p1s > p0s
    if not np.any(mask):
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty((n_attrs, 0), dtype=np.int64),
            np.empty((n_sq, 0), dtype=np.int64),
            np.zeros(m, dtype=np.int64),
            np.zeros(m, dtype=np.int64),
        )

    nz0 = p0s[mask].astype(np.int64, copy=False)
    nz1 = p1s[mask].astype(np.int64, copy=False)
    order = np.lexsort((nz1, nz0))
    sp0 = np.ascontiguousarray(nz0[order], dtype=np.int64)
    sp1 = np.ascontiguousarray(nz1[order], dtype=np.int64)

    seg_s, seg_e, seg_out, n_seg, total_len = _coalesce_segments_njit(sp0, sp1)

    px = np.empty(total_len, dtype=np.float64)
    py = np.empty(total_len, dtype=np.float64)
    pvals = np.empty((n_attrs, total_len), dtype=np.int64)
    pvsq = np.empty((n_sq, total_len), dtype=np.int64)

    ro_i64 = types.Array(types.int64, 1, "A", readonly=True)
    vals_tl = NumbaList.empty_list(ro_i64)
    for a in attrs:
        vals_tl.append(np.asarray(part.values[a], dtype=np.int64))
    sq_src_tl = NumbaList.empty_list(ro_i64)
    for q in sq_attrs:
        sq_src_tl.append(np.asarray(part.values[q], dtype=np.int64))

    lp0_nz = np.empty(len(nz0), dtype=np.int64)
    lp1_nz = np.empty(len(nz0), dtype=np.int64)
    _copy_and_remap_njit(
        part.x,
        part.y,
        vals_tl,
        sq_src_tl,
        n_attrs,
        n_sq,
        seg_s,
        seg_e,
        seg_out,
        n_seg,
        px,
        py,
        pvals,
        pvsq,
        np.ascontiguousarray(nz0, dtype=np.int64),
        np.ascontiguousarray(nz1, dtype=np.int64),
        lp0_nz,
        lp1_nz,
    )

    lp0 = np.zeros(m, dtype=np.int64)
    lp1 = np.zeros(m, dtype=np.int64)
    lp0[mask] = lp0_nz
    lp1[mask] = lp1_nz
    return px, py, pvals, pvsq, lp0, lp1


def _run_interior_cpu(
    part: ExaCoverPartition,
    int_lo: np.ndarray,
    int_hi: np.ndarray,
    int_poly: np.ndarray,
    attrs: list[str],
    sq_attrs: list[str],
    n_polys: int,
    pref_row: np.ndarray | None = None,
    shift_dir: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = np.zeros(n_polys, dtype=np.int64)
    sums = np.zeros((len(attrs), n_polys), dtype=np.int64)
    sq_sums = np.zeros((len(sq_attrs), n_polys), dtype=np.int64)
    if len(int_lo) == 0:
        return counts, sums, sq_sums

    p0s = np.empty(len(int_lo), dtype=np.int64)
    p1s = np.empty(len(int_lo), dtype=np.int64)
    if pref_row is not None:
        low_mask = np.uint64((1 << shift_dir) - 1) if shift_dir > 0 else np.uint64(0)
        _run_batch_bounds_dir(part.keys, pref_row, shift_dir, low_mask, int_lo, int_hi, p0s, p1s)
    else:
        _batch_bounds(part.keys, part.fence_keys, part.fence_stride, int_lo, int_hi, p0s, p1s)

    cnt = p1s - p0s
    pos_mask = cnt > 0
    if not np.any(pos_mask):
        return counts, sums, sq_sums
    vp0 = p0s[pos_mask]
    vp1 = p1s[pos_mask]
    vpoly = int_poly[pos_mask]
    np.add.at(counts, vpoly, cnt[pos_mask])
    for a_i, a in enumerate(attrs):
        pa = part.prefix[a]
        d = np.asarray(pa[vp1], dtype=np.int64) - np.asarray(pa[vp0], dtype=np.int64)
        np.add.at(sums[a_i], vpoly, d)
    for q_i, q in enumerate(sq_attrs):
        pq_arr = part.prefix[f"{q}_sq"]
        d_sq = np.asarray(pq_arr[vp1], dtype=np.int64) - np.asarray(pq_arr[vp0], dtype=np.int64)
        np.add.at(sq_sums[q_i], vpoly, d_sq)
    return counts, sums, sq_sums


@njit(parallel=True)
def _batch_bounds(
    keys: np.ndarray,
    fence_keys: np.ndarray,
    stride: int,
    los: np.ndarray,
    his: np.ndarray,
    out_p0: np.ndarray,
    out_p1: np.ndarray,
) -> None:
    n = keys.shape[0]
    for i in prange(los.shape[0]):
        p0 = fence_searchsorted(keys, fence_keys, los[i], stride)
        if p0 >= n or keys[p0] >= his[i]:
            p1 = p0
        elif p0 + stride < n and keys[p0 + stride] >= his[i]:
            p1 = _lower_bound(keys, p0, p0 + stride, his[i])
        else:
            p1 = fence_searchsorted(keys, fence_keys, his[i], stride)
        out_p0[i] = p0
        out_p1[i] = p1


@njit(parallel=True)
def _batch_bounds_dir(
    keys: np.ndarray,
    pref_row: np.ndarray,
    shift_dir: int,
    low_mask: np.uint64,
    los: np.ndarray,
    his: np.ndarray,
    out_p0: np.ndarray,
    out_p1: np.ndarray,
) -> None:
    n = keys.shape[0]
    n_buckets = pref_row.shape[0] - 1
    sh = uint64(shift_dir)
    for i in prange(los.shape[0]):
        lo = los[i]
        hi = his[i]
        if n == 0 or hi <= lo:
            out_p0[i] = 0
            out_p1[i] = 0
            continue
        c_lo = int(lo >> sh)
        if c_lo >= n_buckets:
            out_p0[i] = n
            out_p1[i] = n
            continue
        if (lo & low_mask) == uint64(0):
            p0 = pref_row[c_lo]
        else:
            p0 = _lower_bound(keys, pref_row[c_lo], pref_row[c_lo + 1], lo)
        c_hi = int(hi >> sh)
        if c_hi >= n_buckets:
            p1 = pref_row[n_buckets]
        elif (hi & low_mask) == uint64(0):
            p1 = pref_row[c_hi]
        elif c_hi == c_lo:
            p1 = _lower_bound(keys, p0, pref_row[c_hi + 1], hi)
        else:
            p1 = _lower_bound(keys, pref_row[c_hi], pref_row[c_hi + 1], hi)
        out_p0[i] = p0
        out_p1[i] = p1


@njit(nogil=True)
def _batch_bounds_dir_serial(
    keys: np.ndarray,
    pref_row: np.ndarray,
    shift_dir: int,
    low_mask: np.uint64,
    los: np.ndarray,
    his: np.ndarray,
    out_p0: np.ndarray,
    out_p1: np.ndarray,
) -> None:
    n = keys.shape[0]
    n_buckets = pref_row.shape[0] - 1
    sh = uint64(shift_dir)
    for i in range(los.shape[0]):
        lo = los[i]
        hi = his[i]
        if n == 0 or hi <= lo:
            out_p0[i] = 0
            out_p1[i] = 0
            continue
        c_lo = int(lo >> sh)
        if c_lo >= n_buckets:
            out_p0[i] = n
            out_p1[i] = n
            continue
        if (lo & low_mask) == uint64(0):
            p0 = pref_row[c_lo]
        else:
            p0 = _lower_bound(keys, pref_row[c_lo], pref_row[c_lo + 1], lo)
        c_hi = int(hi >> sh)
        if c_hi >= n_buckets:
            p1 = pref_row[n_buckets]
        elif (hi & low_mask) == uint64(0):
            p1 = pref_row[c_hi]
        elif c_hi == c_lo:
            p1 = _lower_bound(keys, p0, pref_row[c_hi + 1], hi)
        else:
            p1 = _lower_bound(keys, pref_row[c_hi], pref_row[c_hi + 1], hi)
        out_p0[i] = p0
        out_p1[i] = p1


def _run_batch_bounds_dir(
    keys: np.ndarray,
    pref_row: np.ndarray,
    shift_dir: int,
    low_mask: np.uint64,
    los: np.ndarray,
    his: np.ndarray,
    out_p0: np.ndarray,
    out_p1: np.ndarray,
) -> None:
    if los.shape[0] < 2_048:
        _batch_bounds_dir_serial(keys, pref_row, shift_dir, low_mask, los, his, out_p0, out_p1)
    else:
        _batch_bounds_dir(keys, pref_row, shift_dir, low_mask, los, his, out_p0, out_p1)


@dataclass
class QueryResult:
    counts: np.ndarray
    sums: dict[str, np.ndarray]
    avgs: dict[str, np.ndarray]
    stddevs: dict[str, np.ndarray]
    timings_ms: dict[str, float]
    stats: dict[str, float | int | str]


class ExaCoverEngine:
    """High-performance spatial aggregation engine supporting CPU, GPU, and Hybrid CPU/GPU execution."""

    def __init__(
        self,
        index: ExaCoverIndex,
        cost_params: CostParams | None = None,
        gpu_budget_bytes: int = 8 << 30,
        enable_gpu: bool = True,
    ):
        self.index = index
        self.cost_params = cost_params or CostParams()
        self.gpu_budget_bytes = int(gpu_budget_bytes)
        self.enable_gpu = enable_gpu
        self._gpu_cache: dict[tuple[int, tuple[str, ...], tuple[str, ...]], dict] = {}
        self._gpu_compact_cache: dict[tuple[int, tuple[str, ...], tuple[str, ...]], dict] = {}
        self._gpu_dir_tree_cache: dict[tuple[int, ...], tuple] = {}
        self._part_lists_cache: dict[tuple[int, ...], tuple] = {}
        self.n_gpu_evictions: int = 0

    def _partition_gpu_footprint(self, part: ExaCoverPartition, attrs: list[str], sq_attrs: list[str]) -> int:
        # keys(8) + x(8) + y(8) + (8 + 8) per attr + (8 + 8) per sq_attr
        per_row = 24 + 16 * len(attrs) + 16 * len(sq_attrs)
        return part.n_rows * per_row

    def _partition_gpu_footprint_compact(self, part: ExaCoverPartition, attrs: list[str], sq_attrs: list[str]) -> int:
        # Zero-redundancy prefix-derived layout: x(8) + y(8) + pre(8) per attr + pre_sq(8) per sq_attr
        per_row = 16 + 8 * len(attrs) + 8 * len(sq_attrs)
        return part.n_rows * per_row

    def _get_gpu_resident_compact(self, part: ExaCoverPartition, attrs: list[str], sq_attrs: list[str]) -> dict | None:
        if not self.enable_gpu or part.n_rows == 0:
            return None
        need = self._partition_gpu_footprint_compact(part, attrs, sq_attrs)
        budget_cap = int(self.gpu_budget_bytes * 0.85)
        if need > budget_cap:
            return None
        ck = (part.part_id, tuple(attrs), tuple(sq_attrs))
        if ck in self._gpu_compact_cache:
            return self._gpu_compact_cache[ck]
        if self._gpu_cache:
            self._gpu_cache.clear()
            try:
                import cupy as cp
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass
        used = sum(e["bytes"] for e in self._gpu_compact_cache.values())
        if self._gpu_compact_cache and used + need > budget_cap:
            self._gpu_compact_cache.clear()
            self.n_gpu_evictions += 1
        import cupy as cp

        d_xs = cp.asarray(part.x)
        d_ys = cp.asarray(part.y)
        d_pre = [cp.asarray(part.prefix[a]) for a in attrs]
        d_pre_sq = [cp.asarray(part.prefix[f"{q}_sq"]) for q in sq_attrs]
        entry = {
            "d_xs": d_xs,
            "d_ys": d_ys,
            "d_pre": d_pre,
            "d_pre_sq": d_pre_sq,
            "bytes": need,
        }
        self._gpu_compact_cache[ck] = entry
        return entry

    def _get_gpu_resident(self, part: ExaCoverPartition, attrs: list[str], sq_attrs: list[str]) -> dict | None:
        if not self.enable_gpu or part.n_rows == 0:
            return None
        need = self._partition_gpu_footprint(part, attrs, sq_attrs)
        budget_cap = int(self.gpu_budget_bytes * 0.85)
        if need > budget_cap:
            return None
        ck = (part.part_id, tuple(attrs), tuple(sq_attrs))
        if ck in self._gpu_cache:
            return self._gpu_cache[ck]
        if self._gpu_compact_cache:
            self._gpu_compact_cache.clear()
            try:
                import cupy as cp
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass
        used = sum(e["bytes"] for e in self._gpu_cache.values())
        if self._gpu_cache and used + need > budget_cap:
            self.clear_gpu_cache()
            self.n_gpu_evictions += 1
        import cupy as cp

        d_keys = cp.asarray(part.keys)
        d_fence = cp.asarray(part.fence_keys)
        d_xs = cp.asarray(part.x)
        d_ys = cp.asarray(part.y)
        d_pre = [cp.asarray(part.prefix[a]) for a in attrs]
        d_pre_sq = [cp.asarray(part.prefix[f"{q}_sq"]) for q in sq_attrs]
        d_vals = cp.stack([cp.asarray(part.values[a]) for a in attrs], axis=0) if attrs else cp.zeros((1, 1), dtype=cp.int64)
        d_vals_sq = (
            cp.stack(
                [d_vals[attrs.index(q)] ** 2 if q in attrs else cp.asarray(part.values[q]) ** 2 for q in sq_attrs],
                axis=0,
            )
            if sq_attrs
            else cp.zeros((1, 1), dtype=cp.int64)
        )
        entry = {
            "d_keys": d_keys,
            "d_fence": d_fence,
            "d_xs": d_xs,
            "d_ys": d_ys,
            "d_pre": d_pre,
            "d_pre_sq": d_pre_sq,
            "d_vals": d_vals,
            "d_vals_sq": d_vals_sq,
            "bytes": need,
        }
        self._gpu_cache[ck] = entry
        return entry

    def clear_gpu_cache(self) -> None:
        self._gpu_cache.clear()
        self._gpu_compact_cache.clear()
        self._gpu_dir_tree_cache.clear()
        if self.enable_gpu:
            try:
                from exacover.refine_gpu import free_pinned_pool
                free_pinned_pool()
            except Exception:
                try:
                    import cupy as cp
                    cp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass

    def clear_polygon_cache(self) -> None:
        self._part_lists_cache.clear()

    def _get_partition_typed_lists(self, active_parts: list[ExaCoverPartition]) -> tuple:
        ck = tuple(p.part_id for p in active_parts)
        cached = self._part_lists_cache.get(ck)
        if cached is None:
            kl, fl = build_partition_typed_lists(active_parts)
            stride = active_parts[0].fence_stride if active_parts else 1024
            pref_dir, eff_dir = build_partition_prefix_dir(kl, fl, stride, level=self.index.level, dir_level=8)
            shift_dir = 2 * (int(self.index.level) - eff_dir)
            cached = (kl, fl, pref_dir, eff_dir, shift_dir)
            self._part_lists_cache[ck] = cached
        return cached

    def _get_gpu_dir_tree(self) -> tuple:
        """Build or fetch the cached GPU-resident ExaDirTree over all non-empty index partitions."""
        all_parts = [
            self.index.partitions[pid]
            for pid in sorted(self.index.partitions.keys())
            if self.index.partitions[pid].n_rows > 0
        ]
        ck = tuple(p.part_id for p in all_parts)
        cached = self._gpu_dir_tree_cache.get(ck)
        if cached is None:
            from exacover.gpu_cover import build_exa_dir_tree

            kl, fl, pref_dir, eff_dir, shift_dir = self._get_partition_typed_lists(all_parts)
            tree = build_exa_dir_tree(
                ck,
                kl,
                pref_dir,
                eff_dir,
                shift_dir,
                self.index.bbox,
                level=self.index.level,
                mode=self.index.mode,
            )
            col_by_pid = {pid: i for i, pid in enumerate(ck)}
            cached = (tree, col_by_pid)
            self._gpu_dir_tree_cache[ck] = cached
        return cached

    def _build_query_result(
        self,
        total_counts: np.ndarray,
        total_sums: np.ndarray,
        total_sq: np.ndarray,
        attrs: list[str],
        sq_attrs: list[str],
        n_polys: int,
        t_total0: float,
        t_cover_ms: float,
        t_int_ms: float,
        t_bnd_ms: float,
        mode_used: str,
        cover_engine: str,
        covering_mode: str,
        n_int_intervals: int,
        n_raw_int: int,
        n_bnd_cells: int,
        n_bnd_cells_unique: int,
        n_bnd_points: int,
        n_unique_bnd_points: int,
        h2d_bytes: int,
        n_stream_batches: int,
        pred_cost_sum: float,
        nodes_visited: int,
        gamma_ooc: float | None,
    ) -> QueryResult:
        """Rescale fixed-point int64 aggregates to FP64 moments and construct QueryResult."""
        sums_dict: dict[str, np.ndarray] = {}
        avgs_dict: dict[str, np.ndarray] = {}
        stddevs_dict: dict[str, np.ndarray] = {}
        for i, a in enumerate(attrs):
            scale = float(self.index.scales[a])
            s_float = total_sums[i].astype(np.float64) / scale
            sums_dict[a] = s_float
            avgs_dict[a] = np.where(total_counts > 0, s_float / np.maximum(total_counts, 1), np.nan)
        for i, q in enumerate(sq_attrs):
            scale = float(self.index.scales[q])
            ex2 = total_sq[i].astype(np.float64) / (scale * scale * np.maximum(total_counts, 1))
            ex = avgs_dict[q]
            var = np.maximum(ex2 - ex * ex, 0.0)
            stddevs_dict[q] = np.where(total_counts > 0, np.sqrt(var), np.nan)

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        return QueryResult(
            counts=total_counts,
            sums=sums_dict,
            avgs=avgs_dict,
            stddevs=stddevs_dict,
            timings_ms={
                "total_ms": total_ms,
                "cover_ms": t_cover_ms,
                "interior_ms": t_int_ms,
                "boundary_ms": t_bnd_ms,
            },
            stats={
                "backend_used": mode_used,
                "cover_engine": cover_engine,
                "covering_mode": covering_mode,
                "n_polys": n_polys,
                "n_int_intervals": n_int_intervals,
                "n_raw_int_cells": n_raw_int,
                "n_bnd_cells": n_bnd_cells,
                "n_bnd_cells_unique": n_bnd_cells_unique,
                "n_bnd_points": n_bnd_points,
                "n_unique_bnd_points": n_unique_bnd_points,
                "h2d_bytes": h2d_bytes,
                "n_stream_batches": n_stream_batches,
                "predicted_cost_us": pred_cost_sum,
                "nodes_visited": nodes_visited,
                "cover_threads": max(1, int(self.cost_params.cover_threads)),
                "n_gpu_evictions": self.n_gpu_evictions,
                "hybrid_gpu_share": round(gamma_ooc, 4) if (mode_used == "hybrid" and gamma_ooc is not None) else None,
            },
        )

    def _run_interior_dispatch(
        self,
        part: ExaCoverPartition,
        gpu_res: dict | None,
        int_lo: np.ndarray,
        int_hi: np.ndarray,
        int_poly: np.ndarray,
        attrs: list[str],
        sq_attrs: list[str],
        n_polys: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if gpu_res is not None and len(int_lo) > 0:
            from exacover.refine_gpu import run_interior_gpu
            return run_interior_gpu(
                gpu_res["d_keys"],
                gpu_res["d_fence"],
                part.fence_stride,
                gpu_res["d_pre"],
                gpu_res["d_pre_sq"],
                int_lo,
                int_hi,
                int_poly,
                n_polys,
            )
        return _run_interior_cpu(part, int_lo, int_hi, int_poly, attrs, sq_attrs, n_polys)

    def _run_gpu_or_hybrid_boundary(
        self,
        part: ExaCoverPartition,
        gpu_res: dict | None,
        sched: dict,
        edges_all: np.ndarray,
        attrs: list[str],
        sq_attrs: list[str],
        n_polys: int,
        backend: str,
        d_edges=None,
        d_counts=None,
        d_sums=None,
        d_sq=None,
        sync: bool = True,
        gpu_share: float | None = None,
    ):
        from exacover.refine_gpu import (
            run_shared_boundary_gpu_resident,
            run_shared_boundary_gpu_streaming,
        )

        own_acc = d_counts is None
        h2d = 0
        nb_total = 0
        vals_host_list = [part.values[a] for a in attrs]
        sq_src_host_list = [part.values[q] for q in sq_attrs]

        if backend == "hybrid" and gpu_res is None:
            mode_used = "hybrid"
            cell_lens = sched["uniq_p1"] - sched["uniq_p0"]
            tot_uniq_pts = int(cell_lens.sum())
            bytes_per_pt = 16 + 8 * (len(attrs) + len(sq_attrs))
            min_stream_pts = min(20_000, max(2_048, self.gpu_budget_bytes // (4 * bytes_per_pt)))
            if tot_uniq_pts < min_stream_pts or len(cell_lens) < 8:
                c_off = sched["csr_off"]
                rep_counts = np.diff(c_off)
                cpu_p0_arr = np.repeat(sched["uniq_p0"], rep_counts).astype(np.int64, copy=False)
                cpu_p1_arr = np.repeat(sched["uniq_p1"], rep_counts).astype(np.int64, copy=False)
                px_c, py_c, vals_cpu, vsq_cpu, cpu_lp0, cpu_lp1 = _pack_boundary(
                    part, cpu_p0_arr, cpu_p1_arr, attrs, sq_attrs
                )
                cc = np.zeros(n_polys, dtype=np.int64)
                cs = np.zeros((len(attrs), n_polys), dtype=np.int64)
                cq = np.zeros((len(sq_attrs), n_polys), dtype=np.int64)
                refine_cells_cpu_batch(
                    px_c, py_c, vals_cpu, vsq_cpu,
                    cpu_lp0, cpu_lp1,
                    sched["cand_poly"],
                    sched["cand_rx"],
                    sched["cand_ry"],
                    sched["cand_ref_in"],
                    sched["cand_e_start"],
                    sched["cand_e_len"],
                    edges_all, n_polys, cc, cs, cq,
                )
                return cc, cs, cq, 0, 0, mode_used

            if gpu_share is None:
                g_rate = max(self.cost_params.gpu_pts_per_s, 1.0)
                c_rate = max(self.cost_params.cpu_pts_per_s, 1.0)
                gpu_share = g_rate / (g_rate + c_rate)
            else:
                gpu_share = float(gpu_share)
            cell_work = cell_lens.astype(np.int64) * np.maximum(np.diff(sched["csr_off"]).astype(np.int64), 1)
            cum = np.cumsum(cell_work)
            split_idx = int(np.searchsorted(cum, cum[-1] * gpu_share))
            split_idx = max(1, min(split_idx, len(cell_lens) - 1))

            c_off = sched["csr_off"]
            gpu_t_end = int(c_off[split_idx])
            sched_gpu = {
                "uniq_p0": sched["uniq_p0"][:split_idx],
                "uniq_p1": sched["uniq_p1"][:split_idx],
                "csr_off": c_off[: split_idx + 1],
                "cand_poly": sched["cand_poly"][:gpu_t_end],
                "cand_rx": sched["cand_rx"][:gpu_t_end],
                "cand_ry": sched["cand_ry"][:gpu_t_end],
                "cand_ref_in": sched["cand_ref_in"][:gpu_t_end],
                "cand_e_start": sched["cand_e_start"][:gpu_t_end],
                "cand_e_len": sched["cand_e_len"][:gpu_t_end],
                "tile_size": sched["tile_size"],
            }
            rep_counts = np.diff(c_off[split_idx:])
            cpu_p0_arr = np.repeat(sched["uniq_p0"][split_idx:], rep_counts).astype(np.int64, copy=False)
            cpu_p1_arr = np.repeat(sched["uniq_p1"][split_idx:], rep_counts).astype(np.int64, copy=False)

            def _run_cpu_half():
                px_c, py_c, vals_cpu, vsq_cpu, cpu_lp0, cpu_lp1 = _pack_boundary(
                    part, cpu_p0_arr, cpu_p1_arr, attrs, sq_attrs
                )
                cc = np.zeros(n_polys, dtype=np.int64)
                cs = np.zeros((len(attrs), n_polys), dtype=np.int64)
                cq = np.zeros((len(sq_attrs), n_polys), dtype=np.int64)
                refine_cells_cpu_batch(
                    px_c, py_c, vals_cpu, vsq_cpu,
                    cpu_lp0, cpu_lp1,
                    sched["cand_poly"][gpu_t_end:],
                    sched["cand_rx"][gpu_t_end:],
                    sched["cand_ry"][gpu_t_end:],
                    sched["cand_ref_in"][gpu_t_end:],
                    sched["cand_e_start"][gpu_t_end:],
                    sched["cand_e_len"][gpu_t_end:],
                    edges_all, n_polys, cc, cs, cq,
                )
                return cc, cs, cq

            with ThreadPoolExecutor(max_workers=1) as ex:
                fut_cpu = ex.submit(_run_cpu_half)
                gc, gs, gq, hb, nb = run_shared_boundary_gpu_streaming(
                    part.x,
                    part.y,
                    vals_host_list,
                    [],
                    edges_all,
                    sched_gpu,
                    n_polys,
                    self.gpu_budget_bytes,
                    sq_src_host=sq_src_host_list,
                    d_edges=d_edges,
                    d_counts=d_counts,
                    d_sums=d_sums,
                    d_sq=d_sq,
                )
                cc, cs, cq = fut_cpu.result()
            h2d += hb
            nb_total += nb
            if not own_acc:
                return cc, cs, cq, h2d, nb_total, mode_used
            return gc + cc, (gs + cs if len(attrs) else gs), (gq + cq if len(sq_attrs) else gq), h2d, nb_total, mode_used

        if gpu_res is not None:
            mode_used = "gpu_resident"
            res = run_shared_boundary_gpu_resident(
                gpu_res["d_xs"],
                gpu_res["d_ys"],
                gpu_res["d_vals"],
                gpu_res["d_vals_sq"],
                len(attrs),
                len(sq_attrs),
                edges_all,
                sched,
                n_polys,
                d_edges=d_edges,
                d_counts=d_counts,
                d_sums=d_sums,
                d_sq=d_sq,
                sync=sync,
            )
            if not own_acc:
                return None, None, None, 0, 0, mode_used
            gc, gs, gq = res
            return gc, gs, gq, 0, 0, mode_used

        mode_used = "gpu_streaming"
        gc, gs, gq, hb, nb = run_shared_boundary_gpu_streaming(
            part.x,
            part.y,
            vals_host_list,
            [],
            edges_all,
            sched,
            n_polys,
            self.gpu_budget_bytes,
            sq_src_host=sq_src_host_list,
            d_edges=d_edges,
            d_counts=d_counts,
            d_sums=d_sums,
            d_sq=d_sq,
        )
        return gc, gs, gq, hb, nb, mode_used

    def plan_polygons(
        self,
        polygons: list,
        part: ExaCoverPartition,
        covering_mode: str = "dp",
        max_depth: int = 16,
        fixed_depth: int = 12,
        max_cells: int = 64,
    ) -> list[CoveringPlan]:
        cp_params = self.cost_params
        plans: list[CoveringPlan] = []
        for pid, geom in enumerate(polygons):
            if covering_mode == "dp":
                pl = compute_optimal_covering(
                    pid,
                    geom,
                    part.keys,
                    part.fence_keys,
                    self.index.bbox,
                    level=self.index.level,
                    mode=self.index.mode,
                    max_depth=max_depth,
                    c_int=cp_params.c_int,
                    c_split=cp_params.c_split,
                    c_pip=cp_params.c_pip,
                    c_cell=cp_params.c_cell,
                    fence_stride=part.fence_stride,
                )
            elif covering_mode == "fixed":
                pl = compute_fixed_level_covering(
                    pid,
                    geom,
                    part.keys,
                    part.fence_keys,
                    self.index.bbox,
                    fixed_depth=fixed_depth,
                    level=self.index.level,
                    mode=self.index.mode,
                    fence_stride=part.fence_stride,
                )
            elif covering_mode == "max_cells":
                pl = compute_max_cells_covering(
                    pid,
                    geom,
                    part.keys,
                    part.fence_keys,
                    self.index.bbox,
                    max_cells=max_cells,
                    level=self.index.level,
                    mode=self.index.mode,
                    max_depth=max_depth,
                    fence_stride=part.fence_stride,
                )
            else:
                raise ValueError(f"Unknown covering_mode: {covering_mode}")
            plans.append(pl)
        return plans

    def aggregate(
        self,
        polygons: list | PreparedPolySet,
        attrs: list[str] = (),
        sq_attrs: list[str] = (),
        part_ids: list[int] | None = None,
        backend: str = "auto",         # "auto", "gpu", "cpu", "hybrid"
        covering_mode: str = "dp",     # "dp", "fixed", "max_cells"
        max_depth: int = 16,
        fixed_depth: int = 12,
        max_cells: int = 64,
        use_shared_csr: bool = True,
        use_parity: bool = True,
        use_gpu_cover: bool = True,
    ) -> QueryResult:
        t_total0 = time.perf_counter()
        req_attrs = list(attrs)
        sq_attrs = list(sq_attrs)
        attrs = list(req_attrs)
        for q in sq_attrs:
            if q not in attrs:
                attrs.append(q)
        n_polys = polygons.n_polys if isinstance(polygons, PreparedPolySet) else len(polygons)
        if part_ids is None:
            part_ids = sorted(self.index.partitions.keys())

        total_counts = np.zeros(n_polys, dtype=np.int64)
        total_sums = np.zeros((len(attrs), n_polys), dtype=np.int64)
        total_sq = np.zeros((len(sq_attrs), n_polys), dtype=np.int64)

        t_cover_ms = 0.0
        t_int_ms = 0.0
        t_bnd_ms = 0.0
        n_int_intervals = 0
        n_raw_int = 0
        n_bnd_cells = 0
        n_bnd_cells_unique = 0
        n_bnd_points = 0
        n_unique_bnd_points = 0
        h2d_bytes = 0
        n_stream_batches = 0
        pred_cost_sum = 0.0
        nodes_visited = 0
        mode_used = backend
        cover_engine = "host_dp"
        gamma_ooc: float | None = None

        active_parts = [
            self.index.partitions[pid]
            for pid in part_ids
            if pid in self.index.partitions and self.index.partitions[pid].n_rows > 0
        ]
        use_gpu_path = self.enable_gpu and backend in ("auto", "gpu", "hybrid")
        if not use_gpu_path:
            mode_used = "cpu"

        if active_parts and n_polys > 0:
            from exacover.refine_gpu import build_shared_boundary_schedule

            # Cost-Based Execution Router: Compact 45%-smaller VRAM admission selects GPU-Native Cover vs Host/OOC DP
            allow_resident = False
            gpu_parts: list[dict | None] = [None] * len(active_parts)
            cp_base = self.cost_params
            can_gpu_native = (
                use_gpu_path
                and covering_mode == "dp"
                and use_shared_csr
                and use_parity
                and use_gpu_cover
            )
            if can_gpu_native:
                total_compact_bytes = sum(
                    self._partition_gpu_footprint_compact(p, attrs, sq_attrs) for p in active_parts
                )
                budget_cap = int(self.gpu_budget_bytes * 0.85)
                if total_compact_bytes <= budget_cap:
                    for pi_idx, part in enumerate(active_parts):
                        gpu_parts[pi_idx] = self._get_gpu_resident_compact(part, attrs, sq_attrs)
                    if all(gp is not None for gp in gpu_parts):
                        from exacover.gpu_cover import run_gpu_native_cover_and_eval

                        tree, col_by_pid = self._get_gpu_dir_tree()
                        if tree.n_nodes > 0:
                            polyset = polygons if isinstance(polygons, PreparedPolySet) else prepare_polygons(polygons)
                            act_cols = [col_by_pid[p.part_id] for p in active_parts]
                            gc_c, gc_s, gc_q, gc_t, gc_st = run_gpu_native_cover_and_eval(
                                tree, polyset, act_cols, gpu_parts, attrs, sq_attrs, cp_base
                            )
                            if len(attrs):
                                total_sums = gc_s
                            if len(sq_attrs):
                                total_sq = gc_q
                            return self._build_query_result(
                                gc_c, total_sums, total_sq, attrs, sq_attrs, n_polys, t_total0,
                                gc_t["cover_ms"], gc_t["interior_ms"], gc_t["boundary_ms"],
                                "gpu_resident", "gpu_native", covering_mode,
                                gc_st["n_int_intervals"], gc_st["n_raw_int"],
                                gc_st["n_bnd_cells"], gc_st["n_bnd_cells_unique"],
                                gc_st["n_bnd_points"], gc_st["n_unique_bnd_points"],
                                gc_st["h2d_bytes"], gc_st["n_stream_batches"],
                                gc_st["pred_cost_sum"], gc_st["nodes_visited"], gamma_ooc,
                            )

            if use_gpu_path:
                total_active_bytes = sum(self._partition_gpu_footprint(p, attrs, sq_attrs) for p in active_parts)
                budget_cap = int(self.gpu_budget_bytes * 0.85)
                allow_resident = total_active_bytes <= budget_cap
                if allow_resident:
                    mode_used = "gpu_resident"
                else:
                    mode_used = "hybrid" if backend == "hybrid" else "gpu_streaming"

            bytes_per_pt = 16 + 8 * (len(attrs) + len(sq_attrs))
            ooc_bw = float(getattr(cp_base, "ooc_bytes_per_s", 0.0))
            if ooc_bw <= 0.0:
                ooc_bw = 4.0 * (1024 ** 3)
            c_h2d_pt = (float(bytes_per_pt) * 1e6) / ooc_bw
            c_pt_g = float(getattr(cp_base, "c_pt_gpu", 0.0))
            if c_pt_g <= 0.0:
                c_pt_g = float(getattr(cp_base, "c_pt", 0.0))
            c_pt_ooc_gpu = max(c_h2d_pt, c_pt_g)
            c_int_c = float(cp_base.c_int_cpu) if getattr(cp_base, "c_int_cpu", 0.0) > 0.0 else float(cp_base.c_int)
            c_pip_c = cp_base.c_pip_cpu if getattr(cp_base, "c_pip_cpu", 0.0) > 0.0 else cp_base.c_pip
            c_cell_c = cp_base.c_cell_cpu if getattr(cp_base, "c_cell_cpu", 0.0) > 0.0 else cp_base.c_cell
            c_pt_c = float(getattr(cp_base, "c_pt_cpu", 0.0))
            if c_pt_c <= 0.0:
                c_pt_c = 1e6 / max(float(cp_base.cpu_pts_per_s), 1.0)
            if use_gpu_path and not allow_resident and backend == "hybrid":
                r_gpu_ooc = 1e6 / max(c_pt_ooc_gpu + 6.0 * cp_base.c_pip, 1e-6)
                r_cpu_eff = 1e6 / max(c_pt_c + 6.0 * c_pip_c, 1e-6)
                gamma_ooc = float(np.clip(r_gpu_ooc / (r_gpu_ooc + r_cpu_eff), 0.15, 0.85))

            tc0 = time.perf_counter()
            polyset = polygons if isinstance(polygons, PreparedPolySet) else prepare_polygons(polygons)
            keys_list, fence_list, pref_dir, eff_dir, shift_dir = self._get_partition_typed_lists(active_parts)
            low_mask = np.uint64((1 << shift_dir) - 1) if shift_dir > 0 else np.uint64(0)
            stride = active_parts[0].fence_stride
            cover_threads = max(1, int(cp_base.cover_threads))
            if covering_mode == "dp":
                if not use_gpu_path:
                    cp_dp = replace(
                        cp_base,
                        c_int=c_int_c,
                        c_pt=c_pt_c,
                        c_pip=c_pip_c,
                        c_cell=c_cell_c,
                    )
                elif allow_resident:
                    cp_dp = replace(cp_base, c_pt=c_pt_g)
                elif backend == "hybrid" and gamma_ooc is not None:
                    cp_dp = replace(
                        cp_base,
                        c_int=c_int_c,
                        c_pt=max(gamma_ooc * c_pt_ooc_gpu, (1.0 - gamma_ooc) * c_pt_c),
                        c_pip=max(gamma_ooc * cp_base.c_pip, (1.0 - gamma_ooc) * c_pip_c),
                        c_cell=max(gamma_ooc * cp_base.c_cell, (1.0 - gamma_ooc) * c_cell_c),
                    )
                else:
                    cp_dp = replace(cp_base, c_int=c_int_c, c_pt=c_pt_ooc_gpu)
                fc = cover_batch(
                    polyset,
                    keys_list,
                    fence_list,
                    stride=stride,
                    bbox=self.index.bbox,
                    level=self.index.level,
                    mode=self.index.mode,
                    max_depth=max_depth,
                    cp=cp_dp,
                    n_threads=cover_threads,
                    pref_dir=pref_dir,
                    dir_level=eff_dir,
                )
            elif covering_mode == "fixed":
                cp_fixed = CostParams(
                    c_int=0.0,
                    c_split=0.0,
                    c_pip=1e9,
                    c_cell=0.0,
                    c_split_raw=0.0,
                    cover_threads=cover_threads,
                    c_split_base=0.0,
                    c_split_part=0.0,
                    c_cell_part=0.0,
                    c_pt=0.0,
                    c_poly_base=0.0,
                    c_poly_part=0.0,
                )
                fc = cover_batch(
                    polyset,
                    keys_list,
                    fence_list,
                    stride=stride,
                    bbox=self.index.bbox,
                    level=self.index.level,
                    mode=self.index.mode,
                    max_depth=fixed_depth,
                    cp=cp_fixed,
                    n_threads=cover_threads,
                    pref_dir=pref_dir,
                    dir_level=eff_dir,
                )
            elif covering_mode == "max_cells":
                fc = cover_max_cells_batch(
                    polyset,
                    keys_list,
                    fence_list,
                    stride=stride,
                    bbox=self.index.bbox,
                    level=self.index.level,
                    mode=self.index.mode,
                    max_cells=max_cells,
                    max_depth=max_depth,
                    n_threads=cover_threads,
                    pref_dir=pref_dir,
                    dir_level=eff_dir,
                )
            else:
                raise ValueError(f"Unknown covering_mode: {covering_mode}")
            t_cover_ms = (time.perf_counter() - tc0) * 1000.0

            if allow_resident:
                for pi_idx, part in enumerate(active_parts):
                    gpu_parts[pi_idx] = self._get_gpu_resident(part, attrs, sq_attrs)

            pred_cost_sum = fc.pred_cost_sum if covering_mode == "dp" else 0.0
            nodes_visited = fc.nodes_visited
            n_raw_int = fc.raw_interior_cells
            n_int_intervals = len(fc.int_lo)
            n_bnd_cells = len(fc.b_lo)

            # Interior pass: hoisted GPU batching when resident, CPU prefix sums otherwise
            ti0 = time.perf_counter()
            if n_int_intervals > 0:
                if allow_resident:
                    import cupy as cp
                    from exacover.refine_gpu import run_interior_gpu

                    d_int_lo = cp.asarray(np.ascontiguousarray(fc.int_lo, dtype=np.uint64))
                    d_int_hi = cp.asarray(np.ascontiguousarray(fc.int_hi, dtype=np.uint64))
                    d_int_poly = cp.asarray(np.ascontiguousarray(fc.int_poly, dtype=np.int32))
                    d_ic = cp.zeros(n_polys, dtype=cp.uint64)
                    d_is = cp.zeros((max(len(attrs), 1), n_polys), dtype=cp.uint64)
                    d_iq = cp.zeros((max(len(sq_attrs), 1), n_polys), dtype=cp.uint64)
                    for pi_idx, part in enumerate(active_parts):
                        gres = gpu_parts[pi_idx]
                        run_interior_gpu(
                            gres["d_keys"],
                            gres["d_fence"],
                            part.fence_stride,
                            gres["d_pre"],
                            gres["d_pre_sq"],
                            fc.int_lo,
                            fc.int_hi,
                            fc.int_poly,
                            n_polys,
                            d_lo=d_int_lo,
                            d_hi=d_int_hi,
                            d_poly=d_int_poly,
                            d_counts=d_ic,
                            d_sums=d_is,
                            d_sq=d_iq,
                            sync=False,
                        )
                    cp.cuda.Stream.null.synchronize()
                    total_counts += d_ic.get().astype(np.int64)
                    if len(attrs):
                        total_sums += d_is.get().astype(np.int64)[: len(attrs)]
                    if len(sq_attrs):
                        total_sq += d_iq.get().astype(np.int64)[: len(sq_attrs)]
                    del d_int_lo, d_int_hi, d_int_poly, d_ic, d_is, d_iq
                else:
                    for pi_idx, part in enumerate(active_parts):
                        ic, isum, isq = _run_interior_cpu(
                            part, fc.int_lo, fc.int_hi, fc.int_poly, attrs, sq_attrs, n_polys,
                            pref_row=pref_dir[pi_idx], shift_dir=shift_dir,
                        )
                        total_counts += ic
                        if len(attrs):
                            total_sums += isum
                        if len(sq_attrs):
                            total_sq += isq
            t_int_ms = (time.perf_counter() - ti0) * 1000.0

            # Boundary pass: CSR scheduling + hoisted d_edges and GPU accumulators inside timed window
            tb0 = time.perf_counter()
            base_sched = None
            uniq_lo = np.empty(0, dtype=np.uint64)
            uniq_hi = np.empty(0, dtype=np.uint64)
            edges_all = np.empty((0, 4), dtype=np.float64)
            if n_bnd_cells > 0:
                if use_parity:
                    b_rx = fc.b_rx
                    b_ry = fc.b_ry
                    b_rin = fc.b_rin
                    b_es = fc.b_es
                    b_el = fc.b_el
                    edges_all = fc.b_edges
                else:
                    b_rx = np.full(n_bnd_cells, self.index.bbox[0] - 10.0, dtype=np.float64)
                    b_ry = np.full(n_bnd_cells, self.index.bbox[1] - 10.0, dtype=np.float64)
                    b_rin = np.zeros(n_bnd_cells, dtype=np.int32)
                    edges_all = polyset.edges_all
                    poly_lens = np.diff(polyset.poly_edge_off).astype(np.int32, copy=False)
                    b_es = polyset.poly_edge_off[fc.b_poly].astype(np.int32, copy=False)
                    b_el = poly_lens[fc.b_poly]

                if use_shared_csr:
                    base_sched = build_shared_boundary_schedule(
                        fc.b_lo, fc.b_hi, fc.b_poly, b_rx, b_ry, b_rin, b_es, b_el
                    )
                else:
                    base_sched = {
                        "uniq_p0": fc.b_lo,
                        "uniq_p1": fc.b_hi,
                        "csr_off": np.arange(n_bnd_cells + 1, dtype=np.int32),
                        "cand_poly": fc.b_poly,
                        "cand_rx": b_rx,
                        "cand_ry": b_ry,
                        "cand_ref_in": b_rin,
                        "cand_e_start": b_es,
                        "cand_e_len": b_el,
                        "tile_size": 128,
                    }
                uniq_lo = base_sched["uniq_p0"]
                uniq_hi = base_sched["uniq_p1"]
                n_bnd_cells_unique = len(uniq_lo)
                deg_all = np.diff(base_sched["csr_off"])

            if base_sched is not None and n_bnd_cells_unique > 0:
                if use_gpu_path:
                    import cupy as cp

                    d_edges_shared = (
                        cp.asarray(np.ascontiguousarray(edges_all, dtype=np.float64))
                        if len(edges_all) > 0
                        else cp.empty((0, 4), dtype=np.float64)
                    )
                    d_bc = cp.zeros(n_polys, dtype=cp.uint64)
                    d_bs = cp.zeros((max(len(attrs), 1), n_polys), dtype=cp.uint64)
                    d_bq = cp.zeros((max(len(sq_attrs), 1), n_polys), dtype=cp.uint64)
                    if not allow_resident:
                        h2d_bytes += int(d_edges_shared.nbytes)
                any_hybrid = False
                seen_mode = None

                for pi_idx, part in enumerate(active_parts):
                    u_p0 = np.empty(n_bnd_cells_unique, dtype=np.int64)
                    u_p1 = np.empty(n_bnd_cells_unique, dtype=np.int64)
                    _run_batch_bounds_dir(part.keys, pref_dir[pi_idx], shift_dir, low_mask, uniq_lo, uniq_hi, u_p0, u_p1)
                    lens = u_p1 - u_p0
                    nz_mask = lens > 0
                    if not np.any(nz_mask):
                        continue

                    n_bnd_points += int(np.sum(lens * deg_all))
                    n_unique_bnd_points += int(lens.sum())

                    if np.all(nz_mask):
                        part_sched = dict(base_sched)
                        part_sched["uniq_p0"] = u_p0
                        part_sched["uniq_p1"] = u_p1
                    else:
                        keep_task = np.repeat(nz_mask, deg_all)
                        nz_deg = deg_all[nz_mask]
                        nz_csr = np.empty(len(nz_deg) + 1, dtype=np.int32)
                        nz_csr[0] = 0
                        np.cumsum(nz_deg, out=nz_csr[1:])
                        part_sched = {
                            "uniq_p0": u_p0[nz_mask],
                            "uniq_p1": u_p1[nz_mask],
                            "csr_off": nz_csr,
                            "cand_poly": base_sched["cand_poly"][keep_task],
                            "cand_rx": base_sched["cand_rx"][keep_task],
                            "cand_ry": base_sched["cand_ry"][keep_task],
                            "cand_ref_in": base_sched["cand_ref_in"][keep_task],
                            "cand_e_start": base_sched["cand_e_start"][keep_task],
                            "cand_e_len": base_sched["cand_e_len"][keep_task],
                            "tile_size": base_sched["tile_size"],
                        }

                    if not use_gpu_path:
                        rep = np.diff(part_sched["csr_off"])
                        t_p0 = np.repeat(part_sched["uniq_p0"], rep).astype(np.int64, copy=False)
                        t_p1 = np.repeat(part_sched["uniq_p1"], rep).astype(np.int64, copy=False)
                        px_b, py_b, vals_cpu, vsq_cpu, lp0, lp1 = _pack_boundary(
                            part, t_p0, t_p1, attrs, sq_attrs
                        )
                        bc_c = np.zeros(n_polys, dtype=np.int64)
                        bc_s = np.zeros((len(attrs), n_polys), dtype=np.int64)
                        bc_q = np.zeros((len(sq_attrs), n_polys), dtype=np.int64)
                        refine_cells_cpu_batch(
                            px_b, py_b, vals_cpu, vsq_cpu,
                            lp0, lp1,
                            part_sched["cand_poly"],
                            part_sched["cand_rx"],
                            part_sched["cand_ry"],
                            part_sched["cand_ref_in"],
                            part_sched["cand_e_start"],
                            part_sched["cand_e_len"],
                            edges_all, n_polys, bc_c, bc_s, bc_q,
                        )
                        total_counts += bc_c
                        if len(attrs):
                            total_sums += bc_s
                        if len(sq_attrs):
                            total_sq += bc_q
                    else:
                        cc, cs, cq, hb, nb, cur_mode = self._run_gpu_or_hybrid_boundary(
                            part,
                            gpu_parts[pi_idx],
                            part_sched,
                            edges_all,
                            attrs,
                            sq_attrs,
                            n_polys,
                            backend,
                            d_edges=d_edges_shared,
                            d_counts=d_bc,
                            d_sums=d_bs,
                            d_sq=d_bq,
                            sync=False,
                            gpu_share=gamma_ooc,
                        )
                        h2d_bytes += hb
                        n_stream_batches += nb
                        if cur_mode == "hybrid":
                            any_hybrid = True
                        seen_mode = cur_mode
                        if cc is not None:
                            total_counts += cc
                            if len(attrs):
                                total_sums += cs
                            if len(sq_attrs):
                                total_sq += cq

                if use_gpu_path:
                    cp.cuda.Stream.null.synchronize()
                    total_counts += d_bc.get().astype(np.int64)
                    if len(attrs):
                        total_sums += d_bs.get().astype(np.int64)[: len(attrs)]
                    if len(sq_attrs):
                        total_sq += d_bq.get().astype(np.int64)[: len(sq_attrs)]
                    del d_edges_shared, d_bc, d_bs, d_bq
                    if any_hybrid:
                        mode_used = "hybrid"
                    elif seen_mode is not None:
                        mode_used = seen_mode
            t_bnd_ms = (time.perf_counter() - tb0) * 1000.0

        return self._build_query_result(
            total_counts, total_sums, total_sq, attrs, sq_attrs, n_polys, t_total0,
            t_cover_ms, t_int_ms, t_bnd_ms, mode_used, cover_engine, covering_mode,
            n_int_intervals, n_raw_int, n_bnd_cells, n_bnd_cells_unique,
            n_bnd_points, n_unique_bnd_points, h2d_bytes, n_stream_batches,
            pred_cost_sum, nodes_visited, gamma_ooc,
        )
