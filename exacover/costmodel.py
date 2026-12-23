"""Hardware microbenchmark calibration for ExaCover cost-model constants (c_int, c_split, c_pt, c_pip, c_cell, ooc_bytes_per_s)."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import time

from numba import njit, prange
import numpy as np

from exacover.cover import filter_edges_aabb
from exacover.encode import cell_key_range_and_ori, child_hilbert_step
from exacover.layout import _lower_bound, fence_searchsorted
from exacover.refine_cpu import refine_cells_cpu_batch


@njit
def _bench_interior(
    keys: np.ndarray,
    fence: np.ndarray,
    los: np.ndarray,
    his: np.ndarray,
    pre: np.ndarray,
    stride: int,
) -> int:
    acc = 0
    for i in range(los.shape[0]):
        p0 = fence_searchsorted(keys, fence, los[i], stride)
        p1 = fence_searchsorted(keys, fence, his[i], stride)
        acc += int(pre[p1] - pre[p0])
    return acc


@njit(nogil=True)
def _bench_split_multi(
    keys: np.ndarray,
    edges: np.ndarray,
    eidx: np.ndarray,
    n_iter: int,
    n_parts_sim: int,
    mode: int,
) -> int:
    """Measure one node's 4-child AABB filters, Hilbert steps, ref-parity work, and n_parts_sim L8-narrowed 3-splits."""
    acc = 0
    n_k = keys.shape[0]
    ori = np.int64(0)
    for i in range(n_iter):
        # Cycle window spans across 256..16K (L8-narrowed quadtree split slices)
        window = 256 << ((i & 3) * 2)
        if window > n_k:
            window = n_k
        span_lo = max(1, n_k - window)

        for dx in range(2):
            cx0 = 0.2 + 0.1 * dx
            for dy in range(2):
                cy0 = 0.2 + 0.1 * dy
                sub = filter_edges_aabb(edges, eidx, cx0, cy0, cx0 + 0.1, cy0 + 0.1)
                acc += sub.shape[0]
                q, co = child_hilbert_step(ori, dx, dy, mode)
                acc += q + co
                rx = cx0 + 0.05
                ry = cy0 + 0.05
                best = 1e300
                crossings = 0
                rdx = rx - 0.15
                rdy = ry - 0.15
                for j in range(sub.shape[0]):
                    eid = sub[j]
                    ax = edges[eid, 0]
                    ay = edges[eid, 1]
                    bx = edges[eid, 2]
                    by = edges[eid, 3]
                    ex = bx - ax
                    ey = by - ay
                    l2 = ex * ex + ey * ey
                    t = 0.0 if l2 == 0.0 else ((rx - ax) * ex + (ry - ay) * ey) / l2
                    if t < 0.0:
                        t = 0.0
                    elif t > 1.0:
                        t = 1.0
                    qx = ax + t * ex
                    qy = ay + t * ey
                    d2 = (rx - qx) * (rx - qx) + (ry - qy) * (ry - qy)
                    if d2 < best:
                        best = d2
                    sa = rdx * (ay - 0.15) - rdy * (ax - 0.15)
                    sb = rdx * (by - 0.15) - rdy * (bx - 0.15)
                    if (sa > 0.0) != (sb > 0.0):
                        crossings ^= 1
                if best > 1e-24:
                    acc += 1 + crossings
        for p in range(n_parts_sim):
            a0 = (i * 1000003 + p * 7919) % span_lo
            a4 = a0 + window
            if a4 > n_k:
                a4 = n_k
            lo = keys[a0]
            hi = keys[a4 - 1]
            q_span = (hi - lo) >> np.uint64(2)
            k1 = lo + q_span
            k2 = k1 + q_span
            k3 = k2 + q_span
            m2 = _lower_bound(keys, a0, a4, k2)
            m1 = _lower_bound(keys, a0, m2, k1)
            m3 = _lower_bound(keys, m2, a4, k3)
            acc += (m1 - a0) + (m2 - m1) + (m3 - m2) + (a4 - m3)
        ori = (ori + 1) & 3
    return acc


@njit(nogil=True)
def _bench_poly_init(
    keys: np.ndarray,
    n_iter: int,
    n_parts_sim: int,
    mode: int,
) -> int:
    """Measure per-polygon root key-range mapping + L8-narrowed single-slice bound lookups."""
    acc = 0
    nk = keys.shape[0]
    span = max(1, nk - 512)
    for i in range(n_iter):
        cx = (i * 7) & 63
        cy = (i * 13) & 63
        r_lo, r_hi, r_ori = cell_key_range_and_ori(6, cx, cy, 20, mode)
        acc += int(r_ori)
        for p in range(n_parts_sim):
            b0 = (i * 97 + p * 104729) % span
            b1 = b0 + 512
            lo = keys[b0 + 64]
            hi = keys[b0 + 448]
            if r_lo < lo:
                a0 = _lower_bound(keys, b0, b1, lo)
            else:
                a0 = _lower_bound(keys, b0, b1, lo)
            a1 = _lower_bound(keys, a0, b1, hi)
            if hi > r_hi:
                acc += a1 - a0
            else:
                acc += a1 - a0 + 1
    return acc


@njit(parallel=True)
def _bench_bounds_part(
    keys: np.ndarray,
    fence: np.ndarray,
    stride: int,
    los: np.ndarray,
    his: np.ndarray,
) -> int:
    """Measure parallel per-partition fence+upper-bound batch lookups mirroring _batch_bounds."""
    nk = keys.shape[0]
    out = np.empty(los.shape[0], dtype=np.int64)
    for i in prange(los.shape[0]):
        p0 = fence_searchsorted(keys, fence, los[i], stride)
        if p0 >= nk or keys[p0] >= his[i]:
            p1 = p0
        elif p0 + stride < nk and keys[p0 + stride] >= his[i]:
            p1 = _lower_bound(keys, p0, p0 + stride, his[i])
        else:
            p1 = fence_searchsorted(keys, fence, his[i], stride)
        out[i] = p1 - p0
    return int(out.sum())


@njit(nogil=True)
def _bench_gather_copy_njit(
    x: np.ndarray,
    y: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    sp0: np.ndarray,
    sp1: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    pvals: np.ndarray,
) -> int:
    """Mirror _coalesce_segments_njit + _copy_and_remap_njit gather across 2 attributes."""
    n = sp0.shape[0]
    cur = 0
    for k in range(n):
        s = sp0[k]
        e = sp1[k]
        ln = e - s
        for t in range(ln):
            px[cur + t] = x[s + t]
            py[cur + t] = y[s + t]
            pvals[0, cur + t] = v0[s + t]
            pvals[1, cur + t] = v1[s + t]
        cur += ln
    return cur


def _measure_diff_pair(
    fn_small,
    fn_large,
    min_dt_large: float = 0.05,
    trials: int = 7,
    max_reps: int = 4096,
) -> tuple[float, float, float, int]:
    """Run interleaved paired measurements using p25 to resist background jitter without downward bias."""
    _ = fn_small()
    _ = fn_large()
    reps = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(reps):
            _ = fn_large()
        dt_large = time.perf_counter() - t0
        if dt_large >= min_dt_large or reps >= max_reps:
            break
        reps = min(max_reps, reps * 2)

    ts_s = []
    ts_l = []
    deltas = []
    for tr in range(trials):
        if tr % 2 == 0:
            t0 = time.perf_counter()
            for _ in range(reps):
                _ = fn_small()
            ds = (time.perf_counter() - t0) / reps
            t0 = time.perf_counter()
            for _ in range(reps):
                _ = fn_large()
            dl = (time.perf_counter() - t0) / reps
        else:
            t0 = time.perf_counter()
            for _ in range(reps):
                _ = fn_large()
            dl = (time.perf_counter() - t0) / reps
            t0 = time.perf_counter()
            for _ in range(reps):
                _ = fn_small()
            ds = (time.perf_counter() - t0) / reps
        ts_s.append(ds)
        ts_l.append(dl)
        deltas.append(dl - ds)
    return float(np.percentile(ts_s, 25.0)), float(np.percentile(ts_l, 25.0)), float(np.median(deltas)), reps


def _make_bench_edges(n_edges: int) -> np.ndarray:
    """Construct distinct non-degenerate test segments in [0.05, 0.95]^2."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_edges, endpoint=False)
    r0 = 0.15 + 0.25 * ((np.arange(n_edges) % 5) / 4.0)
    r1 = 0.18 + 0.25 * (((np.arange(n_edges) + 2) % 5) / 4.0)
    ax = 0.5 + r0 * np.cos(angles)
    ay = 0.5 + r0 * np.sin(angles)
    bx = 0.5 + r1 * np.cos(angles + 0.73)
    by = 0.5 + r1 * np.sin(angles + 0.73)
    return np.ascontiguousarray(np.column_stack([ax, ay, bx, by]), dtype=np.float64)


@dataclass
class CostParams:
    # Units: microseconds (throughputs in pts/s and bytes/s)
    c_int: float = 0.05
    c_split: float = 0.15
    c_pip: float = 0.001
    c_cell: float = 1.50
    cpu_pts_per_s: float = 5e7
    gpu_pts_per_s: float = 2e8
    device_name: str = "unknown"
    c_split_raw: float = 0.0
    cover_threads: int = 1
    c_split_base: float = 0.0
    c_split_part: float = 0.0
    c_cell_part: float = 0.0
    c_int_cpu: float = 0.0
    c_pip_cpu: float = 0.0
    c_cell_cpu: float = 0.0
    c_pt: float = 0.0
    c_pt_gpu: float = 0.0
    c_pt_cpu: float = 0.0
    ooc_bytes_per_s: float = 0.0
    c_poly_base: float = 0.0
    c_poly_part: float = 0.0
    calib_note: str = ""

    @property
    def c_split_eff(self) -> float:
        if self.c_split > 0.0:
            return self.c_split
        if self.c_split_raw > 0.0:
            return self.c_split_raw / max(self.cover_threads, 1)
        return self.c_split

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "CostParams":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def calibrate_cost_model(use_gpu: bool = True) -> CostParams:
    """Run compiled @njit & GPU microbenchmarks (>=50ms windows) with partition-aware, per-point, and OOC DMA calibration."""
    try:
        from exacover.refine_gpu import build_shared_boundary_schedule
    except Exception:
        build_shared_boundary_schedule = None

    rng = np.random.default_rng(7)
    n = 1_000_000
    keys = np.sort(rng.integers(0, 1 << 40, size=n, dtype=np.uint64))
    fence = keys[::1024].copy()
    pre = np.arange(n + 1, dtype=np.int64)
    cover_threads = min(16, os.cpu_count() or 1)

    # 1. Measure c_int inside compiled @njit loop (>= 50 ms)
    n_int_bench = 200_000
    los = np.sort(rng.integers(0, 1 << 40, size=n_int_bench, dtype=np.uint64))
    his = los + np.uint64(1 << 24)
    _ = _bench_interior(keys, fence, los[:100], his[:100], pre, 1024)
    reps_int = 1
    while True:
        t0 = time.perf_counter()
        acc = 0
        for _ in range(reps_int):
            acc += _bench_interior(keys, fence, los, his, pre, 1024)
        dt_int = time.perf_counter() - t0
        if dt_int >= 0.05 or reps_int >= 64:
            break
        reps_int *= 2
    c_int_cpu = (dt_int * 1e6) / (reps_int * n_int_bench)
    _ = acc

    # 2. Measure c_split_raw, (c_split_base, c_split_part), (c_poly_base, c_poly_part), and c_cell_part on 8M keys (64 MiB > L3)
    n_split_keys = 8_000_000
    split_keys = np.sort(rng.integers(0, 1 << 40, size=n_split_keys, dtype=np.uint64))
    split_fence = split_keys[::1024].copy()
    edges = _make_bench_edges(16)
    eidx = np.arange(16, dtype=np.int32)
    _ = _bench_split_multi(split_keys, edges, eidx, 100, 1, 0)
    n_split_iter = 25_000
    while True:
        t0 = time.perf_counter()
        acc_s = _bench_split_multi(split_keys, edges, eidx, n_split_iter, 1, 0)
        dt_split = time.perf_counter() - t0
        if dt_split >= 0.05 or n_split_iter >= 3_200_000:
            break
        n_split_iter *= 2
    _ = acc_s
    c_split_raw = (dt_split * 1e6) / n_split_iter

    with ThreadPoolExecutor(max_workers=cover_threads) as pool:
        n_split_par = max(4_000, n_split_iter // max(cover_threads * 2, 1))
        ds_sp, _, dd_sp, _ = _measure_diff_pair(
            lambda: list(
                pool.map(
                    lambda _tid: _bench_split_multi(split_keys, edges, eidx, n_split_par, 1, 0),
                    range(cover_threads),
                )
            ),
            lambda: list(
                pool.map(
                    lambda _tid: _bench_split_multi(split_keys, edges, eidx, n_split_par, 9, 0),
                    range(cover_threads),
                )
            ),
            min_dt_large=0.05,
            trials=7,
            max_reps=64,
        )
        n_poly_par = max(512, n_split_par // 4)
        ds_pi, _, dd_pi, _ = _measure_diff_pair(
            lambda: list(
                pool.map(
                    lambda _tid: _bench_poly_init(split_keys, n_poly_par, 1, 0),
                    range(cover_threads),
                )
            ),
            lambda: list(
                pool.map(
                    lambda _tid: _bench_poly_init(split_keys, n_poly_par, 9, 0),
                    range(cover_threads),
                )
            ),
            min_dt_large=0.05,
            trials=7,
            max_reps=64,
        )
    denom_split = max(cover_threads, 1) * n_split_par
    t_1 = (ds_sp * 1e6) / denom_split
    dt_8 = (dd_sp * 1e6) / denom_split
    c_split_part = max(dt_8 / 8.0, 0.005)
    c_split_base = max(t_1 - c_split_part, 0.01)
    c_split_eff = c_split_base + c_split_part

    denom_poly = max(cover_threads, 1) * n_poly_par
    tp_1 = (ds_pi * 1e6) / denom_poly
    dt_pi_8 = (dd_pi * 1e6) / denom_poly
    c_poly_part = max(dt_pi_8 / 8.0, 0.01)
    c_poly_base = max(tp_1 - c_poly_part, 0.05)

    # Differential parallel per-partition boundary-lookup overhead (20k vs 120k intervals on 8M keys)
    los_b120 = np.sort(rng.integers(0, 1 << 40, size=120_000, dtype=np.uint64))
    his_b120 = los_b120 + np.uint64(1 << 20)
    los_b20 = los_b120[:20_000]
    his_b20 = his_b120[:20_000]
    _, _, dd_bp, _ = _measure_diff_pair(
        lambda: _bench_bounds_part(split_keys, split_fence, 1024, los_b20, his_b20),
        lambda: _bench_bounds_part(split_keys, split_fence, 1024, los_b120, his_b120),
    )
    c_cell_part = max((dd_bp * 1e6) / 100_000.0, 0.002) if dd_bp > 0.0 else 0.002
    del split_keys, split_fence

    c_int = c_int_cpu

    # 3. Differential CPU boundary refinement + gather cost: 200k pts (100 distinct polys), n_edges=8 vs n_edges=40
    m_pts_cpu = 200_000
    xs_c = rng.uniform(0.0, 1.0, size=m_pts_cpu)
    ys_c = rng.uniform(0.0, 1.0, size=m_pts_cpu)
    vals_c = np.ones((2, m_pts_cpu), dtype=np.int64)
    vsq_c = np.empty((0, m_pts_cpu), dtype=np.int64)
    b_edges_8 = _make_bench_edges(8)
    b_edges_40 = _make_bench_edges(40)
    b_edges_64 = _make_bench_edges(64)
    n_tasks_cpu = 100
    tp0_c = np.arange(0, m_pts_cpu, 2000, dtype=np.int64)
    tp1_c = tp0_c + 2000
    pid_c = np.arange(n_tasks_cpu, dtype=np.int32)
    z_fc = np.zeros(n_tasks_cpu, dtype=np.float64)
    z_ic = np.zeros(n_tasks_cpu, dtype=np.int32)
    el_8c = np.full(n_tasks_cpu, 8, dtype=np.int32)
    el_40c = np.full(n_tasks_cpu, 40, dtype=np.int32)
    oc = np.zeros(n_tasks_cpu, dtype=np.int64)
    os_ = np.zeros((2, n_tasks_cpu), dtype=np.int64)
    oq = np.zeros((0, n_tasks_cpu), dtype=np.int64)

    ds_cpu, dl_cpu, dd_cpu, _ = _measure_diff_pair(
        lambda: refine_cells_cpu_batch(
            xs_c, ys_c, vals_c, vsq_c, tp0_c, tp1_c, pid_c, z_fc, z_fc, z_ic, z_ic,
            el_8c, b_edges_8, n_tasks_cpu, oc, os_, oq,
        ),
        lambda: refine_cells_cpu_batch(
            xs_c, ys_c, vals_c, vsq_c, tp0_c, tp1_c, pid_c, z_fc, z_fc, z_ic, z_ic,
            el_40c, b_edges_40, n_tasks_cpu, oc, os_, oq,
        ),
    )

    # Measure CPU _pack_boundary gather overhead across out-of-L3 4M host rows (128 MiB)
    n_src_pack = 4_000_000
    xs_src = rng.uniform(0.0, 1.0, size=n_src_pack)
    ys_src = rng.uniform(0.0, 1.0, size=n_src_pack)
    v0_src = np.ones(n_src_pack, dtype=np.int64)
    v1_src = np.ones(n_src_pack, dtype=np.int64)
    sp0_g = np.sort(rng.integers(0, n_src_pack - 2001, size=n_tasks_cpu, dtype=np.int64))
    sp1_g = sp0_g + 2000
    px_tmp = np.empty(m_pts_cpu, dtype=np.float64)
    py_tmp = np.empty(m_pts_cpu, dtype=np.float64)
    pv_tmp = np.empty((2, m_pts_cpu), dtype=np.int64)

    def _run_pack_cpu():
        order_p = np.lexsort((sp1_g, sp0_g))
        return _bench_gather_copy_njit(xs_src, ys_src, v0_src, v1_src, sp0_g[order_p], sp1_g[order_p], px_tmp, py_tmp, pv_tmp)

    _ = _run_pack_cpu()
    reps_pack = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(reps_pack):
            _ = _run_pack_cpu()
        if (time.perf_counter() - t0) >= 0.05 or reps_pack >= 1024:
            break
        reps_pack *= 2
    t_pack_trials = []
    for _ in range(7):
        t0 = time.perf_counter()
        for _ in range(reps_pack):
            _ = _run_pack_cpu()
        t_pack_trials.append((time.perf_counter() - t0) / reps_pack)
    dt_pack_cpu = float(np.percentile(t_pack_trials, 25.0))
    del xs_src, ys_src, v0_src, v1_src, px_tmp, py_tmp, pv_tmp

    if dd_cpu > 0.0:
        c_pip_cpu = max((dd_cpu * 1e6) / (m_pts_cpu * 32.0), 1e-5)
    else:
        c_pip_cpu = max((dl_cpu * 1e6) / (m_pts_cpu * 40.0) * 0.25, 1e-5)
    c_pack_cpu = (dt_pack_cpu * 1e6) / m_pts_cpu
    t_pt_cpu_8 = (ds_cpu * 1e6) / m_pts_cpu
    c_pt_cpu = max(t_pt_cpu_8 - 8.0 * c_pip_cpu, 1e-5) + c_pack_cpu
    cpu_pts_per_s = m_pts_cpu / max(ds_cpu + dt_pack_cpu, 1e-9)

    # End-to-end differential CPU c_cell (2k vs 22k 1-pt cells including build_shared_boundary_schedule)
    tp0_c2 = np.arange(22_000, dtype=np.int64)
    tp1_c2 = tp0_c2 + 1
    pid_c2 = (np.arange(22_000) % n_tasks_cpu).astype(np.int32)
    z_f2 = np.zeros(22_000, dtype=np.float64)
    z_i2 = np.zeros(22_000, dtype=np.int32)
    el_c2 = np.full(22_000, 8, dtype=np.int32)
    tp0_c1, tp1_c1 = tp0_c2[:2_000], tp1_c2[:2_000]
    pid_c1, z_f1, z_i1, el_c1 = pid_c2[:2_000], z_f2[:2_000], z_i2[:2_000], el_c2[:2_000]

    def _cpu_cell_pass(p0, p1, pid_a, rf, ri, el_a):
        if build_shared_boundary_schedule is not None:
            _ = build_shared_boundary_schedule(p0, p1, pid_a, rf, rf, ri, ri, el_a)
        refine_cells_cpu_batch(xs_c, ys_c, vals_c, vsq_c, p0, p1, pid_a, rf, rf, ri, ri, el_a, b_edges_8, n_tasks_cpu, oc, os_, oq)

    _, dl_cc, dd_cc, _ = _measure_diff_pair(
        lambda: _cpu_cell_pass(tp0_c1, tp1_c1, pid_c1, z_f1, z_i1, el_c1),
        lambda: _cpu_cell_pass(tp0_c2, tp1_c2, pid_c2, z_f2, z_i2, el_c2),
    )
    c_cell_cpu = max((dd_cc * 1e6) / 20_000.0, 0.05) if dd_cc > 0.0 else max((dl_cc * 1e6) / 22_000.0, 0.05)

    dev_name = "CPU"
    gpu_pts_per_s = 0.0
    c_pip = c_pip_cpu
    c_cell = c_cell_cpu
    c_pt_gpu = 0.0
    ooc_bytes_per_s = 0.0

    if use_gpu:
        try:
            import cupy as cp
            from exacover.refine_gpu import (
                build_shared_boundary_schedule as build_sched_gpu,
                free_pinned_pool,
                run_interior_gpu,
                run_shared_boundary_gpu_resident,
                run_shared_boundary_gpu_streaming,
            )

            dev_name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
            d_keys_b = cp.asarray(keys)
            d_fence_b = cp.asarray(fence)
            d_pre_b = [cp.asarray(pre)]
            los_g = los[:100_000]
            his_g = his[:100_000]
            polys_g = np.zeros(len(los_g), dtype=np.int32)
            _ = run_interior_gpu(d_keys_b, d_fence_b, 1024, d_pre_b, [], los_g, his_g, polys_g, 1)
            reps_g = 0
            t0 = time.perf_counter()
            while True:
                _ = run_interior_gpu(d_keys_b, d_fence_b, 1024, d_pre_b, [], los_g, his_g, polys_g, 1)
                reps_g += 1
                dt_ig = time.perf_counter() - t0
                if dt_ig >= 0.05 or reps_g >= 50:
                    break
            c_int = (dt_ig * 1e6) / (reps_g * len(los_g))
            del d_keys_b, d_fence_b, d_pre_b

            # GPU differential PIP + per-point scan intercept: 1M pts (400 distinct polys x 2,500 pts), n_edges=8 vs n_edges=64
            m_pts_gpu = 1_000_000
            xs_g = rng.uniform(0.0, 1.0, size=m_pts_gpu)
            ys_g = rng.uniform(0.0, 1.0, size=m_pts_gpu)
            vals_g = np.ones((2, m_pts_gpu), dtype=np.int64)
            d_xs = cp.asarray(xs_g)
            d_ys = cp.asarray(ys_g)
            d_vals = cp.asarray(vals_g)
            d_vsq = cp.zeros((1, 1), dtype=np.int64)
            n_tasks_gpu = 400
            tp0_g = np.arange(0, m_pts_gpu, 2500, dtype=np.int64)
            tp1_g = tp0_g + 2500
            pid_g = np.arange(n_tasks_gpu, dtype=np.int32)
            z_fg = np.zeros(n_tasks_gpu, dtype=np.float64)
            z_ig = np.zeros(n_tasks_gpu, dtype=np.int32)
            el_8g = np.full(n_tasks_gpu, 8, dtype=np.int32)
            el_64g = np.full(n_tasks_gpu, 64, dtype=np.int32)

            sched_8g = build_sched_gpu(tp0_g, tp1_g, pid_g, z_fg, z_fg, z_ig, z_ig, el_8g)
            sched_64g = build_sched_gpu(tp0_g, tp1_g, pid_g, z_fg, z_fg, z_ig, z_ig, el_64g)
            d_e8 = cp.asarray(b_edges_8)
            d_e64 = cp.asarray(b_edges_64)

            ds_gpu, dl_gpu, dd_gpu, _ = _measure_diff_pair(
                lambda: run_shared_boundary_gpu_resident(d_xs, d_ys, d_vals, d_vsq, 2, 0, b_edges_8, sched_8g, n_tasks_gpu, d_edges=d_e8),
                lambda: run_shared_boundary_gpu_resident(d_xs, d_ys, d_vals, d_vsq, 2, 0, b_edges_64, sched_64g, n_tasks_gpu, d_edges=d_e64),
            )
            gpu_pts_per_s = m_pts_gpu / max(ds_gpu, 1e-9)
            if dd_gpu > 0.0:
                c_pip = max((dd_gpu * 1e6) / (m_pts_gpu * 56.0), 1e-6)
            else:
                c_pip = max((dl_gpu * 1e6) / (m_pts_gpu * 64.0) * 0.25, 1e-6)
            t_pt_gpu_8 = (ds_gpu * 1e6) / m_pts_gpu
            c_pt_gpu = max(t_pt_gpu_8 - 8.0 * c_pip, 1e-5)

            # End-to-end differential GPU c_cell (2k vs 22k 1-pt cells including build_shared_boundary_schedule)
            pid_g2 = (np.arange(22_000) % n_tasks_gpu).astype(np.int32)
            pid_g1 = pid_g2[:2_000]

            def _gpu_cell_pass(p0, p1, pid_a, rf, ri, el_a):
                sc = build_sched_gpu(p0, p1, pid_a, rf, rf, ri, ri, el_a)
                return run_shared_boundary_gpu_resident(d_xs, d_ys, d_vals, d_vsq, 2, 0, b_edges_8, sc, n_tasks_gpu, d_edges=d_e8)

            _, dl_cg, dd_cg, _ = _measure_diff_pair(
                lambda: _gpu_cell_pass(tp0_c1, tp1_c1, pid_g1, z_f1, z_i1, el_c1),
                lambda: _gpu_cell_pass(tp0_c2, tp1_c2, pid_g2, z_f2, z_i2, el_c2),
            )
            c_cell = max((dd_cg * 1e6) / 20_000.0, 0.05) if dd_cg > 0.0 else max((dl_cg * 1e6) / 22_000.0, 0.05)
            del d_xs, d_ys, d_vals, d_vsq, d_e8, d_e64

            # 4. Real GPU out-of-core pinned-pack + async PCIe H2D streaming throughput (2M pts = 64 MiB @ 32 B/pt)
            n_ooc = 2_000_000
            xs_o = rng.uniform(0.0, 1.0, size=n_ooc)
            ys_o = rng.uniform(0.0, 1.0, size=n_ooc)
            vals_o = [np.ones(n_ooc, dtype=np.int64), np.ones(n_ooc, dtype=np.int64)]
            n_cells_ooc = 2_000
            tp0_o = np.arange(0, n_ooc, 1000, dtype=np.int64)
            tp1_o = tp0_o + 1000
            pid_o = (np.arange(n_cells_ooc) % n_tasks_gpu).astype(np.int32)
            z_fo = np.zeros(n_cells_ooc, dtype=np.float64)
            z_io = np.zeros(n_cells_ooc, dtype=np.int32)
            el_8o = np.full(n_cells_ooc, 8, dtype=np.int32)
            sched_ooc = build_sched_gpu(tp0_o, tp1_o, pid_o, z_fo, z_fo, z_io, z_io, el_8o)

            _, _, _, ooc_hb, _ = run_shared_boundary_gpu_streaming(
                xs_o, ys_o, vals_o, [], b_edges_8, sched_ooc, n_tasks_gpu, gpu_budget_bytes=(256 << 20),
            )
            ooc_dts = []
            for _ in range(5):
                t0 = time.perf_counter()
                _, _, _, ooc_hb, _ = run_shared_boundary_gpu_streaming(
                    xs_o, ys_o, vals_o, [], b_edges_8, sched_ooc, n_tasks_gpu, gpu_budget_bytes=(256 << 20),
                )
                ooc_dts.append(time.perf_counter() - t0)
            dt_ooc = float(np.median(ooc_dts))
            ooc_bytes_per_s = float(ooc_hb / max(dt_ooc, 1e-9))
            del xs_o, ys_o, vals_o
            free_pinned_pool()
        except Exception as e:
            print("GPU calibration skipped:", e)

    c_pt_active = c_pt_gpu if use_gpu and c_pt_gpu > 0.0 else c_pt_cpu
    note = (
        f"v5.2_diff_c_cell(8v64,2kv22k+sched); part_split_8M_L8({cover_threads}t)="
        f"{c_split_base:.4f}+{c_split_part:.4f}*n_act; poly={c_poly_base:.3f}+{c_poly_part:.4f}*n_p; "
        f"c_pt_gpu={c_pt_gpu:.5f}; c_pt_cpu={c_pt_cpu:.5f}; ooc_gbps={ooc_bytes_per_s/(1024**3):.2f}; "
        f"c_int_cpu={c_int_cpu:.5f}; c_cell_part={c_cell_part:.4f}; c_pip_cpu={c_pip_cpu:.5f}; c_cell_cpu={c_cell_cpu:.4f}"
    )
    return CostParams(
        c_int=float(c_int),
        c_split=float(c_split_eff),
        c_pip=float(c_pip),
        c_cell=float(c_cell),
        cpu_pts_per_s=float(cpu_pts_per_s),
        gpu_pts_per_s=float(gpu_pts_per_s),
        device_name=dev_name,
        c_split_raw=float(c_split_raw),
        cover_threads=int(cover_threads),
        c_split_base=float(c_split_base),
        c_split_part=float(c_split_part),
        c_cell_part=float(c_cell_part),
        c_int_cpu=float(c_int_cpu),
        c_pip_cpu=float(c_pip_cpu),
        c_cell_cpu=float(c_cell_cpu),
        c_pt=float(c_pt_active),
        c_pt_gpu=float(c_pt_gpu),
        c_pt_cpu=float(c_pt_cpu),
        ooc_bytes_per_s=float(ooc_bytes_per_s),
        c_poly_base=float(c_poly_base),
        c_poly_part=float(c_poly_part),
        calib_note=note,
    )
