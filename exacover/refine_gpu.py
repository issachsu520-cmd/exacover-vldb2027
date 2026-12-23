"""CuPy GPU kernels for ExaCover: batched interior prefix lookups, GPU-resident & pinned double-buffered out-of-core shared CSR boundary refinement."""

import os
import tempfile
os.environ.setdefault("CUPY_CACHE_DIR", os.path.join(tempfile.gettempdir(), "exacover_cupy_cache"))

import numpy as np
import cupy as cp
import cupyx
from numba import njit, types
from numba.typed import List as NumbaList

_CUDA_SRC = r'''
extern "C" {

__device__ __forceinline__ long long fence_lower_bound(
    const unsigned long long* __restrict__ keys,
    const unsigned long long* __restrict__ fence,
    long long n,
    long long nf,
    int stride,
    unsigned long long target
) {
    if (n == 0) return 0;
    long long lo_f = 0, hi_f = nf;
    while (lo_f < hi_f) {
        long long mid = (lo_f + hi_f) >> 1;
        if (fence[mid] < target) lo_f = mid + 1;
        else hi_f = mid;
    }
    long long block = (lo_f > 0) ? (lo_f - 1) : 0;
    long long lo = block * (long long)stride;
    long long hi = (lo_f < nf) ? (lo_f * (long long)stride) : n;
    if (hi > n) hi = n;
    while (lo < hi) {
        long long mid = (lo + hi) >> 1;
        if (keys[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__global__ void interior_prefix_kernel(
    const unsigned long long* __restrict__ keys,
    const unsigned long long* __restrict__ fence,
    long long n,
    long long nf,
    int stride,
    const unsigned long long* __restrict__ int_lo,
    const unsigned long long* __restrict__ int_hi,
    const int* __restrict__ int_poly,
    int n_intervals,
    const unsigned long long* __restrict__ pre_ptrs,    // array of device pointers (n_attrs)
    const unsigned long long* __restrict__ pre_sq_ptrs, // array of device pointers (n_sq)
    int n_attrs,
    int n_sq,
    int n_polys,
    unsigned long long* __restrict__ out_counts,
    unsigned long long* __restrict__ out_sums,
    unsigned long long* __restrict__ out_sq
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_intervals) return;
    long long p0 = fence_lower_bound(keys, fence, n, nf, stride, int_lo[tid]);
    long long p1 = fence_lower_bound(keys, fence, n, nf, stride, int_hi[tid]);
    long long cnt = p1 - p0;
    if (cnt <= 0) return;
    int pid = int_poly[tid];
    atomicAdd(&out_counts[pid], (unsigned long long)cnt);
    for (int a = 0; a < n_attrs; ++a) {
        const long long* pa = (const long long*)(pre_ptrs[a]);
        long long diff = pa[p1] - pa[p0];
        atomicAdd(&out_sums[(long long)a * n_polys + pid], (unsigned long long)diff);
    }
    for (int s = 0; s < n_sq; ++s) {
        const long long* ps = (const long long*)(pre_sq_ptrs[s]);
        long long diff = ps[p1] - ps[p0];
        atomicAdd(&out_sq[(long long)s * n_polys + pid], (unsigned long long)diff);
    }
}

__device__ __forceinline__ int pip_parity_device(
    double px, double py,
    double rx, double ry,
    int ref_in,
    const double4* __restrict__ edges,
    int e_start, int e_len
) {
    double dx = px - rx;
    double dy = py - ry;
    int crossings = 0;
    bool non_zero_seg = (dx != 0.0 || dy != 0.0);
    for (int k = e_start; k < e_start + e_len; ++k) {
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
    return ref_in ^ crossings;
}

__device__ __forceinline__ long long warp_reduce_sum_ll(long long v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffU, v, off);
    }
    return v;
}

__global__ void shared_boundary_refine_kernel(
    long long chunk_len,
    const double* __restrict__ xs,
    const double* __restrict__ ys,
    const long long* __restrict__ vals,     // (n_attrs, chunk_len)
    const long long* __restrict__ vals_sq,  // (n_sq, chunk_len)
    int n_attrs,
    int n_sq,
    const long long* __restrict__ tile_p0,
    const long long* __restrict__ tile_p1,
    const int* __restrict__ tile_cell,
    int n_tiles,
    const int* __restrict__ csr_off,
    const int* __restrict__ cand_poly,
    const double* __restrict__ cand_rx,
    const double* __restrict__ cand_ry,
    const int* __restrict__ cand_ref_in,
    const int* __restrict__ cand_e_start,
    const int* __restrict__ cand_e_len,
    const double4* __restrict__ edges,
    int n_polys,
    unsigned long long* __restrict__ out_counts,
    unsigned long long* __restrict__ out_sums,
    unsigned long long* __restrict__ out_sq
) {
    int tid = blockIdx.x;
    if (tid >= n_tiles) return;
    long long p0 = tile_p0[tid];
    long long p1 = tile_p1[tid];
    long long pi = p0 + (long long)threadIdx.x;
    bool active = (pi < p1);

    double px = 0.0, py = 0.0;
    if (active) {
        px = xs[pi];
        py = ys[pi];
    }

    int cell = tile_cell[tid];
    int c_start = csr_off[cell];
    int c_end = csr_off[cell + 1];
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;

    __shared__ long long s_warp[4];
    __shared__ long long s_tot_cnt;

    for (int ci = c_start; ci < c_end; ++ci) {
        int pid = cand_poly[ci];
        double rx = cand_rx[ci];
        double ry = cand_ry[ci];
        int r_in = cand_ref_in[ci];
        int es = cand_e_start[ci];
        int el = cand_e_len[ci];

        int hit = 0;
        if (active) {
            hit = pip_parity_device(px, py, rx, ry, r_in, edges, es, el);
        }

        long long w_cnt = warp_reduce_sum_ll((long long)hit);
        if (lane == 0) s_warp[warp_id] = w_cnt;
        __syncthreads();
        if (threadIdx.x == 0) {
            long long tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
            s_tot_cnt = tot;
            if (tot > 0) atomicAdd(&out_counts[pid], (unsigned long long)tot);
        }
        __syncthreads();

        if (s_tot_cnt == 0) continue;

        for (int a = 0; a < n_attrs; ++a) {
            long long v = (active && hit) ? vals[(long long)a * chunk_len + pi] : 0LL;
            long long w_v = warp_reduce_sum_ll(v);
            if (lane == 0) s_warp[warp_id] = w_v;
            __syncthreads();
            if (threadIdx.x == 0) {
                long long tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
                if (tot != 0) atomicAdd(&out_sums[(long long)a * n_polys + pid], (unsigned long long)tot);
            }
            __syncthreads();
        }
        for (int q = 0; q < n_sq; ++q) {
            long long v = (active && hit) ? vals_sq[(long long)q * chunk_len + pi] : 0LL;
            long long w_v = warp_reduce_sum_ll(v);
            if (lane == 0) s_warp[warp_id] = w_v;
            __syncthreads();
            if (threadIdx.x == 0) {
                long long tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
                if (tot != 0) atomicAdd(&out_sq[(long long)q * n_polys + pid], (unsigned long long)tot);
            }
            __syncthreads();
        }
    }
}

} // extern "C"
'''

_MOD = None


def _get_kernels():
    global _MOD
    if _MOD is None:
        _MOD = cp.RawModule(code=_CUDA_SRC, options=("--fmad=false",))
    return (
        _MOD.get_function("interior_prefix_kernel"),
        _MOD.get_function("shared_boundary_refine_kernel"),
    )


def run_interior_gpu(
    d_keys: cp.ndarray,
    d_fence: cp.ndarray,
    fence_stride: int,
    d_pre_list: list[cp.ndarray],
    d_pre_sq_list: list[cp.ndarray],
    int_lo: np.ndarray,
    int_hi: np.ndarray,
    int_poly: np.ndarray,
    n_polys: int,
    d_lo: cp.ndarray | None = None,
    d_hi: cp.ndarray | None = None,
    d_poly: cp.ndarray | None = None,
    d_counts: cp.ndarray | None = None,
    d_sums: cp.ndarray | None = None,
    d_sq: cp.ndarray | None = None,
    sync: bool = True,
):
    """Batch interior interval prefix lookups on GPU, optionally reusing hoisted device buffers and accumulators."""
    int_kernel, _ = _get_kernels()
    m = len(int_lo)
    n_attrs = len(d_pre_list)
    n_sq = len(d_pre_sq_list)
    own_acc = d_counts is None
    if m == 0:
        if not own_acc:
            return None
        return (
            np.zeros(n_polys, dtype=np.int64),
            np.zeros((n_attrs, n_polys), dtype=np.int64),
            np.zeros((n_sq, n_polys), dtype=np.int64),
        )
    if d_lo is None:
        d_lo = cp.asarray(np.ascontiguousarray(int_lo, dtype=np.uint64))
    if d_hi is None:
        d_hi = cp.asarray(np.ascontiguousarray(int_hi, dtype=np.uint64))
    if d_poly is None:
        d_poly = cp.asarray(np.ascontiguousarray(int_poly, dtype=np.int32))
    d_pre_ptrs = cp.asarray(np.array([a.data.ptr for a in d_pre_list], dtype=np.uint64)) if n_attrs > 0 else cp.zeros(1, dtype=np.uint64)
    d_sq_ptrs = cp.asarray(np.array([a.data.ptr for a in d_pre_sq_list], dtype=np.uint64)) if n_sq > 0 else cp.zeros(1, dtype=np.uint64)

    if own_acc:
        d_counts = cp.zeros(n_polys, dtype=cp.uint64)
        d_sums = cp.zeros((max(n_attrs, 1), n_polys), dtype=cp.uint64)
        d_sq = cp.zeros((max(n_sq, 1), n_polys), dtype=cp.uint64)

    threads = 256
    blocks = (m + threads - 1) // threads
    int_kernel(
        (blocks,),
        (threads,),
        (
            d_keys,
            d_fence,
            np.int64(len(d_keys)),
            np.int64(len(d_fence)),
            np.int32(fence_stride),
            d_lo,
            d_hi,
            d_poly,
            np.int32(m),
            d_pre_ptrs,
            d_sq_ptrs,
            np.int32(n_attrs),
            np.int32(n_sq),
            np.int32(n_polys),
            d_counts,
            d_sums,
            d_sq,
        ),
    )
    if not sync:
        return None
    cp.cuda.Stream.null.synchronize()
    if not own_acc:
        return None
    return (
        d_counts.get().astype(np.int64),
        d_sums.get().astype(np.int64)[:n_attrs] if n_attrs > 0 else np.zeros((0, n_polys), dtype=np.int64),
        d_sq.get().astype(np.int64)[:n_sq] if n_sq > 0 else np.zeros((0, n_polys), dtype=np.int64),
    )


def build_shared_boundary_schedule(
    cell_p0: np.ndarray,
    cell_p1: np.ndarray,
    poly_id: np.ndarray,
    rx: np.ndarray,
    ry: np.ndarray,
    ref_in: np.ndarray,
    e_start: np.ndarray,
    e_len: np.ndarray,
    tile_size: int = 128,
):
    """Group boundary tasks sharing identical point range [p0, p1) into a CSR cell schedule."""
    n_tasks = len(cell_p0)
    if n_tasks == 0:
        return None
    order = np.lexsort((poly_id, cell_p1, cell_p0))
    sp0 = cell_p0[order]
    sp1 = cell_p1[order]
    spoly = poly_id[order].astype(np.int32)
    srx = rx[order].astype(np.float64)
    sry = ry[order].astype(np.float64)
    srin = ref_in[order].astype(np.int32)
    sest = e_start[order].astype(np.int32)
    selen = e_len[order].astype(np.int32)

    diff = np.empty(n_tasks, dtype=bool)
    diff[0] = True
    diff[1:] = (sp0[1:] != sp0[:-1]) | (sp1[1:] != sp1[:-1])
    cell_starts = np.nonzero(diff)[0]
    n_cells = len(cell_starts)
    csr_off = np.empty(n_cells + 1, dtype=np.int32)
    csr_off[:n_cells] = cell_starts
    csr_off[n_cells] = n_tasks

    uniq_p0 = sp0[cell_starts]
    uniq_p1 = sp1[cell_starts]

    return {
        "uniq_p0": uniq_p0,
        "uniq_p1": uniq_p1,
        "csr_off": csr_off,
        "cand_poly": spoly,
        "cand_rx": srx,
        "cand_ry": sry,
        "cand_ref_in": srin,
        "cand_e_start": sest,
        "cand_e_len": selen,
        "tile_size": tile_size,
    }


def _cells_to_tiles(uniq_p0: np.ndarray, uniq_p1: np.ndarray, cell_ids: np.ndarray, tile_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(uniq_p0) == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int32),
        )
    lengths = uniq_p1 - uniq_p0
    n_t = (lengths + tile_size - 1) // tile_size
    tot = int(n_t.sum())
    if tot == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int32),
        )
    cell_idx = np.arange(len(uniq_p0), dtype=np.int64)
    cell_rep = np.repeat(cell_idx, n_t)
    offsets = np.cumsum(n_t) - n_t
    t_in_cell = np.arange(tot, dtype=np.int64) - np.repeat(offsets, n_t)
    tp0 = uniq_p0[cell_rep] + t_in_cell * tile_size
    tp1 = np.minimum(tp0 + tile_size, uniq_p1[cell_rep])
    tcell = cell_ids[cell_rep].astype(np.int32, copy=False)
    return tp0, tp1, tcell


_PINNED_POOL: dict | None = None


def free_pinned_pool() -> None:
    """Release module-level persistent pinned and device streaming staging buffers."""
    global _PINNED_POOL
    if _PINNED_POOL is not None:
        try:
            for st in _PINNED_POOL.get("streams", ()):
                st.synchronize()
        except Exception:
            pass
        _PINNED_POOL = None
    try:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def _acquire_pinned_pool(req_pts: int, req_attrs: int, req_sq: int) -> dict:
    """Acquire or grow persistent 2-slot pinned staging and async CUDA streaming buffers."""
    global _PINNED_POOL
    need_pts = max(int(req_pts), 2048)
    need_attrs = max(int(req_attrs), 1)
    need_sq = max(int(req_sq), 1)
    if _PINNED_POOL is not None:
        if (
            _PINNED_POOL["cap_pts"] >= need_pts
            and _PINNED_POOL["cap_attrs"] >= need_attrs
            and _PINNED_POOL["cap_sq"] >= need_sq
        ):
            return _PINNED_POOL
        need_pts = max(need_pts, _PINNED_POOL["cap_pts"])
        need_attrs = max(need_attrs, _PINNED_POOL["cap_attrs"])
        need_sq = max(need_sq, _PINNED_POOL["cap_sq"])
        free_pinned_pool()

    _PINNED_POOL = {
        "cap_pts": need_pts,
        "cap_attrs": need_attrs,
        "cap_sq": need_sq,
        "pin_x": [cupyx.empty_pinned(need_pts, dtype=np.float64) for _ in range(2)],
        "pin_y": [cupyx.empty_pinned(need_pts, dtype=np.float64) for _ in range(2)],
        "pin_v": [cupyx.empty_pinned((need_attrs, need_pts), dtype=np.int64) for _ in range(2)],
        "pin_q": [cupyx.empty_pinned((need_sq, need_pts), dtype=np.int64) for _ in range(2)],
        "d_x_buf": [cp.empty(need_pts, dtype=np.float64) for _ in range(2)],
        "d_y_buf": [cp.empty(need_pts, dtype=np.float64) for _ in range(2)],
        "d_v_buf": [cp.empty((need_attrs, need_pts), dtype=np.int64) for _ in range(2)],
        "d_q_buf": [cp.empty((need_sq, need_pts), dtype=np.int64) for _ in range(2)],
        "streams": [cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)],
    }
    return _PINNED_POOL


@njit(nogil=True)
def _pack_cells_to_pinned(
    xs_host: np.ndarray,
    ys_host: np.ndarray,
    vals_list,
    vsq_list,
    sq_src_list,
    n_attrs: int,
    n_sq: int,
    has_vsq: bool,
    uniq_p0: np.ndarray,
    uniq_p1: np.ndarray,
    cs: int,
    ce: int,
    out_x: np.ndarray,
    out_y: np.ndarray,
    out_v: np.ndarray,
    out_q: np.ndarray,
    out_lp0: np.ndarray,
    out_lp1: np.ndarray,
) -> int:
    """Coalesce [uniq_p0, uniq_p1) in batch [cs, ce) directly into pinned staging and remap offsets."""
    m = ce - cs
    if m <= 0:
        return 0
    is_sorted = True
    prev = np.int64(-1)
    for j in range(m):
        p0 = uniq_p0[cs + j]
        if p0 < prev:
            is_sorted = False
            break
        prev = p0

    seg_s = np.empty(m, dtype=np.int64)
    seg_e = np.empty(m, dtype=np.int64)
    n_seg = 0

    if is_sorted:
        for j in range(m):
            p0 = uniq_p0[cs + j]
            p1 = uniq_p1[cs + j]
            if p1 <= p0:
                continue
            if n_seg == 0 or p0 > seg_e[n_seg - 1]:
                seg_s[n_seg] = p0
                seg_e[n_seg] = p1
                n_seg += 1
            elif p1 > seg_e[n_seg - 1]:
                seg_e[n_seg - 1] = p1
    else:
        sub_p0 = uniq_p0[cs:ce]
        ord_j = np.argsort(sub_p0)
        for k in range(m):
            j = ord_j[k]
            p0 = uniq_p0[cs + j]
            p1 = uniq_p1[cs + j]
            if p1 <= p0:
                continue
            if n_seg == 0 or p0 > seg_e[n_seg - 1]:
                seg_s[n_seg] = p0
                seg_e[n_seg] = p1
                n_seg += 1
            elif p1 > seg_e[n_seg - 1]:
                seg_e[n_seg - 1] = p1

    if n_seg == 0:
        for j in range(m):
            out_lp0[j] = 0
            out_lp1[j] = 0
        return 0

    seg_out = np.empty(n_seg, dtype=np.int64)
    cursor = 0
    for s_i in range(n_seg):
        s = seg_s[s_i]
        e = seg_e[s_i]
        seg_out[s_i] = cursor
        ln = e - s
        for t in range(ln):
            out_x[cursor + t] = xs_host[s + t]
            out_y[cursor + t] = ys_host[s + t]
        for a in range(n_attrs):
            va = vals_list[a]
            for t in range(ln):
                out_v[a, cursor + t] = va[s + t]
        if has_vsq:
            for q in range(n_sq):
                vq = vsq_list[q]
                for t in range(ln):
                    out_q[q, cursor + t] = vq[s + t]
        else:
            for q in range(n_sq):
                vs = sq_src_list[q]
                for t in range(ln):
                    vv = vs[s + t]
                    out_q[q, cursor + t] = vv * vv
        cursor += ln

    for j in range(m):
        p0 = uniq_p0[cs + j]
        p1 = uniq_p1[cs + j]
        if p1 <= p0:
            out_lp0[j] = 0
            out_lp1[j] = 0
        else:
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
            out_lp0[j] = p0 + shift
            out_lp1[j] = p1 + shift
    return cursor


def _to_numba_i64_list(arrs: list[np.ndarray] | None):
    ro_i64 = types.Array(types.int64, 1, "A", readonly=True)
    tl = NumbaList.empty_list(ro_i64)
    if arrs:
        for a in arrs:
            tl.append(np.asarray(a, dtype=np.int64))
    return tl


def run_shared_boundary_gpu_resident(
    d_xs: cp.ndarray,
    d_ys: cp.ndarray,
    d_vals: cp.ndarray,       # (max(n_attrs,1), N)
    d_vals_sq: cp.ndarray,    # (max(n_sq,1), N)
    n_attrs: int,
    n_sq: int,
    edges_host: np.ndarray,
    sched: dict,
    n_polys: int,
    d_edges: cp.ndarray | None = None,
    d_counts: cp.ndarray | None = None,
    d_sums: cp.ndarray | None = None,
    d_sq: cp.ndarray | None = None,
    sync: bool = True,
):
    """Run shared CSR boundary refinement directly on GPU-resident coordinate/value arrays (0 H2D point transfer)."""
    _, bnd_kernel = _get_kernels()
    own_acc = d_counts is None
    if sched is None or len(sched["uniq_p0"]) == 0:
        if not own_acc:
            return None
        return (
            np.zeros(n_polys, dtype=np.int64),
            np.zeros((n_attrs, n_polys), dtype=np.int64),
            np.zeros((n_sq, n_polys), dtype=np.int64),
        )
    uniq_p0 = sched["uniq_p0"]
    uniq_p1 = sched["uniq_p1"]
    cell_ids = np.arange(len(uniq_p0), dtype=np.int32)
    tp0, tp1, tcell = _cells_to_tiles(uniq_p0, uniq_p1, cell_ids, 128)
    nt = len(tp0)

    if d_edges is None:
        d_edges = cp.asarray(np.ascontiguousarray(edges_host, dtype=np.float64))
    d_csr_off = cp.asarray(sched["csr_off"])
    d_cand_poly = cp.asarray(sched["cand_poly"])
    d_cand_rx = cp.asarray(sched["cand_rx"])
    d_cand_ry = cp.asarray(sched["cand_ry"])
    d_cand_rin = cp.asarray(sched["cand_ref_in"])
    d_cand_es = cp.asarray(sched["cand_e_start"])
    d_cand_el = cp.asarray(sched["cand_e_len"])
    d_tp0 = cp.asarray(tp0)
    d_tp1 = cp.asarray(tp1)
    d_tcell = cp.asarray(tcell)

    if own_acc:
        d_counts = cp.zeros(n_polys, dtype=cp.uint64)
        d_sums = cp.zeros((max(n_attrs, 1), n_polys), dtype=cp.uint64)
        d_sq = cp.zeros((max(n_sq, 1), n_polys), dtype=cp.uint64)

    bnd_kernel(
        (nt,),
        (128,),
        (
            np.int64(len(d_xs)),
            d_xs,
            d_ys,
            d_vals,
            d_vals_sq,
            np.int32(n_attrs),
            np.int32(n_sq),
            d_tp0,
            d_tp1,
            d_tcell,
            np.int32(nt),
            d_csr_off,
            d_cand_poly,
            d_cand_rx,
            d_cand_ry,
            d_cand_rin,
            d_cand_es,
            d_cand_el,
            d_edges,
            np.int32(n_polys),
            d_counts,
            d_sums,
            d_sq,
        ),
    )
    if not sync:
        return None
    cp.cuda.Stream.null.synchronize()
    if not own_acc:
        return None
    return (
        d_counts.get().astype(np.int64),
        d_sums.get().astype(np.int64)[:n_attrs] if n_attrs > 0 else np.zeros((0, n_polys), dtype=np.int64),
        d_sq.get().astype(np.int64)[:n_sq] if n_sq > 0 else np.zeros((0, n_polys), dtype=np.int64),
    )


def run_shared_boundary_gpu_streaming(
    xs_host: np.ndarray,
    ys_host: np.ndarray,
    vals_host: list[np.ndarray],
    vals_sq_host: list[np.ndarray],
    edges_host: np.ndarray,
    sched: dict,
    n_polys: int,
    gpu_budget_bytes: int = 1 << 30,
    sq_src_host: list[np.ndarray] | None = None,
    d_edges: cp.ndarray | None = None,
    d_counts: cp.ndarray | None = None,
    d_sums: cp.ndarray | None = None,
    d_sq: cp.ndarray | None = None,
):
    """
    Out-of-core double-buffered async GPU streaming using a persistent pinned staging pool.
    Coalesces unique/overlapping boundary cell slices inside Numba directly into pinned host RAM
    to avoid transferring untouched or duplicate points across PCIe.
    Returns (counts, sums, sq_sums, h2d_bytes, n_batches), with None arrays when shared accumulators are passed.
    """
    _, bnd_kernel = _get_kernels()
    n_attrs = len(vals_host)
    has_vsq = len(vals_sq_host) > 0
    n_sq = len(vals_sq_host) if has_vsq else (len(sq_src_host) if sq_src_host is not None else 0)
    own_acc = d_counts is None
    if sched is None or len(sched["uniq_p0"]) == 0:
        if not own_acc:
            return None, None, None, 0, 0
        return (
            np.zeros(n_polys, dtype=np.int64),
            np.zeros((n_attrs, n_polys), dtype=np.int64),
            np.zeros((n_sq, n_polys), dtype=np.int64),
            0,
            0,
        )

    uniq_p0 = sched["uniq_p0"]
    uniq_p1 = sched["uniq_p1"]
    n_cells = len(uniq_p0)
    tile_size = 128
    bytes_per_pt = 16 + 8 * (n_attrs + n_sq)

    edges_pre_uploaded = d_edges is not None
    if not edges_pre_uploaded:
        d_edges = cp.asarray(np.ascontiguousarray(edges_host, dtype=np.float64))
    d_csr_off = cp.asarray(sched["csr_off"])
    d_cand_poly = cp.asarray(sched["cand_poly"])
    d_cand_rx = cp.asarray(sched["cand_rx"])
    d_cand_ry = cp.asarray(sched["cand_ry"])
    d_cand_rin = cp.asarray(sched["cand_ref_in"])
    d_cand_es = cp.asarray(sched["cand_e_start"])
    d_cand_el = cp.asarray(sched["cand_e_len"])
    if own_acc:
        d_counts = cp.zeros(n_polys, dtype=cp.uint64)
        d_sums = cp.zeros((max(n_attrs, 1), n_polys), dtype=cp.uint64)
        d_sq = cp.zeros((max(n_sq, 1), n_polys), dtype=cp.uint64)

    # Ensure zeroing and static uploads on Stream.null finish before async streams launch atomicAdd kernels
    cp.cuda.Stream.null.synchronize()

    static_meta_bytes = (
        d_csr_off.nbytes + d_cand_poly.nbytes
        + d_cand_rx.nbytes + d_cand_ry.nbytes + d_cand_rin.nbytes
        + d_cand_es.nbytes + d_cand_el.nbytes + d_counts.nbytes + d_sums.nbytes + d_sq.nbytes
    )
    static_bytes = d_edges.nbytes + static_meta_bytes
    avail = max(int(gpu_budget_bytes - static_bytes), 64 << 10)
    max_batch_pts = max(min(avail // (2 * bytes_per_pt), 4_000_000), 2048)

    batches = []
    c_idx = 0
    while c_idx < n_cells:
        b_start = c_idx
        b_pts = 0
        while c_idx < n_cells:
            clen = int(uniq_p1[c_idx] - uniq_p0[c_idx])
            if b_pts + clen > max_batch_pts and c_idx > b_start:
                break
            b_pts += clen
            c_idx += 1
            if b_pts >= max_batch_pts:
                break
        batches.append((b_start, c_idx, b_pts))

    max_b_pts = max(b[2] for b in batches)
    pool = _acquire_pinned_pool(max_b_pts, n_attrs, n_sq)
    cap_pts = pool["cap_pts"]
    pin_x, pin_y, pin_v, pin_q = pool["pin_x"], pool["pin_y"], pool["pin_v"], pool["pin_q"]
    d_x_buf, d_y_buf, d_v_buf, d_q_buf = pool["d_x_buf"], pool["d_y_buf"], pool["d_v_buf"], pool["d_q_buf"]
    streams = pool["streams"]
    d_meta_hold = [None, None]

    vals_tl = _to_numba_i64_list(vals_host)
    vsq_tl = _to_numba_i64_list(vals_sq_host)
    sq_src_tl = _to_numba_i64_list(sq_src_host)

    h2d_bytes = int(static_meta_bytes if edges_pre_uploaded else static_bytes)
    for b_i, (cs, ce, b_pts) in enumerate(batches):
        slot = b_i & 1
        st = streams[slot]
        st.synchronize()
        d_meta_hold[slot] = None

        local_p0 = np.empty(ce - cs, dtype=np.int64)
        local_p1 = np.empty(ce - cs, dtype=np.int64)
        px, py, pv, pq_arr = pin_x[slot], pin_y[slot], pin_v[slot], pin_q[slot]
        cursor = _pack_cells_to_pinned(
            xs_host,
            ys_host,
            vals_tl,
            vsq_tl,
            sq_src_tl,
            n_attrs,
            n_sq,
            has_vsq,
            uniq_p0,
            uniq_p1,
            cs,
            ce,
            px,
            py,
            pv,
            pq_arr,
            local_p0,
            local_p1,
        )

        cids = np.arange(cs, ce, dtype=np.int32)
        tp0, tp1, tcell = _cells_to_tiles(local_p0, local_p1, cids, tile_size)
        nt = len(tp0)
        h2d_bytes += cursor * bytes_per_pt + nt * 20

        with st:
            if cursor > 0:
                d_x_buf[slot][:cursor].set(px[:cursor], stream=st)
                d_y_buf[slot][:cursor].set(py[:cursor], stream=st)
                for a in range(n_attrs):
                    d_v_buf[slot][a, :cursor].set(pv[a, :cursor], stream=st)
                for s in range(n_sq):
                    d_q_buf[slot][s, :cursor].set(pq_arr[s, :cursor], stream=st)
            if nt > 0:
                d_tp0 = cp.asarray(tp0)
                d_tp1 = cp.asarray(tp1)
                d_tcell = cp.asarray(tcell)
                d_meta_hold[slot] = (d_tp0, d_tp1, d_tcell)
                bnd_kernel(
                    (nt,),
                    (128,),
                    (
                        np.int64(cap_pts),
                        d_x_buf[slot],
                        d_y_buf[slot],
                        d_v_buf[slot],
                        d_q_buf[slot],
                        np.int32(n_attrs),
                        np.int32(n_sq),
                        d_tp0,
                        d_tp1,
                        d_tcell,
                        np.int32(nt),
                        d_csr_off,
                        d_cand_poly,
                        d_cand_rx,
                        d_cand_ry,
                        d_cand_rin,
                        d_cand_es,
                        d_cand_el,
                        d_edges,
                        np.int32(n_polys),
                        d_counts,
                        d_sums,
                        d_sq,
                    ),
                )

    streams[0].synchronize()
    streams[1].synchronize()

    if not own_acc:
        return None, None, None, h2d_bytes, len(batches)
    return (
        d_counts.get().astype(np.int64),
        d_sums.get().astype(np.int64)[:n_attrs] if n_attrs > 0 else np.zeros((0, n_polys), dtype=np.int64),
        d_sq.get().astype(np.int64)[:n_sq] if n_sq > 0 else np.zeros((0, n_polys), dtype=np.int64),
        h2d_bytes,
        len(batches),
    )
