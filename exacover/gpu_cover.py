"""GPU-native adaptive Hilbert/Morton quadtree covering, fused O(1) interior prefix accumulation, and multi-shard cooperative block-clipped Shared-CSR refinement."""

import math
import time
from dataclasses import dataclass

import cupy as cp
import numpy as np
from numba import njit

from exacover.costmodel import CostParams
from exacover.cover_batch import PreparedPolySet
from exacover.encode import DEFAULT_LEVEL, child_hilbert_step
from exacover.layout import _lower_bound


@njit(nogil=True)
def build_hilbert_dir_tree(
    keys_list,
    pref_dir: np.ndarray,
    dir_level: int,
    shift_dir: int,
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    level: int,
    mode: int,
    leaf_capacity: int,
    max_depth: int,
    cap_nodes: int,
    node_x0: np.ndarray,
    node_y0: np.ndarray,
    node_x1: np.ndarray,
    node_y1: np.ndarray,
    node_ch: np.ndarray,
    node_is_leaf: np.ndarray,
    node_p0: np.ndarray,
    node_p1: np.ndarray,
) -> int:
    """Build compact adaptive tree over Hilbert (mode=0) or Morton (mode=1) sorted shards. Returns n_nodes or -1 on overflow."""
    n_parts = len(keys_list)
    if n_parts == 0 or cap_nodes < 8:
        return 0 if n_parts == 0 else -1

    total_pts = 0
    for p in range(n_parts):
        pn = keys_list[p].shape[0]
        node_p0[0, p] = 0
        node_p1[0, p] = pn
        total_pts += pn
    if total_pts == 0:
        return 0

    node_x0[0] = minx
    node_y0[0] = miny
    node_x1[0] = maxx
    node_y1[0] = maxy
    node_is_leaf[0] = 0
    for s in range(4):
        node_ch[0, s] = -1

    st_nid = np.empty(cap_nodes, dtype=np.int32)
    st_d = np.empty(cap_nodes, dtype=np.int32)
    st_ori = np.empty(cap_nodes, dtype=np.int32)
    st_lo = np.empty(cap_nodes, dtype=np.uint64)
    st_hi = np.empty(cap_nodes, dtype=np.uint64)

    q_mid = np.empty((n_parts, 5), dtype=np.int64)

    st_nid[0] = 0
    st_d[0] = 0
    st_ori[0] = 0
    st_lo[0] = np.uint64(0)
    st_hi[0] = np.uint64(1) << np.uint64(2 * level)
    sp = 1
    n_nodes = 1

    while sp > 0:
        sp -= 1
        nid = int(st_nid[sp])
        d = int(st_d[sp])
        ori = int(st_ori[sp])
        lo_k = st_lo[sp]
        hi_k = st_hi[sp]

        cnt = 0
        for p in range(n_parts):
            cnt += int(node_p1[nid, p]) - int(node_p0[nid, p])
        if cnt <= leaf_capacity or d >= max_depth or (hi_k - lo_k) < np.uint64(4):
            node_is_leaf[nid] = 1
            continue

        q_span = (hi_k - lo_k) >> np.uint64(2)
        k1 = lo_k + q_span
        k2 = k1 + q_span
        k3 = k2 + q_span

        if d < dir_level:
            b1 = int(k1 >> np.uint64(shift_dir))
            b2 = int(k2 >> np.uint64(shift_dir))
            b3 = int(k3 >> np.uint64(shift_dir))
            for p in range(n_parts):
                q_mid[p, 0] = int(node_p0[nid, p])
                q_mid[p, 4] = int(node_p1[nid, p])
                q_mid[p, 1] = pref_dir[p, b1]
                q_mid[p, 2] = pref_dir[p, b2]
                q_mid[p, 3] = pref_dir[p, b3]
        else:
            for p in range(n_parts):
                a0 = int(node_p0[nid, p])
                a4 = int(node_p1[nid, p])
                q_mid[p, 0] = a0
                q_mid[p, 4] = a4
                if a4 <= a0:
                    q_mid[p, 1] = a0
                    q_mid[p, 2] = a0
                    q_mid[p, 3] = a0
                else:
                    ks = keys_list[p]
                    m2 = _lower_bound(ks, a0, a4, k2)
                    m1 = _lower_bound(ks, a0, m2, k1)
                    m3 = _lower_bound(ks, m2, a4, k3)
                    q_mid[p, 1] = m1
                    q_mid[p, 2] = m2
                    q_mid[p, 3] = m3

        x0 = node_x0[nid]
        y0 = node_y0[nid]
        x1 = node_x1[nid]
        y1 = node_y1[nid]
        mx = 0.5 * (x0 + x1)
        my = 0.5 * (y0 + y1)

        # s in {0:(dx=0,dy=0), 1:(dx=0,dy=1), 2:(dx=1,dy=0), 3:(dx=1,dy=1)}
        for s in range(4):
            dx = s >> 1
            dy = s & 1
            q, c_ori = child_hilbert_step(ori, dx, dy, mode)
            c_cnt = 0
            for p in range(n_parts):
                c_cnt += q_mid[p, q + 1] - q_mid[p, q]
            if c_cnt <= 0:
                continue
            if n_nodes >= cap_nodes:
                return -1
            cnid = n_nodes
            n_nodes += 1
            node_ch[nid, s] = cnid
            node_x0[cnid] = x0 if dx == 0 else mx
            node_x1[cnid] = mx if dx == 0 else x1
            node_y0[cnid] = y0 if dy == 0 else my
            node_y1[cnid] = my if dy == 0 else y1
            node_is_leaf[cnid] = 0
            for cs in range(4):
                node_ch[cnid, cs] = -1
            for p in range(n_parts):
                node_p0[cnid, p] = q_mid[p, q]
                node_p1[cnid, p] = q_mid[p, q + 1]
            c_lo = lo_k + np.uint64(q) * q_span
            st_nid[sp] = cnid
            st_d[sp] = d + 1
            st_ori[sp] = c_ori
            st_lo[sp] = c_lo
            st_hi[sp] = c_lo + q_span
            sp += 1

    return n_nodes


@dataclass
class ExaDirTree:
    n_nodes: int
    n_parts: int
    part_ids: tuple[int, ...]
    leaf_capacity: int
    max_depth: int
    idx_is_i64: bool
    node_x0: np.ndarray
    node_y0: np.ndarray
    node_x1: np.ndarray
    node_y1: np.ndarray
    node_ch: np.ndarray
    node_is_leaf: np.ndarray
    node_p0: np.ndarray
    node_p1: np.ndarray
    build_ms: float
    d_x0: cp.ndarray | None = None
    d_y0: cp.ndarray | None = None
    d_x1: cp.ndarray | None = None
    d_y1: cp.ndarray | None = None
    d_ch: cp.ndarray | None = None
    d_leaf: cp.ndarray | None = None
    d_p0: cp.ndarray | None = None
    d_p1: cp.ndarray | None = None
    gpu_bytes: int = 0

    def to_gpu(self) -> None:
        if self.d_x0 is not None or self.n_nodes == 0:
            return
        self.d_x0 = cp.asarray(self.node_x0)
        self.d_y0 = cp.asarray(self.node_y0)
        self.d_x1 = cp.asarray(self.node_x1)
        self.d_y1 = cp.asarray(self.node_y1)
        self.d_ch = cp.asarray(self.node_ch)
        self.d_leaf = cp.asarray(self.node_is_leaf)
        self.d_p0 = cp.asarray(self.node_p0)
        self.d_p1 = cp.asarray(self.node_p1)
        self.gpu_bytes = int(
            self.d_x0.nbytes + self.d_y0.nbytes + self.d_x1.nbytes + self.d_y1.nbytes
            + self.d_ch.nbytes + self.d_leaf.nbytes + self.d_p0.nbytes + self.d_p1.nbytes
        )


def build_exa_dir_tree(
    part_ids: tuple[int, ...],
    keys_list,
    pref_dir: np.ndarray,
    dir_level: int,
    shift_dir: int,
    bbox: tuple[float, float, float, float],
    level: int = DEFAULT_LEVEL,
    mode: int = 0,
    max_depth: int = 15,
) -> ExaDirTree:
    t0 = time.perf_counter()
    n_parts = len(keys_list)
    part_lens = [int(keys_list[p].shape[0]) for p in range(n_parts)]
    n_total = sum(part_lens)
    max_part_rows = max(part_lens) if part_lens else 0

    if n_total == 0:
        return ExaDirTree(
            0, n_parts, tuple(part_ids), 2048, min(15, int(level)), False,
            np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64),
            np.empty((0, 4), dtype=np.int32), np.empty(0, dtype=np.int8),
            np.empty((0, max(n_parts, 1)), dtype=np.int32),
            np.empty((0, max(n_parts, 1)), dtype=np.int32),
            (time.perf_counter() - t0) * 1000.0,
        )

    if n_total < 50_000:
        leaf_capacity = min(2048, max(256, n_total // 200))
    else:
        leaf_capacity = max(2048, n_total // 250_000)

    eff_depth = min(15, int(level), int(max_depth))
    idx_is_i64 = max_part_rows >= (1 << 31)
    idx_dtype = np.int64 if idx_is_i64 else np.int32

    cap_nodes = max(1024, (n_total // max(leaf_capacity // 4, 1)) + 1024)
    minx, miny, maxx, maxy = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])

    while True:
        nx0 = np.empty(cap_nodes, dtype=np.float64)
        ny0 = np.empty(cap_nodes, dtype=np.float64)
        nx1 = np.empty(cap_nodes, dtype=np.float64)
        ny1 = np.empty(cap_nodes, dtype=np.float64)
        nch = np.full((cap_nodes, 4), -1, dtype=np.int32)
        nleaf = np.empty(cap_nodes, dtype=np.int8)
        np0 = np.empty((cap_nodes, n_parts), dtype=idx_dtype)
        np1 = np.empty((cap_nodes, n_parts), dtype=idx_dtype)
        n_nodes = build_hilbert_dir_tree(
            keys_list, pref_dir, int(dir_level), int(shift_dir),
            minx, miny, maxx, maxy, int(level), int(mode),
            int(leaf_capacity), int(eff_depth), int(cap_nodes),
            nx0, ny0, nx1, ny1, nch, nleaf, np0, np1,
        )
        if n_nodes >= 0:
            break
        cap_nodes *= 2

    tree = ExaDirTree(
        n_nodes=int(n_nodes),
        n_parts=n_parts,
        part_ids=tuple(part_ids),
        leaf_capacity=int(leaf_capacity),
        max_depth=int(eff_depth),
        idx_is_i64=idx_is_i64,
        node_x0=np.ascontiguousarray(nx0[:n_nodes]),
        node_y0=np.ascontiguousarray(ny0[:n_nodes]),
        node_x1=np.ascontiguousarray(nx1[:n_nodes]),
        node_y1=np.ascontiguousarray(ny1[:n_nodes]),
        node_ch=np.ascontiguousarray(nch[:n_nodes]),
        node_is_leaf=np.ascontiguousarray(nleaf[:n_nodes]),
        node_p0=np.ascontiguousarray(np0[:n_nodes]),
        node_p1=np.ascontiguousarray(np1[:n_nodes]),
        build_ms=(time.perf_counter() - t0) * 1000.0,
    )
    tree.to_gpu()
    return tree


_CUDA_SRC_TEMPLATE = r'''
extern "C" {

#ifndef EXA_IDX_T
#define EXA_IDX_T int
#endif

__device__ __forceinline__ int seg_intersects_aabb_dev(
    double ax, double ay, double bx, double by,
    double x0, double y0, double x1, double y1
) {
    const double eps = 1e-11;
    x0 -= eps;
    y0 -= eps;
    x1 += eps;
    y1 += eps;
    double minx = ax < bx ? ax : bx;
    double maxx = ax > bx ? ax : bx;
    if (maxx < x0 || minx > x1) return 0;
    double miny = ay < by ? ay : by;
    double maxy = ay > by ? ay : by;
    if (maxy < y0 || miny > y1) return 0;

    double dx = bx - ax;
    double dy = by - ay;
    double t0 = 0.0;
    double t1 = 1.0;

    double ps[4] = {-dx, dx, -dy, dy};
    double qs[4] = {ax - x0, x1 - ax, ay - y0, y1 - ay};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        double p = ps[i];
        double q = qs[i];
        if (p == 0.0) {
            if (q < 0.0) return 0;
        } else {
            double t = q / p;
            if (p < 0.0) {
                if (t > t1) return 0;
                if (t > t0) t0 = t;
            } else {
                if (t < t0) return 0;
                if (t < t1) t1 = t;
            }
        }
    }
    return t0 <= t1 ? 1 : 0;
}

__device__ __forceinline__ int pip_halfopen_edge_dev(
    double px, double py,
    double ax, double ay, double bx, double by,
    int* on_edge
) {
    double ex = bx - ax;
    double ey = by - ay;
    double cross = ex * (py - ay) - ey * (px - ax);
    double minx = ax < bx ? ax : bx;
    double maxx = ax > bx ? ax : bx;
    double miny = ay < by ? ay : by;
    double maxy = ay > by ? ay : by;
    if (px >= minx && px <= maxx && py >= miny && py <= maxy) {
        if (cross == 0.0) {
            *on_edge = 1;
            return 0;
        }
    }
    if ((ay > py) != (by > py)) {
        if ((by > ay && cross > 0.0) || (ay > by && cross < 0.0)) {
            return 1;
        }
    }
    return 0;
}

__device__ __forceinline__ int pip_exact_halfopen_dev(
    double px, double py,
    const double4* __restrict__ edges,
    long long es, long long el
) {
    int inside = 0;
    long long ee = es + el;
    for (long long k = es; k < ee; ++k) {
        double4 e = edges[k];
        int on_e = 0;
        inside ^= pip_halfopen_edge_dev(px, py, e.x, e.y, e.z, e.w, &on_e);
        if (on_e) return 1;
    }
    return inside;
}

__device__ __forceinline__ int pip_local_parity_or_fallback_dev(
    double px, double py,
    double nx0, double ny0, double nx1, double ny1,
    double rx, double ry, int r_in,
    const double4* __restrict__ s_clip, int n_clip,
    const double4* __restrict__ global_edges, long long es, long long el
) {
    if (px < nx0 || px > nx1 || py < ny0 || py > ny1) {
        return pip_exact_halfopen_dev(px, py, global_edges, es, el);
    }
    double dx = px - rx;
    double dy = py - ry;
    double d2 = dx * dx + dy * dy;
    if (d2 == 0.0) return r_in;
    if (d2 <= 1e-28) {
        return pip_exact_halfopen_dev(px, py, global_edges, es, el);
    }
    int crossings = 0;
    for (int i = 0; i < n_clip; ++i) {
        double4 e = s_clip[i];
        double ax = e.x, ay = e.y, bx = e.z, by = e.w;
        double ex = bx - ax;
        double ey = by - ay;
        double el2 = ex * ex + ey * ey;
        double or_p = ex * (py - ay) - ey * (px - ax);
        double minx = ax < bx ? ax : bx;
        double maxx = ax > bx ? ax : bx;
        double miny = ay < by ? ay : by;
        double maxy = ay > by ? ay : by;
        if (px >= minx - 1e-12 && px <= maxx + 1e-12 && py >= miny - 1e-12 && py <= maxy + 1e-12) {
            if (or_p * or_p <= 1e-24 * el2) {
                if (px >= minx && px <= maxx && py >= miny && py <= maxy && or_p == 0.0) return 1;
                return pip_exact_halfopen_dev(px, py, global_edges, es, el);
            }
        }
        double adx = ax - rx, ady = ay - ry;
        double da2 = adx * adx + ady * ady;
        double bdx = bx - rx, bdy = by - ry;
        double db2 = bdx * bdx + bdy * bdy;
        double sa = dx * ady - dy * adx;
        double sb = dx * bdy - dy * bdx;
        if (da2 <= 1e-24 || db2 <= 1e-24) {
            return pip_exact_halfopen_dev(px, py, global_edges, es, el);
        }
        if (sa * sa <= 1e-24 * d2 * da2 || sb * sb <= 1e-24 * d2 * db2) {
            return pip_exact_halfopen_dev(px, py, global_edges, es, el);
        }
        if ((sa > 0.0) != (sb > 0.0)) {
            double or_r = ex * (ry - ay) - ey * (rx - ax);
            if (or_p * or_p <= 1e-24 * el2 || or_r * or_r <= 1e-24 * el2) {
                return pip_exact_halfopen_dev(px, py, global_edges, es, el);
            }
            if (sa > 0.0 && sb <= 0.0) {
                if (or_r < 0.0 && or_p > 0.0) crossings ^= 1;
            } else if (sa <= 0.0 && sb > 0.0) {
                if (or_r > 0.0 && or_p < 0.0) crossings ^= 1;
            }
        }
    }
    return r_in ^ crossings;
}

__device__ __forceinline__ int fast_forward_start_node(
    double bx0, double by0, double bx1, double by1,
    const double* __restrict__ node_x0,
    const double* __restrict__ node_y0,
    const double* __restrict__ node_x1,
    const double* __restrict__ node_y1,
    const int* __restrict__ node_ch,
    const signed char* __restrict__ node_is_leaf
) {
    int u = 0;
    while (node_is_leaf[u] == 0) {
        double ux0 = node_x0[u], uy0 = node_y0[u];
        double ux1 = node_x1[u], uy1 = node_y1[u];
        double mx = 0.5 * (ux0 + ux1);
        double my = 0.5 * (uy0 + uy1);
        int dx = -1;
        int dy = -1;
        if (bx1 < mx) dx = 0;
        else if (bx0 > mx) dx = 1;
        if (by1 < my) dy = 0;
        else if (by0 > my) dy = 1;
        if (dx < 0 || dy < 0) break;
        int s = (dx << 1) | dy;
        int ch = node_ch[u * 4 + s];
        if (ch < 0) return -1;
        u = ch;
    }
    return u;
}

__global__ void gpu_cover_fused_interior_thread_kernel(
    int n_polys,
    const double4* __restrict__ poly_bounds,
    const double4* __restrict__ edges,
    const long long* __restrict__ poly_edge_off,
    const double* __restrict__ node_x0,
    const double* __restrict__ node_y0,
    const double* __restrict__ node_x1,
    const double* __restrict__ node_y1,
    const int* __restrict__ node_ch,
    const signed char* __restrict__ node_is_leaf,
    const EXA_IDX_T* __restrict__ node_p0,
    const EXA_IDX_T* __restrict__ node_p1,
    int n_all_parts,
    const int* __restrict__ act_cols,
    int n_act,
    const unsigned long long* __restrict__ part_pre_ptrs,     // (n_attrs * n_all_parts)
    const unsigned long long* __restrict__ part_pre_sq_ptrs,  // (n_sq * n_all_parts)
    int n_attrs,
    int n_sq,
    double c_pt_gpu,
    double c_pip_gpu,
    double c_split_gpu,
    int bnd_cap,
    int* __restrict__ out_bnd_node,
    int* __restrict__ out_bnd_poly,
    int* __restrict__ out_bnd_cnt,
    int* __restrict__ out_overflow,
    unsigned long long* __restrict__ out_counts,
    unsigned long long* __restrict__ out_sums,
    unsigned long long* __restrict__ out_sq,
    unsigned long long* __restrict__ out_stats  // [nodes_visited, n_int_cells]
) {
    int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= n_polys) return;

    long long es = poly_edge_off[pid];
    long long ee = poly_edge_off[pid + 1];
    if (ee <= es) return;

    double4 pb = poly_bounds[pid];
    double bx0 = pb.x, by0 = pb.y, bx1 = pb.z, by1 = pb.w;
    if (bx1 < bx0 || by1 < by0) return;

    double rx0 = node_x0[0], ry0 = node_y0[0], rx1 = node_x1[0], ry1 = node_y1[0];
    if (bx1 < rx0 - 1e-11 || bx0 > rx1 + 1e-11 || by1 < ry0 - 1e-11 || by0 > ry1 + 1e-11) return;

    int start_u = fast_forward_start_node(
        bx0, by0, bx1, by1, node_x0, node_y0, node_x1, node_y1, node_ch, node_is_leaf
    );
    if (start_u < 0) return;

    int st[64];
    int sp = 0;
    st[sp++] = start_u;

    long long loc_nodes = 0;
    long long loc_ints = 0;
    long long loc_cnt = 0;
    long long loc_sum[8];
    long long loc_sq[8];
    int cache_a = n_attrs < 8 ? n_attrs : 8;
    int cache_q = n_sq < 8 ? n_sq : 8;
    for (int a = 0; a < cache_a; ++a) loc_sum[a] = 0LL;
    for (int q = 0; q < cache_q; ++q) loc_sq[q] = 0LL;

    while (sp > 0) {
        int u = st[--sp];
        loc_nodes += 1;

        long long off = (long long)u * (long long)n_all_parts;
        long long cnt = 0;
        for (int j = 0; j < n_act; ++j) {
            int col = act_cols[j];
            cnt += (long long)node_p1[off + col] - (long long)node_p0[off + col];
        }
        if (cnt <= 0) continue;

        double nx0 = node_x0[u], ny0 = node_y0[u], nx1 = node_x1[u], ny1 = node_y1[u];
        int is_leaf = (node_is_leaf[u] != 0);

        if (!is_leaf && nx0 < bx0 && nx1 > bx1 && ny0 < by0 && ny1 > by1) {
            for (int s = 0; s < 4; ++s) {
                int ch = node_ch[u * 4 + s];
                if (ch >= 0) {
                    if (!(bx1 < node_x0[ch] - 1e-11 || bx0 > node_x1[ch] + 1e-11 ||
                          by1 < node_y0[ch] - 1e-11 || by0 > node_y1[ch] + 1e-11)) {
                        st[sp++] = ch;
                    }
                }
            }
            continue;
        }

        int contained = (nx0 >= bx0 && nx1 <= bx1 && ny0 >= by0 && ny1 <= by1);
        int n_local = 0;
        int c_in = 0;
        int c_on = 0;
        double mx = 0.5 * (nx0 + nx1);
        double my = 0.5 * (ny0 + ny1);

        if (!contained) {
            for (long long k = es; k < ee; ++k) {
                double4 e = edges[k];
                if (seg_intersects_aabb_dev(e.x, e.y, e.z, e.w, nx0, ny0, nx1, ny1)) {
                    n_local += 1;
                }
            }
            if (n_local == 0) continue;
        } else {
            for (long long k = es; k < ee; ++k) {
                double4 e = edges[k];
                if (seg_intersects_aabb_dev(e.x, e.y, e.z, e.w, nx0, ny0, nx1, ny1)) {
                    n_local += 1;
                }
                c_in ^= pip_halfopen_edge_dev(mx, my, e.x, e.y, e.z, e.w, &c_on);
            }
            if (n_local == 0) {
                if (c_in || c_on) {
                    loc_cnt += cnt;
                    loc_ints += 1;
                    for (int j = 0; j < n_act; ++j) {
                        int col = act_cols[j];
                        long long p0 = (long long)node_p0[off + col];
                        long long p1 = (long long)node_p1[off + col];
                        if (p1 <= p0) continue;
                        for (int a = 0; a < n_attrs; ++a) {
                            const long long* pa = (const long long*)(part_pre_ptrs[(long long)a * n_act + j]);
                            long long diff = pa[p1] - pa[p0];
                            if (a < 8) loc_sum[a] += diff;
                            else atomicAdd(&out_sums[(long long)a * n_polys + pid], (unsigned long long)diff);
                        }
                        for (int q = 0; q < n_sq; ++q) {
                            const long long* pq = (const long long*)(part_pre_sq_ptrs[(long long)q * n_act + j]);
                            long long diff = pq[p1] - pq[p0];
                            if (q < 8) loc_sq[q] += diff;
                            else atomicAdd(&out_sq[(long long)q * n_polys + pid], (unsigned long long)diff);
                        }
                    }
                }
                continue;
            }
        }

        double scan_cost = (double)cnt * (c_pt_gpu + (double)n_local * c_pip_gpu);
        if (is_leaf || scan_cost <= c_split_gpu) {
            int pos = atomicAdd(out_bnd_cnt, 1);
            if (pos < bnd_cap) {
                out_bnd_node[pos] = u;
                out_bnd_poly[pos] = pid;
            } else {
                *out_overflow = 1;
            }
        } else {
            for (int s = 0; s < 4; ++s) {
                int ch = node_ch[u * 4 + s];
                if (ch >= 0) {
                    if (!(bx1 < node_x0[ch] - 1e-11 || bx0 > node_x1[ch] + 1e-11 ||
                          by1 < node_y0[ch] - 1e-11 || by0 > node_y1[ch] + 1e-11)) {
                        st[sp++] = ch;
                    }
                }
            }
        }
    }

    if (loc_cnt > 0) out_counts[pid] = (unsigned long long)loc_cnt;
    for (int a = 0; a < cache_a; ++a) {
        if (loc_sum[a] != 0) atomicAdd(&out_sums[(long long)a * n_polys + pid], (unsigned long long)loc_sum[a]);
    }
    for (int q = 0; q < cache_q; ++q) {
        if (loc_sq[q] != 0) atomicAdd(&out_sq[(long long)q * n_polys + pid], (unsigned long long)loc_sq[q]);
    }
    if (loc_nodes > 0) atomicAdd(&out_stats[0], (unsigned long long)loc_nodes);
    if (loc_ints > 0) atomicAdd(&out_stats[1], (unsigned long long)loc_ints);
}

__device__ __forceinline__ int warp_sum_i(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffU, v, off);
    }
    return v;
}

__device__ __forceinline__ long long warp_sum_ll(long long v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffU, v, off);
    }
    return v;
}

__device__ __forceinline__ int warp_xor_i(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v ^= __shfl_down_sync(0xffffffffU, v, off);
    }
    return v;
}

__global__ void gpu_cover_fused_interior_warp_kernel(
    int n_polys,
    const double4* __restrict__ poly_bounds,
    const double4* __restrict__ edges,
    const long long* __restrict__ poly_edge_off,
    const double* __restrict__ node_x0,
    const double* __restrict__ node_y0,
    const double* __restrict__ node_x1,
    const double* __restrict__ node_y1,
    const int* __restrict__ node_ch,
    const signed char* __restrict__ node_is_leaf,
    const EXA_IDX_T* __restrict__ node_p0,
    const EXA_IDX_T* __restrict__ node_p1,
    int n_all_parts,
    const int* __restrict__ act_cols,
    int n_act,
    const unsigned long long* __restrict__ part_pre_ptrs,
    const unsigned long long* __restrict__ part_pre_sq_ptrs,
    int n_attrs,
    int n_sq,
    double c_pt_gpu,
    double c_pip_gpu,
    double c_split_gpu,
    int bnd_cap,
    int* __restrict__ out_bnd_node,
    int* __restrict__ out_bnd_poly,
    int* __restrict__ out_bnd_cnt,
    int* __restrict__ out_overflow,
    unsigned long long* __restrict__ out_counts,
    unsigned long long* __restrict__ out_sums,
    unsigned long long* __restrict__ out_sq,
    unsigned long long* __restrict__ out_stats
) {
    int g_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int pid = g_tid >> 5;
    int lane = threadIdx.x & 31;
    if (pid >= n_polys) return;

    long long es = poly_edge_off[pid];
    long long ee = poly_edge_off[pid + 1];
    if (ee <= es) return;

    double4 pb = poly_bounds[pid];
    double bx0 = pb.x, by0 = pb.y, bx1 = pb.z, by1 = pb.w;
    if (bx1 < bx0 || by1 < by0) return;

    double rx0 = node_x0[0], ry0 = node_y0[0], rx1 = node_x1[0], ry1 = node_y1[0];
    if (bx1 < rx0 - 1e-11 || bx0 > rx1 + 1e-11 || by1 < ry0 - 1e-11 || by0 > ry1 + 1e-11) return;

    int start_u = 0;
    if (lane == 0) {
        start_u = fast_forward_start_node(
            bx0, by0, bx1, by1, node_x0, node_y0, node_x1, node_y1, node_ch, node_is_leaf
        );
    }
    start_u = __shfl_sync(0xffffffffU, start_u, 0);
    if (start_u < 0) return;

    int st[64];
    int sp = 0;
    st[sp++] = start_u;

    long long loc_nodes = 0;
    long long loc_ints = 0;
    long long loc_cnt = 0;
    long long loc_sum[8];
    long long loc_sq[8];
    int cache_a = n_attrs < 8 ? n_attrs : 8;
    int cache_q = n_sq < 8 ? n_sq : 8;
    for (int a = 0; a < cache_a; ++a) loc_sum[a] = 0LL;
    for (int q = 0; q < cache_q; ++q) loc_sq[q] = 0LL;

    while (sp > 0) {
        int u = st[--sp];
        loc_nodes += 1;

        long long off = (long long)u * (long long)n_all_parts;
        long long my_cnt = 0;
        for (int j = lane; j < n_act; j += 32) {
            int col = act_cols[j];
            my_cnt += (long long)node_p1[off + col] - (long long)node_p0[off + col];
        }
        my_cnt = warp_sum_ll(my_cnt);
        long long cnt = __shfl_sync(0xffffffffU, my_cnt, 0);
        if (cnt <= 0) continue;

        double nx0 = node_x0[u], ny0 = node_y0[u], nx1 = node_x1[u], ny1 = node_y1[u];
        int is_leaf = (node_is_leaf[u] != 0);

        if (!is_leaf && nx0 < bx0 && nx1 > bx1 && ny0 < by0 && ny1 > by1) {
            for (int s = 0; s < 4; ++s) {
                int ch = node_ch[u * 4 + s];
                if (ch >= 0) {
                    if (!(bx1 < node_x0[ch] - 1e-11 || bx0 > node_x1[ch] + 1e-11 ||
                          by1 < node_y0[ch] - 1e-11 || by0 > node_y1[ch] + 1e-11)) {
                        st[sp++] = ch;
                    }
                }
            }
            continue;
        }

        int contained = (nx0 >= bx0 && nx1 <= bx1 && ny0 >= by0 && ny1 <= by1);
        int force_no_cnt = is_leaf || ((double)cnt * c_pt_gpu > c_split_gpu);
        int n_local = 0;
        double mx = 0.5 * (nx0 + nx1);
        double my = 0.5 * (ny0 + ny1);

        if (!contained) {
            if (force_no_cnt) {
                for (long long kb = es; kb < ee; kb += 32) {
                    long long k = kb + (long long)lane;
                    int hit_e = 0;
                    if (k < ee) {
                        double4 e = edges[k];
                        hit_e = seg_intersects_aabb_dev(e.x, e.y, e.z, e.w, nx0, ny0, nx1, ny1);
                    }
                    if (__any_sync(0xffffffffU, hit_e != 0)) {
                        n_local = 1;
                        break;
                    }
                }
            } else {
                int my_local = 0;
                for (long long k = es + (long long)lane; k < ee; k += 32) {
                    double4 e = edges[k];
                    if (seg_intersects_aabb_dev(e.x, e.y, e.z, e.w, nx0, ny0, nx1, ny1)) {
                        my_local += 1;
                    }
                }
                my_local = warp_sum_i(my_local);
                n_local = __shfl_sync(0xffffffffU, my_local, 0);
            }
            if (n_local == 0) continue;

            double scan_cost = (double)cnt * (c_pt_gpu + (double)n_local * c_pip_gpu);
            if (is_leaf || scan_cost <= c_split_gpu) {
                if (lane == 0) {
                    int pos = atomicAdd(out_bnd_cnt, 1);
                    if (pos < bnd_cap) {
                        out_bnd_node[pos] = u;
                        out_bnd_poly[pos] = pid;
                    } else {
                        *out_overflow = 1;
                    }
                }
            } else {
                for (int s = 0; s < 4; ++s) {
                    int ch = node_ch[u * 4 + s];
                    if (ch >= 0) {
                        if (!(bx1 < node_x0[ch] - 1e-11 || bx0 > node_x1[ch] + 1e-11 ||
                              by1 < node_y0[ch] - 1e-11 || by0 > node_y1[ch] + 1e-11)) {
                            st[sp++] = ch;
                        }
                    }
                }
            }
        } else {
            int my_in = 0;
            int my_on = 0;
            if (force_no_cnt) {
                for (long long kb = es; kb < ee; kb += 32) {
                    long long k = kb + (long long)lane;
                    double4 e;
                    int hit_e = 0;
                    if (k < ee) {
                        e = edges[k];
                        hit_e = seg_intersects_aabb_dev(e.x, e.y, e.z, e.w, nx0, ny0, nx1, ny1);
                    }
                    if (__any_sync(0xffffffffU, hit_e != 0)) {
                        n_local = 1;
                        break;
                    }
                    if (k < ee) {
                        my_in ^= pip_halfopen_edge_dev(mx, my, e.x, e.y, e.z, e.w, &my_on);
                    }
                }
            } else {
                int my_local = 0;
                for (long long k = es + (long long)lane; k < ee; k += 32) {
                    double4 e = edges[k];
                    if (seg_intersects_aabb_dev(e.x, e.y, e.z, e.w, nx0, ny0, nx1, ny1)) {
                        my_local += 1;
                    }
                    my_in ^= pip_halfopen_edge_dev(mx, my, e.x, e.y, e.z, e.w, &my_on);
                }
                my_local = warp_sum_i(my_local);
                n_local = __shfl_sync(0xffffffffU, my_local, 0);
            }

            if (n_local == 0) {
                my_in = warp_xor_i(my_in);
                int any_on = __any_sync(0xffffffffU, my_on != 0);
                int c_in = __shfl_sync(0xffffffffU, my_in, 0);
                if (c_in || any_on) {
                    loc_cnt += cnt;
                    loc_ints += 1;
                    for (int a = 0; a < cache_a; ++a) {
                        long long my_d = 0;
                        for (int j = lane; j < n_act; j += 32) {
                            int col = act_cols[j];
                            long long p0 = (long long)node_p0[off + col];
                            long long p1 = (long long)node_p1[off + col];
                            if (p1 > p0) {
                                const long long* pa = (const long long*)(part_pre_ptrs[(long long)a * n_act + j]);
                                my_d += (pa[p1] - pa[p0]);
                            }
                        }
                        my_d = warp_sum_ll(my_d);
                        if (lane == 0) loc_sum[a] += my_d;
                    }
                    for (int a = 8; a < n_attrs; ++a) {
                        long long my_d = 0;
                        for (int j = lane; j < n_act; j += 32) {
                            int col = act_cols[j];
                            long long p0 = (long long)node_p0[off + col];
                            long long p1 = (long long)node_p1[off + col];
                            if (p1 > p0) {
                                const long long* pa = (const long long*)(part_pre_ptrs[(long long)a * n_act + j]);
                                my_d += (pa[p1] - pa[p0]);
                            }
                        }
                        my_d = warp_sum_ll(my_d);
                        if (lane == 0 && my_d != 0) atomicAdd(&out_sums[(long long)a * n_polys + pid], (unsigned long long)my_d);
                    }
                    for (int q = 0; q < cache_q; ++q) {
                        long long my_d = 0;
                        for (int j = lane; j < n_act; j += 32) {
                            int col = act_cols[j];
                            long long p0 = (long long)node_p0[off + col];
                            long long p1 = (long long)node_p1[off + col];
                            if (p1 > p0) {
                                const long long* pq = (const long long*)(part_pre_sq_ptrs[(long long)q * n_act + j]);
                                my_d += (pq[p1] - pq[p0]);
                            }
                        }
                        my_d = warp_sum_ll(my_d);
                        if (lane == 0) loc_sq[q] += my_d;
                    }
                    for (int q = 8; q < n_sq; ++q) {
                        long long my_d = 0;
                        for (int j = lane; j < n_act; j += 32) {
                            int col = act_cols[j];
                            long long p0 = (long long)node_p0[off + col];
                            long long p1 = (long long)node_p1[off + col];
                            if (p1 > p0) {
                                const long long* pq = (const long long*)(part_pre_sq_ptrs[(long long)q * n_act + j]);
                                my_d += (pq[p1] - pq[p0]);
                            }
                        }
                        my_d = warp_sum_ll(my_d);
                        if (lane == 0 && my_d != 0) atomicAdd(&out_sq[(long long)q * n_polys + pid], (unsigned long long)my_d);
                    }
                }
                continue;
            }

            double scan_cost = (double)cnt * (c_pt_gpu + (double)n_local * c_pip_gpu);
            if (is_leaf || scan_cost <= c_split_gpu) {
                if (lane == 0) {
                    int pos = atomicAdd(out_bnd_cnt, 1);
                    if (pos < bnd_cap) {
                        out_bnd_node[pos] = u;
                        out_bnd_poly[pos] = pid;
                    } else {
                        *out_overflow = 1;
                    }
                }
            } else {
                for (int s = 0; s < 4; ++s) {
                    int ch = node_ch[u * 4 + s];
                    if (ch >= 0) {
                        if (!(bx1 < node_x0[ch] - 1e-11 || bx0 > node_x1[ch] + 1e-11 ||
                              by1 < node_y0[ch] - 1e-11 || by0 > node_y1[ch] + 1e-11)) {
                            st[sp++] = ch;
                        }
                    }
                }
            }
        }
    }

    if (lane == 0) {
        if (loc_cnt > 0) out_counts[pid] = (unsigned long long)loc_cnt;
        for (int a = 0; a < cache_a; ++a) {
            if (loc_sum[a] != 0) atomicAdd(&out_sums[(long long)a * n_polys + pid], (unsigned long long)loc_sum[a]);
        }
        for (int q = 0; q < cache_q; ++q) {
            if (loc_sq[q] != 0) atomicAdd(&out_sq[(long long)q * n_polys + pid], (unsigned long long)loc_sq[q]);
        }
        if (loc_nodes > 0) atomicAdd(&out_stats[0], (unsigned long long)loc_nodes);
        if (loc_ints > 0) atomicAdd(&out_stats[1], (unsigned long long)loc_ints);
    }
}

__global__ void gpu_shared_csr_multishard_coop_kernel(
    int n_uniq,
    const int* __restrict__ uniq_nodes,
    const int* __restrict__ tile_off,
    int tot_tiles,
    const int* __restrict__ csr_off,
    const int* __restrict__ s_poly,
    const double4* __restrict__ poly_bounds,
    const double4* __restrict__ edges,
    const long long* __restrict__ poly_edge_off,
    const double* __restrict__ node_x0,
    const double* __restrict__ node_y0,
    const double* __restrict__ node_x1,
    const double* __restrict__ node_y1,
    const EXA_IDX_T* __restrict__ node_p0,
    const EXA_IDX_T* __restrict__ node_p1,
    int n_all_parts,
    const int* __restrict__ act_cols,
    int n_act,
    const unsigned long long* __restrict__ part_x_ptrs,
    const unsigned long long* __restrict__ part_y_ptrs,
    const unsigned long long* __restrict__ part_pre_ptrs,     // (n_attrs * n_act)
    const unsigned long long* __restrict__ part_pre_sq_ptrs,  // (n_sq * n_act)
    int n_attrs,
    int n_sq,
    int n_polys,
    int direct_edge_thresh,
    unsigned long long* __restrict__ out_counts,
    unsigned long long* __restrict__ out_sums,
    unsigned long long* __restrict__ out_sq
) {
    int bid = blockIdx.x;
    if (bid >= tot_tiles) return;

    extern __shared__ unsigned long long dyn_smem[];
    long long* s_shard_off = (long long*)dyn_smem;
    long long* s_shard_p0 = s_shard_off + (n_act + 1);

    __shared__ double4 s_clip[128];
    __shared__ long long s_attr_warp[12][4];
    __shared__ int s_xor[4];
    __shared__ int s_cell_c;
    __shared__ int s_local_tile;
    __shared__ int s_u;
    __shared__ long long s_tot_pts;
    __shared__ int s_nclip;
    __shared__ int s_ref_in;
    __shared__ int s_ref_on;
    __shared__ int s_ref_unsafe;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;

    if (tid == 0) {
        int lo = 0, hi = n_uniq;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            if (tile_off[mid] <= bid) lo = mid;
            else hi = mid;
        }
        s_cell_c = lo;
        s_local_tile = bid - tile_off[lo];
        int u = uniq_nodes[lo];
        s_u = u;
        long long off = (long long)u * (long long)n_all_parts;
        long long acc = 0;
        for (int j = 0; j < n_act; ++j) {
            int col = act_cols[j];
            s_shard_off[j] = acc;
            long long p0 = (long long)node_p0[off + col];
            long long p1 = (long long)node_p1[off + col];
            s_shard_p0[j] = p0;
            acc += (p1 - p0);
        }
        s_shard_off[n_act] = acc;
        s_tot_pts = acc;
    }
    __syncthreads();

    int cell_c = s_cell_c;
    int u = s_u;
    long long tot_pts = s_tot_pts;
    long long g = (long long)s_local_tile * 128LL + (long long)tid;
    int active = (g < tot_pts);

    int pt_sh = 0;
    long long pt_row = 0;
    double px = 0.0, py = 0.0;
    if (active) {
        int slo = 0, shi = n_act;
        while (slo + 1 < shi) {
            int smid = (slo + shi) >> 1;
            if (s_shard_off[smid] <= g) slo = smid;
            else shi = smid;
        }
        pt_sh = slo;
        pt_row = s_shard_p0[slo] + (g - s_shard_off[slo]);
        const double* xarr = (const double*)(part_x_ptrs[pt_sh]);
        const double* yarr = (const double*)(part_y_ptrs[pt_sh]);
        px = xarr[pt_row];
        py = yarr[pt_row];
    }

    double nx0 = node_x0[u], ny0 = node_y0[u], nx1 = node_x1[u], ny1 = node_y1[u];
    double mx = 0.5 * (nx0 + nx1);
    double my = 0.5 * (ny0 + ny1);

    int c_start = csr_off[cell_c];
    int c_end = csr_off[cell_c + 1];

    for (int ci = c_start; ci < c_end; ++ci) {
        int pid = s_poly[ci];
        long long es = poly_edge_off[pid];
        long long el = poly_edge_off[pid + 1] - es;
        double4 pb = poly_bounds[pid];
        int in_pb = active && (px >= pb.x && px <= pb.z && py >= pb.y && py <= pb.w);
        int n_in_pb = __syncthreads_count(in_pb);
        if (n_in_pb == 0) continue;

        int hit = 0;
        if (el <= direct_edge_thresh) {
            if (in_pb) {
                hit = pip_exact_halfopen_dev(px, py, edges, es, el);
            }
        } else {
            if (tid == 0) {
                s_nclip = 0;
                s_ref_unsafe = 0;
                s_ref_in = 0;
                s_ref_on = 0;
            }
            __syncthreads();

            int my_in = 0;
            int my_on = 0;
            int my_unsafe = 0;
            for (long long k = (long long)tid; k < el; k += 128) {
                double4 e = edges[es + k];
                if (seg_intersects_aabb_dev(e.x, e.y, e.z, e.w, nx0, ny0, nx1, ny1)) {
                    int idx = atomicAdd(&s_nclip, 1);
                    if (idx < 128) {
                        s_clip[idx] = e;
                    }
                    double ex = e.z - e.x, ey = e.w - e.y;
                    double l2 = ex * ex + ey * ey;
                    double t = (l2 > 0.0) ? (((mx - e.x) * ex + (my - e.y) * ey) / l2) : 0.0;
                    if (t < 0.0) t = 0.0;
                    else if (t > 1.0) t = 1.0;
                    double qx = e.x + t * ex, qy = e.y + t * ey;
                    double d2 = (mx - qx) * (mx - qx) + (my - qy) * (my - qy);
                    if (d2 <= 1e-22) my_unsafe = 1;
                }
                my_in ^= pip_halfopen_edge_dev(mx, my, e.x, e.y, e.z, e.w, &my_on);
            }

            int w_in = warp_xor_i(my_in);
            int w_on = __any_sync(0xffffffffU, my_on != 0);
            int w_un = __any_sync(0xffffffffU, my_unsafe != 0);
            if (lane == 0) {
                s_xor[warp_id] = w_in;
                if (w_on) atomicOr(&s_ref_on, 1);
                if (w_un) atomicOr(&s_ref_unsafe, 1);
            }
            __syncthreads();

            if (tid == 0) {
                s_ref_in = s_xor[0] ^ s_xor[1] ^ s_xor[2] ^ s_xor[3];
            }
            __syncthreads();

            int n_clip = s_nclip;
            if (n_clip == 0) {
                if (in_pb) hit = (s_ref_in || s_ref_on) ? 1 : 0;
            } else if (n_clip <= 128 && s_ref_unsafe == 0 && s_ref_on == 0) {
                if (in_pb) {
                    hit = pip_local_parity_or_fallback_dev(
                        px, py, nx0, ny0, nx1, ny1, mx, my, s_ref_in,
                        s_clip, n_clip, edges, es, el
                    );
                }
            } else {
                if (in_pb) {
                    hit = pip_exact_halfopen_dev(px, py, edges, es, el);
                }
            }
        }

        int tot_hits = __syncthreads_count(hit);
        if (tot_hits == 0) continue;
        if (tid == 0) atomicAdd(&out_counts[pid], (unsigned long long)tot_hits);

        if (n_attrs + n_sq == 0) continue;
        if (n_attrs + n_sq <= 12) {
            for (int a = 0; a < n_attrs; ++a) {
                long long v = 0;
                if (hit) {
                    const long long* pa = (const long long*)(part_pre_ptrs[(long long)a * n_act + pt_sh]);
                    v = pa[pt_row + 1] - pa[pt_row];
                }
                long long w_v = warp_sum_ll(v);
                if (lane == 0) s_attr_warp[a][warp_id] = w_v;
            }
            for (int q = 0; q < n_sq; ++q) {
                long long v = 0;
                if (hit) {
                    const long long* pq = (const long long*)(part_pre_sq_ptrs[(long long)q * n_act + pt_sh]);
                    v = pq[pt_row + 1] - pq[pt_row];
                }
                long long w_v = warp_sum_ll(v);
                if (lane == 0) s_attr_warp[n_attrs + q][warp_id] = w_v;
            }
            __syncthreads();
            if (tid < n_attrs) {
                long long tot = s_attr_warp[tid][0] + s_attr_warp[tid][1] + s_attr_warp[tid][2] + s_attr_warp[tid][3];
                if (tot != 0) atomicAdd(&out_sums[(long long)tid * n_polys + pid], (unsigned long long)tot);
            } else if (tid < n_attrs + n_sq) {
                int q = tid - n_attrs;
                long long tot = s_attr_warp[tid][0] + s_attr_warp[tid][1] + s_attr_warp[tid][2] + s_attr_warp[tid][3];
                if (tot != 0) atomicAdd(&out_sq[(long long)q * n_polys + pid], (unsigned long long)tot);
            }
            __syncthreads();
        } else {
            for (int a = 0; a < n_attrs; ++a) {
                long long v = 0;
                if (hit) {
                    const long long* pa = (const long long*)(part_pre_ptrs[(long long)a * n_act + pt_sh]);
                    v = pa[pt_row + 1] - pa[pt_row];
                }
                long long w_v = warp_sum_ll(v);
                if (lane == 0) s_attr_warp[0][warp_id] = w_v;
                __syncthreads();
                if (tid == 0) {
                    long long tot = s_attr_warp[0][0] + s_attr_warp[0][1] + s_attr_warp[0][2] + s_attr_warp[0][3];
                    if (tot != 0) atomicAdd(&out_sums[(long long)a * n_polys + pid], (unsigned long long)tot);
                }
                __syncthreads();
            }
            for (int q = 0; q < n_sq; ++q) {
                long long v = 0;
                if (hit) {
                    const long long* pq = (const long long*)(part_pre_sq_ptrs[(long long)q * n_act + pt_sh]);
                    v = pq[pt_row + 1] - pq[pt_row];
                }
                long long w_v = warp_sum_ll(v);
                if (lane == 0) s_attr_warp[0][warp_id] = w_v;
                __syncthreads();
                if (tid == 0) {
                    long long tot = s_attr_warp[0][0] + s_attr_warp[0][1] + s_attr_warp[0][2] + s_attr_warp[0][3];
                    if (tot != 0) atomicAdd(&out_sq[(long long)q * n_polys + pid], (unsigned long long)tot);
                }
                __syncthreads();
            }
        }
    }
}

} // extern "C"
'''

_GPU_COVER_MODS: dict[bool, cp.RawModule] = {}


def _get_gpu_cover_kernels(idx_is_i64: bool):
    mod = _GPU_COVER_MODS.get(idx_is_i64)
    if mod is None:
        idx_def = "#define EXA_IDX_T long long\n" if idx_is_i64 else "#define EXA_IDX_T int\n"
        mod = cp.RawModule(code=idx_def + _CUDA_SRC_TEMPLATE, options=("--fmad=false",))
        _GPU_COVER_MODS[idx_is_i64] = mod
    return (
        mod.get_function("gpu_cover_fused_interior_thread_kernel"),
        mod.get_function("gpu_cover_fused_interior_warp_kernel"),
        mod.get_function("gpu_shared_csr_multishard_coop_kernel"),
    )


def run_gpu_native_cover_and_eval(
    tree: ExaDirTree,
    polyset: PreparedPolySet,
    act_cols: list[int],
    active_gpu_parts: list[dict],
    attrs: list[str],
    sq_attrs: list[str],
    cp_params: CostParams,
    initial_bnd_cap: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, dict]:
    """
    Execute GPU-native covering + fused O(1) interior prefix + multi-shard cooperative Shared-CSR refinement.
    Returns (counts, sums, sq, timings_ms, stats).
    """
    n_polys = polyset.n_polys
    n_attrs = len(attrs)
    n_sq = len(sq_attrs)
    n_all_parts = tree.n_parts
    n_act = len(act_cols)

    if n_polys == 0 or n_act == 0 or tree.n_nodes == 0:
        return (
            np.zeros(n_polys, dtype=np.int64),
            np.zeros((n_attrs, n_polys), dtype=np.int64),
            np.zeros((n_sq, n_polys), dtype=np.int64),
            {"cover_ms": 0.0, "interior_ms": 0.0, "boundary_ms": 0.0},
            {
                "nodes_visited": 0,
                "n_int_intervals": 0,
                "n_raw_int": 0,
                "n_bnd_cells": 0,
                "n_bnd_cells_unique": 0,
                "n_bnd_points": 0,
                "n_unique_bnd_points": 0,
                "h2d_bytes": 0,
                "n_stream_batches": 0,
                "pred_cost_sum": 0.0,
            },
        )

    tree.to_gpu()
    k_thread, k_warp, k_bnd = _get_gpu_cover_kernels(tree.idx_is_i64)

    tc0 = time.perf_counter()
    d_poly_bounds = cp.asarray(np.ascontiguousarray(polyset.bounds, dtype=np.float64))
    d_edges = (
        cp.asarray(np.ascontiguousarray(polyset.edges_all, dtype=np.float64))
        if len(polyset.edges_all) > 0
        else cp.empty((0, 4), dtype=np.float64)
    )
    d_poly_edge_off = cp.asarray(np.ascontiguousarray(polyset.poly_edge_off, dtype=np.int64))
    d_act_cols = cp.asarray(np.asarray(act_cols, dtype=np.int32))

    # Build device pointer lookup tables over active_gpu_parts (kept alive through sync!)
    keep_refs = [active_gpu_parts, d_poly_bounds, d_edges, d_poly_edge_off, d_act_cols]
    px_ptrs = np.array([int(active_gpu_parts[j]["d_xs"].data.ptr) for j in range(n_act)], dtype=np.uint64)
    py_ptrs = np.array([int(active_gpu_parts[j]["d_ys"].data.ptr) for j in range(n_act)], dtype=np.uint64)

    pre_ptrs = np.zeros((max(n_attrs, 1), n_act), dtype=np.uint64)
    for j in range(n_act):
        gp = active_gpu_parts[j]
        for a in range(n_attrs):
            p_slice = gp["d_pre"][a]
            keep_refs.append(p_slice)
            pre_ptrs[a, j] = int(p_slice.data.ptr)

    pre_sq_ptrs = np.zeros((max(n_sq, 1), n_act), dtype=np.uint64)
    for j in range(n_act):
        gp = active_gpu_parts[j]
        for q in range(n_sq):
            pq_slice = gp["d_pre_sq"][q]
            keep_refs.append(pq_slice)
            pre_sq_ptrs[q, j] = int(pq_slice.data.ptr)

    d_px_ptrs = cp.asarray(px_ptrs)
    d_py_ptrs = cp.asarray(py_ptrs)
    d_pre_ptrs = cp.asarray(pre_ptrs)
    d_pre_sq_ptrs = cp.asarray(pre_sq_ptrs)

    d_counts = cp.zeros(n_polys, dtype=cp.uint64)
    d_sums = cp.zeros((max(n_attrs, 1), n_polys), dtype=cp.uint64)
    d_sq = cp.zeros((max(n_sq, 1), n_polys), dtype=cp.uint64)
    d_stats = cp.zeros(2, dtype=cp.uint64)
    d_bnd_cnt = cp.zeros(1, dtype=cp.int32)
    d_overflow = cp.zeros(1, dtype=cp.int32)

    c_pt_gpu = float(getattr(cp_params, "c_pt_gpu", 0.0))
    if c_pt_gpu <= 0.0:
        c_pt_gpu = float(getattr(cp_params, "c_pt", 0.001))
    c_pip_gpu = float(getattr(cp_params, "c_pip", 1e-5))
    c_split_gpu = max(0.05 * float(getattr(cp_params, "c_cell", 0.07)), 0.002)
    direct_edge_thresh = 96 if c_pip_gpu <= 5e-5 else 24

    elens = np.diff(polyset.poly_edge_off)
    med_edges = float(np.median(elens)) if len(elens) else 0.0
    use_thread_kernel = (med_edges <= 16.0 and n_polys >= 2048)

    bnd_cap = int(initial_bnd_cap) if initial_bnd_cap is not None else max(65_536, n_polys * 6)
    while True:
        d_bnd_node = cp.empty(bnd_cap, dtype=cp.int32)
        d_bnd_poly = cp.empty(bnd_cap, dtype=cp.int32)
        d_bnd_cnt.fill(0)
        d_overflow.fill(0)
        d_counts.fill(0)
        d_sums.fill(0)
        d_sq.fill(0)
        d_stats.fill(0)

        args = (
            np.int32(n_polys),
            d_poly_bounds,
            d_edges,
            d_poly_edge_off,
            tree.d_x0,
            tree.d_y0,
            tree.d_x1,
            tree.d_y1,
            tree.d_ch,
            tree.d_leaf,
            tree.d_p0,
            tree.d_p1,
            np.int32(n_all_parts),
            d_act_cols,
            np.int32(n_act),
            d_pre_ptrs,
            d_pre_sq_ptrs,
            np.int32(n_attrs),
            np.int32(n_sq),
            np.float64(c_pt_gpu),
            np.float64(c_pip_gpu),
            np.float64(c_split_gpu),
            np.int32(bnd_cap),
            d_bnd_node,
            d_bnd_poly,
            d_bnd_cnt,
            d_overflow,
            d_counts,
            d_sums,
            d_sq,
            d_stats,
        )
        if use_thread_kernel:
            blk = 128
            grd = (n_polys + blk - 1) // blk
            k_thread((grd,), (blk,), args)
        else:
            blk = 128  # 4 warps per block
            grd = (n_polys + 3) // 4
            k_warp((grd,), (blk,), args)

        cp.cuda.Stream.null.synchronize()
        ovf = int(d_overflow[0].get())
        n_bnd = int(d_bnd_cnt[0].get())
        if ovf == 0 and n_bnd <= bnd_cap:
            break
        bnd_cap = max(bnd_cap * 2, n_bnd + 4096)

    t_cover_ms = (time.perf_counter() - tc0) * 1000.0

    tb0 = time.perf_counter()
    n_bnd_unique = 0
    n_bnd_points = 0
    n_unique_bnd_points = 0
    d_uniq_cnt = None
    d_deg = None
    if n_bnd > 0:
        b_nodes = d_bnd_node[:n_bnd]
        b_polys = d_bnd_poly[:n_bnd]
        order = cp.argsort(b_nodes)
        s_node = b_nodes[order]
        s_poly = b_polys[order].astype(cp.int32, copy=False)

        diff_mask = cp.empty(n_bnd, dtype=cp.bool_)
        diff_mask[0] = True
        if n_bnd > 1:
            diff_mask[1:] = s_node[1:] != s_node[:-1]
        uniq_pos = cp.nonzero(diff_mask)[0].astype(cp.int32, copy=False)
        d_uniq_nodes = s_node[uniq_pos].astype(cp.int32, copy=False)
        n_bnd_unique = int(len(d_uniq_nodes))

        d_csr_off = cp.empty(n_bnd_unique + 1, dtype=cp.int32)
        d_csr_off[:-1] = uniq_pos
        d_csr_off[-1] = np.int32(n_bnd)

        d_uniq_cnt = cp.sum(
            tree.d_p1[d_uniq_nodes[:, None], d_act_cols[None, :]].astype(cp.int64, copy=False)
            - tree.d_p0[d_uniq_nodes[:, None], d_act_cols[None, :]].astype(cp.int64, copy=False),
            axis=1,
        )
        d_deg = cp.diff(d_csr_off).astype(cp.int64, copy=False)

        d_n_tiles = ((d_uniq_cnt + 127) // 128).astype(cp.int32, copy=False)
        d_tile_off = cp.zeros(n_bnd_unique + 1, dtype=cp.int32)
        d_tile_off[1:] = cp.cumsum(d_n_tiles, dtype=cp.int32)
        tot_tiles = int(d_tile_off[-1].get())

        if tot_tiles > 0:
            smem_bytes = (2 * n_act + 1) * 8
            k_bnd(
                (tot_tiles,),
                (128,),
                (
                    np.int32(n_bnd_unique),
                    d_uniq_nodes,
                    d_tile_off,
                    np.int32(tot_tiles),
                    d_csr_off,
                    s_poly,
                    d_poly_bounds,
                    d_edges,
                    d_poly_edge_off,
                    tree.d_x0,
                    tree.d_y0,
                    tree.d_x1,
                    tree.d_y1,
                    tree.d_p0,
                    tree.d_p1,
                    np.int32(n_all_parts),
                    d_act_cols,
                    np.int32(n_act),
                    d_px_ptrs,
                    d_py_ptrs,
                    d_pre_ptrs,
                    d_pre_sq_ptrs,
                    np.int32(n_attrs),
                    np.int32(n_sq),
                    np.int32(n_polys),
                    np.int32(direct_edge_thresh),
                    d_counts,
                    d_sums,
                    d_sq,
                ),
                shared_mem=smem_bytes,
            )
            cp.cuda.Stream.null.synchronize()

    t_bnd_ms = (time.perf_counter() - tb0) * 1000.0
    if d_uniq_cnt is not None:
        n_unique_bnd_points = int(cp.sum(d_uniq_cnt).get())
        n_bnd_points = int(cp.sum(d_uniq_cnt * d_deg).get())

    counts = d_counts.get().astype(np.int64)
    sums_arr = d_sums.get().astype(np.int64)[:n_attrs] if n_attrs > 0 else np.zeros((0, n_polys), dtype=np.int64)
    sq_arr = d_sq.get().astype(np.int64)[:n_sq] if n_sq > 0 else np.zeros((0, n_polys), dtype=np.int64)
    stats_arr = d_stats.get().astype(np.int64)

    del keep_refs
    timings = {
        "cover_ms": t_cover_ms,
        "interior_ms": 0.0,
        "boundary_ms": t_bnd_ms,
    }
    stats = {
        "nodes_visited": int(stats_arr[0]),
        "n_int_intervals": int(stats_arr[1]),
        "n_raw_int": int(stats_arr[1]),
        "n_bnd_cells": int(n_bnd),
        "n_bnd_cells_unique": int(n_bnd_unique),
        "n_bnd_points": int(n_bnd_points),
        "n_unique_bnd_points": int(n_unique_bnd_points),
        "h2d_bytes": 0,
        "n_stream_batches": 0,
        "pred_cost_sum": 0.0,
    }
    return counts, sums_arr, sq_arr, timings, stats
