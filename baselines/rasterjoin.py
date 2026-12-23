"""Baseline: Bounded GPU Raster Join (Tzirita Zacharatou et al., PVLDB 2017) — APPROXIMATE fixed-resolution raster aggregation."""

import time
import numpy as np
import cupy as cp

from exacover.cover_batch import PreparedPolySet, prepare_polygons

_RASTER_SRC = r'''
extern "C" {

__global__ void rasterize_points_kernel(
    long long n_pts,
    const double* __restrict__ xs,
    const double* __restrict__ ys,
    const double* __restrict__ vals,
    int n_attrs,
    double minx, double miny, double inv_w, double inv_h,
    int res_x, int res_y,
    unsigned long long* __restrict__ grid_cnt,
    double* __restrict__ grid_sum
) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pts) return;
    int px = (int)((xs[i] - minx) * inv_w);
    int py = (int)((ys[i] - miny) * inv_h);
    if (px < 0) px = 0; else if (px >= res_x) px = res_x - 1;
    if (py < 0) py = 0; else if (py >= res_y) py = res_y - 1;
    long long pix = (long long)py * res_x + px;
    atomicAdd(&grid_cnt[pix], 1ULL);
    long long npix = (long long)res_x * res_y;
    for (int a = 0; a < n_attrs; ++a) {
        atomicAdd(&grid_sum[(long long)a * npix + pix], vals[(long long)a * n_pts + i]);
    }
}

__device__ __forceinline__ int pip_ray_device(
    double px, double py,
    double rx, double ry,
    const double4* __restrict__ edges,
    int n_edges
) {
    double dx = px - rx;
    double dy = py - ry;
    int crossings = 0;
    double d2 = dx * dx + dy * dy;
    for (int k = 0; k < n_edges; ++k) {
        double4 e = edges[k];
        double ax = e.x, ay = e.y, bx = e.z, by = e.w;
        double minx = ax < bx ? ax : bx;
        double maxx = ax > bx ? ax : bx;
        double miny = ay < by ? ay : by;
        double maxy = ay > by ? ay : by;
        if (px >= minx && px <= maxx && py >= miny && py <= maxy) {
            double ex = bx - ax;
            double ey = by - ay;
            if (ex * (py - ay) - ey * (px - ax) == 0.0) return 1;
        }
        if (d2 == 0.0) continue;
        double sa = dx * (ay - ry) - dy * (ax - rx);
        double sb = dx * (by - ry) - dy * (bx - rx);
        if ((sa > 0.0) != (sb > 0.0)) {
            double u = sa / (sa - sb);
            double ix = ax + u * (bx - ax);
            double iy = ay + u * (by - ay);
            double t = ((ix - rx) * dx + (iy - ry) * dy) / d2;
            if (t > 0.0 && t < 1.0) crossings ^= 1;
        }
    }
    return crossings;
}

__global__ void rasterize_poly_agg_kernel(
    const unsigned long long* __restrict__ grid_cnt,
    const double* __restrict__ grid_sum,
    int n_attrs,
    int res_x, int res_y,
    double minx, double miny, double cw, double ch,
    double ref_x, double ref_y,
    const int* __restrict__ p_px0,
    const int* __restrict__ p_px1,
    const int* __restrict__ p_py0,
    const int* __restrict__ p_py1,
    const int* __restrict__ p_es,
    const int* __restrict__ p_el,
    const double4* __restrict__ edges,
    int n_polys,
    unsigned long long* __restrict__ out_cnt,
    double* __restrict__ out_sum
) {
    int pid = blockIdx.x;
    if (pid >= n_polys) return;
    int px0 = p_px0[pid], px1 = p_px1[pid];
    int py0 = p_py0[pid], py1 = p_py1[pid];
    int w = px1 - px0 + 1;
    int h = py1 - py0 + 1;
    if (w <= 0 || h <= 0) return;

    int es = p_es[pid];
    int el = p_el[pid];
    long long npix = (long long)res_x * res_y;
    int total = w * h;

    unsigned long long local_cnt = 0;
    double local_s0 = 0.0, local_s1 = 0.0, local_s2 = 0.0, local_s3 = 0.0;

    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int gx = px0 + (idx % w);
        int gy = py0 + (idx / w);
        long long pix = (long long)gy * res_x + gx;
        unsigned long long c = grid_cnt[pix];
        if (c == 0) continue;
        double cx = minx + (gx + 0.5) * cw;
        double cy = miny + (gy + 0.5) * ch;
        if (pip_ray_device(cx, cy, ref_x, ref_y, edges + es, el)) {
            local_cnt += c;
            if (n_attrs > 0) local_s0 += grid_sum[pix];
            if (n_attrs > 1) local_s1 += grid_sum[npix + pix];
            if (n_attrs > 2) local_s2 += grid_sum[2LL * npix + pix];
            if (n_attrs > 3) local_s3 += grid_sum[3LL * npix + pix];
        }
    }

    __shared__ unsigned long long s_cnt[256];
    __shared__ double s_val[256];
    s_cnt[threadIdx.x] = local_cnt;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_cnt[threadIdx.x] += s_cnt[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0 && s_cnt[0] > 0) out_cnt[pid] = s_cnt[0];
    __syncthreads();

    double vals_loc[4] = {local_s0, local_s1, local_s2, local_s3};
    int k_attrs = n_attrs < 4 ? n_attrs : 4;
    for (int a = 0; a < k_attrs; ++a) {
        s_val[threadIdx.x] = vals_loc[a];
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) s_val[threadIdx.x] += s_val[threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0) out_sum[(long long)a * n_polys + pid] = s_val[0];
        __syncthreads();
    }
}

} // extern "C"
'''

_MOD = None


def _get_kernels():
    global _MOD
    if _MOD is None:
        _MOD = cp.RawModule(code=_RASTER_SRC)
    return _MOD.get_function("rasterize_points_kernel"), _MOD.get_function("rasterize_poly_agg_kernel")


class RasterJoinBaseline:
    """APPROXIMATE Bounded GPU Raster Join (PVLDB 2017): rasterizes points and polygon centers at resolution R x R."""

    APPROXIMATE = True

    def __init__(self, resolution: int = 2048):
        self.resolution = int(resolution)
        self.bbox = None
        self.attr_names = []
        self.d_grid_cnt = None
        self.d_grid_sum = None

    def build(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        attrs: dict[str, np.ndarray],
        bbox: tuple[float, float, float, float] | None = None,
        chunk_rows: int = 8_000_000,
    ) -> float:
        rker, _ = _get_kernels()
        t0 = time.perf_counter()
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        if bbox is None:
            minx, miny = float(xs.min()), float(ys.min())
            maxx, maxy = float(xs.max()), float(ys.max())
            bbox = (minx - 1e-4, miny - 1e-4, maxx + 1e-4, maxy + 1e-4)
        self.bbox = bbox
        minx, miny, maxx, maxy = bbox
        inv_w = self.resolution / max(maxx - minx, 1e-12)
        inv_h = self.resolution / max(maxy - miny, 1e-12)

        self.attr_names = list(attrs.keys())[:4]
        n_attrs = len(self.attr_names)
        npix = self.resolution * self.resolution
        self.d_grid_cnt = cp.zeros(npix, dtype=cp.uint64)
        self.d_grid_sum = cp.zeros((max(n_attrs, 1), npix), dtype=cp.float64)

        n = len(xs)
        for off in range(0, n, chunk_rows):
            end = min(n, off + chunk_rows)
            m = end - off
            d_x = cp.asarray(np.ascontiguousarray(xs[off:end], dtype=np.float64))
            d_y = cp.asarray(np.ascontiguousarray(ys[off:end], dtype=np.float64))
            d_v = (
                cp.stack([cp.asarray(np.ascontiguousarray(attrs[a][off:end], dtype=np.float64)) for a in self.attr_names], axis=0)
                if n_attrs > 0
                else cp.zeros((1, 1), dtype=cp.float64)
            )
            blocks = (m + 255) // 256
            rker(
                (blocks,),
                (256,),
                (
                    np.int64(m), d_x, d_y, d_v, np.int32(n_attrs),
                    np.float64(minx), np.float64(miny), np.float64(inv_w), np.float64(inv_h),
                    np.int32(self.resolution), np.int32(self.resolution),
                    self.d_grid_cnt, self.d_grid_sum,
                ),
            )
        cp.cuda.Stream.null.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    def query(self, polygons: list | PreparedPolySet) -> dict:
        _, pker = _get_kernels()
        t0 = time.perf_counter()
        polyset = polygons if isinstance(polygons, PreparedPolySet) else prepare_polygons(polygons)
        n_polys = polyset.n_polys
        minx, miny, maxx, maxy = self.bbox
        r = self.resolution
        cw = max(maxx - minx, 1e-12) / r
        ch = max(maxy - miny, 1e-12) / r

        p_es = polyset.poly_edge_off[:-1].astype(np.int32, copy=False)
        p_el = np.diff(polyset.poly_edge_off).astype(np.int32, copy=False)
        bounds = polyset.bounds
        valid = (p_el > 0) & np.all(np.isfinite(bounds), axis=1) if n_polys > 0 else np.zeros(0, dtype=bool)
        if np.any(valid):
            safe_b = np.where(valid[:, None], bounds, 0.0)
            p_px0 = np.where(valid, np.clip(np.floor((safe_b[:, 0] - minx) / cw).astype(np.int32), 0, r - 1), 0)
            p_px1 = np.where(valid, np.clip(np.floor((safe_b[:, 2] - minx) / cw).astype(np.int32), 0, r - 1), -1)
            p_py0 = np.where(valid, np.clip(np.floor((safe_b[:, 1] - miny) / ch).astype(np.int32), 0, r - 1), 0)
            p_py1 = np.where(valid, np.clip(np.floor((safe_b[:, 3] - miny) / ch).astype(np.int32), 0, r - 1), -1)
            global_min_bx = float(min(minx, float(np.min(bounds[valid, 0]))))
            global_min_by = float(min(miny, float(np.min(bounds[valid, 1]))))
        else:
            p_px0 = np.zeros(n_polys, dtype=np.int32)
            p_px1 = np.full(n_polys, -1, dtype=np.int32)
            p_py0 = np.zeros(n_polys, dtype=np.int32)
            p_py1 = np.full(n_polys, -1, dtype=np.int32)
            global_min_bx = float(minx)
            global_min_by = float(miny)

        edges_arr = np.ascontiguousarray(polyset.edges_all, dtype=np.float64) if len(polyset.edges_all) > 0 else np.empty((0, 4), dtype=np.float64)
        n_attrs = len(self.attr_names)
        d_out_cnt = cp.zeros(n_polys, dtype=cp.uint64)
        d_out_sum = cp.zeros((max(n_attrs, 1), n_polys), dtype=cp.float64)

        if n_polys > 0:
            pker(
                (n_polys,),
                (256,),
                (
                    self.d_grid_cnt, self.d_grid_sum, np.int32(n_attrs),
                    np.int32(r), np.int32(r),
                    np.float64(minx), np.float64(miny), np.float64(cw), np.float64(ch),
                    np.float64(global_min_bx - 10.0), np.float64(global_min_by - 10.0),
                    cp.asarray(np.ascontiguousarray(p_px0, dtype=np.int32)),
                    cp.asarray(np.ascontiguousarray(p_px1, dtype=np.int32)),
                    cp.asarray(np.ascontiguousarray(p_py0, dtype=np.int32)),
                    cp.asarray(np.ascontiguousarray(p_py1, dtype=np.int32)),
                    cp.asarray(np.ascontiguousarray(p_es, dtype=np.int32)),
                    cp.asarray(np.ascontiguousarray(p_el, dtype=np.int32)),
                    cp.asarray(edges_arr),
                    np.int32(n_polys), d_out_cnt, d_out_sum,
                ),
            )
            cp.cuda.Stream.null.synchronize()

        counts = d_out_cnt.get().astype(np.int64)
        sums_arr = d_out_sum.get()
        sums = {a: sums_arr[i] for i, a in enumerate(self.attr_names)}
        avgs = {a: np.where(counts > 0, sums[a] / np.maximum(counts, 1), np.nan) for a in self.attr_names}
        return {
            "approximate": True,
            "counts": counts,
            "sums": sums,
            "avgs": avgs,
            "query_ms": (time.perf_counter() - t0) * 1000.0,
            "stats": {"resolution": self.resolution},
        }
