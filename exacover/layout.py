"""ExaCover storage layout: predicate partitioning, Hilbert/Morton sorting, fixed-point int64 prefix sums, chunked memmaps, and fence index."""

import json
import math
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit, prange
import pyarrow.parquet as pq

from exacover.encode import coords_to_keys, DEFAULT_LEVEL

FENCE_STRIDE = 1024
DEFAULT_CHUNK_ROWS = 8_000_000


@njit(inline="always", nogil=True)
def _lower_bound(arr: np.ndarray, lo: int, hi: int, val: np.uint64) -> int:
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(nogil=True)
def fence_searchsorted(keys: np.ndarray, fence_keys: np.ndarray, target: np.uint64, stride: int = FENCE_STRIDE) -> int:
    """Exact lower_bound on keys using an in-memory fence array (every stride-th key)."""
    n = keys.shape[0]
    if n == 0:
        return 0
    nf = fence_keys.shape[0]
    # Binary search on fence_keys to narrow window to [block*stride, min(n, (block+1)*stride)]
    lo_f = 0
    hi_f = nf
    while lo_f < hi_f:
        mid = (lo_f + hi_f) >> 1
        if fence_keys[mid] < target:
            lo_f = mid + 1
        else:
            hi_f = mid
    # Target cannot be before (lo_f - 1) * stride
    block = lo_f - 1 if lo_f > 0 else 0
    lo = block * stride
    hi = (lo_f * stride) if lo_f < nf else n
    if hi > n:
        hi = n
    return _lower_bound(keys, lo, hi, target)


@njit(parallel=True)
def batch_count_nodes(keys: np.ndarray, fence_keys: np.ndarray, los: np.ndarray, his: np.ndarray, stride: int = FENCE_STRIDE) -> np.ndarray:
    """Return exact point counts for a batch of [lo_key, hi_key) intervals."""
    m = los.shape[0]
    out = np.empty(m, dtype=np.int64)
    for i in prange(m):
        p0 = fence_searchsorted(keys, fence_keys, los[i], stride)
        p1 = fence_searchsorted(keys, fence_keys, his[i], stride)
        out[i] = p1 - p0
    return out


@dataclass
class PartitionMeta:
    part_id: int
    n_rows: int
    min_key: int
    max_key: int
    scales: dict[str, int]  # attr_name -> fixed-point multiplier (1 for exact ints)


class ExaCoverPartition:
    """Memory-mapped single predicate partition sorted by spatial key."""

    def __init__(self, part_dir: Path, meta: dict):
        self.part_dir = part_dir
        self.part_id = int(meta["part_id"])
        self.n_rows = int(meta["n_rows"])
        self.attrs = list(meta["attrs"])
        self.scales = {k: int(v) for k, v in meta["scales"].items()}
        self.fence_stride = int(meta["fence_stride"])

        if self.n_rows == 0:
            self.keys = np.empty(0, dtype=np.uint64)
            self.x = np.empty(0, dtype=np.float64)
            self.y = np.empty(0, dtype=np.float64)
            self.fence_keys = np.empty(0, dtype=np.uint64)
            self.prefix = {a: np.zeros(1, dtype=np.int64) for a in self.attrs}
            self.values = {a: np.empty(0, dtype=np.int64) for a in self.attrs}
            return

        self.keys = np.memmap(part_dir / "keys.mmap", dtype=np.uint64, mode="r", shape=(self.n_rows,))
        self.x = np.memmap(part_dir / "x.mmap", dtype=np.float64, mode="r", shape=(self.n_rows,))
        self.y = np.memmap(part_dir / "y.mmap", dtype=np.float64, mode="r", shape=(self.n_rows,))
        self.fence_keys = np.load(part_dir / "fence_keys.npy")
        self.prefix = {}
        self.values = {}
        for a in self.attrs:
            self.values[a] = np.memmap(part_dir / f"val_{a}.mmap", dtype=np.int64, mode="r", shape=(self.n_rows,))
            self.prefix[a] = np.memmap(part_dir / f"pre_{a}.mmap", dtype=np.int64, mode="r", shape=(self.n_rows + 1,))
            if a in meta.get("sq_attrs", []):
                self.prefix[f"{a}_sq"] = np.memmap(part_dir / f"pre_{a}_sq.mmap", dtype=np.int64, mode="r", shape=(self.n_rows + 1,))


class ExaCoverIndex:
    """Complete ExaCover spatial + predicate-partitioned index stored on disk."""

    def __init__(self, index_dir: Path):
        self.index_dir = Path(index_dir)
        with open(self.index_dir / "manifest.json", "r", encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.level = int(self.manifest["level"])
        self.mode = int(self.manifest["mode"])
        bbox = self.manifest["bbox"]
        self.bbox = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        self.attrs = list(self.manifest["attrs"])
        self.scales = {k: int(v) for k, v in self.manifest["scales"].items()}
        self.sq_attrs = list(self.manifest.get("sq_attrs", []))
        self.n_total = int(self.manifest["n_total"])
        self.partitions: dict[int, ExaCoverPartition] = {}
        for pm in self.manifest["partitions"]:
            pid = int(pm["part_id"])
            self.partitions[pid] = ExaCoverPartition(self.index_dir / f"part_{pid}", pm)


def build_index_from_arrays(
    out_dir: Path,
    x: np.ndarray,
    y: np.ndarray,
    attrs: dict[str, tuple[np.ndarray, int]],
    part_ids: np.ndarray | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    level: int = DEFAULT_LEVEL,
    mode: int = 0,
    sq_attrs: tuple[str, ...] = (),
    fence_stride: int = FENCE_STRIDE,
) -> ExaCoverIndex:
    """
    Build an ExaCover index from in-memory NumPy arrays.

    attrs: dict mapping attr_name -> (float_or_int_array, scale_int).
           Values are quantized as np.rint(arr * scale).astype(np.int64) and checked for int64 prefix overflow.
    part_ids: optional int32/int64 partition labels per row (all 0 if None).
    """
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = len(x)
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    if bbox is None:
        minx, miny = float(x.min()), float(y.min())
        maxx, maxy = float(x.max()), float(y.max())
        pad_x = max((maxx - minx) * 1e-4, 1e-6)
        pad_y = max((maxy - miny) * 1e-4, 1e-6)
        bbox = (minx - pad_x, miny - pad_y, maxx + pad_x, maxy + pad_y)

    keys = coords_to_keys(x, y, bbox[0], bbox[1], bbox[2], bbox[3], level=level, mode=mode)
    if part_ids is None:
        part_ids = np.zeros(n, dtype=np.int32)
    else:
        part_ids = np.asarray(part_ids, dtype=np.int32)

    # Quantize attributes to fixed-point int64 and verify no prefix-sum overflow
    q_attrs: dict[str, np.ndarray] = {}
    scales: dict[str, int] = {}
    int64_max = np.iinfo(np.int64).max
    for name, (arr, scale) in attrs.items():
        scale = int(scale)
        scales[name] = scale
        if np.issubdtype(arr.dtype, np.integer) and scale == 1:
            q = np.asarray(arr, dtype=np.int64)
        else:
            q = np.rint(np.asarray(arr, dtype=np.float64) * scale).astype(np.int64)
        abs_sum = float(np.abs(q.astype(np.float64)).sum())
        if abs_sum > int64_max * 0.9:
            raise OverflowError(f"Attribute {name} with scale={scale} risks int64 prefix overflow (abs_sum={abs_sum:.3e})")
        q_attrs[name] = q

    uniq_parts = np.unique(part_ids)
    # Sort globally by (part_id, key) using lexsort or per-partition index
    part_manifests = []
    for pid_np in uniq_parts:
        pid = int(pid_np)
        idx = np.nonzero(part_ids == pid)[0]
        p_keys = keys[idx]
        order = np.argsort(p_keys, kind="mergesort")
        idx = idx[order]
        p_keys = p_keys[order]
        pn = len(idx)

        pdir = out_dir / f"part_{pid}"
        pdir.mkdir(parents=True, exist_ok=True)

        km = np.memmap(pdir / "keys.mmap", dtype=np.uint64, mode="w+", shape=(pn,))
        km[:] = p_keys
        km.flush()
        xm = np.memmap(pdir / "x.mmap", dtype=np.float64, mode="w+", shape=(pn,))
        xm[:] = x[idx]
        xm.flush()
        ym = np.memmap(pdir / "y.mmap", dtype=np.float64, mode="w+", shape=(pn,))
        ym[:] = y[idx]
        ym.flush()

        fence = p_keys[::fence_stride].copy()
        np.save(pdir / "fence_keys.npy", fence)

        for name, q in q_attrs.items():
            qv = q[idx]
            vm = np.memmap(pdir / f"val_{name}.mmap", dtype=np.int64, mode="w+", shape=(pn,))
            vm[:] = qv
            vm.flush()
            pm = np.memmap(pdir / f"pre_{name}.mmap", dtype=np.int64, mode="w+", shape=(pn + 1,))
            pm[0] = 0
            np.cumsum(qv, dtype=np.int64, out=pm[1:])
            pm.flush()
            if name in sq_attrs:
                qv_sq = qv * qv
                if float(np.abs(qv_sq.astype(np.float64)).sum()) > int64_max * 0.9:
                    raise OverflowError(f"Squared attribute {name} overflows int64 prefix")
                pm_sq = np.memmap(pdir / f"pre_{name}_sq.mmap", dtype=np.int64, mode="w+", shape=(pn + 1,))
                pm_sq[0] = 0
                np.cumsum(qv_sq, dtype=np.int64, out=pm_sq[1:])
                pm_sq.flush()

        part_manifests.append({
            "part_id": pid,
            "n_rows": pn,
            "min_key": int(p_keys[0]) if pn else 0,
            "max_key": int(p_keys[-1]) if pn else 0,
            "attrs": list(q_attrs.keys()),
            "scales": scales,
            "sq_attrs": [a for a in sq_attrs if a in q_attrs],
            "fence_stride": fence_stride,
        })

    manifest = {
        "level": level,
        "mode": mode,
        "bbox": list(bbox),
        "n_total": n,
        "attrs": list(q_attrs.keys()),
        "scales": scales,
        "sq_attrs": list(sq_attrs),
        "partitions": part_manifests,
        "build_s": round(time.perf_counter() - t0, 3),
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return ExaCoverIndex(out_dir)


def build_index_from_parquet(
    pq_path: str | Path,
    out_dir: Path,
    attr_specs: dict[str, int],
    part_col: str | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    level: int = DEFAULT_LEVEL,
    mode: int = 0,
    sq_attrs: tuple[str, ...] = (),
    fence_stride: int = FENCE_STRIDE,
) -> ExaCoverIndex:
    """
    Construct an ExaCoverIndex from a Parquet file using bounded-memory per-partition
    streaming and chunked fixed-point quantization (safe for 200M+ rows on <10 GB free RAM).
    """
    import gc

    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pf = pq.ParquetFile(pq_path)
    n_total = pf.metadata.num_rows
    n_rg = pf.num_row_groups

    # Pass 1: discover global bbox, partition counts, and scale validation
    minx = math.inf
    miny = math.inf
    maxx = -math.inf
    maxy = -math.inf
    part_counts: dict[int, int] = {}

    rg_cols = ["x", "y"] + ([part_col] if part_col else [])
    for rg in range(n_rg):
        tbl = pf.read_row_group(rg, columns=rg_cols)
        rx = tbl["x"].to_numpy(zero_copy_only=False)
        ry = tbl["y"].to_numpy(zero_copy_only=False)
        if len(rx) > 0:
            minx = min(minx, float(rx.min()))
            maxx = max(maxx, float(rx.max()))
            miny = min(miny, float(ry.min()))
            maxy = max(maxy, float(ry.max()))
        if part_col:
            rp = tbl[part_col].to_numpy(zero_copy_only=False)
            vals_u, cnts_u = np.unique(rp, return_counts=True)
            for pv, pc in zip(vals_u.tolist(), cnts_u.tolist()):
                part_counts[int(pv)] = part_counts.get(int(pv), 0) + int(pc)
        else:
            part_counts[0] = part_counts.get(0, 0) + len(rx)
        del tbl

    if bbox is None:
        pad_x = max((maxx - minx) * 1e-4, 1e-6)
        pad_y = max((maxy - miny) * 1e-4, 1e-6)
        bbox = (minx - pad_x, miny - pad_y, maxx + pad_x, maxy + pad_y)

    scales = {name: int(scale) for name, scale in attr_specs.items()}
    int64_max = np.iinfo(np.int64).max
    part_manifests = []

    # Pass 2: build one partition at a time to bound peak memory well below 200M-row footprint
    for pid in sorted(part_counts.keys()):
        pn = part_counts[pid]
        pdir = out_dir / f"part_{pid}"
        pdir.mkdir(parents=True, exist_ok=True)
        if pn == 0:
            part_manifests.append({
                "part_id": pid,
                "n_rows": 0,
                "min_key": 0,
                "max_key": 0,
                "attrs": list(scales.keys()),
                "scales": scales,
                "sq_attrs": [a for a in sq_attrs if a in scales],
                "fence_stride": fence_stride,
            })
            continue

        x_p = np.empty(pn, dtype=np.float64)
        y_p = np.empty(pn, dtype=np.float64)
        pos = 0
        for rg in range(n_rg):
            tbl = pf.read_row_group(rg, columns=rg_cols)
            rx = tbl["x"].to_numpy(zero_copy_only=False)
            ry = tbl["y"].to_numpy(zero_copy_only=False)
            if part_col:
                rp = tbl[part_col].to_numpy(zero_copy_only=False)
                mask = (rp == pid)
                m = int(mask.sum())
                if m > 0:
                    x_p[pos : pos + m] = rx[mask]
                    y_p[pos : pos + m] = ry[mask]
                    pos += m
            else:
                m = len(rx)
                x_p[pos : pos + m] = rx
                y_p[pos : pos + m] = ry
                pos += m
            del tbl
        assert pos == pn

        p_keys = coords_to_keys(x_p, y_p, bbox[0], bbox[1], bbox[2], bbox[3], level=level, mode=mode)
        order = np.argsort(p_keys, kind="mergesort")

        km = np.memmap(pdir / "keys.mmap", dtype=np.uint64, mode="w+", shape=(pn,))
        km[:] = p_keys[order]
        km.flush()
        min_key = int(km[0])
        max_key = int(km[-1])
        fence = km[::fence_stride].copy()
        np.save(pdir / "fence_keys.npy", fence)
        del km, p_keys, fence
        gc.collect()

        xm = np.memmap(pdir / "x.mmap", dtype=np.float64, mode="w+", shape=(pn,))
        xm[:] = x_p[order]
        xm.flush()
        del xm, x_p

        ym = np.memmap(pdir / "y.mmap", dtype=np.float64, mode="w+", shape=(pn,))
        ym[:] = y_p[order]
        ym.flush()
        del ym, y_p
        gc.collect()

        # Process one attribute at a time in 5M-row quantization chunks
        chunk_sz = 5_000_000
        read_cols_attr = [part_col] if part_col else []
        for name, scale in scales.items():
            # Determine Parquet Arrow numpy dtype from schema cleanly
            col_chunks = []
            for rg in range(n_rg):
                tbl = pf.read_row_group(rg, columns=[name] + read_cols_attr)
                ra = tbl[name].to_numpy(zero_copy_only=False)
                if part_col:
                    rp = tbl[part_col].to_numpy(zero_copy_only=False)
                    sub = ra[rp == pid]
                    if len(sub) > 0:
                        col_chunks.append(sub.copy())
                else:
                    if len(ra) > 0:
                        col_chunks.append(ra.copy())
                del tbl
            raw_p = np.concatenate(col_chunks) if col_chunks else np.empty(0, dtype=np.float64)
            del col_chunks
            sorted_raw = raw_p[order]
            del raw_p
            gc.collect()

            vm = np.memmap(pdir / f"val_{name}.mmap", dtype=np.int64, mode="w+", shape=(pn,))
            pm = np.memmap(pdir / f"pre_{name}.mmap", dtype=np.int64, mode="w+", shape=(pn + 1,))
            pm[0] = 0
            has_sq = name in sq_attrs
            pm_sq = np.memmap(pdir / f"pre_{name}_sq.mmap", dtype=np.int64, mode="w+", shape=(pn + 1,)) if has_sq else None
            if pm_sq is not None:
                pm_sq[0] = 0

            is_exact_int = np.issubdtype(sorted_raw.dtype, np.integer) and scale == 1
            acc = 0
            abs_acc = 0.0
            acc_sq = 0
            abs_sq_acc = 0.0
            for s in range(0, pn, chunk_sz):
                e = min(pn, s + chunk_sz)
                sl = sorted_raw[s:e]
                if is_exact_int:
                    qc = np.asarray(sl, dtype=np.int64)
                else:
                    qc = np.rint(np.asarray(sl, dtype=np.float64) * scale).astype(np.int64)
                abs_acc += float(np.abs(qc.astype(np.float64)).sum())
                if abs_acc > int64_max * 0.9:
                    raise OverflowError(f"Attribute {name} with scale={scale} risks int64 prefix overflow (abs_sum={abs_acc:.3e})")
                vm[s:e] = qc
                cs = np.cumsum(qc, dtype=np.int64)
                pm[s + 1 : e + 1] = cs + acc
                acc = int(pm[e])
                if pm_sq is not None:
                    qc_sq = qc * qc
                    abs_sq_acc += float(np.abs(qc_sq.astype(np.float64)).sum())
                    if abs_sq_acc > int64_max * 0.9:
                        raise OverflowError(f"Squared attribute {name} overflows int64 prefix")
                    cs_sq = np.cumsum(qc_sq, dtype=np.int64)
                    pm_sq[s + 1 : e + 1] = cs_sq + acc_sq
                    acc_sq = int(pm_sq[e])

            vm.flush()
            pm.flush()
            if pm_sq is not None:
                pm_sq.flush()
            del vm, pm, pm_sq, sorted_raw
            gc.collect()

        del order
        gc.collect()
        part_manifests.append({
            "part_id": pid,
            "n_rows": pn,
            "min_key": min_key,
            "max_key": max_key,
            "attrs": list(scales.keys()),
            "scales": scales,
            "sq_attrs": [a for a in sq_attrs if a in scales],
            "fence_stride": fence_stride,
        })

    manifest = {
        "level": level,
        "mode": mode,
        "bbox": list(bbox),
        "n_total": int(n_total),
        "attrs": list(scales.keys()),
        "scales": scales,
        "sq_attrs": list(sq_attrs),
        "partitions": part_manifests,
        "build_s": round(time.perf_counter() - t0, 3),
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return ExaCoverIndex(out_dir)
