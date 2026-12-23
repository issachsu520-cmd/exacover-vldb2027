"""Unified YAML-driven benchmark runner for ExaCover and baselines with hardware metadata, median/IQR, exactness audit, and JSONL logging."""

import argparse
import ctypes
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq
import shapely
import yaml

from baselines.duckdb_spatial import DuckDBSpatialBaseline
from baselines.geoblocks import GeoBlocksBaseline
from baselines.gpu_quadtree_pip import GPUQuadtreePIPBaseline
from baselines.naive_gpu import NaiveGPUBaseline
from baselines.rasterjoin import RasterJoinBaseline
from exacover.costmodel import CostParams
from exacover.cover_batch import prepare_polygons
from exacover.engine import ExaCoverEngine
from exacover.layout import ExaCoverIndex


def collect_hardware_metadata() -> dict:
    """Collect OS, CPU, RAM, and CUDA GPU/driver metadata."""
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "cpu_processor": platform.processor(),
        "cpu_cores_logical": os.cpu_count(),
        "python_version": platform.python_version(),
        "duckdb_version": duckdb.__version__,
        "shapely_version": shapely.__version__,
        "numpy_version": np.__version__,
    }
    # Host RAM bytes
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            info["ram_gb"] = round(stat.ullTotalPhys / (1024 ** 3), 2)
            info["avail_phys_gb"] = round(stat.ullAvailPhys / (1024 ** 3), 2)
            info["avail_commit_gb"] = round(stat.ullAvailPageFile / (1024 ** 3), 2)
        else:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        info["ram_gb"] = round(kb / (1024 ** 2), 2)
                        break
    except Exception:
        info["ram_gb"] = None

    try:
        import cupy as cp
        props = cp.cuda.runtime.getDeviceProperties(0)
        info["gpu_name"] = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
        info["gpu_vram_gb"] = round(props["totalGlobalMem"] / (1024 ** 3), 2)
        info["gpu_cc"] = f"{props['major']}.{props['minor']}"
        drv = cp.cuda.runtime.driverGetVersion()
        rt = cp.cuda.runtime.runtimeGetVersion()
        info["cuda_driver"] = f"{drv // 1000}.{(drv % 1000) // 10}"
        info["cuda_runtime"] = f"{rt // 1000}.{(rt % 1000) // 10}"
        info["cupy_version"] = cp.__version__
    except Exception as e:
        info["gpu_name"] = f"unavailable ({e})"

    try:
        res_apps = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res_apps.returncode == 0:
            info["gpu_other_processes"] = [
                ln.strip() for ln in res_apps.stdout.splitlines() if ln.strip()
            ]
    except Exception:
        pass

    try:
        res_gpu = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res_gpu.returncode == 0:
            lines = [ln.strip() for ln in res_gpu.stdout.splitlines() if ln.strip()]
            if lines:
                parts = [p.strip() for p in lines[0].split(",")]
                if len(parts) >= 3:
                    info["gpu_util_pct"] = int(float(parts[0]))
                    info["gpu_mem_free_mib"] = int(float(parts[1]))
                    info["gpu_mem_total_mib"] = int(float(parts[2]))
    except Exception:
        pass

    return info


def summarize_timings(samples_ms: list[float]) -> dict:
    arr = np.asarray(samples_ms, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "median_ms": round(float(med), 4),
        "iqr_ms": round(float(q75 - q25), 4),
        "min_ms": round(float(arr.min()), 4),
        "max_ms": round(float(arr.max()), 4),
        "samples_ms": [round(float(x), 4) for x in samples_ms],
    }


def check_exactness(
    pred_counts: np.ndarray,
    pred_sums: dict[str, np.ndarray],
    gt_counts: np.ndarray,
    gt_sums: dict[str, np.ndarray],
    scales: dict[str, int] | None = None,
    is_approximate: bool = False,
) -> dict:
    diff = pred_counts.astype(np.int64) - gt_counts.astype(np.int64)
    abs_diff = np.abs(diff)
    tot_gt = int(gt_counts.sum())
    tot_pred = int(pred_counts.sum())
    mape = float(np.mean(abs_diff / np.maximum(gt_counts, 1))) * 100.0
    max_rel = float(np.max(abs_diff / np.maximum(gt_counts, 1))) * 100.0

    sum_checks = {}
    all_sums_ok = True
    for a, gt_s in gt_sums.items():
        if a not in pred_sums:
            continue
        ps = pred_sums[a]
        s_diff = np.abs(ps - gt_s)
        sc = float((scales or {}).get(a, 1))
        # Exact count cells must agree within floating accumulation / 0.5/scale quantization per point
        eq_mask = pred_counts == gt_counts
        if np.any(eq_mask):
            max_s_err = float(np.max(s_diff[eq_mask]))
            tol = np.maximum(gt_counts[eq_mask].astype(np.float64) * (0.5 / sc) + 1e-4 * np.abs(gt_s[eq_mask]), 1e-6)
            ok = bool(np.all(s_diff[eq_mask] <= tol))
        else:
            max_s_err = float(np.max(s_diff))
            ok = True
        if not ok:
            all_sums_ok = False
        sum_checks[a] = {"max_abs_err": max_s_err, "within_scale_tol": ok}

    exact_cnt = bool(np.all(abs_diff == 0))
    return {
        "approximate": bool(is_approximate),
        "exact_count_match": exact_cnt,
        "exact_sum_match": bool(all_sums_ok),
        "max_abs_count_diff": int(abs_diff.max()) if len(abs_diff) else 0,
        "n_polys_diff": int(np.sum(abs_diff > 0)),
        "total_pred_count": tot_pred,
        "total_gt_count": tot_gt,
        "mape_count_pct": round(mape, 4),
        "max_rel_err_pct": round(max_rel, 4),
        "sum_checks": sum_checks,
    }


def load_polygons(pq_path: str | Path, limit: int | None = None, seed: int = 42):
    tbl = pq.read_table(pq_path, columns=["wkb"])
    wkbs = tbl["wkb"].to_pylist()
    if limit is not None and limit < len(wkbs):
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(wkbs), size=int(limit), replace=False))
        wkbs = [wkbs[i] for i in idx]
    polys = [shapely.from_wkb(w) for w in wkbs]
    return polys, wkbs


def run_benchmark_job(cfg: dict, out_jsonl: Path, hardware: dict | None = None) -> list[dict]:
    """Execute one benchmark workload spec from dict/YAML config."""
    hw = hardware or collect_hardware_metadata()
    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    name = cfg["name"]
    index_dir = Path(cfg["index_dir"])
    parquet_path = cfg.get("parquet_path")
    poly_path = cfg["polygon_path"]
    poly_limit = cfg.get("polygon_limit")
    attrs = list(cfg.get("attrs", []))
    sq_attrs = list(cfg.get("sq_attrs", []))
    part_ids = cfg.get("part_ids")
    warmup = int(cfg.get("warmup", 1))
    reps = int(cfg.get("reps", 5))
    baseline_reps = int(cfg.get("baseline_reps", reps))
    shapely_subset_size = int(cfg.get("shapely_subset_size", 500))
    gpu_budget_bytes = int(cfg.get("gpu_budget_gb", 8) * (1024 ** 3))
    cost_path = cfg.get("cost_params_path")
    cost_params = CostParams.load(Path(cost_path)) if cost_path else CostParams()

    polygons, wkbs = load_polygons(poly_path, limit=poly_limit)
    t_prep0 = time.perf_counter()
    polyset = prepare_polygons(polygons)
    poly_prep_ms = round((time.perf_counter() - t_prep0) * 1000.0, 4)
    idx = ExaCoverIndex(index_dir)

    # Optionally load sampled ground truth or full parquet points for baselines / verification
    sample_frac = float(cfg.get("baseline_sample_frac", 1.0))
    need_points = any(
        m in cfg.get("methods", [])
        for m in ("geopandas", "duckdb", "naive_gpu", "gpu_quadtree_pip", "geoblocks", "rasterjoin")
    )
    xs_all = ys_all = None
    attr_arrays_all = {}
    if need_points:
        assert parquet_path, "parquet_path required when running baseline methods"
        cols = ["x", "y"] + attrs
        part_col = cfg.get("part_col")
        read_cols = cols + ([part_col] if (part_ids is not None and part_col) else [])
        ptbl = pq.read_table(parquet_path, columns=read_cols)
        if part_ids is not None and part_col:
            pids_col = ptbl[part_col].to_numpy(zero_copy_only=False)
            mask = np.isin(pids_col, part_ids)
            xs_all = np.ascontiguousarray(ptbl["x"].to_numpy(zero_copy_only=False)[mask], dtype=np.float64)
            ys_all = np.ascontiguousarray(ptbl["y"].to_numpy(zero_copy_only=False)[mask], dtype=np.float64)
            attr_arrays_all = {a: ptbl[a].to_numpy(zero_copy_only=False)[mask].copy() for a in attrs}
        else:
            xs_all = np.ascontiguousarray(ptbl["x"].to_numpy(zero_copy_only=False), dtype=np.float64)
            ys_all = np.ascontiguousarray(ptbl["y"].to_numpy(zero_copy_only=False), dtype=np.float64)
            attr_arrays_all = {a: ptbl[a].to_numpy(zero_copy_only=False).copy() for a in attrs}
        del ptbl
        import gc
        gc.collect()

    records = []
    gt_counts = None
    gt_sums = None
    gt_source = None

    def _emit(rec: dict):
        rec["code_version"] = "v5"
        rec["workload"] = name
        rec["n_polygons"] = len(polygons)
        rec["n_points_index"] = idx.n_total
        rec["poly_prep_ms"] = poly_prep_ms
        rec["gpu_budget_gb"] = float(cfg.get("gpu_budget_gb", 8))
        rec["hardware"] = hw
        with open(out_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        records.append(rec)

    methods = list(cfg.get("methods", ["exacover_gpu", "exacover_cpu"]))

    # Run ground-truth / DuckDB / GeoPandas first when full data is used so baselines double as GT
    if "duckdb" in methods:
        con_bl = DuckDBSpatialBaseline(
            threads=int(cfg.get("duckdb_threads", 8)),
            memory_limit=cfg.get("duckdb_mem", "12GB"),
            temp_dir=cfg.get(
                "duckdb_temp_dir",
                os.path.join(os.environ.get("TMPDIR") or os.environ.get("TEMP") or "/tmp", "exacover_duck_tmp"),
            ),
        )
        if sample_frac < 1.0:
            rng = np.random.default_rng(123)
            take = rng.random(len(xs_all)) < sample_frac
            xs_b, ys_b = xs_all[take], ys_all[take]
            aa_b = {a: v[take] for a, v in attr_arrays_all.items()}
        else:
            xs_b, ys_b, aa_b = xs_all, ys_all, attr_arrays_all
        load_ms = con_bl.load_points(xs_b, ys_b, aa_b)
        for _ in range(warmup):
            _ = con_bl.query(wkbs, attrs)
        q_ms = []
        last_res = None
        for _ in range(baseline_reps):
            last_res = con_bl.query(wkbs, attrs)
            q_ms.append(last_res["query_ms"])
        con_bl.close()
        ts = summarize_timings(q_ms)
        extrap_ms = round(ts["median_ms"] / sample_frac, 4) if sample_frac < 1.0 else ts["median_ms"]
        if sample_frac == 1.0 and gt_counts is None:
            gt_counts = last_res["counts"]
            gt_sums = last_res["sums"]
            gt_source = "duckdb_spatial"
        _emit({
            "method": "duckdb_spatial",
            "sample_frac": sample_frac,
            "extrapolated": sample_frac < 1.0,
            "extrapolated_median_ms": extrap_ms,
            "load_ms": round(load_ms, 2),
            "timing": ts,
            "exactness": check_exactness(last_res["counts"], last_res["sums"], gt_counts, gt_sums, idx.scales) if (sample_frac == 1.0 and gt_counts is not None) else None,
        })

    if "geopandas" in methods:
        if sample_frac < 1.0:
            rng = np.random.default_rng(123)
            take = rng.random(len(xs_all)) < sample_frac
            xs_b, ys_b = xs_all[take], ys_all[take]
            aa_b = {a: v[take] for a, v in attr_arrays_all.items()}
        else:
            xs_b, ys_b, aa_b = xs_all, ys_all, attr_arrays_all
        t_build0 = time.perf_counter()
        pts_g = shapely.points(xs_b, ys_b)
        tree_g = shapely.STRtree(pts_g)
        build_ms = (time.perf_counter() - t_build0) * 1000.0
        poly_arr_g = np.asarray(polygons, dtype=object)
        n_polys_g = len(polygons)
        q_ms = []
        last_res = None
        for r_i in range(warmup + baseline_reps):
            t_q0 = time.perf_counter()
            p_idx, pt_idx = tree_g.query(poly_arr_g, predicate="intersects")
            cnt_g = np.bincount(p_idx, minlength=n_polys_g).astype(np.int64)
            sums_g = {
                a_name: np.bincount(p_idx, weights=arr[pt_idx], minlength=n_polys_g).astype(np.float64)
                for a_name, arr in aa_b.items()
            }
            q_elapsed = (time.perf_counter() - t_q0) * 1000.0
            if r_i >= warmup:
                q_ms.append(q_elapsed)
            last_res = {"counts": cnt_g, "sums": sums_g}
        del pts_g, tree_g, poly_arr_g
        ts = summarize_timings(q_ms)
        extrap_ms = round(ts["median_ms"] / sample_frac, 4) if sample_frac < 1.0 else ts["median_ms"]
        if sample_frac == 1.0 and gt_counts is None:
            gt_counts = last_res["counts"]
            gt_sums = last_res["sums"]
            gt_source = "geopandas_strtree"
        _emit({
            "method": "geopandas_strtree",
            "sample_frac": sample_frac,
            "extrapolated": sample_frac < 1.0,
            "extrapolated_median_ms": extrap_ms,
            "build_ms": round(build_ms, 2),
            "timing": ts,
            "exactness": check_exactness(last_res["counts"], last_res["sums"], gt_counts, gt_sums, idx.scales) if (sample_frac == 1.0 and gt_counts is not None) else None,
        })

    if "naive_gpu" in methods:
        ng = NaiveGPUBaseline(grid_res=int(cfg.get("naive_grid_res", 512)), gpu_budget_bytes=gpu_budget_bytes)
        build_ms = ng.build(xs_all, ys_all, attr_arrays_all, bbox=idx.bbox)
        for _ in range(warmup):
            _ = ng.query(polyset)
        q_ms = []
        last_res = None
        for _ in range(baseline_reps):
            last_res = ng.query(polyset)
            q_ms.append(last_res["query_ms"])
        ts = summarize_timings(q_ms)
        if gt_counts is None:
            gt_counts = last_res["counts"]
            gt_sums = last_res["sums"]
            gt_source = "naive_gpu"
        _emit({
            "method": "naive_gpu",
            "build_ms": round(build_ms, 2),
            "timing": ts,
            "stats": last_res["stats"],
            "exactness": check_exactness(last_res["counts"], last_res["sums"], gt_counts, gt_sums, idx.scales),
        })
        del ng
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    if "gpu_quadtree_pip" in methods:
        qt = GPUQuadtreePIPBaseline(
            leaf_capacity=int(cfg.get("qt_leaf_capacity", 2048)),
            max_depth=int(cfg.get("qt_max_depth", 15)),
            gpu_budget_bytes=gpu_budget_bytes,
        )
        build_ms = qt.build(xs_all, ys_all, attr_arrays_all, bbox=idx.bbox)
        for _ in range(warmup):
            _ = qt.query(polyset)
        q_ms = []
        last_res = None
        for _ in range(baseline_reps):
            last_res = qt.query(polyset)
            q_ms.append(last_res["query_ms"])
        ts = summarize_timings(q_ms)
        if gt_counts is None:
            gt_counts = last_res["counts"]
            gt_sums = last_res["sums"]
            gt_source = "gpu_quadtree_pip"
        _emit({
            "method": "gpu_quadtree_pip",
            "build_ms": round(build_ms, 2),
            "timing": ts,
            "stats": last_res["stats"],
            "exactness": check_exactness(last_res["counts"], last_res["sums"], gt_counts, gt_sums, idx.scales),
        })
        del qt
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    if "geoblocks" in methods:
        gb = GeoBlocksBaseline(block_level=int(cfg.get("geoblocks_level", 12)))
        build_ms = gb.build(xs_all, ys_all, attr_arrays_all, bbox=idx.bbox)
        for _ in range(warmup):
            _ = gb.query(polyset)
        q_ms = []
        last_res = None
        for _ in range(baseline_reps):
            last_res = gb.query(polyset)
            q_ms.append(last_res["query_ms"])
        ts = summarize_timings(q_ms)
        _emit({
            "method": f"geoblocks_L{gb.block_level}",
            "build_ms": round(build_ms, 2),
            "timing": ts,
            "stats": last_res["stats"],
            "exactness": check_exactness(last_res["counts"], last_res["sums"], gt_counts, gt_sums, idx.scales, is_approximate=True) if gt_counts is not None else {"approximate": True},
        })

    if "rasterjoin" in methods:
        rj = RasterJoinBaseline(resolution=int(cfg.get("raster_res", 2048)))
        build_ms = rj.build(xs_all, ys_all, attr_arrays_all, bbox=idx.bbox)
        for _ in range(warmup):
            _ = rj.query(polyset)
        q_ms = []
        last_res = None
        for _ in range(baseline_reps):
            last_res = rj.query(polyset)
            q_ms.append(last_res["query_ms"])
        ts = summarize_timings(q_ms)
        _emit({
            "method": f"rasterjoin_R{rj.resolution}",
            "build_ms": round(build_ms, 2),
            "timing": ts,
            "stats": last_res["stats"],
            "exactness": check_exactness(last_res["counts"], last_res["sums"], gt_counts, gt_sums, idx.scales, is_approximate=True) if gt_counts is not None else {"approximate": True},
        })
        del rj
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    sub_check_idx = None
    sub_gt_counts = None
    sub_gt_sums = None
    if need_points and gt_source not in ("duckdb_spatial", "geopandas_strtree"):
        n_sub = min(shapely_subset_size, len(polygons))
        if n_sub > 0:
            rng_sub = np.random.default_rng(777)
            sub_check_idx = np.sort(rng_sub.choice(len(polygons), size=n_sub, replace=False))
            sub_polys = [polygons[int(i)] for i in sub_check_idx]
            poly_tree = shapely.STRtree(sub_polys)
            sub_gt_counts = np.zeros(n_sub, dtype=np.int64)
            sub_gt_sums = {a: np.zeros(n_sub, dtype=np.float64) for a in attrs}
            for s in range(0, len(xs_all), 2_000_000):
                e = min(len(xs_all), s + 2_000_000)
                pts_c = shapely.points(xs_all[s:e], ys_all[s:e])
                pt_i, poly_i = poly_tree.query(pts_c, predicate="intersects")
                sub_gt_counts += np.bincount(poly_i, minlength=n_sub).astype(np.int64)
                for a in attrs:
                    sub_gt_sums[a] += np.bincount(poly_i, weights=attr_arrays_all[a][s + pt_i], minlength=n_sub).astype(np.float64)

    if need_points:
        del xs_all, ys_all, attr_arrays_all
        import gc
        gc.collect()

    # ExaCover modes
    ex_configs = {
        "exacover_cpu": {"backend": "cpu", "enable_gpu": False, "budget": gpu_budget_bytes},
        "exacover_gpu": {"backend": "gpu", "enable_gpu": True, "budget": gpu_budget_bytes},
        "exacover_hybrid": {"backend": "hybrid", "enable_gpu": True, "budget": int(cfg.get("hybrid_budget_mb", 128) * (1024 ** 2))},
    }
    last_ex_res = None
    for m in methods:
        if m not in ex_configs:
            continue
        ec = ex_configs[m]
        eng = ExaCoverEngine(idx, cost_params=cost_params, gpu_budget_bytes=ec["budget"], enable_gpu=ec["enable_gpu"])
        for _ in range(warmup):
            _ = eng.aggregate(polyset, attrs=attrs, sq_attrs=sq_attrs, part_ids=part_ids, backend=ec["backend"])
        q_ms = []
        cover_ms = []
        int_ms = []
        bnd_ms = []
        last_res = None
        for _ in range(reps):
            r = eng.aggregate(polyset, attrs=attrs, sq_attrs=sq_attrs, part_ids=part_ids, backend=ec["backend"])
            q_ms.append(r.timings_ms["total_ms"])
            cover_ms.append(r.timings_ms["cover_ms"])
            int_ms.append(r.timings_ms["interior_ms"])
            bnd_ms.append(r.timings_ms["boundary_ms"])
            last_res = r
        last_ex_res = (m, last_res)
        ts = summarize_timings(q_ms)
        if gt_counts is None:
            gt_counts = last_res.counts
            gt_sums = last_res.sums
            gt_source = m
        rec_out = {
            "method": m,
            "gt_source": gt_source,
            "timing": ts,
            "breakdown_median_ms": {
                "cover_ms": round(float(np.median(cover_ms)), 4),
                "interior_ms": round(float(np.median(int_ms)), 4),
                "boundary_ms": round(float(np.median(bnd_ms)), 4),
            },
            "stats": last_res.stats,
            "exactness": check_exactness(last_res.counts, last_res.sums, gt_counts, gt_sums, idx.scales),
        }
        if m == "exacover_hybrid":
            rec_out["effective_gpu_budget_mb"] = float(cfg.get("hybrid_budget_mb", 128))
        _emit(rec_out)
        eng.clear_gpu_cache()

    if sub_check_idx is not None and last_ex_res is not None:
        m_ex, ex_res = last_ex_res
        ex_sub_cnt = ex_res.counts[sub_check_idx]
        ex_sub_sums = {a: ex_res.sums[a][sub_check_idx] for a in attrs if a in ex_res.sums}
        _emit({
            "method": "shapely_subset_check",
            "verified_method": m_ex,
            "subset_size": int(len(sub_check_idx)),
            "exactness": check_exactness(ex_sub_cnt, ex_sub_sums, sub_gt_counts, sub_gt_sums, idx.scales),
        })

    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="YAML file containing a list of workloads")
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument("--workload", default=None, help="Optional comma-separated workload names to run")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    only = set(args.workload.split(",")) if args.workload else None
    hw = collect_hardware_metadata()
    out_path = Path(args.out)
    for w in doc["workloads"]:
        if only is not None and w["name"] not in only:
            continue
        print(f"=== Running workload: {w['name']} ===")
        run_benchmark_job(w, out_path, hardware=hw)


if __name__ == "__main__":
    main()
