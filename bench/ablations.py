"""Comprehensive restart-safe ablation harness for ExaCover (covering, components, SFC, predicate, geometry, VRAM, 1B scale)."""

import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from baselines.gpu_quadtree_pip import GPUQuadtreePIPBaseline
from baselines.naive_gpu import NaiveGPUBaseline
from baselines.rasterjoin import RasterJoinBaseline
from bench.runner import check_exactness, collect_hardware_metadata, load_polygons, summarize_timings
from data.synth import generate_polygons
from exacover.costmodel import CostParams
from exacover.cover_batch import prepare_polygons
from exacover.engine import ExaCoverEngine
from exacover.layout import ExaCoverIndex, build_index_from_parquet


def _dir_size_bytes(path: Path) -> int:
    tot = 0
    for root, _, files in os.walk(path):
        for fn in files:
            tot += os.path.getsize(os.path.join(root, fn))
    return tot


def _free_cupy() -> None:
    try:
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass
    gc.collect()


def _load_done_keys(out_path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not out_path.exists():
        return done
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "suite" in rec and "case_id" in rec:
                    done.add((str(rec["suite"]), str(rec["case_id"])))
            except Exception:
                continue
    return done


def _emit(out_path: Path, done: set[tuple[str, str]], hw: dict, rec: dict, gpu_budget_gb: float = 0.0) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rec["code_version"] = "v5"
    if gpu_budget_gb > 0.0:
        rec["gpu_budget_gb"] = float(gpu_budget_gb)
    rec["hardware"] = hw
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
    done.add((str(rec["suite"]), str(rec["case_id"])))


def _run_exacover_timed(
    eng: ExaCoverEngine,
    polygons: list,
    attrs: list[str],
    sq_attrs: list[str],
    backend: str,
    warmup: int,
    reps: int,
    part_ids: list[int] | None = None,
    covering_mode: str = "dp",
    fixed_depth: int = 12,
    max_cells: int = 64,
    use_shared_csr: bool = True,
    use_parity: bool = True,
):
    for _ in range(max(0, warmup)):
        _ = eng.aggregate(
            polygons,
            attrs=attrs,
            sq_attrs=sq_attrs,
            part_ids=part_ids,
            backend=backend,
            covering_mode=covering_mode,
            fixed_depth=fixed_depth,
            max_cells=max_cells,
            use_shared_csr=use_shared_csr,
            use_parity=use_parity,
        )
    runs = []
    for _ in range(max(1, reps)):
        r = eng.aggregate(
            polygons,
            attrs=attrs,
            sq_attrs=sq_attrs,
            part_ids=part_ids,
            backend=backend,
            covering_mode=covering_mode,
            fixed_depth=fixed_depth,
            max_cells=max_cells,
            use_shared_csr=use_shared_csr,
            use_parity=use_parity,
        )
        runs.append(r)
    tot = summarize_timings([r.timings_ms["total_ms"] for r in runs])
    brk = {
        "cover_ms": round(float(np.median([r.timings_ms["cover_ms"] for r in runs])), 4),
        "interior_ms": round(float(np.median([r.timings_ms["interior_ms"] for r in runs])), 4),
        "boundary_ms": round(float(np.median([r.timings_ms["boundary_ms"] for r in runs])), 4),
    }
    return runs[-1], tot, brk


def run_suite_covering(args, cp_params: CostParams, hw: dict) -> None:
    suite = "covering"
    out_path = Path(args.out_dir) / f"ablation_{suite}.jsonl"
    done = _load_done_keys(out_path)
    counties_cases = [
        ("dp", "dp", 12, 64),
        ("fixed_d8", "fixed", 8, 64),
        ("fixed_d10", "fixed", 10, 64),
        ("fixed_d12", "fixed", 12, 64),
        ("fixed_d14", "fixed", 14, 64),
        ("max_cells_16", "max_cells", 12, 16),
        ("max_cells_64", "max_cells", 12, 64),
        ("max_cells_256", "max_cells", 12, 256),
    ]
    rail_pq = Path(args.data_dir) / "polygons" / "cn_rail_buffers_500m.parquet"
    rail_cases = [
        ("rail_dp", "dp", 12, 64),
        ("rail_fixed_d8", "fixed", 8, 64),
        ("rail_fixed_d10", "fixed", 10, 64),
        ("rail_fixed_d12", "fixed", 12, 64),
        ("rail_fixed_d14", "fixed", 14, 64),
        ("rail_max_cells_16", "max_cells", 12, 16),
        ("rail_max_cells_64", "max_cells", 12, 64),
        ("rail_max_cells_256", "max_cells", 12, 256),
    ]
    expected_ids = [cid for cid, *_ in counties_cases]
    if rail_pq.exists():
        expected_ids.extend(cid for cid, *_ in rail_cases)
    if all((suite, cid) in done for cid in expected_ids):
        print(f"[{suite}] all cases already done, skipping.", flush=True)
        return

    idx = ExaCoverIndex(Path(args.index_dir) / "cn_poi")
    attrs = ["text_len", "pub_days"]
    gpu_budget = int(args.gpu_budget_gb * (1024 ** 3))
    eng = ExaCoverEngine(idx, cost_params=cp_params, gpu_budget_bytes=gpu_budget, enable_gpu=True)

    poly_groups = [("cn_counties", Path(args.data_dir) / "polygons" / "cn_counties.parquet", counties_cases)]
    if rail_pq.exists():
        poly_groups.append(("cn_rail_500m", rail_pq, rail_cases))

    for pset_name, pset_path, group_cases in poly_groups:
        if all((suite, cid) in done for cid, *_ in group_cases):
            continue
        polygons, _ = load_polygons(pset_path)
        polyset = prepare_polygons(polygons)
        ref_cid, ref_mode, ref_fd, ref_mc = group_cases[0]
        # Always obtain exact DP reference counts in memory for verification
        ref_res, ref_tot, ref_brk = _run_exacover_timed(
            eng, polyset, attrs, [], "gpu", args.warmup, args.reps,
            covering_mode=ref_mode, fixed_depth=ref_fd, max_cells=ref_mc,
        )
        gt_counts, gt_sums = ref_res.counts, ref_res.sums
        if (suite, ref_cid) not in done:
            _emit(out_path, done, hw, {
                "suite": suite,
                "case_id": ref_cid,
                "polygon_set": pset_name,
                "covering_mode": ref_mode,
                "timing": ref_tot,
                "breakdown_median_ms": ref_brk,
                "stats": ref_res.stats,
                "exactness": check_exactness(ref_res.counts, ref_res.sums, gt_counts, gt_sums, idx.scales),
            }, args.gpu_budget_gb)

        for cid, mode, fd, mc in group_cases[1:]:
            if (suite, cid) in done:
                continue
            print(f"[{suite}] running {cid} ({pset_name})...", flush=True)
            res, tot, brk = _run_exacover_timed(
                eng, polyset, attrs, [], "gpu", args.warmup, args.reps,
                covering_mode=mode, fixed_depth=fd, max_cells=mc,
            )
            ex = check_exactness(res.counts, res.sums, gt_counts, gt_sums, idx.scales)
            assert ex["max_abs_count_diff"] == 0, f"{suite}:{cid} exactness mismatch: {ex}"
            _emit(out_path, done, hw, {
                "suite": suite,
                "case_id": cid,
                "polygon_set": pset_name,
                "covering_mode": mode,
                "fixed_depth": fd if mode == "fixed" else None,
                "max_cells": mc if mode == "max_cells" else None,
                "timing": tot,
                "breakdown_median_ms": brk,
                "stats": res.stats,
                "exactness": ex,
            }, args.gpu_budget_gb)
    eng.clear_gpu_cache()
    del eng, idx
    _free_cupy()


def run_suite_components(args, cp_params: CostParams, hw: dict) -> None:
    suite = "components"
    out_path = Path(args.out_dir) / f"ablation_{suite}.jsonl"
    done = _load_done_keys(out_path)
    poly_sets = [
        (pname, pfile, plim)
        for pname, pfile, plim in (
            ("cn_counties", "cn_counties.parquet", None),
            ("cn_rail_500m", "cn_rail_buffers_500m.parquet", None),
            ("cn_voronoi_40k", "cn_voronoi_40k.parquet", None),
            ("cn_bus_40k", "cn_bus_buffers_500m.parquet", 40_000),
        )
        if (Path(args.data_dir) / "polygons" / pfile).exists()
    ]
    configs = [(True, True), (False, True), (True, False), (False, False)]
    expected_keys = [
        (suite, f"{pname}_csr{int(c)}_par{int(p)}")
        for pname, _, _ in poly_sets
        for c, p in configs
    ] + [
        (suite, "cn_counties_ooc512_csr1_par1"),
        (suite, "cn_counties_ooc512_csr0_par1"),
    ]
    if all(k in done for k in expected_keys):
        print(f"[{suite}] all cases already done, skipping.", flush=True)
        return

    idx = ExaCoverIndex(Path(args.index_dir) / "cn_poi")
    attrs = ["text_len", "pub_days"]
    gpu_budget = int(args.gpu_budget_gb * (1024 ** 3))
    eng = ExaCoverEngine(idx, cost_params=cp_params, gpu_budget_bytes=gpu_budget, enable_gpu=True)

    counties_gt = None
    for pname, pfile, plim in poly_sets:
        if all((suite, f"{pname}_csr{int(c)}_par{int(p)}") in done for c, p in configs) and pname != "cn_counties":
            continue
        polygons, _ = load_polygons(Path(args.data_dir) / "polygons" / pfile, limit=plim)
        polyset = prepare_polygons(polygons)
        ref_res, ref_tot, ref_brk = _run_exacover_timed(
            eng, polyset, attrs, [], "gpu", args.warmup, args.reps,
            use_shared_csr=True, use_parity=True,
        )
        gt_counts, gt_sums = ref_res.counts, ref_res.sums
        if pname == "cn_counties":
            counties_gt = (polyset, gt_counts, gt_sums)
        cid_ref = f"{pname}_csr1_par1"
        if (suite, cid_ref) not in done:
            _emit(out_path, done, hw, {
                "suite": suite,
                "case_id": cid_ref,
                "polygon_set": pname,
                "use_shared_csr": True,
                "use_parity": True,
                "timing": ref_tot,
                "breakdown_median_ms": ref_brk,
                "stats": ref_res.stats,
                "exactness": check_exactness(ref_res.counts, ref_res.sums, gt_counts, gt_sums, idx.scales),
            }, args.gpu_budget_gb)

        for use_csr, use_par in configs[1:]:
            cid = f"{pname}_csr{int(use_csr)}_par{int(use_par)}"
            if (suite, cid) in done:
                continue
            print(f"[{suite}] running {cid}...", flush=True)
            res, tot, brk = _run_exacover_timed(
                eng, polyset, attrs, [], "gpu", args.warmup, args.reps,
                use_shared_csr=use_csr, use_parity=use_par,
            )
            ex = check_exactness(res.counts, res.sums, gt_counts, gt_sums, idx.scales)
            assert ex["max_abs_count_diff"] == 0, f"{suite}:{cid} mismatch: {ex}"
            _emit(out_path, done, hw, {
                "suite": suite,
                "case_id": cid,
                "polygon_set": pname,
                "use_shared_csr": use_csr,
                "use_parity": use_par,
                "timing": tot,
                "breakdown_median_ms": brk,
                "stats": res.stats,
                "exactness": ex,
            }, args.gpu_budget_gb)
    eng.clear_gpu_cache()
    del eng
    _free_cupy()

    # Out-of-core (512 MiB) Shared-CSR ablation on cn_counties
    if counties_gt is not None and (
        (suite, "cn_counties_ooc512_csr1_par1") not in done
        or (suite, "cn_counties_ooc512_csr0_par1") not in done
    ):
        polyset_c, gt_c, gt_s = counties_gt
        eng_ooc = ExaCoverEngine(idx, cost_params=cp_params, gpu_budget_bytes=(512 << 20), enable_gpu=True)
        for use_csr in (True, False):
            cid = f"cn_counties_ooc512_csr{int(use_csr)}_par1"
            if (suite, cid) in done:
                continue
            print(f"[{suite}] running {cid}...", flush=True)
            res, tot, brk = _run_exacover_timed(
                eng_ooc, polyset_c, attrs, [], "gpu", args.warmup, args.reps,
                use_shared_csr=use_csr, use_parity=True,
            )
            ex = check_exactness(res.counts, res.sums, gt_c, gt_s, idx.scales)
            assert ex["max_abs_count_diff"] == 0, f"{suite}:{cid} mismatch: {ex}"
            _emit(out_path, done, hw, {
                "suite": suite,
                "case_id": cid,
                "polygon_set": "cn_counties",
                "ooc_budget_mb": 512,
                "use_shared_csr": use_csr,
                "use_parity": True,
                "timing": tot,
                "breakdown_median_ms": brk,
                "stats": res.stats,
                "exactness": ex,
            }, gpu_budget_gb=0.5)
        eng_ooc.clear_gpu_cache()
        del eng_ooc
        _free_cupy()

    del idx
    _free_cupy()


def run_suite_sfc(args, cp_params: CostParams, hw: dict) -> None:
    suite = "sfc"
    out_path = Path(args.out_dir) / f"ablation_{suite}.jsonl"
    done = _load_done_keys(out_path)
    poly_sets = [
        ("cn_counties", "cn_counties.parquet"),
        ("cn_rail_500m", "cn_rail_buffers_500m.parquet"),
        ("cn_voronoi_40k", "cn_voronoi_40k.parquet"),
    ]
    if all((suite, f"{pname}_{sfc}") in done for pname, _ in poly_sets for sfc in ("hilbert", "morton")):
        print(f"[{suite}] all cases already done, skipping.", flush=True)
        return

    morton_dir = Path(args.index_dir) / "cn_poi_morton"
    if not (morton_dir / "manifest.json").exists():
        print(f"[{suite}] building Morton index at {morton_dir}...", flush=True)
        build_index_from_parquet(
            Path(args.data_dir) / "cn_poi.parquet",
            morton_dir,
            attr_specs={"text_len": 1, "pub_days": 1},
            part_col="cat_id",
            mode=1,
        )

    idx_h = ExaCoverIndex(Path(args.index_dir) / "cn_poi")
    idx_m = ExaCoverIndex(morton_dir)
    attrs = ["text_len", "pub_days"]
    gpu_budget = int(args.gpu_budget_gb * (1024 ** 3))

    polys_loaded = {pname: prepare_polygons(load_polygons(Path(args.data_dir) / "polygons" / pfile)[0]) for pname, pfile in poly_sets}
    gt_by_poly: dict[str, tuple[np.ndarray, dict]] = {}

    # Run Hilbert first, then free GPU cache before Morton
    eng_h = ExaCoverEngine(idx_h, cost_params=cp_params, gpu_budget_bytes=gpu_budget, enable_gpu=True)
    for pname, _ in poly_sets:
        polyset = polys_loaded[pname]
        res, tot, brk = _run_exacover_timed(eng_h, polyset, attrs, [], "gpu", args.warmup, args.reps)
        gt_by_poly[pname] = (res.counts, res.sums)
        cid = f"{pname}_hilbert"
        if (suite, cid) not in done:
            raw_c = int(res.stats.get("n_raw_int_cells", 0))
            merged_c = max(int(res.stats.get("n_int_intervals", 0)), 1)
            _emit(out_path, done, hw, {
                "suite": suite,
                "case_id": cid,
                "polygon_set": pname,
                "sfc": "hilbert",
                "coalesce_ratio": round(raw_c / merged_c, 4),
                "timing": tot,
                "breakdown_median_ms": brk,
                "stats": res.stats,
                "exactness": check_exactness(res.counts, res.sums, res.counts, res.sums, idx_h.scales),
            }, args.gpu_budget_gb)
    eng_h.clear_gpu_cache()
    del eng_h
    _free_cupy()

    eng_m = ExaCoverEngine(idx_m, cost_params=cp_params, gpu_budget_bytes=gpu_budget, enable_gpu=True)
    for pname, _ in poly_sets:
        cid = f"{pname}_morton"
        if (suite, cid) in done:
            continue
        print(f"[{suite}] running {cid}...", flush=True)
        polyset = polys_loaded[pname]
        res, tot, brk = _run_exacover_timed(eng_m, polyset, attrs, [], "gpu", args.warmup, args.reps)
        gt_c, gt_s = gt_by_poly[pname]
        ex = check_exactness(res.counts, res.sums, gt_c, gt_s, idx_m.scales)
        assert ex["max_abs_count_diff"] == 0, f"{suite}:{cid} mismatch: {ex}"
        raw_c = int(res.stats.get("n_raw_int_cells", 0))
        merged_c = max(int(res.stats.get("n_int_intervals", 0)), 1)
        _emit(out_path, done, hw, {
            "suite": suite,
            "case_id": cid,
            "polygon_set": pname,
            "sfc": "morton",
            "coalesce_ratio": round(raw_c / merged_c, 4),
            "timing": tot,
            "breakdown_median_ms": brk,
            "stats": res.stats,
            "exactness": ex,
        }, args.gpu_budget_gb)
    eng_m.clear_gpu_cache()
    del eng_m, idx_h, idx_m
    _free_cupy()


def run_suite_predicate(args, cp_params: CostParams, hw: dict) -> None:
    suite = "predicate"
    out_path = Path(args.out_dir) / f"ablation_{suite}.jsonl"
    done = _load_done_keys(out_path)
    idx = ExaCoverIndex(Path(args.index_dir) / "cn_poi")
    sorted_pids = [p.part_id for p in sorted(idx.partitions.values(), key=lambda p: p.n_rows, reverse=True) if p.n_rows > 0]
    ks = sorted({min(k, len(sorted_pids)) for k in (1, 2, 4, 8, 12, 16, 24) if len(sorted_pids) > 0})
    if all((suite, f"top_{k}_{b}") in done for k in ks for b in ("gpu", "cpu")):
        print(f"[{suite}] all cases already done, skipping.", flush=True)
        return

    polygons, _ = load_polygons(Path(args.data_dir) / "polygons" / "cn_counties.parquet")
    polyset = prepare_polygons(polygons)
    attrs = ["text_len", "pub_days"]
    gpu_budget = int(args.gpu_budget_gb * (1024 ** 3))
    eng_gpu = ExaCoverEngine(idx, cost_params=cp_params, gpu_budget_bytes=gpu_budget, enable_gpu=True)
    eng_cpu = ExaCoverEngine(idx, cost_params=cp_params, gpu_budget_bytes=gpu_budget, enable_gpu=False)

    for k in ks:
        pids = sorted_pids[:k]
        active_rows = sum(idx.partitions[pid].n_rows for pid in pids)
        sel = active_rows / max(idx.n_total, 1)
        need_g = (suite, f"top_{k}_gpu") not in done
        need_c = (suite, f"top_{k}_cpu") not in done
        if not (need_g or need_c):
            continue
        print(f"[{suite}] running top_k={k} (active_rows={active_rows:,}, sel={sel:.3f})...", flush=True)
        res_g, tot_g, brk_g = _run_exacover_timed(eng_gpu, polyset, attrs, [], "gpu", args.warmup, args.reps, part_ids=pids)
        res_c, tot_c, brk_c = _run_exacover_timed(eng_cpu, polyset, attrs, [], "cpu", args.warmup, args.reps, part_ids=pids)
        ex = check_exactness(res_g.counts, res_g.sums, res_c.counts, res_c.sums, idx.scales)
        assert ex["max_abs_count_diff"] == 0, f"{suite}:top_{k} mismatch: {ex}"
        if need_g:
            _emit(out_path, done, hw, {
                "suite": suite,
                "case_id": f"top_{k}_gpu",
                "k_parts": k,
                "part_ids": pids,
                "active_rows": active_rows,
                "selectivity": round(sel, 6),
                "backend": "gpu",
                "timing": tot_g,
                "breakdown_median_ms": brk_g,
                "stats": res_g.stats,
                "exactness": ex,
            }, args.gpu_budget_gb)
        if need_c:
            _emit(out_path, done, hw, {
                "suite": suite,
                "case_id": f"top_{k}_cpu",
                "k_parts": k,
                "part_ids": pids,
                "active_rows": active_rows,
                "selectivity": round(sel, 6),
                "backend": "cpu",
                "timing": tot_c,
                "breakdown_median_ms": brk_c,
                "stats": res_c.stats,
                "exactness": check_exactness(res_c.counts, res_c.sums, res_c.counts, res_c.sums, idx.scales),
            }, args.gpu_budget_gb)

    eng_gpu.clear_gpu_cache()
    del eng_gpu, eng_cpu, idx
    _free_cupy()


def run_suite_geometry(args, cp_params: CostParams, hw: dict) -> None:
    suite = "geometry"
    out_path = Path(args.out_dir) / f"ablation_{suite}.jsonl"
    done = _load_done_keys(out_path)
    cases = (
        [("area", a, f"synth_area_{a}km2_v64.parquet") for a in (1, 10, 100, 1000, 10000, 100000)]
        + [("verts", v, f"synth_verts_{v}_a100.parquet") for v in (8, 32, 128, 512, 2048, 4096)]
    )
    methods = ("naive_gpu", "gpu_quadtree_pip", "rasterjoin_R2048", "exacover_gpu", "exacover_cpu")
    if all((suite, f"{stype}_{sparam}_{m}") in done for stype, sparam, _ in cases for m in methods):
        print(f"[{suite}] all cases already done, skipping.", flush=True)
        return

    idx = ExaCoverIndex(Path(args.index_dir) / "cn_poi")
    attrs = ["text_len", "pub_days"]
    gpu_budget = int(args.gpu_budget_gb * (1024 ** 3))

    tbl = pq.read_table(Path(args.data_dir) / "cn_poi.parquet", columns=["x", "y"] + attrs)
    xs = np.ascontiguousarray(tbl["x"].to_numpy(zero_copy_only=False), dtype=np.float64)
    ys = np.ascontiguousarray(tbl["y"].to_numpy(zero_copy_only=False), dtype=np.float64)
    attr_arrays = {a: tbl[a].to_numpy(zero_copy_only=False).copy() for a in attrs}
    del tbl
    gc.collect()

    ng = NaiveGPUBaseline(grid_res=512, gpu_budget_bytes=gpu_budget)
    ng_build_ms = ng.build(xs, ys, attr_arrays, bbox=idx.bbox)
    qt = GPUQuadtreePIPBaseline(leaf_capacity=2048, max_depth=15, gpu_budget_bytes=gpu_budget)
    qt_build_ms = qt.build(xs, ys, attr_arrays, bbox=idx.bbox)
    rj = RasterJoinBaseline(resolution=2048)
    rj_build_ms = rj.build(xs, ys, attr_arrays, bbox=idx.bbox)
    del xs, ys, attr_arrays
    gc.collect()

    eng_gpu = ExaCoverEngine(idx, cost_params=cp_params, gpu_budget_bytes=gpu_budget, enable_gpu=True)
    eng_cpu = ExaCoverEngine(idx, cost_params=cp_params, gpu_budget_bytes=gpu_budget, enable_gpu=False)

    for stype, sparam, pfile in cases:
        if all((suite, f"{stype}_{sparam}_{m}") in done for m in methods):
            continue
        print(f"[{suite}] running {stype}={sparam} ({pfile})...", flush=True)
        polygons, _ = load_polygons(Path(args.data_dir) / "polygons" / pfile)
        polyset = prepare_polygons(polygons)

        # Always run naive_gpu as exact GT for this polygon set
        for _ in range(max(0, args.warmup)):
            _ = ng.query(polyset)
        ng_ms, ng_last = [], None
        for _ in range(max(1, args.reps)):
            ng_last = ng.query(polyset)
            ng_ms.append(ng_last["query_ms"])
        gt_counts, gt_sums = ng_last["counts"], ng_last["sums"]
        if (suite, f"{stype}_{sparam}_naive_gpu") not in done:
            _emit(out_path, done, hw, {
                "suite": suite,
                "case_id": f"{stype}_{sparam}_naive_gpu",
                "sweep_type": stype,
                "sweep_param": sparam,
                "poly_file": pfile,
                "method": "naive_gpu",
                "build_ms": round(ng_build_ms, 2),
                "timing": summarize_timings(ng_ms),
                "stats": ng_last["stats"],
                "exactness": check_exactness(gt_counts, gt_sums, gt_counts, gt_sums, idx.scales),
            }, args.gpu_budget_gb)

        if (suite, f"{stype}_{sparam}_gpu_quadtree_pip") not in done:
            for _ in range(max(0, args.warmup)):
                _ = qt.query(polyset)
            qt_ms, qt_last = [], None
            for _ in range(max(1, args.reps)):
                qt_last = qt.query(polyset)
                qt_ms.append(qt_last["query_ms"])
            ex_qt = check_exactness(qt_last["counts"], qt_last["sums"], gt_counts, gt_sums, idx.scales)
            assert ex_qt["max_abs_count_diff"] == 0, f"{suite}:{pfile} qt mismatch: {ex_qt}"
            _emit(out_path, done, hw, {
                "suite": suite,
                "case_id": f"{stype}_{sparam}_gpu_quadtree_pip",
                "sweep_type": stype,
                "sweep_param": sparam,
                "poly_file": pfile,
                "method": "gpu_quadtree_pip",
                "build_ms": round(qt_build_ms, 2),
                "timing": summarize_timings(qt_ms),
                "stats": qt_last["stats"],
                "exactness": ex_qt,
            }, args.gpu_budget_gb)

        if (suite, f"{stype}_{sparam}_rasterjoin_R2048") not in done:
            for _ in range(max(0, args.warmup)):
                _ = rj.query(polyset)
            rj_ms, rj_last = [], None
            for _ in range(max(1, args.reps)):
                rj_last = rj.query(polyset)
                rj_ms.append(rj_last["query_ms"])
            _emit(out_path, done, hw, {
                "suite": suite,
                "case_id": f"{stype}_{sparam}_rasterjoin_R2048",
                "sweep_type": stype,
                "sweep_param": sparam,
                "poly_file": pfile,
                "method": "rasterjoin_R2048",
                "build_ms": round(rj_build_ms, 2),
                "timing": summarize_timings(rj_ms),
                "stats": rj_last["stats"],
                "exactness": check_exactness(rj_last["counts"], rj_last["sums"], gt_counts, gt_sums, idx.scales, is_approximate=True),
            }, args.gpu_budget_gb)

        if (suite, f"{stype}_{sparam}_exacover_gpu") not in done:
            res_g, tot_g, brk_g = _run_exacover_timed(eng_gpu, polyset, attrs, [], "gpu", args.warmup, args.reps)
            ex_g = check_exactness(res_g.counts, res_g.sums, gt_counts, gt_sums, idx.scales)
            assert ex_g["max_abs_count_diff"] == 0, f"{suite}:{pfile} gpu mismatch: {ex_g}"
            _emit(out_path, done, hw, {
                "suite": suite,
                "case_id": f"{stype}_{sparam}_exacover_gpu",
                "sweep_type": stype,
                "sweep_param": sparam,
                "poly_file": pfile,
                "method": "exacover_gpu",
                "timing": tot_g,
                "breakdown_median_ms": brk_g,
                "stats": res_g.stats,
                "exactness": ex_g,
            }, args.gpu_budget_gb)

        if (suite, f"{stype}_{sparam}_exacover_cpu") not in done:
            res_c, tot_c, brk_c = _run_exacover_timed(eng_cpu, polyset, attrs, [], "cpu", args.warmup, args.reps)
            ex_c = check_exactness(res_c.counts, res_c.sums, gt_counts, gt_sums, idx.scales)
            assert ex_c["max_abs_count_diff"] == 0, f"{suite}:{pfile} cpu mismatch: {ex_c}"
            _emit(out_path, done, hw, {
                "suite": suite,
                "case_id": f"{stype}_{sparam}_exacover_cpu",
                "sweep_type": stype,
                "sweep_param": sparam,
                "poly_file": pfile,
                "method": "exacover_cpu",
                "timing": tot_c,
                "breakdown_median_ms": brk_c,
                "stats": res_c.stats,
                "exactness": ex_c,
            }, args.gpu_budget_gb)

    eng_gpu.clear_gpu_cache()
    del ng, qt, rj, eng_gpu, eng_cpu, idx
    _free_cupy()


def run_suite_vram_budget(args, cp_params: CostParams, hw: dict) -> None:
    suite = "vram_budget"
    out_path = Path(args.out_dir) / f"ablation_{suite}.jsonl"
    done = _load_done_keys(out_path)

    cap_mb = int(args.gpu_budget_gb * 1024)
    budgets_mb = [mb for mb in (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768) if mb <= cap_mb]
    if not budgets_mb:
        budgets_mb = [cap_mb]
    elif cap_mb > budgets_mb[-1] and cap_mb not in budgets_mb:
        budgets_mb.append(cap_mb)

    targets = [
        ("cn_buildings", Path(args.index_dir) / "cn_buildings", Path(args.data_dir) / "polygons" / "cn_counties.parquet", ["height_m", "area_m2", "volume_m3"], ["height_m"]),
    ]
    nyc_idx = Path(args.index_dir) / "nyc_taxi"
    if (nyc_idx / "manifest.json").exists():
        targets.append(
            ("nyc_taxi", nyc_idx, Path(args.data_dir) / "polygons" / "nyc_tracts.parquet", ["fare_amount", "trip_distance", "total_amount"], ["fare_amount"])
        )

    for dname, idir, ppath, attrs, sq_attrs in targets:
        if all((suite, f"{dname}_mb{mb}_{bk}") in done for mb in budgets_mb for bk in ("gpu", "hybrid")):
            continue
        idx = ExaCoverIndex(idir)
        polygons, _ = load_polygons(ppath)
        polyset = prepare_polygons(polygons)
        gt_counts = None
        gt_sums = None

        # Evaluate largest budget first so exact reference counts are established
        for mb in sorted(budgets_mb, reverse=True):
            for bk in ("gpu", "hybrid"):
                cid = f"{dname}_mb{mb}_{bk}"
                need_run = (suite, cid) not in done
                if not need_run and gt_counts is not None:
                    continue
                print(f"[{suite}] running {cid}...", flush=True)
                eng = ExaCoverEngine(idx, cost_params=cp_params, gpu_budget_bytes=int(mb) * (1024 ** 2), enable_gpu=True)
                res, tot, brk = _run_exacover_timed(eng, polyset, attrs, sq_attrs, bk, args.warmup, args.reps)
                if gt_counts is None:
                    gt_counts, gt_sums = res.counts, res.sums
                ex = check_exactness(res.counts, res.sums, gt_counts, gt_sums, idx.scales)
                assert ex["max_abs_count_diff"] == 0, f"{suite}:{cid} mismatch: {ex}"
                if need_run:
                    _emit(out_path, done, hw, {
                        "suite": suite,
                        "case_id": cid,
                        "dataset": dname,
                        "gpu_budget_mb": mb,
                        "backend": bk,
                        "timing": tot,
                        "breakdown_median_ms": brk,
                        "stats": res.stats,
                        "exactness": ex,
                    }, float(mb) / 1024.0)
                eng.clear_gpu_cache()
                del eng
                _free_cupy()
        del idx
        gc.collect()


def run_suite_scale_1b(args, cp_params: CostParams, hw: dict) -> None:
    suite = "scale_1b"
    out_path = Path(args.out_dir) / f"ablation_{suite}.jsonl"
    done = _load_done_keys(out_path)
    sizes = [10_000_000, 50_000_000, 100_000_000, 250_000_000, 500_000_000, 1_000_000_000]
    if all((suite, f"n_{n}_{bk}") in done for n in sizes for bk in ("gpu", "hybrid")):
        print(f"[{suite}] all cases already done, skipping.", flush=True)
        return

    rng = np.random.default_rng(2027)
    cx = rng.uniform(104.5, 120.5, 1000)
    cy = rng.uniform(23.5, 40.0, 1000)
    polygons = list(generate_polygons(cx, cy, area_km2=100.0, n_vertices=64, seed=2027))
    polyset = prepare_polygons(polygons)
    hot_x = np.array([106.5, 108.9, 112.9, 113.2, 114.1, 114.3, 116.4, 117.2, 118.8, 119.3, 120.2, 121.5], dtype=np.float64)
    hot_y = np.array([29.5, 34.3, 28.2, 23.1, 22.5, 30.6, 39.9, 39.1, 32.0, 26.1, 30.3, 31.2], dtype=np.float64)
    hot_sig = np.array([0.4, 0.5, 0.35, 0.3, 0.25, 0.4, 0.45, 0.35, 0.35, 0.4, 0.35, 0.3], dtype=np.float64)

    schema = pa.schema([
        ("x", pa.float64()),
        ("y", pa.float64()),
        ("val", pa.int32()),
        ("part_id", pa.int8()),
    ])
    gpu_budget = int(args.gpu_budget_gb * (1024 ** 3))
    hybrid_budget = 256 * (1024 ** 2)
    idx_root = Path(args.index_dir)

    for n_pts in sizes:
        need_g = (suite, f"n_{n_pts}_gpu") not in done
        need_h = (suite, f"n_{n_pts}_hybrid") not in done
        if not (need_g or need_h):
            continue

        idx_root.mkdir(parents=True, exist_ok=True)
        free_b = shutil.disk_usage(idx_root).free
        if free_b < n_pts * 55:
            print(
                f"[{suite}] SKIP n_pts={n_pts:,}: free disk {free_b / (1024**3):.2f} GiB < required {n_pts * 55 / (1024**3):.2f} GiB",
                flush=True,
            )
            continue

        tmp_dir = idx_root / f"_tmp_scale_{n_pts}"
        tmp_pq = tmp_dir / "pts.parquet"
        tmp_idx = tmp_dir / "idx"
        try:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            print(f"[{suite}] generating {n_pts:,} skewed clustered points -> {tmp_pq}...", flush=True)
            t_gen0 = time.perf_counter()
            chunk_sz = 10_000_000
            rng_p = np.random.default_rng(100 + n_pts % 1000003)
            with pq.ParquetWriter(tmp_pq, schema, compression="zstd") as writer:
                rem = n_pts
                while rem > 0:
                    m = min(chunk_sz, rem)
                    n_uni = m // 5
                    n_cl = m - n_uni
                    ux = rng_p.uniform(104.0, 121.0, n_uni)
                    uy = rng_p.uniform(23.0, 40.5, n_uni)
                    cid_c = rng_p.integers(0, len(hot_x), size=n_cl)
                    cx_c = np.clip(rng_p.normal(hot_x[cid_c], hot_sig[cid_c]), 104.0, 121.0)
                    cy_c = np.clip(rng_p.normal(hot_y[cid_c], hot_sig[cid_c]), 23.0, 40.5)
                    xs_c = np.concatenate([ux, cx_c])
                    ys_c = np.concatenate([uy, cy_c])
                    vals_c = rng_p.integers(1, 1001, size=m, dtype=np.int32)
                    pids_c = rng_p.integers(0, 8, size=m, dtype=np.int8)
                    writer.write_table(pa.table({
                        "x": pa.array(xs_c, type=pa.float64()),
                        "y": pa.array(ys_c, type=pa.float64()),
                        "val": pa.array(vals_c, type=pa.int32()),
                        "part_id": pa.array(pids_c, type=pa.int8()),
                    }, schema=schema))
                    rem -= m
            gen_s = time.perf_counter() - t_gen0

            t_b0 = time.perf_counter()
            idx = build_index_from_parquet(tmp_pq, tmp_idx, attr_specs={"val": 1}, part_col="part_id", sq_attrs=())
            build_s = time.perf_counter() - t_b0
            idx_bytes = _dir_size_bytes(tmp_idx)
            # Remove Parquet before querying to minimize transient disk footprint
            tmp_pq.unlink(missing_ok=True)
            print(f"[{suite}] n_pts={n_pts:,}: gen={gen_s:.1f}s build={build_s:.1f}s idx={idx_bytes/(1024**3):.2f}GiB", flush=True)

            eng_g = ExaCoverEngine(idx, cost_params=cp_params, gpu_budget_bytes=gpu_budget, enable_gpu=True)
            res_g, tot_g, brk_g = _run_exacover_timed(eng_g, polyset, ["val"], [], "gpu", args.warmup, args.reps)
            eng_g.clear_gpu_cache()
            del eng_g
            _free_cupy()

            eng_h = ExaCoverEngine(idx, cost_params=cp_params, gpu_budget_bytes=hybrid_budget, enable_gpu=True)
            res_h, tot_h, brk_h = _run_exacover_timed(eng_h, polyset, ["val"], [], "hybrid", args.warmup, args.reps)
            eng_h.clear_gpu_cache()
            del eng_h
            _free_cupy()

            ex = check_exactness(res_h.counts, res_h.sums, res_g.counts, res_g.sums, idx.scales)
            assert ex["max_abs_count_diff"] == 0, f"{suite}:{n_pts} gpu vs hybrid mismatch: {ex}"

            if need_g:
                _emit(out_path, done, hw, {
                    "suite": suite,
                    "case_id": f"n_{n_pts}_gpu",
                    "n_pts": n_pts,
                    "backend": "gpu",
                    "gen_s": round(gen_s, 2),
                    "build_s": round(build_s, 2),
                    "index_bytes": idx_bytes,
                    "timing": tot_g,
                    "breakdown_median_ms": brk_g,
                    "stats": res_g.stats,
                    "exactness": ex,
                }, args.gpu_budget_gb)
            if need_h:
                _emit(out_path, done, hw, {
                    "suite": suite,
                    "case_id": f"n_{n_pts}_hybrid",
                    "n_pts": n_pts,
                    "backend": "hybrid",
                    "gen_s": round(gen_s, 2),
                    "build_s": round(build_s, 2),
                    "index_bytes": idx_bytes,
                    "timing": tot_h,
                    "breakdown_median_ms": brk_h,
                    "stats": res_h.stats,
                    "exactness": ex,
                }, float(hybrid_budget) / (1024 ** 3))
            del idx
            gc.collect()
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    def_data = "./data_out" if os.name == "nt" else "/content/data_out"
    def_idx = "./indexes" if os.name == "nt" else "/content/indexes"
    def_cp = "./results/local_5070ti/v6/cost_params.json" if os.name == "nt" else "/content/results/cost_params.json"
    def_out = "./results/local_5070ti" if os.name == "nt" else "/content/results"

    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", help="all or comma-separated subset of covering,components,sfc,predicate,geometry,vram_budget,scale_1b")
    ap.add_argument("--data-dir", default=def_data)
    ap.add_argument("--index-dir", default=def_idx)
    ap.add_argument("--cost-params", default=def_cp)
    ap.add_argument("--out-dir", default=def_out)
    ap.add_argument("--gpu-budget-gb", type=float, default=32.0)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()

    runners = {
        "covering": run_suite_covering,
        "components": run_suite_components,
        "sfc": run_suite_sfc,
        "predicate": run_suite_predicate,
        "geometry": run_suite_geometry,
        "vram_budget": run_suite_vram_budget,
        "scale_1b": run_suite_scale_1b,
    }
    if args.suite == "all":
        selected = list(runners.keys())
    else:
        selected = [s.strip() for s in args.suite.split(",") if s.strip()]
        for s in selected:
            if s not in runners:
                raise ValueError(f"Unknown suite '{s}'; valid: {list(runners.keys())}")

    cp_path = Path(args.cost_params)
    cp_params = CostParams.load(cp_path) if cp_path.exists() else CostParams()
    hw = collect_hardware_metadata()
    for s in selected:
        print(f"=== Running ablation suite: {s} ===", flush=True)
        runners[s](args, cp_params, hw)


if __name__ == "__main__":
    main()
