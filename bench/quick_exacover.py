"""Quick verification gate comparing ExaCover (GPU/CPU/Hybrid) against NaiveGPUBaseline on exactness and breakdown."""

import argparse
import gc
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from baselines.naive_gpu import NaiveGPUBaseline
from bench.runner import check_exactness, load_polygons, summarize_timings
from exacover.costmodel import CostParams
from exacover.cover_batch import prepare_polygons
from exacover.engine import ExaCoverEngine
from exacover.layout import ExaCoverIndex


def _summarize_mode(name: str, runs: list, extra: str = "") -> dict:
    tot = summarize_timings([r.timings_ms["total_ms"] for r in runs])
    cov = float(np.median([r.timings_ms["cover_ms"] for r in runs]))
    it = float(np.median([r.timings_ms["interior_ms"] for r in runs]))
    bnd = float(np.median([r.timings_ms["boundary_ms"] for r in runs]))
    st = runs[-1].stats
    pred_ms = float(st.get("predicted_cost_us", 0.0)) / 1000.0
    ratio_p = (tot["median_ms"] / pred_ms) if pred_ms > 0.0 else 0.0
    print(
        f"[{name}] total_med={tot['median_ms']:.2f} ms (iqr={tot['iqr_ms']:.2f} ms) | "
        f"cover={cov:.2f} ms, interior={it:.2f} ms, boundary={bnd:.2f} ms | "
        f"pred={pred_ms:.2f} ms (act/pred={ratio_p:.2f}x){extra}",
        flush=True,
    )
    print(
        f"  stats: backend={st.get('backend_used')} n_int={st.get('n_int_intervals')} "
        f"(raw={st.get('n_raw_int_cells')}) n_bnd_cells={st.get('n_bnd_cells')} "
        f"(uniq={st.get('n_bnd_cells_unique')}) n_bnd_pts={st.get('n_bnd_points'):,} "
        f"(uniq={st.get('n_unique_bnd_points'):,}) batches={st.get('n_stream_batches')} "
        f"nodes={st.get('nodes_visited'):,} threads={st.get('cover_threads')} "
        f"evictions={st.get('n_gpu_evictions')} hyb_share={st.get('hybrid_gpu_share')}",
        flush=True,
    )
    return {"timing": tot, "cover_ms": cov, "interior_ms": it, "boundary_ms": bnd, "stats": st}


def main() -> None:
    def_idx = "./indexes/cn_poi" if os.name == "nt" else "/content/indexes/cn_poi"
    def_pq = "./data_out/cn_poi.parquet" if os.name == "nt" else "/content/data_out/cn_poi.parquet"
    def_poly = "./data_out/polygons/cn_counties.parquet" if os.name == "nt" else "/content/data_out/polygons/cn_counties.parquet"
    def_cp = "./results/local_5070ti/v6/cost_params.json" if os.name == "nt" else "/content/results/cost_params.json"

    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", default=def_idx)
    ap.add_argument("--parquet-path", default=def_pq)
    ap.add_argument("--poly-path", default=def_poly)
    ap.add_argument("--cost-params", default=def_cp)
    ap.add_argument("--attrs", default="text_len,pub_days")
    ap.add_argument("--sq-attrs", default="")
    ap.add_argument("--gpu-budget-gb", type=float, default=12.0)
    ap.add_argument("--hybrid-budget-mb", type=float, default=256.0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--no-naive-gpu", action="store_true")
    args = ap.parse_args()

    attrs = [a.strip() for a in args.attrs.split(",") if a.strip()]
    sq_attrs = [a.strip() for a in args.sq_attrs.split(",") if a.strip()]

    print(f"Loading index={args.index_dir}, polys={args.poly_path}", flush=True)
    idx = ExaCoverIndex(Path(args.index_dir))
    polygons, _ = load_polygons(args.poly_path)
    cp_path = Path(args.cost_params)
    cp_params = CostParams.load(cp_path) if cp_path.exists() else CostParams()
    print(f"CostParams: {cp_params.to_dict()}", flush=True)

    t0 = time.perf_counter()
    polyset = prepare_polygons(polygons)
    prep_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[prepare_polygons] cold_ms={prep_ms:.2f} ms (n_polys={len(polygons)})", flush=True)

    gpu_budget = int(args.gpu_budget_gb * (1024 ** 3))
    hybrid_budget = int(args.hybrid_budget_mb * (1024 ** 2))
    results_by_mode = {}

    # 1. ExaCover GPU
    eng_gpu = ExaCoverEngine(idx, cost_params=cp_params, gpu_budget_bytes=gpu_budget, enable_gpu=True)
    _ = eng_gpu.aggregate(polyset, attrs=attrs, sq_attrs=sq_attrs, backend="gpu")
    gpu_runs = [
        eng_gpu.aggregate(polyset, attrs=attrs, sq_attrs=sq_attrs, backend="gpu")
        for _ in range(max(1, args.reps))
    ]
    uncached_gpu = eng_gpu.aggregate(polygons, attrs=attrs, sq_attrs=sq_attrs, backend="gpu")
    _summarize_mode(
        "exacover_gpu",
        gpu_runs,
        extra=f" | cold_list_cover={uncached_gpu.timings_ms['cover_ms']:.2f} ms (total={uncached_gpu.timings_ms['total_ms']:.2f} ms)",
    )
    results_by_mode["exacover_gpu"] = gpu_runs[-1]
    eng_gpu.clear_gpu_cache()
    del eng_gpu

    # 2. ExaCover CPU
    eng_cpu = ExaCoverEngine(idx, cost_params=cp_params, gpu_budget_bytes=gpu_budget, enable_gpu=False)
    _ = eng_cpu.aggregate(polyset, attrs=attrs, sq_attrs=sq_attrs, backend="cpu")
    cpu_runs = [
        eng_cpu.aggregate(polyset, attrs=attrs, sq_attrs=sq_attrs, backend="cpu")
        for _ in range(max(1, args.reps))
    ]
    _summarize_mode("exacover_cpu", cpu_runs)
    results_by_mode["exacover_cpu"] = cpu_runs[-1]
    del eng_cpu

    # 3. ExaCover Hybrid
    eng_hyb = ExaCoverEngine(idx, cost_params=cp_params, gpu_budget_bytes=hybrid_budget, enable_gpu=True)
    _ = eng_hyb.aggregate(polyset, attrs=attrs, sq_attrs=sq_attrs, backend="hybrid")
    hyb_reps = max(1, min(2, args.reps))
    hyb_runs = [
        eng_hyb.aggregate(polyset, attrs=attrs, sq_attrs=sq_attrs, backend="hybrid")
        for _ in range(hyb_reps)
    ]
    _summarize_mode("exacover_hybrid", hyb_runs)
    results_by_mode["exacover_hybrid"] = hyb_runs[-1]
    eng_hyb.clear_gpu_cache()
    del eng_hyb
    gc.collect()

    # Exactness verification
    gt_counts = results_by_mode["exacover_cpu"].counts
    gt_sums = results_by_mode["exacover_cpu"].sums
    gt_label = "exacover_cpu"

    if not args.no_naive_gpu:
        cols = ["x", "y"] + attrs
        tbl = pq.read_table(args.parquet_path, columns=cols)
        xs = np.ascontiguousarray(tbl["x"].to_numpy(zero_copy_only=False), dtype=np.float64)
        ys = np.ascontiguousarray(tbl["y"].to_numpy(zero_copy_only=False), dtype=np.float64)
        attr_arrays = {a: tbl[a].to_numpy(zero_copy_only=False).copy() for a in attrs}
        del tbl
        gc.collect()

        ng = NaiveGPUBaseline(grid_res=512, gpu_budget_bytes=gpu_budget)
        build_ms = ng.build(xs, ys, attr_arrays, bbox=idx.bbox)
        _ = ng.query(polyset)
        ng_res = ng.query(polyset)
        print(
            f"[naive_gpu] build={build_ms:.2f} ms query={ng_res['query_ms']:.2f} ms | stats={ng_res['stats']}",
            flush=True,
        )
        gt_counts = ng_res["counts"]
        gt_sums = ng_res["sums"]
        gt_label = "naive_gpu"
        del ng, xs, ys, attr_arrays
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass
        gc.collect()

    all_ok = True
    for m_name, res in results_by_mode.items():
        chk = check_exactness(res.counts, res.sums, gt_counts, gt_sums, idx.scales)
        print(f"[exactness vs {gt_label}] {m_name}: {chk}", flush=True)
        if not (chk["exact_count_match"] and chk["exact_sum_match"] and chk["max_abs_count_diff"] == 0):
            all_ok = False
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
