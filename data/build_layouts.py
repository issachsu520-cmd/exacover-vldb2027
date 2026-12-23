"""Calibrate hardware cost model and build ExaCover layouts with strict Python-int int64 overflow verification."""

import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from exacover.costmodel import calibrate_cost_model
from exacover.layout import build_index_from_parquet

DATA_OUT = Path(os.environ.get("EXACOVER_DATA_DIR", "./data_out"))
RESULTS_DIR = Path(os.environ.get("EXACOVER_OUT_DIR", "./results/local_5070ti/v5"))
LIMIT_2_62 = 1 << 62


def dir_size_bytes(path: Path) -> int:
    tot = 0
    for root, _, files in os.walk(path):
        for fn in files:
            tot += os.path.getsize(os.path.join(root, fn))
    return tot


def verify_exact_int64_non_overflow(index_dir: Path, pq_path: Path, scales: dict[str, int], sq_attrs: list[str]) -> dict:
    """Compare last prefix entries against exact Python-int totals streaming Parquet row groups and check < 2^62."""
    import gc
    from exacover.layout import ExaCoverIndex

    idx = ExaCoverIndex(index_dir)
    pf = pq.ParquetFile(pq_path)
    report = {}
    for a, scale in scales.items():
        py_sum = 0
        py_abs_sum = 0
        py_sq_sum = 0 if a in sq_attrs else None
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=[a])
            arr = tbl[a].to_numpy(zero_copy_only=False)
            if np.issubdtype(arr.dtype, np.integer) and scale == 1:
                qc = np.asarray(arr, dtype=np.int64)
            else:
                qc = np.rint(np.asarray(arr, dtype=np.float64) * scale).astype(np.int64)
            c_list = qc.tolist()
            py_sum += sum(c_list)
            py_abs_sum += sum(abs(v) for v in c_list)
            if py_sq_sum is not None:
                py_sq_sum += sum(v * v for v in c_list)
            del tbl, arr, qc, c_list
        gc.collect()

        pref_total = sum(int(p.prefix[a][-1]) for p in idx.partitions.values() if p.n_rows > 0)
        assert abs(py_abs_sum) < LIMIT_2_62, f"OVERFLOW risk on {a}: abs_sum={py_abs_sum} >= 2^62"
        assert py_sum == pref_total, f"Prefix total mismatch on {a}: py={py_sum} vs pref={pref_total}"

        if py_sq_sum is not None:
            pref_sq_total = sum(int(p.prefix[f"{a}_sq"][-1]) for p in idx.partitions.values() if p.n_rows > 0)
            assert py_sq_sum < LIMIT_2_62, f"OVERFLOW risk on {a}^2: sq_sum={py_sq_sum} >= 2^62"
            assert py_sq_sum == pref_sq_total, f"Prefix sq mismatch on {a}: py={py_sq_sum} vs pref={pref_sq_total}"

        report[a] = {
            "scale": scale,
            "py_sum": py_sum,
            "py_abs_sum": py_abs_sum,
            "pref_total": pref_total,
            "under_2_62": abs(py_abs_sum) < LIMIT_2_62,
            "py_sq_sum": py_sq_sum,
            "sq_under_2_62": (py_sq_sum < LIMIT_2_62) if py_sq_sum is not None else None,
        }
    return report


def main():
    import gc
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cp_params = calibrate_cost_model(use_gpu=True)
    cp_path = RESULTS_DIR / "cost_params.json"
    cp_params.save(cp_path)
    print("Calibrated CostParams:", cp_params.to_dict(), flush=True)

    layouts_meta = {"cost_params": cp_params.to_dict(), "layouts": {}}

    # 1. D1 CN-POI layout
    poi_pq = DATA_OUT / "cn_poi.parquet"
    poi_idx_dir = Path(os.environ.get("EXACOVER_INDEX_DIR", "./indexes")) / "cn_poi"
    poi_scales = {"text_len": 1, "pub_days": 1}
    print("Building ExaCover index for CN-POI...", flush=True)
    t0 = time.perf_counter()
    poi_idx = build_index_from_parquet(
        poi_pq,
        poi_idx_dir,
        attr_specs=poi_scales,
        part_col="cat_id",
        sq_attrs=(),
    )
    poi_build_s = round(time.perf_counter() - t0, 2)
    del poi_idx
    gc.collect()
    poi_bytes = dir_size_bytes(poi_idx_dir)
    poi_ovf = verify_exact_int64_non_overflow(poi_idx_dir, poi_pq, poi_scales, [])
    with pq.ParquetFile(poi_pq) as pf:
        poi_nrows = pf.metadata.num_rows
    from exacover.layout import ExaCoverIndex
    pi_meta = ExaCoverIndex(poi_idx_dir)
    layouts_meta["layouts"]["cn_poi"] = {
        "n_total": pi_meta.n_total,
        "n_partitions": len(pi_meta.partitions),
        "build_s": poi_build_s,
        "bytes": poi_bytes,
        "bbox": list(pi_meta.bbox),
        "overflow_check": poi_ovf,
    }
    del pi_meta
    gc.collect()
    print(f"CN-POI layout built in {poi_build_s}s, {poi_bytes / (1024**3):.2f} GiB, overflow OK", flush=True)

    # 2. D2 CN-Bldg layout
    bldg_pq = DATA_OUT / "cn_buildings.parquet"
    bldg_idx_dir = Path(os.environ.get("EXACOVER_INDEX_DIR", "./indexes")) / "cn_buildings"
    bldg_scales = {"height_m": 100, "area_m2": 100, "volume_m3": 10}
    print("Building ExaCover index for CN-Bldg...", flush=True)
    t0 = time.perf_counter()
    bldg_idx = build_index_from_parquet(
        bldg_pq,
        bldg_idx_dir,
        attr_specs=bldg_scales,
        part_col="height_bucket",
        sq_attrs=("height_m",),
    )
    bldg_build_s = round(time.perf_counter() - t0, 2)
    del bldg_idx
    gc.collect()
    bldg_bytes = dir_size_bytes(bldg_idx_dir)
    bldg_ovf = verify_exact_int64_non_overflow(bldg_idx_dir, bldg_pq, bldg_scales, ["height_m"])
    bi_meta = ExaCoverIndex(bldg_idx_dir)
    layouts_meta["layouts"]["cn_buildings"] = {
        "n_total": bi_meta.n_total,
        "n_partitions": len(bi_meta.partitions),
        "build_s": bldg_build_s,
        "bytes": bldg_bytes,
        "bbox": list(bi_meta.bbox),
        "overflow_check": bldg_ovf,
    }
    print(f"CN-Bldg layout built in {bldg_build_s}s, {bldg_bytes / (1024**3):.2f} GiB, overflow OK", flush=True)

    with open(RESULTS_DIR / "layout_report.json", "w", encoding="utf-8") as f:
        json.dump(layouts_meta, f, indent=2)


if __name__ == "__main__":
    main()
