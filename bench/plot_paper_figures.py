"""Publication-grade JSONL & layout_report parser generating LaTeX tables and multi-layer PDF figures."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

# Unified low-saturation academic editorial palette (matching plot_architecture.py)
PALETTE = {
    "exacover_gpu": ("#224B75", "ExaCover-GPU"),
    "exacover_hybrid": ("#3B7A71", "ExaCover-Hybrid (512M OOC)"),
    "exacover_cpu": ("#4F79A1", "ExaCover-CPU"),
    "gpu_quadtree_pip": ("#5A6E8C", "GPU-QT-PIP"),
    "naive_gpu": ("#B36449", "Naive-GPU"),
    "duckdb_spatial": ("#B89352", "DuckDB*"),
    "geopandas_strtree": ("#6A617D", "GeoPandas*"),
    "geoblocks_L12": ("#758392", "GeoBlocks (approx.)"),
    "rasterjoin_R2048": ("#826C5E", "RasterJoin (approx.)"),
}

PHASE_COLORS = {
    "cover": "#4F79A1",     # Muted steel blue (DP covering)
    "interior": "#3B7A71",  # Muted sage teal (O(1) prefix)
    "boundary": "#B36449",  # Muted terracotta (Shared-CSR PIP)
    "other": "#CBD5E1",     # Neutral slate gray (dispatch/pack overhead)
}

WORKLOAD_SHORT = {
    "d1_poi_x_cn_counties": "D1-Counties",
    "d1_poi_x_cn_rail_500m": "D1-Rail500m",
    "d1_poi_x_cn_voronoi_100k": "D1-Voronoi100k",
    "d1_poi_x_bus_buffers_100k": "D1-Bus100k",
    "d2_bldg_x_cn_counties": "D2-Counties",
    "d2_bldg_x_cn_rail_500m": "D2-Rail500m",
    "d2_bldg_x_bus_buffers_100k": "D2-Bus100k",
    "d3_nyc_x_taxi_zones": "D3-TaxiZones",
    "d3_nyc_x_tracts": "D3-Tracts",
    "d3_nyc_x_blocks": "D3-Blocks",
}

WORKLOAD_XTICK = {
    "d1_poi_x_cn_counties": "D1\nCounties",
    "d1_poi_x_cn_rail_500m": "D1\nRail500m",
    "d1_poi_x_cn_voronoi_100k": "D1\nVoronoi100k",
    "d1_poi_x_bus_buffers_100k": "D1\nBus100k",
    "d2_bldg_x_cn_counties": "D2\nCounties",
    "d2_bldg_x_cn_rail_500m": "D2\nRail500m",
    "d2_bldg_x_bus_buffers_100k": "D2\nBus100k",
    "d3_nyc_x_taxi_zones": "D3\nTaxiZones",
    "d3_nyc_x_tracts": "D3\nTracts",
    "d3_nyc_x_blocks": "D3\nBlocks",
}

CASE_SHORT = {
    "dp": "DP",
    "fixed_d8": "d8",
    "fixed_d10": "d10",
    "fixed_d12": "d12",
    "fixed_d14": "d14",
    "max_cells_16": "MC-16",
    "max_cells_64": "MC-64",
    "max_cells_256": "MC-256",
    "rail_dp": "DP",
    "rail_fixed_d8": "d8",
    "rail_fixed_d10": "d10",
    "rail_fixed_d12": "d12",
    "rail_fixed_d14": "d14",
    "rail_max_cells_16": "MC-16",
    "rail_max_cells_64": "MC-64",
    "rail_max_cells_256": "MC-256",
}

BAND_META = {
    "d1_": ("#F3F6FA", "#224B75", "D1: CN-POI (65.27M pts)"),
    "d2_": ("#F1F7F6", "#26544D", "D2: CN-Bldg (223.66M pts)"),
    "d3_": ("#FAF4F1", "#82422C", "D3: NYC-Taxi (336.88M pts)"),
}


def _setup_plt() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "mathtext.cal": "STIXGeneral:italic",
        "mathtext.fallback": "stix",
        "font.size": 9.8,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.labelcolor": "#1E293B",
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.85,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#CBD5E1",
        "grid.linestyle": ":",
        "grid.linewidth": 0.7,
    })


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            rec = json.loads(s)
            m = str(rec.get("method", rec.get("backend", "")))
            ex = rec.get("exactness")
            if ("exacover" in m or rec.get("suite") in ("covering", "components", "sfc", "predicate", "vram_budget", "scale_1b")) and ex is not None:
                if not ex.get("approximate", False):
                    assert ex.get("max_abs_count_diff", 0) == 0, f"Exactness assertion failed in {path}: {rec}"
            rows.append(rec)
    return rows


def _extract_phases(rec: dict) -> tuple[float, float, float, float]:
    """Return (cover_ms, interior_ms, boundary_ms, other_ms) summing monotonically to >= median_ms."""
    tot = float(rec["timing"]["median_ms"])
    brk = rec.get("breakdown_median_ms") or {}
    cov = float(brk.get("cover_ms", 0.0))
    inte = float(brk.get("interior_ms", 0.0))
    bnd = float(brk.get("boundary_ms", 0.0))
    sub_sum = cov + inte + bnd
    if sub_sum <= 0.0:
        return 0.0, 0.0, 0.0, tot
    if sub_sum > tot and tot > 0.0:
        scale = tot / sub_sum
        return cov * scale, inte * scale, bnd * scale, 0.0
    return cov, inte, bnd, max(tot - sub_sum, 0.0)


def _format_pts_short(n_pts: int) -> str:
    if n_pts >= 1_000_000_000:
        return f"{n_pts / 1e9:.2f}B"
    if n_pts >= 1_000_000:
        return f"{n_pts / 1e6:.0f}M" if n_pts >= 100_000_000 else f"{n_pts / 1e6:.1f}M"
    return f"{n_pts / 1e3:.0f}K"


def _load_merged_platform_rows(results_root: Path, plat_name: str) -> tuple[str, list[dict]]:
    p_v5 = results_root / plat_name / "v5" / "main_benchmarks.jsonl"
    p_v6 = results_root / plat_name / "v6" / "main_benchmarks.jsonl"
    if p_v5.exists() and p_v6.exists():
        rows_v5 = _load_jsonl(p_v5)
        rows_v6 = _load_jsonl(p_v6)
        v6_map = {(r["workload"], r["method"]): r for r in rows_v6}
        seen = set()
        merged = []
        for r in rows_v5:
            k = (r["workload"], r["method"])
            seen.add(k)
            merged.append(v6_map.get(k, r))
        for r in rows_v6:
            k = (r["workload"], r["method"])
            if k not in seen:
                seen.add(k)
                merged.append(r)
        return f"{plat_name}/v6", merged
    if p_v6.exists():
        return f"{plat_name}/v6", _load_jsonl(p_v6)
    if p_v5.exists():
        return f"{plat_name}/v5", _load_jsonl(p_v5)
    p_raw = results_root / plat_name / "main_benchmarks.jsonl"
    if p_raw.exists():
        return plat_name, _load_jsonl(p_raw)
    return plat_name, []


def _resolve_plat_dir(results_root: Path, primary_platform: str | None) -> tuple[str, Path] | None:
    if primary_platform and primary_platform != "auto":
        d = results_root / primary_platform
        for fname in ("main_benchmarks.jsonl", "phase2.jsonl"):
            p = d / fname
            if p.exists():
                return primary_platform, p
        return None
    for plat, fname in (
        ("colab_A100/v6", "main_benchmarks.jsonl"),
        ("colab_A100/v5", "main_benchmarks.jsonl"),
        ("colab_A100", "main_benchmarks.jsonl"),
        ("colab_L4", "main_benchmarks.jsonl"),
        ("colab_T4", "main_benchmarks.jsonl"),
        ("local_5070ti/v6", "main_benchmarks.jsonl"),
        ("local_5070ti/v5", "main_benchmarks.jsonl"),
        ("local_5070ti", "phase2.jsonl"),
    ):
        p = results_root / plat / fname
        if p.exists():
            return plat, p
    return None


def _resolve_ablation_dir(results_root: Path, primary_platform: str | None) -> Path | None:
    if primary_platform and primary_platform != "auto":
        d = results_root / primary_platform
        if any(d.glob("ablation_*.jsonl")):
            return d
    for plat in ("colab_A100/v5", "colab_A100", "colab_L4", "colab_T4", "local_5070ti/v5", "local_5070ti"):
        d = results_root / plat
        if any(d.glob("ablation_*.jsonl")):
            return d
    return None


def generate_layout_table(results_root: Path, tables_dir: Path) -> bool:
    merged_layouts: dict[str, tuple[str, dict]] = {}
    for plat in ("local_5070ti", "local_5070ti/v5", "colab_L4", "colab_T4", "colab_A100", "colab_A100/v5"):
        rp = results_root / plat / "layout_report.json"
        if not rp.exists():
            continue
        doc = json.loads(rp.read_text(encoding="utf-8"))
        for k, v in (doc.get("layouts") or {}).items():
            merged_layouts[k] = (plat, v)

    if not merged_layouts:
        return False

    label_map = {
        "cn_poi": ("\\textsc{D1: CN-POI}", "24 categories", "\\texttt{text\\_len}, \\texttt{pub\\_days}"),
        "cn_buildings": ("\\textsc{D2: CN-Bldg}", "6 height bins", "\\texttt{height\\_m}$^{\\dagger}$, \\texttt{area\\_m2}, \\texttt{volume\\_m3}"),
        "nyc_taxi": ("\\textsc{D3: NYC-Taxi}", "24 hour bins", "\\texttt{fare\\_amount}$^{\\dagger}$, \\texttt{trip\\_distance}, \\texttt{total\\_amount}"),
    }
    order = [k for k in ("cn_poi", "cn_buildings", "nyc_taxi") if k in merged_layouts]

    lines = [
        r"\begin{table}[t]",
        r"  \caption{ExaCover disk layout footprint, A100-host construction time, and exact Python-int prefix non-overflow verification ($|P| < 2^{62}$).}",
        r"  \label{tab:layout_stats}",
        r"  \centering",
        r"  \small",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \begin{tabular}{l r c r r c}",
        r"    \toprule",
        r"    Dataset & Rows $N$ & Parts & Build (s) & Size (GiB) & $< 2^{62}$ \\",
        r"    \midrule",
    ]
    for k in order:
        _, info = merged_layouts[k]
        dname, _, _ = label_map.get(k, (k.replace("_", "\\_"), "", ""))
        n_rows = f"{int(info['n_total']):,}"
        n_parts = int(info["n_partitions"])
        build_s = f"{float(info['build_s']):.1f}"
        gib = f"{float(info['bytes']) / (1024 ** 3):.2f}"
        ovf = info.get("overflow_check") or {}
        all_ok = bool(ovf) and all(
            bool(v.get("under_2_62")) and (v.get("sq_under_2_62") in (None, True))
            for v in ovf.values()
        )
        ok_sym = r"\ding{51}" if all_ok else r"\ding{55}"
        lines.append(f"    {dname} & {n_rows} & {n_parts} & {build_s} & {gib} & {ok_sym} \\\\")
    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ])
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "tab_layout_stats.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def _pick_local_cost_path(results_root: Path) -> Path | None:
    for rel in (
        "local_5070ti/v6/cost_params.json",
        "local_5070ti/v5/cost_params.json",
        "local_5070ti/cost_params_v5.json",
        "local_5070ti/cost_params_v4.json",
        "local_5070ti/cost_params.json",
    ):
        p = results_root / rel
        if p.exists():
            return p
    return None


def generate_cost_calib_table(results_root: Path, tables_dir: Path, primary_platform: str | None = None) -> bool:
    p_a100_v6 = results_root / "colab_A100" / "v6" / "cost_params.json"
    p_a100_v5 = results_root / "colab_A100" / "v5" / "cost_params.json"
    p_a100 = p_a100_v6 if p_a100_v6.exists() else (p_a100_v5 if p_a100_v5.exists() else (results_root / "colab_A100" / "cost_params.json"))
    p_5070 = _pick_local_cost_path(results_root)
    if not p_a100.exists() and p_5070 is None:
        return False

    a100 = json.loads(p_a100.read_text(encoding="utf-8")) if p_a100.exists() else None
    rtx = json.loads(p_5070.read_text(encoding="utf-8")) if p_5070 is not None else None

    # Consistent 2-decimal precision per numeric column using natural ns / ps / GiB/s / M pts/s units
    def _extract_row_val(doc: dict | None, key: str, scale: float) -> float | None:
        if doc is None:
            return None
        val = doc.get(key)
        if val is None:
            return None
        fval = float(val)
        if key in ("c_pt_gpu", "c_pt_cpu", "c_poly_base", "c_poly_part", "ooc_bytes_per_s") and fval <= 0.0:
            return None
        return fval * scale

    rows_spec = [
        (r"$c_{\text{int}}$ (ns/interval)", "c_int", 1e3),
        (r"$c_{\text{split,base}}$ (ns/node)", "c_split_base", 1e3),
        (r"$c_{\text{split,part}}$ (ns/shard)", "c_split_part", 1e3),
        (r"$c_{\text{poly,base}}$ (ns/poly)", "c_poly_base", 1e3),
        (r"$c_{\text{poly,part}}$ (ns/shard)", "c_poly_part", 1e3),
        (r"$c_{\text{cell}}$ (ns/cell)", "c_cell", 1e3),
        (r"$c_{\text{cell,part}}$ (ns/shard)", "c_cell_part", 1e3),
        (r"$c_{\text{pt,gpu}}$ (ns/pt)", "c_pt_gpu", 1e3),
        (r"$c_{\text{pt,cpu}}$ (ns/pt)", "c_pt_cpu", 1e3),
        (r"$c_{\text{pip,gpu}}$ (ps/pt-edge)", "c_pip", 1e6),
        (r"$c_{\text{pip,cpu}}$ (ns/pt-edge)", "c_pip_cpu", 1e3),
        (r"OOC DMA $B_{\text{ooc}}$ (GiB/s)", "ooc_bytes_per_s", 1.0 / (1024 ** 3)),
        (r"GPU PIP rate (M pts/s)", "gpu_pts_per_s", 1e-6),
    ]

    if a100 is not None and rtx is not None and primary_platform != "local_5070ti/v5_only":
        th_a = int(a100.get("cover_threads", 12))
        th_r = int(rtx.get("cover_threads", 16))
        a100_tag = "A100-40GB" if "40GB" in str(a100.get("device_name", "")) else "A100-80GB"
        lines = [
            r"\begin{table}[t]",
            r"  \caption{Hardware-calibrated cost parameters across NVIDIA A100 (1:2 FP64) and RTX 5070 Ti (1:64 FP64).}",
            r"  \label{tab:cost_calib}",
            r"  \centering",
            r"  \small",
            r"  \setlength{\tabcolsep}{3.5pt}",
            r"  \begin{tabular}{l r r r}",
            r"    \toprule",
            f"    Parameter (Unit) & {a100_tag} ({th_a}t) & RTX 5070 Ti ({th_r}t) & Ratio \\\\",
            r"    \midrule",
        ]
        for label, key, scale in rows_spec:
            v1 = _extract_row_val(a100, key, scale)
            v2 = _extract_row_val(rtx, key, scale)
            s1 = f"{v1:,.2f}" if v1 is not None else "--"
            s2 = f"{v2:,.2f}" if v2 is not None else "--"
            ratio_s = f"{(v2 / v1):.2f}$\\times$" if (v1 is not None and v2 is not None and v1 > 0.0) else "--"
            lines.append(f"    {label} & {s1} & {s2} & {ratio_s} \\\\")
    else:
        doc = rtx if (primary_platform == "local_5070ti/v5" or a100 is None) else a100
        dev_lbl = f"RTX 5070 Ti ({int(doc.get('cover_threads', 16))}t)" if doc is rtx else f"A100-80GB ({int(doc.get('cover_threads', 12))}t)"
        lines = [
            r"\begin{table}[t]",
            f"  \\caption{{Hardware-calibrated v5.1 cost parameters on NVIDIA {doc.get('device_name', dev_lbl)}.}}",
            r"  \label{tab:cost_calib}",
            r"  \centering",
            r"  \small",
            r"  \begin{tabular}{l r}",
            r"    \toprule",
            f"    Parameter (Unit) & {dev_lbl} \\\\",
            r"    \midrule",
        ]
        for label, key, scale in rows_spec:
            v1 = _extract_row_val(doc, key, scale)
            if v1 is None:
                continue
            lines.append(f"    {label} & {v1:,.2f} \\\\")

    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ])
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "tab_cost_calib.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def generate_main_outputs(
    results_root: Path,
    figs_dir: Path,
    tables_dir: Path,
    primary_platform: str | None = None,
) -> bool:
    picked = _resolve_plat_dir(results_root, primary_platform)
    if picked is None:
        return False
    plat, jsonl_path = picked
    plat_base = plat.split("/")[0]
    if plat.endswith("/v6") and (results_root / plat_base / "v5" / "main_benchmarks.jsonl").exists():
        plat, rows = _load_merged_platform_rows(results_root, plat_base)
    else:
        rows = _load_jsonl(jsonl_path)
    if not rows:
        return False

    by_wl: dict[str, dict[str, dict]] = defaultdict(dict)
    wl_order: list[str] = []
    for r in rows:
        m = r.get("method")
        if m == "shapely_subset_check":
            continue
        wl = r["workload"]
        if wl not in by_wl:
            wl_order.append(wl)
        by_wl[wl][m] = r

    has_qt = any(r.get("method") == "gpu_quadtree_pip" for r in rows)
    has_d3 = any(w.startswith("d3_") for w in wl_order)
    hyb_budget_mb = 512
    for r in rows:
        if r.get("method") == "exacover_hybrid" and r.get("effective_gpu_budget_mb"):
            hyb_budget_mb = int(r["effective_gpu_budget_mb"])
            break
    exa_gpu_rows = [r for r in rows if r.get("method") == "exacover_gpu"]
    gpu_budget_gb = int((exa_gpu_rows[0] if exa_gpu_rows else rows[0]).get("gpu_budget_gb", 64))

    if plat == "colab_A100/v6" and any(r.get("code_version") == "v5" for r in rows):
        plat_caption = (
            "NVIDIA A100-SXM4-40GB (v6.1 GPU exact engines, 32\\,GiB budget) paired with "
            "same-cloud A100-SXM4-80GB (v5 CPU, 512\\,MiB OOC, and approximate baselines; SM\\,8.0 FP64 within 0.6\\%)"
        )
        plat_plot_title = "NVIDIA A100"
    elif plat.startswith("colab_A100"):
        plat_caption = "NVIDIA A100-SXM4-80GB"
        plat_plot_title = plat_caption
    elif plat.startswith("local_5070ti"):
        plat_caption = "NVIDIA RTX 5070 Ti"
        plat_plot_title = plat_caption
    else:
        plat_caption = f"\\texttt{{{plat.replace('_', '\\_')}}}"
        plat_plot_title = plat_caption.replace(chr(92), "")

    ds_span = "D1--D3" if has_d3 else "D1--D2"

    # Collect exactness summary ranges dynamically for table caption
    gb_mapes = [
        float(r["exactness"]["mape_count_pct"])
        for r in rows if r.get("method") == "geoblocks_L12" and r.get("exactness")
    ]
    rj_mapes = [
        float(r["exactness"]["mape_count_pct"])
        for r in rows if r.get("method") == "rasterjoin_R2048" and r.get("exactness")
    ]
    gb_rng = f"{min(gb_mapes):.1f}\\%--{max(gb_mapes):,.0f}\\%" if gb_mapes else "--"
    rj_rng = f"{min(rj_mapes):.1f}\\%--{max(rj_mapes):,.0f}\\%" if rj_mapes else "--"

    method_cols = [
        ("exacover_gpu", "Exa-GPU"),
        ("exacover_hybrid", "Exa-Hyb$^{\\diamond}$"),
        ("exacover_cpu", "Exa-CPU"),
    ]
    if has_qt:
        method_cols.append(("gpu_quadtree_pip", "GPU-QT"))
    method_cols.extend([
        ("naive_gpu", "Naive-GPU"),
        ("duckdb_spatial", "DuckDB$^{*}$"),
        ("geopandas_strtree", "GeoPandas$^{*}$"),
        ("geoblocks_L12", "GeoBlocks$^{\\approx}$"),
        ("rasterjoin_R2048", "Raster$^{\\approx}$"),
    ])

    hdr_cols = " & ".join(
        f"\\textbf{{{lbl}}}" if k == "exacover_gpu" else lbl
        for k, lbl in method_cols
    )
    col_spec = "l r " + "r" * len(method_cols) + " r"
    tlines = [
        r"\begin{table*}[t]",
        (
            f"  \\caption{{End-to-end query latency (median ms; 5 runs for ExaCover, 3 for baselines) on {plat_caption} across {ds_span} real workloads. "
            f"ExaCover guarantees exact zero count deviation ($0\\%$ error) on every query (bold marks the fastest ExaCover variant per workload); $\\diamond$ constrains Exa-Hyb to a {hyb_budget_mb}\\,MiB out-of-core budget "
            f"(vs.\\ {gpu_budget_gb}\\,GiB for GPU runs); $*$ marks sampled CPU baseline extrapolations; $\\approx$ marks approximate methods "
            f"(GeoBlocks MAPE {gb_rng}; RasterJoin MAPE {rj_rng}).}}"
        ),
        r"  \label{tab:main_results}",
        r"  \centering",
        r"  \scriptsize",
        r"  \setlength{\tabcolsep}{3.5pt}",
        f"  \\begin{{tabular}}{{{col_spec}}}",
        r"    \toprule",
        f"    Workload & $N_{{\\text{{poly}}}}$ & {hdr_cols} & \\textbf{{Speedup}} \\\\",
        r"    \midrule",
    ]

    plot_wls: list[str] = []
    speedups: list[float | None] = []
    for wl in wl_order:
        mrecs = by_wl[wl]
        np_cnt = next(iter(mrecs.values())).get("n_polygons", 0)
        vals = []
        exact_base_ms = []
        ex_best = None
        ex_g = None
        ex_times = [
            float(mrecs[k]["timing"]["median_ms"])
            for k in ("exacover_gpu", "exacover_hybrid", "exacover_cpu")
            if k in mrecs
        ]
        ex_win = min(ex_times) if ex_times else None
        for mkey, _ in method_cols:
            r = mrecs.get(mkey)
            if r is None:
                vals.append("--")
                continue
            tval = float(r.get("extrapolated_median_ms", r["timing"]["median_ms"]))
            s_val = f"{tval:,.1f}"
            if mkey in ("exacover_gpu", "exacover_hybrid", "exacover_cpu") and ex_win is not None and abs(tval - ex_win) < 1e-6:
                vals.append(f"\\textbf{{{s_val}}}")
            else:
                vals.append(s_val)
            if mkey == "exacover_gpu":
                ex_g = tval
            else:
                ex = r.get("exactness") or {}
                if mkey not in ("exacover_cpu", "exacover_hybrid") and not ex.get("approximate", False):
                    exact_base_ms.append(tval)
        if ex_g is not None:
            ex_h = mrecs.get("exacover_hybrid")
            ex_best = min(ex_g, float(ex_h["timing"]["median_ms"])) if ex_h else ex_g
        sp = (min(exact_base_ms) / ex_best) if (ex_best and exact_base_ms) else None
        if sp is not None:
            sp_str = f"\\textbf{{{sp:.2f}$\\times$}}" if sp >= 1.0 else f"{sp:.2f}$\\times$"
        else:
            sp_str = "--"
        wl_lbl = WORKLOAD_SHORT.get(wl, wl).replace("_", "\\_")
        tlines.append(f"    {wl_lbl} & {np_cnt:,} & {' & '.join(vals)} & {sp_str} \\\\")
        if ex_best and exact_base_ms:
            plot_wls.append(wl)
            speedups.append(sp)

    tlines.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table*}"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "tab_main_results.tex").write_text("\n".join(tlines) + "\n", encoding="utf-8")

    # =========================================================================
    # Rich 3-Panel Main Dashboard:
    #  (a) Grouped log latency across workloads with dynamic dataset bands
    #  (b) ExaCover-GPU phase composition (% + ms breakdown)
    #  (c) Speed vs Exactness Pareto frontier (all engines x workloads)
    # =========================================================================
    if plot_wls:
        _setup_plt()
        fig = plt.figure(figsize=(11.9, 6.45))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], width_ratios=[1.18, 1.0], hspace=0.82, wspace=0.28)
        ax_top = fig.add_subplot(gs[0, :])
        ax_ph = fig.add_subplot(gs[1, 0])
        ax_par = fig.add_subplot(gs[1, 1])

        x = np.arange(len(plot_wls))
        bar_methods = [
            ("exacover_gpu", None),
            ("exacover_hybrid", "//"),
            ("exacover_cpu", None),
        ]
        if has_qt:
            bar_methods.append(("gpu_quadtree_pip", "--"))
        bar_methods.extend([
            ("naive_gpu", ".."),
            ("duckdb_spatial", "\\\\"),
            ("geopandas_strtree", "xx"),
        ])
        width = 0.84 / len(bar_methods)
        group_tops = np.zeros(len(plot_wls))
        all_bar_vals: list[float] = []

        # Dynamic contiguous dataset bands (handles D1+D2 or D1+D2+D3 cleanly)
        i_cur = 0
        while i_cur < len(plot_wls):
            pfx = plot_wls[i_cur][:3]
            j_end = i_cur
            while j_end + 1 < len(plot_wls) and plot_wls[j_end + 1].startswith(pfx):
                j_end += 1
            bfc, btc, btitle = BAND_META.get(pfx, ("#F3F6FA", "#224B75", pfx.upper()))
            bx0, bx1 = i_cur - 0.48, j_end + 0.48
            ax_top.axvspan(bx0, bx1, facecolor=bfc, alpha=0.82, zorder=0)
            i_cur = j_end + 1

        for i, (mkey, hatch) in enumerate(bar_methods):
            ys = [
                float(by_wl[w][mkey].get("extrapolated_median_ms", by_wl[w][mkey]["timing"]["median_ms"]))
                if mkey in by_wl[w] else np.nan
                for w in plot_wls
            ]
            color, label = PALETTE[mkey]
            ax_top.bar(
                x + (i - (len(bar_methods) - 1) / 2.0) * width,
                ys,
                width=width * 0.90,
                color=color,
                edgecolor="#16324F" if mkey == "exacover_gpu" else "white",
                linewidth=0.65 if mkey == "exacover_gpu" else 0.35,
                hatch=hatch,
                label=label,
                zorder=3,
            )
            for j, yv in enumerate(ys):
                if np.isfinite(yv):
                    all_bar_vals.append(yv)
                    if yv > group_tops[j]:
                        group_tops[j] = yv

        ymin_top = max(8.0, min(all_bar_vals) * 0.38) if all_bar_vals else 50.0
        ymax_data = max(all_bar_vals) if all_bar_vals else 1e6
        ymax_top = ymax_data * 24.0
        banner_y = ymax_top * 0.65

        # Draw dataset banners cleanly at banner_y
        i_cur = 0
        while i_cur < len(plot_wls):
            pfx = plot_wls[i_cur][:3]
            j_end = i_cur
            while j_end + 1 < len(plot_wls) and plot_wls[j_end + 1].startswith(pfx):
                j_end += 1
            _, btc, btitle = BAND_META.get(pfx, ("#F3F6FA", "#224B75", pfx.upper()))
            ax_top.text(
                0.5 * (i_cur + j_end), banner_y, btitle,
                ha="center", va="top", fontsize=9.1, fontweight="bold", color=btc,
                bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=btc, lw=0.70, alpha=0.94),
                zorder=5,
            )
            i_cur = j_end + 1

        for ref_ms, ref_lbl in ((100.0, "100 ms"), (1000.0, "1 s")):
            ax_top.axhline(ref_ms, color="#64748B", ls="--", lw=0.8, alpha=0.7, zorder=2)
            ax_top.text(
                -0.46, ref_ms * 1.12, ref_lbl, ha="left", va="bottom", fontsize=7.9,
                color="#334155", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
                zorder=4,
            )

        for j, sp in enumerate(speedups):
            if sp is not None:
                badge_y = min(group_tops[j] * 1.48, ymax_top * 0.14)
                bcol = "#224B75" if sp >= 1.0 else "#475569"
                ax_top.text(
                    x[j], badge_y, f"{sp:.2f}×",
                    ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=bcol,
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=bcol, lw=0.65, alpha=0.95),
                    zorder=6,
                )

        ax_top.set_yscale("log")
        ax_top.set_xlim(-0.52, len(plot_wls) - 0.48)
        ax_top.set_ylim(ymin_top, ymax_top)
        ax_top.set_ylabel("Latency (ms, log scale)")
        ax_top.set_xticks(x)
        ax_top.set_xticklabels([WORKLOAD_XTICK.get(w, w) for w in plot_wls], fontsize=8.7)
        ax_top.set_title(f"(a) End-to-End Exact & Hybrid Query Latency Across {len(plot_wls)} Workloads ({plat_plot_title})", pad=24)
        ax_top.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=len(bar_methods),
            frameon=False,
            columnspacing=0.72,
            handletextpad=0.32,
            fontsize=8.3 if len(bar_methods) >= 7 else 8.9,
        )
        ax_top.grid(axis="y", alpha=0.55, zorder=1)

        # --- Panel (b): 100% Phase Breakdown of ExaCover-GPU ---
        y_pos = np.arange(len(plot_wls))[::-1]
        cov_pcts, int_pcts, bnd_pcts, oth_pcts = [], [], [], []
        tot_list, cov_list, int_list, bnd_list = [], [], [], []
        for w in plot_wls:
            rec = by_wl[w]["exacover_gpu"]
            tot = float(rec["timing"]["median_ms"])
            cov, inte, bnd, oth = _extract_phases(rec)
            cov_pcts.append(100.0 * cov / tot)
            int_pcts.append(100.0 * inte / tot)
            bnd_pcts.append(100.0 * bnd / tot)
            oth_pcts.append(100.0 * oth / tot)
            cov_list.append(cov)
            int_list.append(inte)
            bnd_list.append(bnd)
            tot_list.append(tot)

        cov_pcts = np.asarray(cov_pcts)
        int_pcts = np.asarray(int_pcts)
        bnd_pcts = np.asarray(bnd_pcts)
        oth_pcts = np.asarray(oth_pcts)

        max_int_all = max(int_list) if int_list else 0.0
        is_fused_gpu_cover = max_int_all <= 0.01 and any(
            by_wl[w]["exacover_gpu"].get("stats", {}).get("cover_engine") == "gpu_native"
            for w in plot_wls
        )
        cov_lbl = "GPU Cover+Int" if is_fused_gpu_cover else "DP Cover"
        bnd_lbl = "Boundary CSR" if is_fused_gpu_cover else "Boundary"
        oth_lbl = "Host/D2H" if is_fused_gpu_cover else "Sched/Pack"

        ax_ph.barh(y_pos, cov_pcts, height=0.68, color=PHASE_COLORS["cover"], label=cov_lbl, zorder=3)
        if not is_fused_gpu_cover:
            ax_ph.barh(y_pos, int_pcts, left=cov_pcts, height=0.68, color=PHASE_COLORS["interior"], label="Interior", zorder=3)
        ax_ph.barh(y_pos, bnd_pcts, left=cov_pcts + int_pcts, height=0.68, color=PHASE_COLORS["boundary"], label=bnd_lbl, zorder=3)
        ax_ph.barh(y_pos, oth_pcts, left=cov_pcts + int_pcts + bnd_pcts, height=0.68, color=PHASE_COLORS["other"], label=oth_lbl, zorder=3)

        for idx_y, yp in enumerate(y_pos):
            if cov_pcts[idx_y] >= 12.0:
                ax_ph.text(cov_pcts[idx_y] * 0.5, yp, f"{cov_pcts[idx_y]:.0f}%", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold", zorder=4)
            if bnd_pcts[idx_y] >= 12.0:
                ax_ph.text(cov_pcts[idx_y] + int_pcts[idx_y] + bnd_pcts[idx_y] * 0.5, yp, f"{bnd_pcts[idx_y]:.0f}%", ha="center", va="center", fontsize=7.9, color="white", fontweight="bold", zorder=4)
            t_v = tot_list[idx_y]
            c_v = cov_list[idx_y]
            b_v = bnd_list[idx_y]
            i_v = int_list[idx_y]
            if is_fused_gpu_cover:
                txt_b = f"{t_v:,.0f} ms (cov {c_v:.1f}, bnd {b_v:.1f})" if t_v >= 1000 else f"{t_v:.1f} ms (cov {c_v:.1f}, bnd {b_v:.1f})"
            else:
                txt_b = f"{t_v:,.0f} ms (int {i_v:.1f}ms)" if t_v >= 1000 else f"{t_v:.1f} ms (int {i_v:.1f}ms)"
            ax_ph.text(101.8, yp, txt_b, ha="left", va="center", fontsize=7.6 if is_fused_gpu_cover else 7.8, color="#1E293B")

        res_ints = [float(by_wl[w]["exacover_gpu"]["breakdown_median_ms"]["interior_ms"])
                    for w in plot_wls if by_wl[w]["exacover_gpu"]["stats"].get("backend_used") == "gpu_resident"]
        if is_fused_gpu_cover:
            ph_title = "(b) Phase Breakdown (Interior Fused in GPU Cover)"
        elif max_int_all <= 10.0:
            ph_title = f"(b) Phase Breakdown: Interior ≤ {max_int_all:.1f} ms Everywhere"
        elif res_ints:
            ph_title = f"(b) Phase Breakdown (Resident Interior ≤ {max(res_ints):.1f} ms)"
        else:
            ph_title = "(b) Phase Breakdown of ExaCover-GPU"

        ax_ph.set_xlim(0, 188.0 if is_fused_gpu_cover else 168.0)
        ax_ph.set_xticks([0, 25, 50, 75, 100])
        ax_ph.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax_ph.set_yticks(y_pos)
        ax_ph.set_yticklabels([WORKLOAD_SHORT[w] for w in plot_wls], fontsize=8.5)
        ax_ph.set_xlabel("Share of ExaCover-GPU Query Latency (%)")
        ax_ph.set_title(ph_title, pad=24)
        ax_ph.legend(loc="lower center", bbox_to_anchor=(0.43, 1.005), ncol=4, frameon=False, fontsize=8.2, columnspacing=0.75, handletextpad=0.3)
        ax_ph.grid(axis="x", alpha=0.5, zorder=0)

        # --- Panel (c): Speed vs. Accuracy Pareto Frontier (Fully Dynamic) ---
        ax_par.axhspan(-0.35, 0.62, facecolor="#E1EDE9", alpha=0.75, zorder=0)
        ax_par.axhline(0.0, color="#26544D", lw=0.9, ls="-", alpha=0.75, zorder=1)

        pareto_specs = [
            ("exacover_gpu", "*", 82, "Exa-GPU"),
            ("exacover_hybrid", "^", 30, "Exa-Hyb"),
            ("exacover_cpu", "s", 24, "Exa-CPU"),
        ]
        if has_qt:
            pareto_specs.append(("gpu_quadtree_pip", "X", 28, "GPU-QT"))
        pareto_specs.extend([
            ("naive_gpu", "P", 30, "Naive-GPU"),
            ("duckdb_spatial", "v", 26, "DuckDB*"),
            ("geopandas_strtree", "p", 26, "GeoPandas*"),
            ("geoblocks_L12", "D", 30, "GeoBlocks~"),
            ("rasterjoin_R2048", "o", 32, "Raster~"),
        ])

        all_par_x: list[float] = []
        gb_pts: list[tuple[float, float, str]] = []
        rj_pts: list[tuple[float, float, str]] = []
        for mkey, mk, msz, mlab in pareto_specs:
            xs_p, ys_p = [], []
            for w in plot_wls:
                r = by_wl[w].get(mkey)
                if r is None:
                    continue
                ms = float(r.get("extrapolated_median_ms", r["timing"]["median_ms"]))
                ex = r.get("exactness") or {}
                mape = float(ex.get("mape_count_pct", 0.0)) if ex.get("approximate", False) else 0.0
                xs_p.append(ms)
                ys_p.append(mape)
                all_par_x.append(ms)
                if mkey == "geoblocks_L12":
                    gb_pts.append((ms, mape, WORKLOAD_SHORT[w]))
                elif mkey == "rasterjoin_R2048":
                    rj_pts.append((ms, mape, WORKLOAD_SHORT[w]))
            if xs_p:
                col = PALETTE[mkey][0]
                ax_par.scatter(
                    xs_p, ys_p, s=msz, marker=mk, color=col,
                    edgecolor="#16324F" if mkey == "exacover_gpu" else "white",
                    linewidth=0.55, alpha=0.92, label=mlab, zorder=5 if mkey == "exacover_gpu" else 4,
                )

        par_xmin = max(0.25, min(all_par_x) * 0.55) if all_par_x else 80.0
        par_xmax = max(all_par_x) * 2.1 if all_par_x else 1.4e6
        ax_par.text(par_xmin * 1.45, 0.34, "Exact Zone (0%)", ha="left", va="center", fontsize=7.8, fontweight="bold", color="#26544D", zorder=2)

        ex_xs = [float(by_wl[w]["exacover_gpu"]["timing"]["median_ms"]) for w in plot_wls]
        ax_par.add_patch(FancyBboxPatch(
            (min(ex_xs) * 0.80, -0.25), max(ex_xs) * 1.25 - min(ex_xs) * 0.80, 0.50,
            boxstyle="round,pad=0.0,rounding_size=0.0",
            facecolor="none", edgecolor="#224B75", linewidth=1.1, linestyle="--", zorder=3,
        ))
        n_wins = sum(1 for s in speedups if s is not None and s >= 1.0)
        ex_min, ex_max = min(ex_xs), max(ex_xs)
        ex_mid = float(np.sqrt(ex_min * ex_max))
        if n_wins == len(plot_wls) and any(by_wl[w]["exacover_gpu"].get("stats", {}).get("cover_engine") == "gpu_native" for w in plot_wls):
            ex_label = f"Fast Exact Frontier (ExaCover-GPU v6.1)\n{n_wins}/{len(plot_wls)} Wins · 0% MAPE · {ex_min:.1f}–{ex_max:.1f} ms"
            ex_xy = (ex_max * 0.72, 0.25)
            ex_xytext = (max(ex_mid * 4.5, 480.0), 4.2)
        else:
            taxi_row = by_wl.get("d3_nyc_x_taxi_zones", {})
            if "exacover_gpu" in taxi_row and "gpu_quadtree_pip" in taxi_row:
                taxi_ex = float(taxi_row["exacover_gpu"]["timing"]["median_ms"])
                taxi_qt = float(taxi_row["gpu_quadtree_pip"]["timing"]["median_ms"])
                taxi_spd = taxi_qt / taxi_ex
                ex_label = f"Exact 0% MAPE Regime (ExaCover-GPU)\nD3-TaxiZones: {taxi_ex:.0f} ms ({taxi_spd:.2f}× vs. GPU-QT)"
                ex_xy = (taxi_ex, 0.25)
            else:
                ex_label = "Exact 0% MAPE Regime\n(ExaCover-GPU)"
                ex_xy = (ex_mid, 0.25)
            ex_xytext = (max(ex_mid * 0.95, 500.0), 5.0)
        ax_par.annotate(
            ex_label,
            xy=ex_xy, xytext=ex_xytext,
            ha="left", va="bottom",
            fontsize=7.5, fontweight="bold", color="#224B75",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#224B75", lw=0.75),
            arrowprops=dict(arrowstyle="->", color="#224B75", lw=0.95),
            zorder=7,
        )
        if gb_pts:
            gb_x, gb_y, gb_wl = max(gb_pts, key=lambda t: t[1])
            ax_par.annotate(
                f"{gb_wl}: {gb_y:,.0f}% MAPE\n(GeoBlocks)",
                xy=(gb_x, gb_y), xytext=(min(par_xmax * 0.22, max(gb_x * 6.0, par_xmin * 25.0)), max(gb_y * 0.65, 380.0)),
                fontsize=7.9, fontweight="bold", color="#475569",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#758392", lw=0.65),
                arrowprops=dict(arrowstyle="->", color="#758392", lw=0.85),
                zorder=7,
            )
        if rj_pts:
            rj_x, rj_y, rj_wl = max(rj_pts, key=lambda t: t[1])
            ax_par.annotate(
                f"{rj_wl}: {rj_y:,.0f}% MAPE\n(RasterJoin)",
                xy=(rj_x, rj_y), xytext=(min(par_xmax * 0.20, max(rj_x * 3.5, par_xmin * 18.0)), min(max(rj_y * 0.35, 35.0), 85.0)),
                fontsize=7.9, fontweight="bold", color="#5D4B40",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#826C5E", lw=0.65),
                arrowprops=dict(arrowstyle="->", color="#826C5E", lw=0.85),
                zorder=7,
            )

        ax_par.set_xscale("log")
        ax_par.set_yscale("symlog", linthresh=1.0, linscale=0.55)
        ax_par.set_xlim(par_xmin, par_xmax)
        ax_par.set_ylim(-0.35, 2400.0)
        ax_par.set_yticks([0, 1, 10, 100, 1000])
        ax_par.set_yticklabels(["0%", "1%", "10%", "100%", "1,000%"])
        ax_par.set_xlabel("Query Latency (ms, log scale)")
        ax_par.set_ylabel("Count Error (MAPE %, symlog)")
        ax_par.set_title(f"(c) Speed vs. Exactness Pareto ({len(plot_wls) * len(method_cols)} Query Runs)", pad=28)
        ax_par.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=5 if has_qt else 4, frameon=False, fontsize=7.5 if has_qt else 7.9, columnspacing=0.35, handletextpad=0.12)
        ax_par.grid(True, alpha=0.5, zorder=0)

        figs_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(figs_dir / "fig_main_speedup.pdf", bbox_inches="tight", pad_inches=0.04, dpi=300)
        plt.close(fig)
    return True


def _draw_stacked_phase_bar(ax, x_pos, cov, inte, bnd, oth, width=0.62, zorder=3):
    ax.bar(x_pos, cov, width=width, color=PHASE_COLORS["cover"], zorder=zorder)
    ax.bar(x_pos, inte, bottom=cov, width=width, color=PHASE_COLORS["interior"], zorder=zorder)
    ax.bar(x_pos, bnd, bottom=cov + inte, width=width, color=PHASE_COLORS["boundary"], zorder=zorder)
    ax.bar(x_pos, oth, bottom=cov + inte + bnd, width=width, color=PHASE_COLORS["other"], zorder=zorder)


def _plot_covering_panel(ax, recs: list[dict], title: str, is_rail: bool = False) -> tuple[list, list]:
    labs = [CASE_SHORT.get(r["case_id"], r["case_id"]) for r in recs]
    xs = np.arange(len(recs))
    ph = np.array([_extract_phases(r) for r in recs])
    tots = np.array([float(r["timing"]["median_ms"]) for r in recs])
    bpts = np.array([max(int(r["stats"].get("n_bnd_points", 0)), 1) / 1e6 for r in recs])

    # Auto-cap extreme outliers (e.g. MC-16/64/256 on A100 or d8 on Rail 500m) so DP remains crisp
    sorted_t = np.sort(tots)
    second_or_mid = float(sorted_t[-3] if len(sorted_t) >= 4 else sorted_t[-1])
    non_mc = [tots[i] for i, r in enumerate(recs) if "max_cells" not in str(r["case_id"])]
    ref_base = max(non_mc) if (not is_rail and non_mc) else second_or_mid
    has_extreme = float(tots.max()) > max(ref_base * 2.2, 2000.0)
    cap_ms = max(ref_base * 1.12, 650.0) if has_extreme else float(tots.max()) * 1.15

    cov_pl, int_pl, bnd_pl, oth_pl = [], [], [], []
    for j in range(len(recs)):
        c_ms, i_ms, b_ms, o_ms = ph[j]
        if tots[j] > cap_ms:
            s = cap_ms / tots[j]
            c_ms, i_ms, b_ms, o_ms = c_ms * s, i_ms * s, b_ms * s, o_ms * s
        cov_pl.append(c_ms); int_pl.append(i_ms); bnd_pl.append(b_ms); oth_pl.append(o_ms)
    cov_pl = np.asarray(cov_pl); int_pl = np.asarray(int_pl); bnd_pl = np.asarray(bnd_pl); oth_pl = np.asarray(oth_pl)

    bar_w = 0.58 if is_rail else 0.62
    ax.bar(xs, cov_pl, width=bar_w, color=PHASE_COLORS["cover"], label="DP Cover", zorder=3)
    ax.bar(xs, int_pl, bottom=cov_pl, width=bar_w, color=PHASE_COLORS["interior"], label="Interior O(1)", zorder=3)
    ax.bar(xs, bnd_pl, bottom=cov_pl + int_pl, width=bar_w, color=PHASE_COLORS["boundary"], label="Boundary CSR", zorder=3)
    ax.bar(xs, oth_pl, bottom=cov_pl + int_pl + bnd_pl, width=bar_w, color=PHASE_COLORS["other"], label="Other", zorder=3)

    ax.add_patch(Rectangle((xs[0] - bar_w * 0.55, 0), bar_w * 1.10, min(tots[0], cap_ms) + 0.015 * cap_ms,
                           facecolor="none", edgecolor="#26544D", lw=1.7, zorder=5))

    ylim_top = cap_ms * (1.50 if is_rail else 1.36)
    for j, r in enumerate(recs):
        ms = tots[j]
        bstr = _format_pts_short(int(r["stats"].get("n_bnd_points", 0)))
        is_dp = (r["covering_mode"] == "dp")
        is_bad = (r["case_id"] == "rail_fixed_d8")
        if ms > cap_ms:
            ax.plot([xs[j] - bar_w * 0.53, xs[j] + bar_w * 0.53], [cap_ms * 0.87, cap_ms * 0.91], color="white", lw=3.0, zorder=6)
            ax.plot([xs[j] - bar_w * 0.53, xs[j] + bar_w * 0.53], [cap_ms * 0.87, cap_ms * 0.91], color="#1E293B", lw=0.85, zorder=7)
            ms_str = f"{ms / 1000:.2f}s" if ms >= 1000 else f"{ms:.0f}ms"
            ax.text(xs[j], cap_ms + 0.025 * cap_ms, f"{ms_str}\n({bstr})", ha="center", va="bottom",
                    fontsize=7.8, fontweight="bold", color="#82422C" if is_bad else "#334155", zorder=9)
        else:
            ms_str = f"{ms:.1f}ms" if is_rail else f"{ms:.0f}ms"
            ax.text(
                xs[j], ms + 0.022 * cap_ms, f"{ms_str}\n({bstr})", ha="center", va="bottom", fontsize=7.6,
                fontweight="bold" if (is_dp or is_bad) else "normal",
                color="#26544D" if is_dp else ("#82422C" if is_bad else "#1E293B"),
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.94),
                zorder=9,
            )

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.plot(xs, bpts, color="#1E293B", marker="D", ms=4.2, lw=1.3, ls="--", label="Boundary Pts (M)", zorder=5)
    ax_r.set_ylim(0.0, max(bpts) * (1.35 if is_rail else 1.75))
    ax_r.set_ylabel("Boundary Candidates (M pts)", fontsize=9.2, color="#1E293B")
    ax_r.tick_params(axis="y", labelsize=8.4)
    ax.set_zorder(ax_r.get_zorder() + 1)
    ax.patch.set_visible(False)

    if is_rail:
        r_dp = next((r for r in recs if r["covering_mode"] == "dp"), None)
        r_d8 = next((r for r in recs if r["case_id"] == "rail_fixed_d8"), None)
        if r_dp is not None and r_d8 is not None:
            sp_d8 = float(r_d8["timing"]["median_ms"]) / max(float(r_dp["timing"]["median_ms"]), 1e-6)
            p_dp = _format_pts_short(int(r_dp["stats"].get("n_bnd_points", 0)))
            p_d8 = _format_pts_short(int(r_d8["stats"].get("n_bnd_points", 0)))
            ax.annotate(
                f"{sp_d8:.2f}× faster than d8\n({p_dp} vs {p_d8} pts)",
                xy=(xs[0], min(tots[0], cap_ms) * 0.65), xytext=(xs[int(len(xs) * 0.56)], ylim_top * 0.80),
                ha="center", fontsize=8.1, fontweight="bold", color="#26544D",
                bbox=dict(boxstyle="round,pad=0.18", fc="#F1F7F6", ec="#3B7A71", lw=0.8),
                arrowprops=dict(arrowstyle="->", color="#3B7A71", lw=0.95),
                zorder=9,
            )

    ax.set_ylim(0.0, ylim_top)
    ax.set_xticks(xs)
    ax.set_xticklabels(labs, fontsize=8.6)
    ax.set_ylabel("Latency (ms, outlier capped)" if has_extreme else "Latency (ms)")
    ax.set_title(title, pad=22)
    ax.grid(axis="y", alpha=0.5, zorder=0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    return h1 + h2, l1 + l2


def generate_ablations(
    results_root: Path,
    figs_dir: Path,
    tables_dir: Path,
    primary_platform: str | None = None,
) -> None:
    _setup_plt()
    abl_dir = _resolve_ablation_dir(results_root, primary_platform)
    if abl_dir is None:
        return

    # -------------------------------------------------------------------------
    # 1. Dual-Geometry Covering Ablation (Stacked Phases + Boundary Pts Curve)
    # -------------------------------------------------------------------------
    cov_rows = _load_jsonl(abl_dir / "ablation_covering.jsonl")
    if cov_rows:
        counties = [r for r in cov_rows if r.get("polygon_set", "cn_counties") == "cn_counties"]
        rail = [r for r in cov_rows if r.get("polygon_set") == "cn_rail_500m"]
        if rail:
            fig, (ax1, ax2) = plt.subplots(
                1, 2, figsize=(11.2, 3.55), gridspec_kw={"width_ratios": [max(len(counties), 1), max(len(rail), 1)], "wspace": 0.36}
            )
            h_all, l_all = _plot_covering_panel(ax1, counties, "(a) CN-Counties (2,891 Area Polygons)", is_rail=False)
            _plot_covering_panel(ax2, rail, "(b) CN-Rail 500m (8,438 Narrow Corridors)", is_rail=True)
            fig.legend(h_all, l_all, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=5, frameon=False, fontsize=8.9, columnspacing=1.1)
            fig.savefig(figs_dir / "fig_ablation_covering.pdf", bbox_inches="tight", pad_inches=0.04, dpi=300)
            plt.close(fig)

    # -------------------------------------------------------------------------
    # 2. Components & SFC (or High-Overlap/OOC fallback) Ablation
    # -------------------------------------------------------------------------
    comp_rows = _load_jsonl(abl_dir / "ablation_components.jsonl")
    sfc_rows = _load_jsonl(abl_dir / "ablation_sfc.jsonl")
    if comp_rows or sfc_rows:
        configs = [(True, True), (False, True), (True, False), (False, False)]
        cfg_labs = ["Full", "-CSR", "-Par", "-Both"]
        has_ooc512 = any(r.get("ooc_budget_mb") == 512 for r in comp_rows)
        has_bus40k = any(r.get("polygon_set") == "cn_bus_40k" and not r.get("ooc_budget_mb") for r in comp_rows)
        use_3panel = bool(comp_rows and sfc_rows and (has_bus40k or has_ooc512))

        if use_3panel:
            fig, (ax1, ax_ext, ax_sfc) = plt.subplots(
                1, 3, figsize=(12.8, 3.38), gridspec_kw={"width_ratios": [1.22, 1.04, 0.96], "wspace": 0.28}
            )
        else:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.30), gridspec_kw={"width_ratios": [1.24, 1.0], "wspace": 0.25})
            ax_ext = ax2
            ax_sfc = ax2
        if comp_rows:
            cty = {(bool(r["use_shared_csr"]), bool(r["use_parity"])): r for r in comp_rows if r.get("polygon_set") == "cn_counties" and not r.get("ooc_budget_mb")}
            rail_c = {(bool(r["use_shared_csr"]), bool(r["use_parity"])): r for r in comp_rows if r.get("polygon_set") == "cn_rail_500m" and not r.get("ooc_budget_mb")}
            x_cty = np.arange(4)
            x_rail = np.arange(4) + 4.75
            max_y_c = 1.0
            for xs, rec_map in ((x_cty, cty), (x_rail, rail_c)):
                if all(k in rec_map for k in configs):
                    phs = np.array([_extract_phases(rec_map[k]) for k in configs])
                    _draw_stacked_phase_bar(ax1, xs, phs[:, 0], phs[:, 1], phs[:, 2], phs[:, 3], width=0.64)
                    for j, k in enumerate(configs):
                        tot = float(rec_map[k]["timing"]["median_ms"])
                        bnd = phs[j, 2]
                        max_y_c = max(max_y_c, tot)
                        ax1.text(xs[j], tot + 0.018 * max_y_c, f"{tot:.0f}ms\n(bnd {bnd:.0f})", ha="center", va="bottom", fontsize=7.3, color="#1E293B")

            ylim1 = max_y_c * 1.62
            ax1.axvline(3.875, color="#94A3B8", ls="--", lw=1.0, zorder=1)
            ax1.text(1.5, ylim1 * 0.96, "CN-Counties (2,891)", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#224B75",
                     bbox=dict(boxstyle="round,pad=0.16", fc="#F3F6FA", ec="#224B75", lw=0.65))
            ax1.text(6.25, ylim1 * 0.96, "CN-Rail 500m (8,438)", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#26544D",
                     bbox=dict(boxstyle="round,pad=0.16", fc="#F1F7F6", ec="#3B7A71", lw=0.65))

            if all(k in cty for k in configs):
                full_r, no_csr, no_par = cty[(True, True)], cty[(False, True)], cty[(True, False)]
                csr_bnd_sp = float(no_csr["breakdown_median_ms"]["boundary_ms"]) / max(float(full_r["breakdown_median_ms"]["boundary_ms"]), 1e-6)
                par_bnd_sp = float(no_par["breakdown_median_ms"]["boundary_ms"]) / max(float(full_r["breakdown_median_ms"]["boundary_ms"]), 1e-6)
                par_tot_sp = float(no_par["timing"]["median_ms"]) / max(float(full_r["timing"]["median_ms"]), 1e-6)
                if csr_bnd_sp >= par_bnd_sp:
                    dom_lbl = f"CSR: {csr_bnd_sp:.2f}× Bnd | Par: {par_bnd_sp:.2f}× Bnd"
                    dom_x = x_cty[1]
                    dom_y = float(no_csr["timing"]["median_ms"])
                else:
                    dom_lbl = f"Par: {par_bnd_sp:.2f}× Bnd ({par_tot_sp:.2f}× tot) | CSR: {csr_bnd_sp:.2f}× Bnd"
                    dom_x = x_cty[2]
                    dom_y = float(no_par["timing"]["median_ms"])
                ax1.annotate(
                    dom_lbl,
                    xy=(dom_x - 0.16, dom_y + 0.04 * max_y_c), xytext=(1.65, ylim1 * 0.82),
                    ha="center", fontsize=7.4, fontweight="bold", color="#82422C",
                    bbox=dict(boxstyle="round,pad=0.16", fc="#FAF4F1", ec="#B36449", lw=0.75),
                    arrowprops=dict(arrowstyle="->", color="#B36449", lw=0.95, connectionstyle="arc3,rad=0.15"),
                    zorder=6,
                )

            all_xt = np.concatenate([x_cty, x_rail])
            ax1.set_xticks(all_xt)
            ax1.set_xticklabels(cfg_labs + cfg_labs, fontsize=7.8)
            ax1.set_ylim(0.0, ylim1)
            ax1.set_ylabel("Query Latency (ms)")
            ax1.set_title("(a) Shared-CSR & Local-Edge Parity Phase Impact", pad=20)
            ax1.grid(axis="y", alpha=0.5, zorder=0)

            ph_h = [Rectangle((0, 0), 1, 1, facecolor=PHASE_COLORS[k], edgecolor="none") for k in ("cover", "interior", "boundary", "other")]
            ph_l = ["DP Cover", "Interior O(1)", "Boundary CSR", "Other"]
            ax1.legend(ph_h, ph_l, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=4, frameon=False, fontsize=8.3, columnspacing=0.65)

        if comp_rows and (has_bus40k or has_ooc512) and (use_3panel or not sfc_rows):
            # Render v5 extended component groups (Bus 40k & OOC-512M) cleanly in Panel (b)
            groups_b = []
            if has_bus40k:
                bus_map = {(bool(r["use_shared_csr"]), bool(r["use_parity"])): r for r in comp_rows if r.get("polygon_set") == "cn_bus_40k" and not r.get("ooc_budget_mb")}
                groups_b.append(("CN-Bus 40k", configs, cfg_labs, bus_map, "#224B75"))
            if has_ooc512:
                ooc_map = {(bool(r["use_shared_csr"]), bool(r["use_parity"])): r for r in comp_rows if r.get("ooc_budget_mb") == 512}
                groups_b.append(("Counties OOC-512M", [(True, True), (False, True)], ["+CSR\nOOC", "-CSR\nOOC"], ooc_map, "#82422C"))

            x_cur = 0.0
            xt_all, xl_all = [], []
            max_yb = 1.0
            for gi, (gtitle, gcfgs, glabs, gmap, gcol) in enumerate(groups_b):
                valid_cfgs = [k for k in gcfgs if k in gmap]
                xs_g = np.arange(len(valid_cfgs)) + x_cur
                phs_g = np.array([_extract_phases(gmap[k]) for k in valid_cfgs])
                _draw_stacked_phase_bar(ax_ext, xs_g, phs_g[:, 0], phs_g[:, 1], phs_g[:, 2], phs_g[:, 3], width=0.62)
                for j, k in enumerate(valid_cfgs):
                    tot = float(gmap[k]["timing"]["median_ms"])
                    bnd = phs_g[j, 2]
                    max_yb = max(max_yb, tot)
                    h2d_mb = float(gmap[k]["stats"].get("h2d_bytes", 0)) / (1024 ** 2)
                    extra = f"\n{h2d_mb:.0f}M" if gmap[k].get("ooc_budget_mb") else f"\n(bnd {bnd:.0f})"
                    ax_ext.text(xs_g[j], tot + 0.02 * max_yb, f"{tot:.0f}ms{extra}", ha="center", va="bottom", fontsize=7.2, color="#1E293B")
                xt_all.extend(xs_g.tolist())
                xl_all.extend(glabs[:len(valid_cfgs)])
                if gi == 0 and len(groups_b) > 1:
                    ax_ext.axvline(xs_g[-1] + 0.72, color="#94A3B8", ls="--", lw=1.0, zorder=1)
                x_cur = xs_g[-1] + 1.45

            ylim2 = max_yb * 1.56
            if has_bus40k:
                ax_ext.text(1.5, ylim2 * 0.96, "CN-Bus 40k (High Overlap)", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#224B75",
                            bbox=dict(boxstyle="round,pad=0.14", fc="#F3F6FA", ec="#224B75", lw=0.65))
            if has_ooc512:
                ooc_x0 = xt_all[-2] if len(xt_all) >= 2 else 0.5
                ooc_xc = 0.5 * (ooc_x0 + xt_all[-1])
                ax_ext.text(ooc_xc, ylim2 * 0.96, "Counties OOC", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#82422C",
                            bbox=dict(boxstyle="round,pad=0.14", fc="#FAF4F1", ec="#B36449", lw=0.65))
                if (True, True) in ooc_map and (False, True) in ooc_map:
                    ooc_sp = float(ooc_map[(False, True)]["breakdown_median_ms"]["boundary_ms"]) / max(
                        float(ooc_map[(True, True)]["breakdown_median_ms"]["boundary_ms"]), 1e-6
                    )
                    tot_no_csr_ooc = float(ooc_map[(False, True)]["timing"]["median_ms"])
                    ax_ext.annotate(
                        f"CSR: {ooc_sp:.2f}× OOC Bnd",
                        xy=(xt_all[-1] - 0.16, tot_no_csr_ooc + 0.04 * max_yb),
                        xytext=(ooc_xc - 0.18, ylim2 * 0.83),
                        ha="center", fontsize=7.4, fontweight="bold", color="#82422C",
                        bbox=dict(boxstyle="round,pad=0.14", fc="#FAF4F1", ec="#B36449", lw=0.75),
                        arrowprops=dict(arrowstyle="->", color="#B36449", lw=0.9, connectionstyle="arc3,rad=0.15"),
                        zorder=6,
                    )
            ax_ext.set_ylim(0, ylim2)
            ax_ext.set_xticks(xt_all)
            ax_ext.set_xticklabels(xl_all, fontsize=7.6)
            ax_ext.set_ylabel("Query Latency (ms)")
            ax_ext.set_title("(b) Dense Overlap (Bus 40k) & OOC 512 MiB CSR", pad=20)
            ax_ext.grid(axis="y", alpha=0.5, zorder=0)

        if sfc_rows:
            psets = []
            for r in sfc_rows:
                if r["polygon_set"] not in psets:
                    psets.append(r["polygon_set"])
            hil_r = [next((r for r in sfc_rows if r["polygon_set"] == p and r["sfc"] == "hilbert"), None) for p in psets]
            mor_r = [next((r for r in sfc_rows if r["polygon_set"] == p and r["sfc"] == "morton"), None) for p in psets]
            hil = [r["timing"]["median_ms"] if r else np.nan for r in hil_r]
            mor = [r["timing"]["median_ms"] if r else np.nan for r in mor_r]
            xs = np.arange(len(psets))
            w = 0.36
            ax_sfc.bar(xs - w / 2, hil, width=w * 0.88, color="#224B75", edgecolor="#16324F", lw=0.5, label="Hilbert (40-bit Klein-4)", zorder=3)
            ax_sfc.bar(xs + w / 2, mor, width=w * 0.88, color="#B89352", edgecolor="white", hatch="///", lw=0.5, label="Morton (Z-order)", zorder=3)

            max_sfc = max([v for v in hil + mor if np.isfinite(v)] or [100.0])
            for j in range(len(psets)):
                if hil_r[j] and mor_r[j]:
                    rh = hil_r[j]["stats"]["n_raw_int_cells"] / max(hil_r[j]["stats"]["n_int_intervals"], 1)
                    rm = mor_r[j]["stats"]["n_raw_int_cells"] / max(mor_r[j]["stats"]["n_int_intervals"], 1)
                    ax_sfc.text(xs[j] - w * 0.56, hil[j] + 0.02 * max_sfc, f"{hil[j]:.0f}ms\n({rh:.2f}×)", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#224B75")
                    ax_sfc.text(xs[j] + w * 0.56, mor[j] + 0.02 * max_sfc, f"{mor[j]:.0f}ms\n({rm:.2f}×)", ha="center", va="bottom", fontsize=7.1, color="#7F6230")
                    ih = int(hil_r[j]["stats"]["n_int_intervals"])
                    im = int(mor_r[j]["stats"]["n_int_intervals"])
                    top_p = max(hil[j], mor[j]) + 0.22 * max_sfc
                    ax_sfc.text(
                        xs[j], top_p, f"{ih:,} vs {im:,} runs",
                        ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#334155",
                        bbox=dict(boxstyle="round,pad=0.14", fc="#F7F9FB", ec="#CBD5E1", lw=0.65),
                    )
            ax_sfc.set_ylim(0, max_sfc * 1.44)
            ax_sfc.set_xticks(xs)
            sfc_labels = {"cn_counties": "CN-Counties", "cn_rail_500m": "CN-Rail 500m", "cn_voronoi_40k": "CN-Voronoi 40k"}
            ax_sfc.set_xticklabels([sfc_labels.get(p, p) for p in psets], fontsize=8.3)
            ax_sfc.set_ylabel("Query Latency (ms)")
            sfc_pfx = "(c)" if use_3panel else "(b)"
            ax_sfc.set_title(f"{sfc_pfx} Hilbert vs. Morton Coalescing (Ratio & Runs)", pad=20)
            ax_sfc.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, frameon=False, fontsize=8.2)
            ax_sfc.grid(axis="y", alpha=0.5, zorder=0)

        fig.savefig(figs_dir / "fig_ablation_components_sfc.pdf", bbox_inches="tight", pad_inches=0.04, dpi=300)
        plt.close(fig)

    # -------------------------------------------------------------------------
    # 3. Predicate Selectivity (Stacked GPU Phase Area + Top k-Parts Axis)
    # -------------------------------------------------------------------------
    pred_rows = _load_jsonl(abl_dir / "ablation_predicate.jsonl")
    gpu_cover_abl_path = abl_dir.parent / "v6" / "ablation_gpu_cover.jsonl"
    if not gpu_cover_abl_path.exists():
        gpu_cover_abl_path = results_root / "colab_A100" / "v6" / "ablation_gpu_cover.jsonl"
    gc_pred_rows = [
        r for r in (_load_jsonl(gpu_cover_abl_path) if gpu_cover_abl_path.exists() else [])
        if r.get("n_shards") is not None
    ]
    if pred_rows:
        fig, ax = plt.subplots(figsize=(5.3, 3.15))
        sub_g = sorted([r for r in pred_rows if r.get("backend") == "gpu"], key=lambda x: x["selectivity"])
        sub_c = sorted([r for r in pred_rows if r.get("backend") == "cpu"], key=lambda x: x["selectivity"])
        max_p_y = 100.0
        sel_by_k = {int(r["k_parts"]): float(r["selectivity"]) * 100.0 for r in sub_g}
        if sub_g:
            xg = np.array([r["selectivity"] * 100.0 for r in sub_g])
            yg = np.array([r["timing"]["median_ms"] for r in sub_g])
            max_p_y = max(max_p_y, float(yg.max()))
            ks = [int(r["k_parts"]) for r in sub_g]
            ph_g = np.array([_extract_phases(r) for r in sub_g])
            ax.stackplot(
                xg, ph_g[:, 0], ph_g[:, 1], ph_g[:, 2], ph_g[:, 3],
                colors=[PHASE_COLORS["cover"], PHASE_COLORS["interior"], PHASE_COLORS["boundary"], PHASE_COLORS["other"]],
                alpha=0.22,
                labels=["Host-DP: Cover", "Host-DP: Interior O(1)", "Host-DP: Boundary", "_nolegend_"],
                zorder=1,
            )
            ax.plot(xg, yg, marker="o", ms=4.5, lw=1.7, color="#224B75", label="ExaCover-GPU (Host-DP v5)", zorder=4)
            ax.plot(xg, yg[-1] * (xg / 100.0), ls=":", lw=1.0, color="#64748B", label="Ideal linear sel.", zorder=2)
        sub_gc = sorted([r for r in gc_pred_rows if int(r["n_shards"]) in sel_by_k], key=lambda x: sel_by_k[int(x["n_shards"])])
        if sub_gc:
            xgc = np.array([sel_by_k[int(r["n_shards"])] for r in sub_gc])
            ygc = np.array([float(r["timing"]["median_ms"]) for r in sub_gc])
            ax.plot(xgc, ygc, marker="^", ms=5.5, lw=2.2, color="#26544D", label="ExaCover-GPU v6.1 (GPU-Cover)", zorder=5)
        if sub_c:
            xc = np.array([r["selectivity"] * 100.0 for r in sub_c])
            yc = np.array([r["timing"]["median_ms"] for r in sub_c])
            max_p_y = max(max_p_y, float(yc.max()))
            ax.plot(xc, yc, marker="s", ms=4.3, lw=1.8, color="#4F79A1", label="ExaCover-CPU", zorder=4)

        ylim_p = max_p_y * 1.18
        if sub_gc:
            ax.annotate(
                f"{ygc[-1]/ygc[0]:.2f}× GPU-Cover ({ygc[0]:.1f}–{ygc[-1]:.1f} ms)\n{yg[-1]/ygc[-1]:.1f}× vs Host-DP at k=24",
                xy=(xgc[0], ygc[0]), xytext=(40.0, ylim_p * 0.14),
                fontsize=7.7, fontweight="bold", color="#26544D",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#26544D", lw=0.75),
                arrowprops=dict(arrowstyle="->", color="#26544D", lw=0.95), zorder=6,
            )
        elif sub_g:
            ax.annotate(
                f"{yg[-1]/yg[0]:.2f}× GPU pruning\n({yg[0]:.1f} vs {yg[-1]:.1f} ms)",
                xy=(xg[0], yg[0]), xytext=(36.0, min(ylim_p * 0.42, yg[0] + ylim_p * 0.14)),
                fontsize=8.2, fontweight="bold", color="#224B75",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#224B75", lw=0.75),
                arrowprops=dict(arrowstyle="->", color="#224B75", lw=0.95), zorder=6,
            )
        if sub_c:
            ax.annotate(
                f"{yc[-1]/yc[0]:.2f}× CPU pruning\n({yc[0]:.1f} vs {yc[-1]:.1f} ms)",
                xy=(xc[-1], yc[-1]), xytext=(58.0, yc[-1] * 0.42),
                fontsize=8.0, fontweight="bold", color="#335473",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#4F79A1", lw=0.75),
                arrowprops=dict(arrowstyle="->", color="#4F79A1", lw=0.95), zorder=6,
            )

        ax.set_xlim(15.0, 104.0)
        ax.set_ylim(0.0, ylim_p)
        ax.set_xlabel("Active Partition Selectivity (% of 65.27M POIs)")
        ax.set_ylabel("Query Latency (ms)")
        ax.set_title("Predicate-Partitioned Filtering (CN-POI × Counties)", pad=30)
        ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=8.0)
        ax.grid(True, alpha=0.5, zorder=0)

        if sub_g:
            ax_top_k = ax.twiny()
            ax_top_k.spines["right"].set_visible(False)
            ax_top_k.set_xlim(ax.get_xlim())
            top_x = [xg[i] for i in range(len(ks)) if ks[i] != 16]
            top_l = [f"k={ks[i]}" for i in range(len(ks)) if ks[i] != 16]
            ax_top_k.set_xticks(top_x)
            ax_top_k.set_xticklabels(top_l, fontsize=8.1, color="#334155")
            ax_top_k.set_xlabel("Active Partition Shards k (of 24; k=16 at 96.7%)", fontsize=8.8, color="#475569", labelpad=5)
            ax_top_k.tick_params(axis="x", pad=2, length=3)

        fig.savefig(figs_dir / "fig_predicate_selectivity.pdf", bbox_inches="tight", pad_inches=0.04, dpi=300)
        plt.close(fig)

    # -------------------------------------------------------------------------
    # 4. Geometry Sweeps (with GPU-QT-PIP + Shaded Gap + Dynamic MAPE Insets)
    # -------------------------------------------------------------------------
    geom_rows = _load_jsonl(abl_dir / "ablation_geometry.jsonl")
    if geom_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.45), gridspec_kw={"wspace": 0.24})
        handles, labels = [], []
        has_gqt = any(r.get("method") == "gpu_quadtree_pip" for r in geom_rows)
        g_methods = [("exacover_gpu", "o"), ("exacover_cpu", "s")]
        if has_gqt:
            g_methods.append(("gpu_quadtree_pip", "X"))
        g_methods.extend([("naive_gpu", "^"), ("rasterjoin_R2048", "D")])

        for ax, stype, xlabel, title in (
            (ax1, "area", r"Polygon Area ($\mathrm{km}^2$)", "(a) Selectivity / Area Sweep (200 Polygons)"),
            (ax2, "verts", r"Polygon Vertices $|V|$", "(b) Vertex Complexity Sweep (50 Polygons)"),
        ):
            series_data = {}
            all_y_ax = []
            for mkey, marker in g_methods:
                sub = sorted(
                    [r for r in geom_rows if r.get("sweep_type") == stype and r.get("method") == mkey],
                    key=lambda x: x["sweep_param"],
                )
                if sub:
                    col, lab = PALETTE[mkey]
                    xs_v = [r["sweep_param"] for r in sub]
                    ys_v = [r["timing"]["median_ms"] for r in sub]
                    all_y_ax.extend(ys_v)
                    series_data[mkey] = (xs_v, ys_v, sub)
                    (ln,) = ax.plot(xs_v, ys_v, marker=marker, ms=4.5, lw=1.8, color=col, label=lab, zorder=4)
                    if stype == "area":
                        handles.append(ln)
                        labels.append(lab)

            cmp_key = "gpu_quadtree_pip" if (stype == "area" and "gpu_quadtree_pip" in series_data) else "naive_gpu"
            if stype == "area" and "exacover_gpu" in series_data and cmp_key in series_data:
                xa, y_ex, _ = series_data["exacover_gpu"]
                _, y_cmp, _ = series_data[cmp_key]
                ax.fill_between(xa, y_ex, y_cmp, color="#B36449", alpha=0.09, zorder=1)
                sp_max = y_cmp[-1] / max(y_ex[-1], 1e-6)
                cmp_lbl = "GPU-QT-PIP" if cmp_key == "gpu_quadtree_pip" else "Naive-GPU"
                xy_t = (1.6e2, max(y_cmp[-1] * 1.45, y_ex[-1] * 2.2)) if max(all_y_ax) < 800 else (1.4e2, min(max(all_y_ax) * 0.28, y_ex[-1] * 3.0))
                ax.annotate(
                    f"{sp_max:.2f}× vs {cmp_lbl}\n(O(1) interior)",
                    xy=(xa[-1], y_ex[-1]), xytext=xy_t,
                    fontsize=8.1, fontweight="bold", color="#224B75",
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#224B75", lw=0.75),
                    arrowprops=dict(arrowstyle="->", color="#224B75", lw=0.95), zorder=6,
                )

            ax.set_xscale("log")
            ax.set_yscale("log")
            if all_y_ax:
                ax.set_ylim(max(0.25, min(all_y_ax) * 0.55), max(all_y_ax) * 2.8)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Query Latency (ms, log scale)")
            ax.set_title(title, pad=20)
            ax.grid(True, alpha=0.5, zorder=0)

            if "rasterjoin_R2048" in series_data:
                xs_r, _, sub_r = series_data["rasterjoin_R2048"]
                mapes = [float((r.get("exactness") or {}).get("mape_count_pct", 0.0)) for r in sub_r]
                axin = ax.inset_axes([0.09, 0.56, 0.42, 0.35] if stype == "area" else [0.09, 0.27, 0.44, 0.30])
                axin.patch.set_facecolor("#FAF7F4")
                axin.patch.set_alpha(0.97)
                axin.plot(xs_r, mapes, marker="D", ms=2.8, lw=1.3, color="#826C5E", label="RasterJoin")
                axin.axhline(0.0, color="#224B75", lw=1.2, ls="-", label="ExaCover (0%)")
                axin.set_xscale("log")
                m_top = max(mapes) if mapes else 20.0
                axin.set_ylim(-max(2.0, m_top * 0.08), m_top * 1.25)
                axin.set_title("Count MAPE (%)", fontsize=8.0, fontweight="bold", pad=2.5, color="#5D4B40")
                axin.tick_params(labelsize=7.1, pad=1)
                axin.grid(True, alpha=0.4)
                axin.spines["top"].set_visible(False)
                axin.spines["right"].set_visible(False)
                if stype == "area":
                    axin.text(xs_r[len(xs_r) // 4], m_top * 0.90, f"{mapes[0]:.1f}% @ 1 km²", fontsize=7.3, fontweight="bold", color="#5D4B40")
                else:
                    axin.text(xs_r[0], m_top * 1.07, f"{min(mapes):.1f}–{max(mapes):.1f}% vs 0.0%", fontsize=7.2, fontweight="bold", color="#5D4B40")

        ex_v = sorted([r for r in geom_rows if r.get("sweep_type") == "verts" and r.get("method") == "exacover_gpu"], key=lambda x: x["sweep_param"])
        cmp_v = sorted([r for r in geom_rows if r.get("sweep_type") == "verts" and r.get("method") == ("gpu_quadtree_pip" if has_gqt else "naive_gpu")], key=lambda x: x["sweep_param"])
        if ex_v:
            sp_v = (cmp_v[-1]["timing"]["median_ms"] / ex_v[-1]["timing"]["median_ms"]) if cmp_v else 0.0
            extra_v = f"\n({sp_v:.1f}× vs {'QT' if has_gqt else 'Naive'} @ 4096)" if sp_v >= 1.0 else "\n(0% boundary drift)"
            y_pos_v = 3.2 if sp_v >= 1.0 else (ex_v[-1]["timing"]["median_ms"] * 2.2)
            ax2.annotate(
                f"{ex_v[-1]['timing']['median_ms']/ex_v[0]['timing']['median_ms']:.2f}× over 512× |V|{extra_v}",
                xy=(ex_v[-1]["sweep_param"], ex_v[-1]["timing"]["median_ms"]),
                xytext=(340.0, y_pos_v),
                fontsize=8.0, fontweight="bold", color="#224B75",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#224B75", lw=0.75),
                arrowprops=dict(arrowstyle="->", color="#224B75", lw=0.95, connectionstyle="arc3,rad=0.22"), zorder=6,
            )

        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=len(labels), frameon=False, fontsize=8.8)
        fig.savefig(figs_dir / "fig_geometry_sweeps.pdf", bbox_inches="tight", pad_inches=0.04, dpi=300)
        plt.close(fig)

    # -------------------------------------------------------------------------
    # 5. VRAM Budget & Hybrid Streaming (with Dynamic Admission & Metrics)
    # -------------------------------------------------------------------------
    vram_rows = _load_jsonl(abl_dir / "ablation_vram_budget.jsonl")
    if vram_rows:
        lr_doc = {}
        for lr_p in (abl_dir / "layout_report.json", results_root / "colab_A100" / "v5" / "layout_report.json", results_root / "colab_A100" / "layout_report.json", results_root / "local_5070ti" / "layout_report.json"):
            if lr_p.exists():
                lr_doc.update(json.loads(lr_p.read_text(encoding="utf-8")).get("layouts") or {})
        dsets = [d for d in ("cn_buildings", "nyc_taxi") if any(r["dataset"] == d for r in vram_rows)]
        for r in vram_rows:
            if r["dataset"] not in dsets:
                dsets.append(r["dataset"])

        fig_w = 5.85 if len(dsets) == 1 else 5.3 * len(dsets)
        fig, axes = plt.subplots(1, len(dsets), figsize=(fig_w, 3.25), squeeze=False, gridspec_kw={"wspace": 0.38})
        meta_titles = (
            {"cn_buildings": "D2: CN-Bldg (16.67 GiB Index, Out-of-Core)", "nyc_taxi": "D3: NYC-Taxi (25.10 GiB Index, Out-of-Core)"}
            if len(dsets) == 1
            else {"cn_buildings": "(a) D2: CN-Bldg (16.67 GiB Index)", "nyc_taxi": "(b) D3: NYC-Taxi (25.10 GiB Index)"}
        )
        for j, dname in enumerate(dsets):
            ax = axes[0, j]
            sub_all = [r for r in vram_rows if r["dataset"] == dname]
            budgets = sorted({int(r["gpu_budget_mb"]) for r in sub_all})

            ax_b = ax.twinx()
            ax_b.spines["top"].set_visible(False)
            gpu_sub = sorted([r for r in sub_all if r["backend"] == "gpu"], key=lambda x: x["gpu_budget_mb"])
            hyb_sub = sorted([r for r in sub_all if r["backend"] == "hybrid"], key=lambda x: x["gpu_budget_mb"])
            batches = [int(r["stats"].get("n_stream_batches", 0)) for r in gpu_sub]
            bar_w = [b * 0.28 for b in budgets]
            ax_b.bar(budgets, batches, width=bar_w, color="#64748B", alpha=0.22, edgecolor="#64748B", linewidth=0.45, zorder=1, label="DMA Batches")
            ax_b.set_ylim(0.0, max(batches) * 1.40 if max(batches) > 0 else 10.0)
            ax_b.set_ylabel("Pinned DMA Batches", fontsize=9.0, color="#475569")
            ax_b.tick_params(axis="y", labelsize=8.3, colors="#475569")

            thresh_mib = None
            if dname in lr_doc:
                nrows = int(lr_doc[dname]["n_total"])
                thresh_mib = (nrows * 88.0) / (0.85 * 1024 * 1024)
            xlim_lo = min(budgets) * 0.70
            xlim_hi = max(budgets) * 1.65
            has_split_thresh = thresh_mib is not None and (min(budgets) < thresh_mib < max(budgets))
            if has_split_thresh:
                ax.axvspan(xlim_lo, thresh_mib, facecolor="#FAF4F1", alpha=0.78, zorder=0)
                ax.axvspan(thresh_mib, xlim_hi, facecolor="#F3F6FA", alpha=0.82, zorder=0)
                ax.axvline(thresh_mib, color="#475569", ls="--", lw=1.2, label="0.85 B Admission" if j == 0 else None, zorder=2)
            else:
                ax.axvspan(xlim_lo, xlim_hi, facecolor="#FAF4F1", alpha=0.65, zorder=0)

            for bk, col, lab, mk in (
                ("gpu", "#224B75", "GPU Resident / Streaming", "o"),
                ("hybrid", "#3B7A71", "Hybrid CPU+GPU Co-Run", "s"),
            ):
                sub = sorted([r for r in sub_all if r["backend"] == bk], key=lambda x: x["gpu_budget_mb"])
                if sub:
                    ax.plot([r["gpu_budget_mb"] for r in sub], [r["timing"]["median_ms"] for r in sub],
                            marker=mk, ms=4.6, lw=1.9, color=col, label=lab, zorder=5)

            ymax = max(r["timing"]["median_ms"] for r in sub_all)
            ax.set_ylim(0.0, ymax * 1.28)
            if has_split_thresh:
                ax.text(thresh_mib * 0.78, ymax * 1.18, "Streaming / Hybrid ←", ha="right", va="top", fontsize=7.9, fontweight="bold", color="#82422C")
                res_lbl = "→ Resident\n(0 evictions)" if dname == "nyc_taxi" else "→ Resident\n(0 evict)"
                ax.text(thresh_mib * 1.12, ymax * 1.18, res_lbl, ha="left", va="top", fontsize=7.7, fontweight="bold", color="#224B75")
            elif thresh_mib is not None:
                ax.text(0.50, 0.96, f"All B ≤ {thresh_mib / 1024:.1f}G 0.85B cap (OOC Mode · 0 Evict)",
                        transform=ax.transAxes, ha="center", va="top", fontsize=7.9, fontweight="bold", color="#82422C")

            # Dynamically compute OOC H2D reduction and latency gain/drift
            ooc_g = [r for r in gpu_sub if r["stats"].get("backend_used") == "gpu_streaming"]
            ooc_h = [r for r in hyb_sub if r["stats"].get("backend_used") == "hybrid"]
            notes = []
            if ooc_g and ooc_h:
                h2d_g = float(np.median([r["stats"]["h2d_bytes"] for r in ooc_g]))
                h2d_h = float(np.median([r["stats"]["h2d_bytes"] for r in ooc_h]))
                if h2d_g > 0:
                    notes.append(f"−{(h2d_g - h2d_h) / h2d_g * 100:.1f}% H2D")
                med_g = float(np.median([r["timing"]["median_ms"] for r in ooc_g]))
                med_h = float(np.median([r["timing"]["median_ms"] for r in ooc_h]))
                if med_g > 0 and med_h < med_g:
                    notes.append(f"{med_g / med_h:.2f}× Hyb speedup")
            if ooc_g:
                t_ooc = [r["timing"]["median_ms"] for r in ooc_g]
                drift_pct = (max(t_ooc) - min(t_ooc)) / max(min(t_ooc), 1e-6) * 100.0
                span_b = max(r["gpu_budget_mb"] for r in ooc_g) // max(min(r["gpu_budget_mb"] for r in ooc_g), 1)
                notes.append(f"{drift_pct:.1f}% range/{span_b}× B")
            if notes:
                ax.text(
                    0.04, 0.16, " · ".join(notes),
                    transform=ax.transAxes, fontsize=7.9, fontweight="bold", color="#26544D",
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#3B7A71", lw=0.75, alpha=0.94),
                    zorder=6,
                )

            ax.set_xscale("log", base=2)
            ax.set_xlim(xlim_lo, xlim_hi)
            ax.set_xticks(budgets)
            ax.set_xticklabels([f"{b // 1024}G" if b >= 1024 else f"{b}M" for b in budgets], fontsize=8.2, rotation=28, ha="right")
            ax.set_xlabel("Configured GPU VRAM Budget B")
            ax.set_ylabel("Query Latency (ms)")
            ax.set_title(meta_titles.get(dname, dname), pad=20)
            ax.grid(True, alpha=0.45, zorder=1)
            ax.set_zorder(ax_b.get_zorder() + 1)
            ax.patch.set_visible(False)

        h1, l1 = axes[0, 0].get_legend_handles_labels()
        hb = Rectangle((0, 0), 1, 1, facecolor="#94A3B8", alpha=0.35, edgecolor="none")
        fig.legend(h1 + [hb], l1 + ["DMA Batches (right axis)"], loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=4, frameon=False, fontsize=8.9)
        fig.savefig(figs_dir / "fig_vram_budget_hybrid.pdf", bbox_inches="tight", pad_inches=0.04, dpi=300)
        plt.close(fig)

    # -------------------------------------------------------------------------
    # 6. 1B Scaling (Sub-Curves + Dynamic Throughput + GiB Footprints)
    # -------------------------------------------------------------------------
    sc_rows = _load_jsonl(abl_dir / "ablation_scale_1b.jsonl")
    if sc_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.20), gridspec_kw={"wspace": 0.26})
        sub_g = sorted([r for r in sc_rows if r["backend"] == "gpu"], key=lambda x: x["n_pts"])
        sub_h = sorted([r for r in sc_rows if r["backend"] == "hybrid"], key=lambda x: x["n_pts"])

        if sub_g:
            xs = np.array([r["n_pts"] / 1e6 for r in sub_g])
            ys = np.array([r["timing"]["median_ms"] for r in sub_g])
            phs = np.array([_extract_phases(r) for r in sub_g])

            ax1.plot(xs, ys[0] * (xs / xs[0]), ls=":", lw=1.0, color="#94A3B8", label="O(N) linear slope", zorder=1)
            ax1.plot(xs, ys[0] * np.sqrt(xs / xs[0]), ls="-.", lw=1.0, color="#64748B", label=r"$O(\sqrt{N})$ slope", zorder=1)

            ax1.plot(xs, phs[:, 0], ls="--", lw=1.2, marker="^", ms=3.5, color=PHASE_COLORS["cover"], label="GPU: DP Cover", zorder=3)
            ax1.plot(xs, phs[:, 2], ls="--", lw=1.2, marker="v", ms=3.5, color=PHASE_COLORS["boundary"], label="GPU: Boundary CSR", zorder=3)
            ax1.plot(xs, ys, marker="o", ms=5.2, lw=2.1, color="#224B75", label="ExaCover-GPU (Total)", zorder=5)

            ax1.annotate(
                f"{ys[-1]:.2f} ms @ 1B\n({ys[-1]/ys[0]:.2f}× for {xs[-1]/xs[0]:.0f}× pts)",
                xy=(xs[-1], ys[-1]), xytext=(380.0, 215.0),
                fontsize=8.2, fontweight="bold", color="#224B75",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#224B75", lw=0.75),
                arrowprops=dict(arrowstyle="->", color="#224B75", lw=0.95), zorder=6,
            )

        if sub_h:
            xh = np.array([r["n_pts"] / 1e6 for r in sub_h])
            yh = np.array([r["timing"]["median_ms"] for r in sub_h])
            ax1.plot(xh, yh, marker="s", ms=4.8, lw=1.9, color="#3B7A71", label="ExaCover-Hybrid (256M)", zorder=4)

        ax1.set_xscale("log")
        ax1.set_yscale("log")
        ax1.set_ylim(8.0, 2200.0)
        ax1.set_xlabel("Dataset Size (Millions of Points)")
        ax1.set_ylabel("Query Latency (ms, log scale)")
        ax1.set_title("(a) Sub-Linear Query Scaling (10M → 1B Points)", pad=44)
        ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, frameon=False, fontsize=7.8, columnspacing=0.48, handletextpad=0.30)
        ax1.grid(True, alpha=0.5, zorder=0)

        if sub_g:
            xb = np.array([r["n_pts"] / 1e6 for r in sub_g])
            yb = np.array([r["build_s"] for r in sub_g])
            gibs = [r["index_bytes"] / (1024 ** 3) for r in sub_g]
            rate_mpts_s = float(xb[-1] / max(yb[-1], 1e-6))
            ax2.plot(xb, yb, marker="D", ms=5.0, lw=2.0, color="#B36449", label="Index Build Time (s)", zorder=4)
            ax2.plot(xb, xb / rate_mpts_s, ls="--", lw=1.0, color="#64748B", label=f"Linear (~{rate_mpts_s:.2f}M pts/s)", zorder=2)

            offsets = [(12, 16), (20, -16), (-26, 16), (26, -16), (30, -18), (-48, 4)]
            for idx_b, (xv, yv, gb) in enumerate(zip(xb, yb, gibs)):
                dx_o, dy_o = offsets[idx_b % len(offsets)]
                ax2.annotate(
                    f"{gb:.2f} GiB" if gb < 10.0 else f"{gb:.1f} GiB",
                    xy=(xv, yv), xytext=(dx_o, dy_o), textcoords="offset points",
                    ha="center", va="center", fontsize=7.8, fontweight="bold", color="#82422C",
                    bbox=dict(boxstyle="round,pad=0.14", fc="#FAF4F1", ec="#B36449", lw=0.60),
                    arrowprops=dict(arrowstyle="-", color="#B36449", lw=0.60),
                    zorder=5,
                )

            ax2.text(
                0.04, 0.90, f"1B Build: {yb[-1]:.0f} s · Peak Host RAM < 6 GiB",
                transform=ax2.transAxes, fontsize=8.3, fontweight="bold", color="#1E293B",
                bbox=dict(boxstyle="round,pad=0.18", fc="#F7F9FB", ec="#94A3B8", lw=0.75),
            )

        ax2.set_xscale("log")
        ax2.set_yscale("log")
        ax2.set_ylim(7.0, 2100.0)
        ax2.set_xlabel("Dataset Size (Millions of Points)")
        ax2.set_ylabel("Offline Layout Build Time (s, log scale)")
        ax2.set_title("(b) Bounded-Memory Index Build & Footprint", pad=44)
        ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.4)
        ax2.grid(True, alpha=0.5, zorder=0)

        fig.savefig(figs_dir / "fig_scale_1b.pdf", bbox_inches="tight", pad_inches=0.04, dpi=300)
        plt.close(fig)


def generate_cross_gpu(results_root: Path, figs_dir: Path, tables_dir: Path) -> None:
    _, rows_a = _load_merged_platform_rows(results_root, "colab_A100")
    _, rows_r = _load_merged_platform_rows(results_root, "local_5070ti")
    if rows_a and rows_r:
        shared_wls = [
            "d1_poi_x_cn_counties",
            "d1_poi_x_cn_rail_500m",
            "d1_poi_x_cn_voronoi_100k",
            "d1_poi_x_bus_buffers_100k",
            "d2_bldg_x_cn_counties",
            "d2_bldg_x_cn_rail_500m",
            "d2_bldg_x_bus_buffers_100k",
        ]
        by_a = defaultdict(dict)
        by_r = defaultdict(dict)
        for rec in rows_a:
            by_a[rec["workload"]][rec["method"]] = rec
        for rec in rows_r:
            by_r[rec["workload"]][rec["method"]] = rec

        tlines = [
            r"\begin{table*}[t]",
            r"  \caption{Cross-GPU portability across all 7 shared D1--D2 workloads (median ms; $0\%$ count error everywhere): NVIDIA A100-40GB (v6.1, 1:2 FP64, 32\,GiB GPU; v5 512\,MiB OOC) vs.\ NVIDIA RTX 5070 Ti (v6.1, 1:64 FP64, 8\,GiB GPU / 512\,MiB OOC). Bold highlights the fastest \ExaCover{} variant per GPU and speedups over \texttt{GPU-QT-PIP}.}",
            r"  \label{tab:hardware_portability}",
            r"  \centering",
            r"  \scriptsize",
            r"  \setlength{\tabcolsep}{4.0pt}",
            r"  \begin{tabular}{l rrrr rrrr}",
            r"    \toprule",
            r"    & \multicolumn{4}{c}{\textbf{Platform A: A100-40GB (32G GPU / 512M OOC)}} & \multicolumn{4}{c}{\textbf{Platform B: RTX 5070 Ti (8G GPU / 512M OOC)}} \\",
            r"    \cmidrule(lr){2-5} \cmidrule(lr){6-9}",
            r"    Workload & Exa-GPU & Exa-Hyb$^{\diamond}$ & GPU-QT & Spd vs.\ QT & Exa-GPU & Exa-Hyb$^{\diamond}$ & GPU-QT & Spd vs.\ QT \\",
            r"    \midrule",
        ]
        a_gpus, a_qts, r_gpus, r_hybs, r_qts = [], [], [], [], []
        for w in shared_wls:
            ma, mr = by_a[w], by_r[w]
            ag = float(ma["exacover_gpu"]["timing"]["median_ms"])
            ah = float(ma["exacover_hybrid"]["timing"]["median_ms"])
            aq = float(ma["gpu_quadtree_pip"]["timing"]["median_ms"])
            asp = aq / min(ag, ah)
            rg = float(mr["exacover_gpu"]["timing"]["median_ms"])
            rh = float(mr["exacover_hybrid"]["timing"]["median_ms"])
            rq = float(mr["gpu_quadtree_pip"]["timing"]["median_ms"])
            rsp = rq / min(rg, rh)
            a_gpus.append(ag); a_qts.append(aq)
            r_gpus.append(rg); r_hybs.append(rh); r_qts.append(rq)

            ag_s = f"\\textbf{{{ag:,.1f}}}" if ag <= ah else f"{ag:,.1f}"
            ah_s = f"\\textbf{{{ah:,.1f}}}" if ah < ag else f"{ah:,.1f}"
            rg_s = f"\\textbf{{{rg:,.1f}}}" if rg <= rh else f"{rg:,.1f}"
            rh_s = f"\\textbf{{{rh:,.1f}}}" if rh < rg else f"{rh:,.1f}"
            asp_s = f"\\textbf{{{asp:.2f}$\\times$}}" if asp >= 1.0 else f"{asp:.2f}$\\times$"
            rsp_s = f"\\textbf{{{rsp:.2f}$\\times$}}" if rsp >= 1.0 else f"{rsp:.2f}$\\times$"
            wl_lbl = WORKLOAD_SHORT.get(w, w)
            tlines.append(f"    {wl_lbl} & {ag_s} & {ah_s} & {aq:,.1f} & {asp_s} & {rg_s} & {rh_s} & {rq:,.1f} & {rsp_s} \\\\")

        tlines.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table*}"])
        tables_dir.mkdir(parents=True, exist_ok=True)
        (tables_dir / "tab_hardware_portability.tex").write_text("\n".join(tlines) + "\n", encoding="utf-8")

        _setup_plt()
        fig, ax = plt.subplots(figsize=(9.2, 3.35))
        x = np.arange(len(shared_wls))
        width = 0.19
        series = [
            ("A100 Exa-GPU", a_gpus, "#224B75", None),
            ("A100 GPU-QT-PIP", a_qts, "#5A6E8C", "--"),
            ("5070 Ti Exa-GPU", r_gpus, "#3B7A71", None),
            ("5070 Ti Exa-Hyb", r_hybs, "#4F79A1", "//"),
            ("5070 Ti GPU-QT-PIP", r_qts, "#B36449", ".."),
        ]
        for idx_s, (lbl, vals, col, hch) in enumerate(series):
            ax.bar(x + (idx_s - 2.0) * width, vals, width=width * 0.90, color=col, hatch=hch, edgecolor="white", lw=0.45, label=lbl, zorder=3)
        ax.set_yscale("log")
        ax.set_ylim(10.0, max(max(r_qts), max(a_gpus)) * 2.4)
        ax.set_xticks(x)
        ax.set_xticklabels([WORKLOAD_XTICK.get(w, w) for w in shared_wls], fontsize=8.4)
        ax.set_ylabel("Query Latency (ms, log scale)")
        ax.set_title("Cross-GPU Portability: A100 (1:2 FP64) vs. RTX 5070 Ti (1:64 FP64)", pad=22)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=5, frameon=False, fontsize=8.0, columnspacing=0.65)
        ax.grid(axis="y", alpha=0.5, zorder=0)
        fig.savefig(figs_dir / "fig_cross_gpu.pdf", bbox_inches="tight", pad_inches=0.04, dpi=300)
        plt.close(fig)
        return

    plats = []
    for p, fn in (
        ("colab_A100", "main_benchmarks.jsonl"),
        ("colab_L4", "main_benchmarks.jsonl"),
        ("colab_T4", "main_benchmarks.jsonl"),
        ("local_5070ti/v5", "main_benchmarks.jsonl"),
        ("local_5070ti", "phase2.jsonl"),
    ):
        f = results_root / p / fn
        if f.exists():
            plats.append((p, _load_jsonl(f)))
    if len(plats) < 2:
        return
    common_wls = ("d1_poi_x_cn_counties", "d1_poi_x_bus_buffers_100k", "d2_bldg_x_cn_counties", "d3_nyc_x_tracts")
    _setup_plt()
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    x = np.arange(len(common_wls))
    width = 0.8 / len(plats)
    tlines = [
        r"\begin{table}[t]",
        r"  \caption{Cross-GPU portability of ExaCover-GPU latency (median ms).}",
        r"  \label{tab:hardware_portability}",
        r"  \centering\small",
        "  \\begin{tabular}{l " + "r " * len(plats) + "}",
        r"    \toprule",
        "    Workload & " + " & ".join(p.replace("_", "\\_") for p, _ in plats) + r" \\",
        r"    \midrule",
    ]
    for i, (pname, rows) in enumerate(plats):
        ys = []
        for w in common_wls:
            match = next((r for r in rows if r["workload"] == w and r["method"] == "exacover_gpu"), None)
            ys.append(match["timing"]["median_ms"] if match else np.nan)
        ax.bar(x + (i - (len(plats) - 1) / 2.0) * width, ys, width=width * 0.9, label=pname)
    for w in common_wls:
        row_vals = []
        for _, rows in plats:
            match = next((r for r in rows if r["workload"] == w and r["method"] == "exacover_gpu"), None)
            row_vals.append(f"{match['timing']['median_ms']:,.1f}" if match else "--")
        tlines.append(f"    \\texttt{{{w.replace('_', '\\_')}}} & " + " & ".join(row_vals) + r" \\")
    tlines.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table}"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "tab_hardware_portability.tex").write_text("\n".join(tlines) + "\n", encoding="utf-8")

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([w.replace("_", "\n") for w in common_wls], fontsize=7.2)
    ax.set_ylabel("ExaCover-GPU Latency (ms)")
    ax.set_title("Cross-GPU Portability")
    ax.legend()
    ax.grid(axis="y", ls=":", alpha=0.4)
    fig.savefig(figs_dir / "fig_cross_gpu.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--paper-dir", default="paper")
    ap.add_argument("--primary-platform", default="auto", help="auto, colab_A100, local_5070ti/v5, etc.")
    ap.add_argument("--out-figs-dir", default=None, help="Optional override directory for generated PDFs")
    ap.add_argument("--out-tables-dir", default=None, help="Optional override directory for generated TeX tables")
    args = ap.parse_args()

    res_root = Path(args.results_root)
    paper_dir = Path(args.paper_dir)
    figs_dir = Path(args.out_figs_dir) if args.out_figs_dir else (paper_dir / "figures")
    tables_dir = Path(args.out_tables_dir) if args.out_tables_dir else (paper_dir / "tables")
    figs_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    ok_layout = generate_layout_table(res_root, tables_dir)
    ok_calib = generate_cost_calib_table(res_root, tables_dir, primary_platform=args.primary_platform)
    ok_main = generate_main_outputs(res_root, figs_dir, tables_dir, primary_platform=args.primary_platform)
    generate_ablations(res_root, figs_dir, tables_dir, primary_platform=args.primary_platform)
    generate_cross_gpu(res_root, figs_dir, tables_dir)
    print(f"plot_paper_figures done (layout_table={ok_layout}, calib_table={ok_calib}, main_outputs={ok_main})", flush=True)


if __name__ == "__main__":
    main()
