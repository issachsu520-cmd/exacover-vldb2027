# ExaCover: Exact High-Throughput Spatial Aggregation via Data-Aware Quadtree Covering and Shared-CSR Local-Edge Parity

Artifact repository accompanying **PVLDB Vol. 20 / VLDB 2027**.

## What Is New in v6.1

- **GPU-Native `ExaDirTree` Covering (`exacover/gpu_cover.py`)**: Lockstep warp early-exit fused with $O(1)$ `int64` interior prefix subtraction (`8.55×–357.81×` faster covering/end-to-end vs. Host-DP on resident workloads).
- **Compact Prefix-Derived VRAM Layout (`exacover/engine.py`)**: Reconstructs boundary values on the fly via $v_a[r] = P_a[r+1] - P_a[r]$ (`16 + 8|A| + 8|A_sq|` bytes/row), saving **45.5%** GPU memory (fitting 336.88M NYC Taxi points into **15.06 GiB** instead of 27.61 GiB).
- **Cost-Based Execution Router**: Admits prefix-derived resident workloads to `gpu_native` covering (`<= 0.85 B`) and routes out-of-core (OOC) workloads to PCIe-calibrated Host-DP + 2-slot async hybrid streaming.
- **Cooperative 128-Thread Shared-CSR (`exacover/gpu_cover.py`, `exacover/refine_gpu.py`)**: Adds block-wide `__syncthreads_count` skip/hit ballots, `s_attr_warp` warp reductions, and cost-calibrated `direct_edge_thresh` (`96` on A100 vs. `24` on 1:64 FP64 consumer GPUs).
- **Dual-Platform Exact Sweeps (`max_abs_count_diff == 0`)**: Sweeps **10/10** workloads on NVIDIA A100 (`14.0–181.4 ms`, `1.08×–9.01×` vs. `GPU-QT-PIP`, `179.1×–4,788.8×` vs. extrapolated `DuckDB*`) and **7/7** shared workloads on NVIDIA RTX 5070 Ti (`1.01×–8.67×` vs. `GPU-QT-PIP`).

## Repository Structure

- `exacover/`: Core CPU/GPU engine (`encode.py`, `layout.py`, `cover.py`, `cover_batch.py`, `gpu_cover.py`, `refine_cpu.py`, `refine_gpu.py`, `engine.py`, `costmodel.py`)
- `baselines/`: Fair compiled & CPU baselines (`gpu_quadtree_pip.py`, `naive_gpu.py`, `geoblocks.py`, `rasterjoin.py`, `duckdb_spatial.py`, `geopandas_sjoin.py`)
- `data/`: Public NYC Taxi TLC ingestion (`ingest_nyc.py`), synthetic generator (`synth.py`), and layout builders (`build_layouts.py`)
- `bench/`: Benchmark runner (`runner.py`), ablation suites (`ablations.py`), paper architecture & figure/table generators (`plot_architecture.py`, `plot_paper_figures.py`), and Colab YAML configs (`configs/`)
- `colab/`: Colab A100 verification notebooks (`ExaCover_VLDB2027_Colab_v5.ipynb`, `ExaCover_VLDB2027_Colab_v6.ipynb`)
- `tests/`: Exactness & GPU-native cover unit tests against Shapely/GEOS (`pytest tests/ -v`)
- `paper/tables/`: Auto-generated LaTeX tables (`tab_layout_stats.tex`, `tab_cost_calib.tex`, `tab_main_results.tex`, `tab_hardware_portability.tex`)
- `results/`: Sanitized benchmark JSONL logs (`results/colab_A100/{v5,v6}/`, `results/local_5070ti/{v5,v6}/`)

## Quick Verification

1. Run exactness and GPU-native covering tests against Shapely ground truth (`max_abs_count_diff == 0`):

```bash
pip install -r requirements.txt
pytest tests/ -v
```

2. Regenerate all paper figures and LaTeX tables directly from verified `v5` + `v6` logs:

```bash
python -m bench.plot_architecture
python -m bench.plot_paper_figures
```

3. Reproduce public NYC Taxi & A100 benchmarks on Google Colab using `colab/ExaCover_VLDB2027_Colab_v6.ipynb` (`v6.1`) and `colab/ExaCover_VLDB2027_Colab_v5.ipynb` (ablation suites).

## Data Licensing Note

Public NYC Taxi TLC trip records and sanitized benchmark logs (`results/`) are included/supported directly. Third-party proprietary Chinese POI/building/transit shapefiles (`D1: CN-POI`, `D2: CN-Bldg`) cannot be redistributed due to vendor licensing; synthetic generators (`data/synth.py`) and public ingestion (`data/ingest_nyc.py`) reproduce all algorithmic behaviors without proprietary files.
