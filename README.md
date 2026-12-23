# ExaCover: Exact High-Throughput Spatial Aggregation via Data-Aware Quadtree Covering and Shared-CSR Local-Edge Parity

Artifact repository accompanying **PVLDB Vol. 20 / VLDB 2027**.

## Repository Structure

- `exacover/`: Core CPU/GPU engine (`encode.py`, `layout.py`, `cover.py`, `cover_batch.py`, `refine_cpu.py`, `refine_gpu.py`, `engine.py`, `costmodel.py`)
- `baselines/`: Fair compiled & CPU baselines (`gpu_quadtree_pip.py`, `naive_gpu.py`, `geoblocks.py`, `rasterjoin.py`, `duckdb_spatial.py`, `geopandas_sjoin.py`)
- `data/`: Public NYC Taxi TLC ingestion (`ingest_nyc.py`), synthetic generator (`synth.py`), and layout builders (`build_layouts.py`)
- `bench/`: Benchmark runner (`runner.py`), ablation suites (`ablations.py`), paper plot/table generator (`plot_paper_figures.py`), and A100/L4/T4 YAML configs (`configs/`)
- `colab/`: Unified Colab A100 verification notebook (`ExaCover_VLDB2027_Colab_v5.ipynb`)
- `tests/`: Exactness and correctness unit tests against Shapely/GEOS (`pytest tests/ -v`)
- `results/`: Verified benchmark JSONL logs (`results/colab_A100/v5/` and `results/local_5070ti/v5/`)

## Quick Verification

1. Run exactness & unit tests (against Shapely ground truth, asserting zero count difference):

```bash
pip install -r requirements.txt
pytest tests/ -v
```

2. Regenerate paper figures and LaTeX tables from verified `v5` logs:

```bash
python -m bench.plot_paper_figures
```

3. Reproduce public NYC Taxi & 1B-point scaling benchmarks on Google Colab (A100) using `colab/ExaCover_VLDB2027_Colab_v5.ipynb`.

## Data Licensing Note

Public NYC Taxi TLC trip records and public benchmark outputs (`results/`) are included/supported directly. Third-party proprietary Chinese POI/building/transit shapefiles (`D1: CN-POI`, `D2: CN-Bldg`) cannot be redistributed due to vendor licensing; synthetic generators (`data/synth.py`) and public ingestion (`data/ingest_nyc.py`) reproduce all algorithmic behaviors without proprietary files.
