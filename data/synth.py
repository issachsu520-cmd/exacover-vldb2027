"""Synthetic query polygon generator with controlled area and vertex complexity."""

import math
import os
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely


def generate_polygons(
    centers_lng: np.ndarray,
    centers_lat: np.ndarray,
    area_km2: float,
    n_vertices: int,
    concave_amp: float = 0.25,
    hole_frac: float = 0.0,
    seed: int = 123,
) -> np.ndarray:
    """Generate controlled-area, controlled-vertex star/concave polygons centered at (lng, lat)."""
    rng = np.random.default_rng(seed)
    n = len(centers_lng)
    base_r_m = math.sqrt(area_km2 * 1e6 / math.pi)
    angles = np.linspace(0.0, 2.0 * math.pi, n_vertices, endpoint=False)

    polys = np.empty(n, dtype=object)
    for i in range(n):
        lat_rad = math.radians(centers_lat[i])
        m_lat = 111132.92 - 559.82 * math.cos(2 * lat_rad)
        m_lon = 111412.84 * math.cos(lat_rad)
        # Star perturbation preserving mean radius roughly
        if concave_amp > 0:
            harmonics = rng.uniform(0.0, 2.0 * math.pi, 3)
            mod = 1.0 + concave_amp * (
                0.5 * np.sin(3 * angles + harmonics[0])
                + 0.3 * np.sin(5 * angles + harmonics[1])
                + 0.2 * np.sin(9 * angles + harmonics[2])
            )
            mod = np.clip(mod, 0.3, 1.8)
        else:
            mod = np.ones(n_vertices)
        rs = base_r_m * mod
        xs = centers_lng[i] + (rs * np.cos(angles)) / m_lon
        ys = centers_lat[i] + (rs * np.sin(angles)) / m_lat
        shell = np.column_stack([np.append(xs, xs[0]), np.append(ys, ys[0])])
        if hole_frac > 0:
            hr = rs * math.sqrt(hole_frac)
            hx = centers_lng[i] + (hr * np.cos(angles[::-1])) / m_lon
            hy = centers_lat[i] + (hr * np.sin(angles[::-1])) / m_lat
            hole = np.column_stack([np.append(hx, hx[0]), np.append(hy, hy[0])])
            p = shapely.polygons(shell, holes=[hole])
        else:
            p = shapely.polygons(shell)
        if not shapely.is_valid(p):
            p = shapely.make_valid(p)
        polys[i] = p
    return polys


def save_synthetic_suite(out_dir: str, seed: int = 123) -> None:
    """Save standard selectivity & vertex-complexity sweeps over mainland China."""
    rng = np.random.default_rng(seed)
    import os
    os.makedirs(out_dir, exist_ok=True)
    # Sample 200 centers in dense eastern/central China (102..122 E, 22..41 N)
    cx = rng.uniform(104.0, 121.0, 200)
    cy = rng.uniform(23.0, 40.5, 200)

    for area in [1.0, 10.0, 100.0, 1000.0, 10_000.0, 100_000.0]:
        polys = generate_polygons(cx, cy, area_km2=area, n_vertices=64, concave_amp=0.25, seed=seed)
        _write(polys, f"{out_dir}/synth_area_{int(area)}km2_v64.parquet", area)

    for nv in [8, 32, 128, 512, 2048, 4096]:
        polys = generate_polygons(cx[:50], cy[:50], area_km2=100.0, n_vertices=nv, concave_amp=0.3, seed=seed)
        _write(polys, f"{out_dir}/synth_verts_{nv}_a100.parquet", 100.0)


def _write(polys: np.ndarray, path: str, nominal_area: float) -> None:
    bounds = shapely.bounds(polys)
    n_verts = np.array([shapely.get_num_coordinates(p) for p in polys], dtype=np.int32)
    wkb = shapely.to_wkb(polys, hex=False, flavor="iso")
    n = len(polys)
    table = pa.table({
        "poly_id": pa.array(np.arange(n, dtype=np.int32)),
        "name": pa.array([f"synth_{i}" for i in range(n)], type=pa.string()),
        "code": pa.array([""] * n, type=pa.string()),
        "minx": pa.array(bounds[:, 0], type=pa.float64()),
        "miny": pa.array(bounds[:, 1], type=pa.float64()),
        "maxx": pa.array(bounds[:, 2], type=pa.float64()),
        "maxy": pa.array(bounds[:, 3], type=pa.float64()),
        "n_vertices": pa.array(n_verts, type=pa.int32()),
        "area_km2": pa.array(np.full(n, nominal_area, dtype=np.float64())),
        "wkb": pa.array(list(wkb), type=pa.binary()),
    })
    pq.write_table(table, path, compression="zstd")
    print(f"Wrote {os.path.basename(path)}: {n} polygons")
