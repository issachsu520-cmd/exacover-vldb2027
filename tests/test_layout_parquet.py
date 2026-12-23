"""Equivalence test verifying streaming build_index_from_parquet matches build_index_from_arrays identically."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from exacover.layout import build_index_from_arrays, build_index_from_parquet


def test_parquet_streaming_matches_arrays(tmp_path):
    rng = np.random.default_rng(12345)
    n = 200_000
    xs = rng.uniform(100.0, 125.0, size=n).astype(np.float64)
    ys = rng.uniform(22.0, 42.0, size=n).astype(np.float64)
    attr_f = rng.uniform(0.0, 200.0, size=n).astype(np.float32)
    attr_i = rng.integers(-1000, 5000, size=n, dtype=np.int32)
    pids = rng.integers(0, 3, size=n, dtype=np.int8)

    pq_path = tmp_path / "sample.parquet"
    tbl = pa.table({
        "x": pa.array(xs, type=pa.float64()),
        "y": pa.array(ys, type=pa.float64()),
        "attr_f": pa.array(attr_f, type=pa.float32()),
        "attr_i": pa.array(attr_i, type=pa.int32()),
        "part_id": pa.array(pids, type=pa.int8()),
    })
    pq.write_table(tbl, pq_path, row_group_size=30_000, compression="zstd")

    bbox = (99.9, 21.9, 125.1, 42.1)
    scales = {"attr_f": 100, "attr_i": 1}
    sq = ("attr_f",)

    idx_arr = build_index_from_arrays(
        tmp_path / "idx_arr",
        xs,
        ys,
        attrs={"attr_f": (attr_f, 100), "attr_i": (attr_i, 1)},
        part_ids=pids,
        bbox=bbox,
        sq_attrs=sq,
    )
    idx_pq = build_index_from_parquet(
        pq_path,
        tmp_path / "idx_pq",
        attr_specs=scales,
        part_col="part_id",
        bbox=bbox,
        sq_attrs=sq,
    )

    assert sorted(idx_arr.partitions.keys()) == sorted(idx_pq.partitions.keys())
    assert idx_arr.n_total == idx_pq.n_total == n
    for pid in idx_arr.partitions:
        pa_part = idx_arr.partitions[pid]
        pq_part = idx_pq.partitions[pid]
        assert pa_part.n_rows == pq_part.n_rows
        assert np.array_equal(pa_part.keys, pq_part.keys)
        assert np.array_equal(pa_part.x, pq_part.x)
        assert np.array_equal(pa_part.y, pq_part.y)
        assert np.array_equal(pa_part.fence_keys, pq_part.fence_keys)
        for a in ("attr_f", "attr_i"):
            assert np.array_equal(pa_part.values[a], pq_part.values[a])
            assert np.array_equal(pa_part.prefix[a], pq_part.prefix[a])
        assert np.array_equal(pa_part.prefix["attr_f_sq"], pq_part.prefix["attr_f_sq"])
