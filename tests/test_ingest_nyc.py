"""Offline unit tests for data.ingest_nyc Azure Open Datasets and CloudFront SQL builders."""

from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.ingest_nyc import (
    _build_azure_month_sql,
    _build_cloudfront_month_sql,
)

EXPECTED_SCHEMA = [
    ("x", "DOUBLE"),
    ("y", "DOUBLE"),
    ("fare_amount", "DOUBLE"),
    ("trip_distance", "DOUBLE"),
    ("total_amount", "DOUBLE"),
    ("passenger_count", "TINYINT"),
    ("hour_bucket", "TINYINT"),
    ("ym", "INTEGER"),
]


def _write_azure_sample(path: Path) -> None:
    tbl = pa.table(
        {
            "startLon": pa.array([-73.985, -75.500, -73.970, -73.960, float("nan"), -73.950], type=pa.float64()),
            "startLat": pa.array([40.748, 40.748, 40.760, 40.770, 40.750, 40.780], type=pa.float64()),
            "endLon": pa.array([-73.990, -73.980, -75.200, -73.955, -73.940, -73.930], type=pa.float64()),
            "endLat": pa.array([40.752, 40.740, 40.755, 40.765, 40.758, 40.790], type=pa.float64()),
            "fareAmount": pa.array([12.5, 10.0, 8.0, 15.0, 9.0, float("nan")], type=pa.float64()),
            "tripDistance": pa.array([2.1, 1.5, 1.2, 3.0, 1.8, 2.0], type=pa.float64()),
            "totalAmount": pa.array([15.0, 12.0, 9.5, 18.0, 11.0, 14.0], type=pa.float64()),
            "passengerCount": pa.array([255, -3, None, 2, 4, 1], type=pa.int32()),
            "tpepPickupDateTime": pa.array(
                [
                    np.datetime64("2009-01-15T08:30:00", "us"),
                    np.datetime64("2009-01-15T09:15:00", "us"),
                    np.datetime64("2009-01-15T10:00:00", "us"),
                    None,
                    np.datetime64("2009-01-15T11:45:00", "us"),
                    np.datetime64("2009-01-15T12:00:00", "us"),
                ],
                type=pa.timestamp("us"),
            ),
            "tpepDropoffDateTime": pa.array(
                [
                    np.datetime64("2009-01-15T08:45:00", "us"),
                    np.datetime64("2009-01-15T09:25:00", "us"),
                    np.datetime64("2009-01-15T10:12:00", "us"),
                    np.datetime64("2009-01-15T23:10:00", "us"),
                    np.datetime64("2009-01-15T11:55:00", "us"),
                    np.datetime64("2009-01-15T12:15:00", "us"),
                ],
                type=pa.timestamp("us"),
            ),
        }
    )
    pq.write_table(tbl, path)


def _write_cf_sample(path: Path, year: int) -> None:
    if year == 2009:
        cols = {
            "Start_Lon": [-73.985, -75.500, -73.970, -73.960, float("nan"), -73.950],
            "Start_Lat": [40.748, 40.748, 40.760, 40.770, 40.750, 40.780],
            "End_Lon": [-73.990, -73.980, -75.200, -73.955, -73.940, -73.930],
            "End_Lat": [40.752, 40.740, 40.755, 40.765, 40.758, 40.790],
            "Fare_Amt": [12.5, 10.0, 8.0, 15.0, 9.0, float("nan")],
            "Trip_Distance": [2.1, 1.5, 1.2, 3.0, 1.8, 2.0],
            "Total_Amt": [15.0, 12.0, 9.5, 18.0, 11.0, 14.0],
            "Passenger_Count": [255, -3, None, 2, 4, 1],
            "Trip_Pickup_DateTime": [
                "2009-01-15 08:30:00",
                "2009-01-15 09:15:00",
                "2009-01-15 10:00:00",
                "not-a-timestamp",
                "2009-01-15 11:45:00",
                "2009-01-15 12:00:00",
            ],
            "Trip_Dropoff_DateTime": [
                "2009-01-15 08:45:00",
                "2009-01-15 09:25:00",
                "2009-01-15 10:12:00",
                "2009-01-15 23:10:00",
                "2009-01-15 11:55:00",
                "2009-01-15 12:15:00",
            ],
        }
    else:
        cols = {
            "pickup_longitude": [-73.985, -75.500, -73.970, -73.960, float("nan"), -73.950],
            "pickup_latitude": [40.748, 40.748, 40.760, 40.770, 40.750, 40.780],
            "dropoff_longitude": [-73.990, -73.980, -75.200, -73.955, -73.940, -73.930],
            "dropoff_latitude": [40.752, 40.740, 40.755, 40.765, 40.758, 40.790],
            "fare_amount": [12.5, 10.0, 8.0, 15.0, 9.0, float("nan")],
            "trip_distance": [2.1, 1.5, 1.2, 3.0, 1.8, 2.0],
            "total_amount": [15.0, 12.0, 9.5, 18.0, 11.0, 14.0],
            "passenger_count": [255, -3, None, 2, 4, 1],
            "pickup_datetime": [
                "2010-03-15 08:30:00",
                "2010-03-15 09:15:00",
                "2010-03-15 10:00:00",
                None,
                "2010-03-15 11:45:00",
                "2010-03-15 12:00:00",
            ],
            "dropoff_datetime": [
                "2010-03-15 08:45:00",
                "2010-03-15 09:25:00",
                "2010-03-15 10:12:00",
                "2010-03-15 23:10:00",
                "2010-03-15 11:55:00",
                "2010-03-15 12:15:00",
            ],
        }
    tbl = pa.table(
        {
            k: pa.array(v, type=pa.int64() if "pass" in k.lower() else (pa.string() if "time" in k.lower() else pa.float64()))
            for k, v in cols.items()
        }
    )
    pq.write_table(tbl, path)


@pytest.mark.parametrize("kind,year,month", [("azure", 2009, 1), ("cf2009", 2009, 1), ("cf2010", 2010, 3)])
def test_nyc_sql_builders_schema_and_edge_cases(tmp_path: Path, kind: str, year: int, month: int):
    pq_file = tmp_path / f"{kind}.parquet"
    if kind == "azure":
        _write_azure_sample(pq_file)
        sql_both = _build_azure_month_sql([pq_file.as_posix()], year, month, include_dropoff=True)
        sql_pick = _build_azure_month_sql([pq_file.as_posix()], year, month, include_dropoff=False)
    else:
        _write_cf_sample(pq_file, year)
        sql_both = _build_cloudfront_month_sql(pq_file.as_posix(), year, month, include_dropoff=True)
        sql_pick = _build_cloudfront_month_sql(pq_file.as_posix(), year, month, include_dropoff=False)

    con = duckdb.connect()
    try:
        desc_both = [(c[0], c[1]) for c in con.execute(f"DESCRIBE ({sql_both})").fetchall()]
        desc_pick = [(c[0], c[1]) for c in con.execute(f"DESCRIBE ({sql_pick})").fetchall()]
        assert desc_both == EXPECTED_SCHEMA
        assert desc_pick == EXPECTED_SCHEMA

        # Valid points breakdown across the 6 synthetic trips:
        # Row 0: both pickup & dropoff valid (pass=255 -> 127, h=8) -> 2 pts
        # Row 1: pickup out of bbox, dropoff valid (pass=-3 -> 0, h=9) -> 1 pt
        # Row 2: pickup valid, dropoff out of bbox (pass=None -> 1, h=10) -> 1 pt
        # Row 3: pickup timestamp NULL/invalid, dropoff valid (pass=2, h=23) -> 1 pt
        # Row 4: pickup x=NaN, dropoff valid (pass=4, h=11) -> 1 pt
        # Row 5: fare=NaN -> entire trip dropped -> 0 pts
        rows_both = con.execute(f"SELECT passenger_count, hour_bucket, ym FROM ({sql_both}) ORDER BY hour_bucket").fetchall()
        assert len(rows_both) == 6
        assert rows_both == [
            (127, 8, year * 100 + month),
            (127, 8, year * 100 + month),
            (0, 9, year * 100 + month),
            (1, 10, year * 100 + month),
            (4, 11, year * 100 + month),
            (2, 23, year * 100 + month),
        ]

        rows_pick = con.execute(f"SELECT passenger_count, hour_bucket, ym FROM ({sql_pick}) ORDER BY hour_bucket").fetchall()
        # Only rows 0 and 2 have valid pickup coords, timestamps, and finite attrs
        assert rows_pick == [
            (127, 8, year * 100 + month),
            (1, 10, year * 100 + month),
        ]
    finally:
        con.close()
