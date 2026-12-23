"""Coordinate conversion helpers (GCJ-02 <-> WGS84) with Numba acceleration."""

import math
import numpy as np
from numba import njit, prange

_PI = math.pi
_A = 6378245.0
_EE = 0.00669342162296594323


@njit(inline="always")
def _out_of_china(lng: float, lat: float) -> bool:
    return not (72.004 <= lng <= 137.8347 and 0.8293 <= lat <= 55.8271)


@njit(inline="always")
def _transform_lat(x: float, y: float) -> float:
    ret = (
        -100.0
        + 2.0 * x
        + 3.0 * y
        + 0.2 * y * y
        + 0.1 * x * y
        + 0.2 * math.sqrt(abs(x))
    )
    ret += (20.0 * math.sin(6.0 * x * _PI) + 20.0 * math.sin(2.0 * x * _PI)) * 2.0 / 3.0
    ret += (20.0 * math.sin(y * _PI) + 40.0 * math.sin(y / 3.0 * _PI)) * 2.0 / 3.0
    ret += (160.0 * math.sin(y / 12.0 * _PI) + 320.0 * math.sin(y * _PI / 30.0)) * 2.0 / 3.0
    return ret


@njit(inline="always")
def _transform_lng(x: float, y: float) -> float:
    ret = (
        300.0
        + x
        + 2.0 * y
        + 0.1 * x * x
        + 0.1 * x * y
        + 0.1 * math.sqrt(abs(x))
    )
    ret += (20.0 * math.sin(6.0 * x * _PI) + 20.0 * math.sin(2.0 * x * _PI)) * 2.0 / 3.0
    ret += (20.0 * math.sin(x * _PI) + 40.0 * math.sin(x / 3.0 * _PI)) * 2.0 / 3.0
    ret += (150.0 * math.sin(x / 12.0 * _PI) + 300.0 * math.sin(x / 30.0 * _PI)) * 2.0 / 3.0
    return ret


@njit(inline="always")
def wgs84_to_gcj02_one(lng: float, lat: float) -> tuple[float, float]:
    if _out_of_china(lng, lat):
        return lng, lat
    dlat = _transform_lat(lng - 105.0, lat - 35.0)
    dlng = _transform_lng(lng - 105.0, lat - 35.0)
    radlat = lat / 180.0 * _PI
    magic = math.sin(radlat)
    magic = 1.0 - _EE * magic * magic
    sqrtmagic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((_A * (1.0 - _EE)) / (magic * sqrtmagic) * _PI)
    dlng = (dlng * 180.0) / (_A / sqrtmagic * math.cos(radlat) * _PI)
    return lng + dlng, lat + dlat


@njit(inline="always")
def gcj02_to_wgs84_exact_one(lng: float, lat: float, tol: float = 1e-7) -> tuple[float, float]:
    """Iterative inverse of GCJ-02 to WGS84 (converges to < tol degrees)."""
    if _out_of_china(lng, lat):
        return lng, lat
    w_lng = lng
    w_lat = lat
    for _ in range(15):
        g_lng, g_lat = wgs84_to_gcj02_one(w_lng, w_lat)
        d_lng = g_lng - lng
        d_lat = g_lat - lat
        w_lng -= d_lng
        w_lat -= d_lat
        if abs(d_lng) <= tol and abs(d_lat) <= tol:
            break
    return w_lng, w_lat


@njit(parallel=True)
def gcj02_to_wgs84_array(lng: np.ndarray, lat: np.ndarray, tol: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    n = lng.shape[0]
    out_lng = np.empty(n, dtype=np.float64)
    out_lat = np.empty(n, dtype=np.float64)
    for i in prange(n):
        x, y = gcj02_to_wgs84_exact_one(lng[i], lat[i], tol)
        out_lng[i] = x
        out_lat[i] = y
    return out_lng, out_lat
