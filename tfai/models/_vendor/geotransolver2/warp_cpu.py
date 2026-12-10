"""CPU approximation of the native Warp capped radius-query order."""
import ctypes
from functools import lru_cache
import os

import numpy as np


@lru_cache(maxsize=1)
def load_query(path):
    function = ctypes.CDLL(path).capped_radius_query
    floats = np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS")
    indexes = np.ctypeslib.ndpointer(dtype=np.int32, ndim=2, flags="C_CONTIGUOUS")
    function.argtypes = [floats, ctypes.c_int, floats, ctypes.c_int, ctypes.c_float, ctypes.c_int, indexes]
    function.restype = ctypes.c_int
    return function


def warp_cpu_candidates(points, queries, radius, neighbors):
    path = os.environ.get("TURBINE_GEO_WARP_CPU_LIBRARY")
    if not path:
        raise RuntimeError("Set TURBINE_GEO_WARP_CPU_LIBRARY to the compiled CR15 Warp CPU library")
    points = np.ascontiguousarray(points, dtype=np.float32)
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    if any(a.ndim != 2 or a.shape[1] != 3 or len(a) >= 2**31 for a in (points, queries)):
        raise ValueError("Warp CPU requires [N,3] points and queries with int32 node IDs")
    if not np.isfinite(radius) or radius <= 0 or neighbors <= 0:
        raise ValueError("Warp CPU requires a positive radius and neighbor cap")
    limit = radius * 1e8
    if any(not np.isfinite(a).all() or (len(a) and max(abs(a.min()), abs(a.max())) > limit)
           for a in (points, queries)):
        raise ValueError("Warp CPU coordinates must be finite and fit the integer grid")
    result = np.empty((len(queries), min(neighbors, len(points))), dtype=np.int32)
    if result.size and load_query(path)(points, len(points), queries, len(queries), radius, result.shape[1], result):
        raise RuntimeError("Warp CPU query failed")
    return result
