"""Build CPU Warp-approximation caches for prepared CR15 meshes."""
import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch

from tfai.benchmarks.cr15 import CR15Normalizer, load_prepared
from tfai.models._vendor.geotransolver2.ball_query import BQWarp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="only process this many meshes for a timing run")
    args = parser.parse_args()
    if not os.environ.get("TURBINE_GEO_CACHE_DIR"):
        parser.error("Set TURBINE_GEO_CACHE_DIR")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    prepared = load_prepared(args.prepared)
    normalizer = CR15Normalizer(prepared)
    queries = [BQWarp(radius, cap, backend="kdtree") for radius, cap in ((.05, 8), (.25, 32))]
    for query in queries:
        query.neighbor_policy = "warp-cpu"
    paths = [path for split in prepared["paths"].values() for path in split][:args.limit]

    for index, path in enumerate(paths, 1):
        start = time.monotonic()
        with np.load(path, allow_pickle=False) as sample:
            points = torch.from_numpy((sample["coordinates"] - normalizer.origin) / normalizer.length)
        for query in queries:
            query._spatial_raw(points, points)
        print(f"{index}/{len(paths)} {Path(path).stem}: {len(points)} nodes, "
              f"{time.monotonic() - start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
