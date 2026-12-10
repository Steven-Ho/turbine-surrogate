"""Prepare ORI outlet vertices from the named native CGNS face section."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from tfai.benchmarks.data_th import dataset_hash, face_vertices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "raw", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    payload = (args.prepared / "manifest.json").read_bytes()
    mesh = json.loads(payload)["schemes"]["ORI"]
    case = mesh["cases"]["1"]
    names = [name for name in case["boundaries"] if name.casefold().split()[-1] == "outlet"]
    name, = names
    with h5py.File(args.raw / case["source"], "r") as handle:
        zone = handle["Base/HPT_S1"]
        for axis in "XYZ":
            key = f"GridCoordinates/Coordinate{axis}/ data"
            if dataset_hash(zone[key]) != mesh["grid_sha256"][key]:
                raise ValueError("Raw coordinates do not match the cached ORI mesh")
        ids = face_vertices(zone[name], mesh["nodes"])
    with args.output.open("xb") as stream:
        np.savez(stream, outlet_ids=ids, manifest_sha256=hashlib.sha256(payload).hexdigest())
    print(f"ORI outlet {name}: {len(ids)} vertices", flush=True)


if __name__ == "__main__":
    main()
