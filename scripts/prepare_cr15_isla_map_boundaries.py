"""Build coarse, closed ISLA boundaries for the existing CR15 data splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import vtk

from prepare_cr15_isla_capacity import boundary_surfaces, check_surface, read_map_volume
from tfai.benchmarks.cr15 import load_prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("raw", "prepared", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--coarse-fraction", type=float, default=.05)
    parser.add_argument("--boundary-tokens", type=int, default=16384)
    args = parser.parse_args()
    if not 0 < args.coarse_fraction < 1 or args.boundary_tokens < 1:
        parser.error("Expected a coarse fraction between zero and one and a positive token budget")
    prepared = load_prepared(args.prepared)
    samples = [Path(p) for paths in prepared["paths"].values() for p in paths]
    if len({sample.name for sample in samples}) != len(samples):
        raise ValueError("Prepared cases must have unique filenames")
    native = [args.raw / sample.stem.split("_", 1)[0] / "mesh" / sample.stem / "inmeshcfd.xyz"
              for sample in samples]
    for path in native:
        if not path.is_file():
            raise FileNotFoundError(path)

    args.output.mkdir(parents=True, exist_ok=False)
    counts = {}
    for sample, path in zip(samples, native):
        full, coarse = boundary_surfaces(read_map_volume(path), True, args.coarse_fraction)
        check_surface(full)
        try:
            xyz, faces, _ = check_surface(coarse)
        except ValueError:
            # DecimatePro can produce a non-manifold edge on some MAP surfaces.
            decimate = vtk.vtkQuadricDecimation()
            decimate.SetInputData(full)
            decimate.SetTargetReduction(1 - args.coarse_fraction)
            decimate.Update()
            xyz, faces, _ = check_surface(decimate.GetOutput())
            print(sample.stem, "used quadric decimation", flush=True)
        if len(faces) > args.boundary_tokens:
            raise ValueError(f"{path}: {len(faces)} coarse triangles exceed the configured token budget")
        np.savez_compressed(args.output / sample.name, points=xyz, triangles=faces,
                            patch_ids=np.zeros(len(faces), dtype=np.int32))
        counts[sample.stem] = len(faces)
        print(sample.stem, len(faces), flush=True)
    (args.output / "patches.json").write_text('["fluid_boundary"]\n')
    (args.output / "summary.json").write_text(json.dumps(dict(counts=counts,
        cache_identity=prepared["identity"], coarse_fraction=args.coarse_fraction), indent=2) + "\n")


if __name__ == "__main__":
    main()
