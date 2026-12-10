"""Pack named native CR15 boundary surface exports for the PhysicsNeMo ISLA adapter."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from tfai.benchmarks.cr15 import load_prepared
from tfai.benchmarks.cr15_isla import read_boundary


def read_patch(path, flip):
    if not path.is_file():
        raise FileNotFoundError(path)
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    triangulate = vtk.vtkTriangleFilter()
    triangulate.SetInputConnection(reader.GetOutputPort())
    triangulate.PassLinesOff()
    triangulate.PassVertsOff()
    triangulate.Update()
    mesh = triangulate.GetOutput()
    if not mesh.GetNumberOfPolys():
        raise ValueError(f"{path}: no surface cells")
    points = vtk_to_numpy(mesh.GetPoints().GetData()).astype(np.float32)
    triangles = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    if flip:
        triangles = triangles[:, ::-1]
    return points, triangles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--surfaces", type=Path, required=True, help="Directory of <case>/<patch>.vtp exports in metres")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patches", nargs="+", required=True)
    parser.add_argument("--flip", action="store_true", help="reverse all faces if the exports point out of the fluid")
    args = parser.parse_args()
    if (any(Path(name).name != name or name in (".", "..", "") for name in args.patches)
            or len(set(args.patches)) != len(args.patches)):
        parser.error("patches must be distinct file stems")
    if args.output.exists():
        parser.error("output already exists")
    prepared = load_prepared(args.prepared)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".isla-") as temporary:
        stage = Path(temporary) / "boundaries"
        stage.mkdir()
        for paths in prepared["paths"].values():
            for item in paths:
                sample = Path(item)
                points, triangles, labels = [], [], []
                offset = 0
                for index, patch in enumerate(args.patches):
                    xyz, cells = read_patch(args.surfaces / sample.stem / f"{patch}.vtp", args.flip)
                    points.append(xyz)
                    triangles.append(cells + offset)
                    labels.append(np.full(len(cells), index, dtype=np.int32))
                    offset += len(xyz)
                file = stage / sample.name
                np.savez_compressed(file, points=np.concatenate(points), triangles=np.concatenate(triangles),
                                    patch_ids=np.concatenate(labels))
                read_boundary(file, args.patches)
                print(sample.stem, sum(map(len, triangles)), "boundary triangles", flush=True)
        (stage / "patches.json").write_text(json.dumps(args.patches, indent=2) + "\n")
        stage.rename(args.output)


if __name__ == "__main__":
    main()
