"""Extract a closed boundary and native cell centres for an ISLA capacity probe."""
import argparse
import json
from pathlib import Path

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy


def check_surface(mesh):
    xyz = vtk_to_numpy(mesh.GetPoints().GetData()).astype(np.float32)
    faces = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    directed = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0,
                                        return_inverse=True, return_counts=True)
    directions = np.sign(directed[:, 1] - directed[:, 0])
    if not np.all(counts == 2) or np.any(np.bincount(inverse.reshape(-1), weights=directions, minlength=len(edges))):
        raise ValueError("The extracted boundary is not consistently oriented and closed")
    tri = xyz.astype(np.float64)[faces] - xyz.mean(axis=0)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if np.any(np.linalg.norm(cross, axis=1) == 0):
        raise ValueError("The boundary contains zero-area triangles")
    volume = np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6
    if not np.isfinite(volume) or volume == 0:
        raise ValueError("Invalid enclosed volume")
    return xyz, faces[:, ::-1].copy() if volume > 0 else faces, abs(volume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cgns", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coarse-fraction", type=float, default=.05)
    args = parser.parse_args()
    if not 0 < args.coarse_fraction < 1:
        parser.error("--coarse-fraction must lie between zero and one")
    if not args.cgns.is_file():
        parser.error(f"Cannot read {args.cgns}")

    reader = vtk.vtkCGNSReader()
    reader.SetFileName(str(args.cgns))
    reader.Update()
    iterator = reader.GetOutput().NewIterator()
    iterator.InitTraversal()
    domains = []
    while not iterator.IsDoneWithTraversal():
        leaf = iterator.GetCurrentDataObject()
        if leaf is not None and leaf.IsA("vtkUnstructuredGrid") and leaf.GetNumberOfCells():
            domains.append(leaf)
        iterator.GoToNextItem()
    if len(domains) != 1 or domains[0].GetCell(0).GetCellDimension() != 3:
        raise ValueError("Expected one three-dimensional CR15 fluid volume zone")
    volume = domains[0]
    exterior = vtk.vtkDataSetSurfaceFilter()
    exterior.SetInputData(volume)
    triangulate = vtk.vtkTriangleFilter()
    triangulate.SetInputConnection(exterior.GetOutputPort())
    triangulate.Update()
    decimate = vtk.vtkDecimatePro()
    decimate.SetInputConnection(triangulate.GetOutputPort())
    decimate.SetTargetReduction(1 - args.coarse_fraction)
    decimate.PreserveTopologyOn()
    decimate.SplittingOff()
    decimate.BoundaryVertexDeletionOff()
    decimate.Update()
    centres = vtk.vtkCellCenters()
    centres.SetInputData(volume)
    centres.Update()
    queries = vtk_to_numpy(centres.GetOutput().GetPoints().GetData()).astype(np.float32)
    metadata = {"case": args.cgns.stem, "query_pool": len(queries), "surfaces": {}}
    arrays = {"queries": queries}
    for name, mesh in (("coarse", decimate.GetOutput()), ("full", triangulate.GetOutput())):
        xyz, faces, enclosed = check_surface(mesh)
        arrays[f"{name}_points"] = xyz
        arrays[f"{name}_triangles"] = faces
        metadata["surfaces"][name] = {"triangles": len(faces), "volume_m3": enclosed}
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "geometry.npz", **arrays)
    (args.output / "geometry.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
