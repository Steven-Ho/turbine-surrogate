"""Extract a closed boundary and native cell centres for an ISLA capacity probe."""
import argparse
import json
from pathlib import Path

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy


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


def read_map_volume(path):
    from prepare_cr15_map import read_map

    shapes, coordinates, _ = read_map(path, grid=True)
    merged = vtk.vtkAppendFilter()
    merged.MergePointsOn()
    merged.ToleranceIsAbsoluteOn()
    merged.SetTolerance(1e-10)  # metres, joins roundoff differences at block interfaces
    for shape, xyz in zip(shapes, coordinates):
        block = vtk.vtkStructuredGrid()
        block.SetDimensions(*shape)
        points = vtk.vtkPoints()
        points.SetData(numpy_to_vtk(xyz, deep=True))
        block.SetPoints(points)
        merged.AddInputData(block)
    merged.Update()
    return merged.GetOutput()


def read_cgns_volume(path):
    reader = vtk.vtkCGNSReader()
    reader.SetFileName(str(path))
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
    return domains[0]


def full_boundary_surface(volume, is_map):
    exterior = vtk.vtkDataSetSurfaceFilter()
    exterior.SetInputData(volume)
    triangulate = vtk.vtkTriangleFilter()
    triangulate.SetInputConnection(exterior.GetOutputPort())
    triangulate.Update()
    full_surface = triangulate.GetOutput()
    if is_map:
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(full_surface)
        normals.SplittingOff()
        normals.ConsistencyOn()
        normals.AutoOrientNormalsOn()
        normals.NonManifoldTraversalOff()
        normals.Update()
        full_surface = normals.GetOutput()
    return full_surface


def boundary_surfaces(volume, is_map, coarse_fraction):
    full_surface = full_boundary_surface(volume, is_map)
    decimate = vtk.vtkDecimatePro()
    decimate.SetInputData(full_surface)
    decimate.SetTargetReduction(1 - coarse_fraction)
    decimate.PreserveTopologyOn()
    decimate.SplittingOff()
    decimate.BoundaryVertexDeletionOff()
    decimate.Update()
    return full_surface, decimate.GetOutput()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", "--cgns", dest="mesh", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coarse-fraction", type=float, default=.05)
    args = parser.parse_args()
    if not 0 < args.coarse_fraction < 1:
        parser.error("--coarse-fraction must lie between zero and one")
    if not args.mesh.is_file():
        parser.error(f"Cannot read {args.mesh}")

    is_map = args.mesh.suffix.lower() == ".xyz"
    if not is_map and args.mesh.suffix.lower() != ".cgns":
        parser.error("Expected a native MAP inmeshcfd.xyz or CGNS file")
    volume = read_map_volume(args.mesh) if is_map else read_cgns_volume(args.mesh)
    full_surface, coarse_surface = boundary_surfaces(volume, is_map, args.coarse_fraction)
    centres = vtk.vtkCellCenters()
    centres.SetInputData(volume)
    centres.Update()
    queries = vtk_to_numpy(centres.GetOutput().GetPoints().GetData()).astype(np.float32)
    metadata = {"case": args.mesh.parent.name if is_map else args.mesh.stem, "query_pool": len(queries), "surfaces": {}}
    arrays = {"queries": queries}
    for name, mesh in (("coarse", coarse_surface), ("full", full_surface)):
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
