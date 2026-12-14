"""Export full-resolution named CR15 MAP boundary patches as VTP files."""
import argparse
import json
from pathlib import Path
import re
import tempfile

import numpy as np
from scipy.spatial import cKDTree
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

from prepare_cr15_isla_capacity import check_surface, full_boundary_surface, read_map_volume
from prepare_cr15_map import read_map
from tfai.benchmarks.cr15 import load_prepared

PATCHES = ("inlet", "outlet", "blade", "hub", "shroud", "periodic_a", "periodic_b")
MATCH_TOLERANCE_M = 1e-7


def classify(mesh_path, geometry):
    points, faces, volume = check_surface(full_boundary_surface(read_map_volume(mesh_path), True))
    points = points.astype(np.float64)
    shapes, coordinates, _ = read_map(mesh_path, grid=True)
    if any(len(shape) != 3 or min(shape) < 2 for shape in shapes):
        raise ValueError("Expected three-dimensional structured MAP blocks")
    blocks = [xyz.reshape((*shape, 3), order="F") for shape, xyz in zip(shapes, coordinates)]
    tree = cKDTree(points)
    masks = np.zeros((len(PATCHES), len(faces)), dtype=bool)

    def logical_face_mask(surface):
        distances, indices = tree.query(surface.reshape(-1, 3))
        return np.isin(faces, indices[distances < MATCH_TOLERANCE_M]).all(axis=1)

    axial_ends = [block[i, :, :] for block in blocks for i in (0, -1)]
    axial_ends.sort(key=lambda face: face[..., 0].mean())
    for patch, surface in zip((0, 1), (axial_ends[0], axial_ends[-1])):
        masks[patch] = logical_face_mask(surface)
        expected = 2 * (surface.shape[0] - 1) * (surface.shape[1] - 1)
        if masks[patch].sum() != expected:
            raise ValueError(f"{PATCHES[patch]} does not match a complete structured end face")

    endwall_count = sum(2 * (shape[0] - 1) * (shape[1] - 1) for shape in shapes)
    for patch, k in ((3, 0), (4, -1)):
        for block in blocks:
            masks[patch] |= logical_face_mask(block[:, :, k])
        if masks[patch].sum() != endwall_count:
            raise ValueError(f"{PATCHES[patch]} does not match the complete structured endwall")

    marker = re.search(r"^\s*PERIODICITY\s+(\d+)", geometry.read_text(), re.MULTILINE)
    if not marker or int(marker[1]) < 2:
        raise ValueError("Missing valid PERIODICITY in blade.geomTurbo")
    period = int(marker[1])
    angle = 2 * np.pi / period
    axial, y, z = points.T
    matches = []
    for sign, patch in ((1, 5), (-1, 6)):
        cosine, sine = np.cos(angle), sign * np.sin(angle)
        rotated = np.column_stack((axial, cosine * y - sine * z, sine * y + cosine * z))
        distances, indices = tree.query(rotated)
        masks[patch] = (distances[faces] < MATCH_TOLERANCE_M).all(axis=1)
        vertices = np.unique(faces[masks[patch]])
        matches.append((vertices, indices[vertices], distances[vertices]))
    if (not len(matches[0][0]) or masks[5].sum() != masks[6].sum()
            or any(not np.array_equal(np.sort(matches[i][1]), matches[1-i][0]) for i in (0, 1))):
        raise ValueError("Periodic faces do not have a reciprocal vertex match")
    if np.any(masks.sum(axis=0) > 1):
        raise ValueError("Boundary classification overlaps")
    masks[2] = ~masks.any(axis=0)
    if not masks.any(axis=1).all():
        raise ValueError("One or more patches have no triangles")
    stats = dict(triangles={name: int(mask.sum()) for name, mask in zip(PATCHES, masks)},
                 enclosed_volume_m3=volume, periodicity=period,
                 periodic_vertex_max_error_m=max(float(match[2].max()) for match in matches))
    return points, faces, masks, stats


def write_patch(path, points, triangles):
    ids, local = np.unique(triangles, return_inverse=True)
    vertices = vtk.vtkPoints()
    vertices.SetData(numpy_to_vtk(points[ids].astype(np.float32), deep=True))
    cells = vtk.vtkCellArray()
    offsets = np.arange(0, local.size + 1, 3, dtype=np.int64)
    cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True),
                  numpy_to_vtkIdTypeArray(local.ravel().astype(np.int64), deep=True))
    mesh = vtk.vtkPolyData()
    mesh.SetPoints(vertices)
    mesh.SetPolys(cells)
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(mesh)
    if writer.Write() != 1:
        raise OSError(f"Could not write {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--prepared", type=Path)
    selection.add_argument("--cases", nargs="+", help="Named cases for a local smoke test")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    prepared = load_prepared(args.prepared) if args.prepared else None
    cases = (args.cases if prepared is None else
             [Path(path).stem for paths in prepared["paths"].values() for path in paths])
    if len(set(cases)) != len(cases) or any(not re.fullmatch(r"CR15[SW]_(?:\d+|BASE)", case) for case in cases):
        parser.error("Expected unique CR15S/CR15W case names")
    sources = {}
    for case in cases:
        family = args.raw / case.split("_", 1)[0]
        mesh = family / "mesh" / case / "inmeshcfd.xyz"
        geometry = family / "geometry" / case / "blade.geomTurbo"
        for path in (mesh, geometry):
            if not path.is_file():
                raise FileNotFoundError(path)
        sources[case] = (mesh, geometry)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary = {}
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".cr15-vtp-") as temp:
        stage = Path(temp) / "exports"
        stage.mkdir()
        for case, (mesh, geometry) in sources.items():
            try:
                points, faces, masks, stats = classify(mesh, geometry)
            except ValueError as error:
                raise ValueError(f"{case}: {error}") from error
            folder = stage / case
            folder.mkdir()
            for name, mask in zip(PATCHES, masks):
                write_patch(folder / f"{name}.vtp", points, faces[mask])
            summary[case] = stats
            print(case, stats["triangles"], flush=True)
        (stage / "summary.json").write_text(json.dumps(
            dict(cache_identity=prepared["identity"] if prepared else None, cases=summary), indent=2) + "\n")
        stage.rename(args.output)


if __name__ == "__main__":
    main()
