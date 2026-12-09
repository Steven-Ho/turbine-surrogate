"""Native-cell intersections for unfolded cylindrical S1 sections."""
from dataclasses import dataclass

import h5py
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

# CGNS linear TETRA_4, PYRA_5 and PENTA_6, in native CGNS vertex order.
EDGES = {
    10: ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)),
    12: ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)),
    14: ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)),
}


@dataclass
class Section:
    xy: np.ndarray
    edges: np.ndarray
    fraction: np.ndarray
    triangles: np.ndarray

    def interpolate(self, field):
        weight = self.fraction[:, None]
        return field[self.edges[:, 0]] * (1 - weight) + field[self.edges[:, 1]] * weight


def intersections(xyz, radial, cells, edge_template, radius):
    rr = radial[cells]
    candidates = (rr.min(axis=1) < radius) & (rr.max(axis=1) >= radius)
    if not candidates.any():
        return
    edges = cells[candidates][:, edge_template]
    left, right = np.moveaxis(radial[edges] < radius, -1, 0)
    crosses = left != right
    rows, cols = np.nonzero(crosses)
    edges = edges[rows, cols]
    r0 = radial[edges[:, 0]]
    fraction = (radius - r0) / (radial[edges[:, 1]] - r0)
    points = xyz[edges[:, 0]] + fraction[:, None] * (xyz[edges[:, 1]] - xyz[edges[:, 0]])
    xy = np.column_stack((points[:, 0], radius * np.arctan2(points[:, 1], points[:, 2]))) * 1000
    counts = crosses.sum(axis=1)
    start = np.r_[0, np.cumsum(counts[:-1])]
    for n in np.unique(counts):
        if n < 3:
            continue
        group = start[counts == n, None] + np.arange(n)
        delta = xy[group] - xy[group].mean(axis=1, keepdims=True)
        order = np.argsort(np.arctan2(delta[:, :, 1], delta[:, :, 0]), axis=1)
        group = np.take_along_axis(group, order, axis=1)
        triangles = np.stack((np.broadcast_to(group[:, :1], group[:, 1:-1].shape),
                              group[:, 1:-1], group[:, 2:]), axis=-1).reshape(-1, 3)
        # Exact vertex intersections can introduce duplicate points and zero-area triangles.
        u = xy[triangles[:, 1]] - xy[triangles[:, 0]]
        v = xy[triangles[:, 2]] - xy[triangles[:, 0]]
        keep = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) > 1e-9
        if keep.any():
            yield xy, edges, fraction, triangles[keep]


def build_sections(mesh, cgns, radii):
    xyz = np.load(mesh, mmap_mode="r")
    radial = np.hypot(xyz[:, 1], xyz[:, 2])
    data = {radius: ([], [], [], []) for radius in radii}
    point_counts = dict.fromkeys(radii, 0)
    with h5py.File(cgns, "r") as handle:
        zone = handle["Base/HPT_S1"]
        if int(zone[" data"][0].item()) != len(xyz):
            raise ValueError("CGNS and cached mesh node counts differ")
        for i, axis in enumerate("XYZ"):
            coordinates = zone[f"GridCoordinates/Coordinate{axis}/ data"]
            for start in range(0, len(xyz), 262144):
                rows = slice(start, start + 262144)
                if not np.array_equal(xyz[rows, i], coordinates[rows].astype(xyz.dtype)):
                    raise ValueError("CGNS and cached mesh coordinate order differ")
        section = zone["part fluid"]
        offsets = section["ElementStartOffset/ data"]
        connectivity = section["ElementConnectivity/ data"]
        for start in range(0, len(offsets) - 1, 262144):
            boundary = offsets[start:min(start + 262145, len(offsets))]
            raw = connectivity[int(boundary[0]):int(boundary[-1])]
            local = boundary - boundary[0]
            kinds = raw[local[:-1]]
            if not np.isin(kinds, tuple(EDGES)).all():
                raise ValueError("Unexpected volume element in Data_TH ORI mesh")
            for kind, edges in EDGES.items():
                starts = local[:-1][kinds == kind]
                if not len(starts):
                    continue
                cells = raw[starts[:, None] + np.arange(1, max(map(max, edges)) + 2)] - 1
                for radius in radii:
                    for xy, ids, fraction, triangles in intersections(xyz, radial, cells, edges, radius):
                        target = data[radius]
                        # Compact to referenced points before accumulating blocks.
                        keep, compact = np.unique(triangles, return_inverse=True)
                        target[0].append(xy[keep])
                        target[1].append(ids[keep])
                        target[2].append(fraction[keep])
                        target[3].append(compact.reshape(-1, 3) + point_counts[radius])
                        point_counts[radius] += len(keep)
    return {radius: Section(*(np.concatenate(parts) for parts in arrays)) for radius, arrays in data.items()}


def plot_section(section, actual, prediction, output, title, response=False):
    figure = Figure(figsize=(14, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3, sharex=True, sharey=True)
    speed_limit, error_limit = (180, 180) if response else (1200, 350)
    label = "velocity change" if response else "speed"
    panels = (
        (f"CFD {label}", np.linalg.norm(actual, axis=1), speed_limit, "viridis"),
        (f"Predicted {label}", np.linalg.norm(prediction, axis=1), speed_limit, "viridis"),
        ("Velocity vector error", np.linalg.norm(prediction - actual, axis=1), error_limit, "magma"),
    )
    for axis, (heading, values, limit, cmap) in zip(axes, panels):
        artist = axis.tripcolor(*section.xy.T, section.triangles, values, shading="gouraud",
                               vmin=0, vmax=limit, cmap=cmap, rasterized=True)
        axis.set(title=heading, xlabel="Axial x (mm)", aspect="equal")
        figure.colorbar(artist, ax=axis, label="m/s", extend="max")
    axes[0].set_ylabel("Circumferential arc (mm)")
    figure.suptitle(title)
    figure.savefig(output, dpi=155)
