"""Compare original BQWarp, KDTree nearest and stratified neighborhoods on ORI."""
import argparse
import csv
import json
from importlib.metadata import version
from pathlib import Path

import h5py
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.spatial import cKDTree

from tfai.benchmarks.data_th import dataset_hash, face_vertices
from tfai.models._vendor.geotransolver2.spatial_neighbors import stratified_candidates, tree_candidates

SCALES = ((.05, 8), (.25, 32))
COLORS = {"Warp": "#ce522f", "KDTree": "#176a9c", "Stratified": "#238653"}
MARKERS = {"Warp": "o", "KDTree": "+", "Stratified": "x"}


def select_points(xyz, roles, raw_file, metadata):
    with h5py.File(raw_file, "r") as handle:
        zone = handle["Base/HPT_S1"]
        for axis, name in enumerate("XYZ"):
            key = f"GridCoordinates/Coordinate{name}/ data"
            if dataset_hash(zone[key]) != metadata["grid_sha256"][key]:
                raise ValueError("Raw mesh does not match the prepared manifest")
            if not np.array_equal(xyz[:, axis], zone[key][:].astype(xyz.dtype)):
                raise ValueError("Cached coordinates do not match raw node order")
        fsi, = [name for name in zone["ZoneBC"] if "fsi interface" in name.casefold()]
        wall = xyz[face_vertices(zone[fsi], len(xyz))]
    tree = cKDTree(wall)
    radius = np.hypot(xyz[:, 1], xyz[:, 2])
    arc = radius * np.arctan2(xyz[:, 1], xyz[:, 2])
    targets = (
        ("Blade front", .415, -.004, .00010, True),
        ("Mid-chord", .435, .015, .00010, True),
        ("Trailing edge", .455, .049, .00010, True),
        ("Downstream", .525, .051, 0., False),
    )
    selected = []
    for name, x, tangent, desired, near in targets:
        ids = np.flatnonzero((roles == 0) & (np.abs(radius - .34) < .0025) &
                             (np.abs(xyz[:, 0] - x) < (.005 if near else .025)))
        if not len(ids):
            raise ValueError(f"No fluid vertices for {name}")
        distance, nearest = tree.query(xyz[ids], workers=4)
        score = ((xyz[ids, 0] - x) / .004)**2 + ((radius[ids] - .34) / .0015)**2
        score += ((arc[ids] - tangent) / .010)**2
        if near:
            score += ((distance - desired) / .00007)**2
            score[(distance < .00002) | (distance > .00020)] = np.inf
        selected_id = int(np.argmin(score))
        if not np.isfinite(score[selected_id]):
            raise ValueError(f"No qualifying near-wall vertices for {name}")
        index = int(ids[selected_id])
        offset = xyz[index] - wall[nearest[selected_id]]
        # The nearest FSI vertex gives a directional proxy. Downstream, project on radial instead.
        direction = offset if near else xyz[index] * np.array([0, 1, 1])
        normal = direction / np.linalg.norm(direction)
        tangent_axis = np.array([1., 0., 0.]) - normal[0] * normal
        if np.linalg.norm(tangent_axis) < .05:
            tangent_axis = np.array([0., 1., 0.]) - normal[1] * normal
        tangent_axis /= np.linalg.norm(tangent_axis)
        selected.append(dict(name=name, index=index, point=xyz[index].tolist(),
                             fsi_distance_mm=float(distance[selected_id] * 1000),
                             normal=normal.tolist(), tangent=tangent_axis.tolist(), near_wall=near))
    return selected


def query(xyz, selected, origin, length):
    from physicsnemo.nn.functional.radius_search._warp_impl import radius_search_impl
    from physicsnemo.nn.module.ball_query import BQWarp

    if version("nvidia-physicsnemo") != "2.0.0" or not torch.cuda.is_available():
        raise RuntimeError("The comparison requires PhysicsNeMo 2.0.0 on NVIDIA CUDA")
    points = np.ascontiguousarray((xyz - origin) / length, dtype=np.float32)
    ids = [site["index"] for site in selected]
    q = points[ids]
    gpu_points = torch.from_numpy(points).cuda()
    gpu_queries = torch.from_numpy(q).cuda()
    output = []
    for radius, cap in SCALES:
        # BQWarp verifies the public model path. The raw kernel supplies counts for padding.
        mapping, _ = BQWarp(radius, cap)(gpu_queries[None], gpu_points[None], reverse_mapping=False)
        raw, _, _, counts = radius_search_impl(gpu_points, gpu_queries, radius, cap, False, True)
        if not torch.equal(raw, mapping[0]):
            raise RuntimeError("The BQWarp dispatch did not match the native Warp kernel")
        kd_indices, _ = tree_candidates(points, q, radius, cap)
        stratified = stratified_candidates(points, q, radius, cap)
        raw, counts = raw.cpu().numpy(), counts.cpu().numpy()
        output.append([
            {"Warp": wa[:n], "KDTree": kd[kd >= 0], "Stratified": st[st >= 0]}
            for wa, n, kd, st in zip(raw, counts, kd_indices, stratified)
        ])
    return output


def describe(xyz, sites, output, length):
    rows = []
    for site_no, site in enumerate(sites):
        for (radius, cap), scale in zip(SCALES, output):
            neighbors = scale[site_no]
            common = len(np.intersect1d(neighbors["Warp"], neighbors["KDTree"]))
            for name, ids in neighbors.items():
                shift = (xyz[ids] - xyz[site["index"]]) * 1000
                distances = np.linalg.norm(shift, axis=1)
                axial = shift @ np.array(site["normal"])
                rows.append(dict(site=site["name"], query_id=site["index"], backend=name,
                                 radius_mm=radius*length*1000, cap=cap, neighbors=len(ids),
                                 shared=common, shared_with_kdtree=len(np.intersect1d(ids, neighbors["KDTree"])),
                                 within_0_5_mm=int(np.count_nonzero(distances <= .5)),
                                 fsi_distance_mm=site["fsi_distance_mm"],
                                 farthest_mm=float(distances.max()), normal_span_mm=float(np.ptp(axial)),
                                 self_returned=bool(site["index"] in ids), node_ids=ids.tolist()))
    return rows


def atlas(xyz, sites, output, panels, mesh_label="ORI full mesh"):
    figure = Figure(figsize=(14, 10.6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(sites), 3, squeeze=False)
    for i, site in enumerate(sites):
        normal, tangent = np.array(site["normal"]), np.array(site["tangent"])
        geo = {"normal": {}, "distance": {}}
        for j, scale in enumerate(output):
            for backend, ids in scale[i].items():
                offsets = (xyz[ids] - xyz[site["index"]]) * 1000
                geo["normal"][j, backend] = np.column_stack((offsets @ tangent, offsets @ normal))
                geo["distance"][j, backend] = np.sort(np.linalg.norm(offsets, axis=1))
        for j in range(2):
            axis = axes[i, j]
            for backend, marker in MARKERS.items():
                axis.scatter(*geo["normal"][j, backend].T, c=COLORS[backend], label=backend, s=35,
                             marker=marker, alpha=.85, linewidths=.9)
            axis.scatter(0, 0, marker="*", color="#161616", s=65, zorder=5, label="Query")
            axis.axvline(0, lw=.45, color="0.76")
            axis.axhline(0, lw=.45, color="0.76")
            axis.set_aspect("equal", adjustable="box")
            axis.set_title(f"{site['name']} | K={SCALES[j][1]}")
            if j == 0:
                axis.set_ylabel("Near-wall normal proxy (mm)" if site["near_wall"] else "Radial offset (mm)")
            if i == len(sites) - 1:
                axis.set_xlabel("Local tangential offset (mm)")
        axis = axes[i, 2]
        for j, (_, cap) in enumerate(SCALES):
            for backend in COLORS:
                distances = geo["distance"][j, backend]
                axis.plot(np.arange(1, len(distances) + 1), distances, color=COLORS[backend],
                          linestyle="--" if j == 0 else "-", label=f"{backend}, K={cap}")
        axis.set_title("Sorted 3D distance to query")
        axis.set_ylabel("Distance (mm)")
        axis.grid(alpha=.25)
        if i == len(sites) - 1:
            axis.set_xlabel("Neighbor rank (for display)")
    axes[0, 0].legend(loc="best", fontsize=8)
    axes[0, 2].legend(loc="best", fontsize=8)
    figure.suptitle(f"{mesh_label} | BQWarp, KDTree nearest and distance stratification", fontsize=16)
    figure.savefig(panels / "neighbor_comparison.png", dpi=185)
    figure.savefig(panels / "neighbor_comparison.pdf")


def zoom_near_wall(xyz, sites, output, directory):
    figure = Figure(figsize=(10, 9), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 2, squeeze=False, sharex=True, sharey=True)
    limit_mm = .50
    for i, site in enumerate(sites[:3]):
        normal, tangent = np.array(site["normal"]), np.array(site["tangent"])
        for j, (_, cap) in enumerate(SCALES):
            ax = axes[i, j]
            counts = []
            for method, marker in MARKERS.items():
                ids = output[j][i][method]
                offsets = (xyz[ids] - xyz[site["index"]]) * 1000
                local = offsets[np.linalg.norm(offsets, axis=1) <= limit_mm]
                counts.append(str(len(local)))
                ax.scatter(local @ tangent, local @ normal, color=COLORS[method], marker=marker, s=52, label=method)
            ax.scatter(0, 0, marker="*", color="#161616", s=60, zorder=5)
            ax.axhline(0, lw=.45, color="0.76")
            ax.axvline(0, lw=.45, color="0.76")
            ax.set(xlim=(-limit_mm, limit_mm), ylim=(-limit_mm, limit_mm), aspect="equal",
                   title=f"{site['name']} | K={cap} | " + " / ".join(counts))
            if j == 0:
                ax.set_ylabel("Near-wall normal proxy (mm)")
            if i == 2:
                ax.set_xlabel("Local tangential offset (mm)")
    figure.suptitle("Near-wall zoom | neighbors within 0.50 mm in 3D | counts: Warp / KDTree / Stratified")
    axes[0, 0].legend(loc="best", fontsize=8)
    figure.savefig(directory / "neighbor_near_wall_zoom.png", dpi=170)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "raw", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.prepared / "manifest.json").read_text())["schemes"]["ORI"]
    xyz = np.load(args.prepared / "ORI" / "xyz.npy", mmap_mode="r")
    roles = np.load(args.prepared / "ORI" / "roles.npy", mmap_mode="r")
    bounds = np.array(metadata["bounds"])
    origin = bounds[0].astype(np.float32)
    length = float((bounds[1] - origin).max())
    sites = select_points(xyz, roles, args.raw / metadata["cases"]["1"]["source"], metadata)
    output = query(xyz, sites, origin, length)
    rows = describe(xyz, sites, output, length)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "neighbors.json").write_text(json.dumps(dict(
        nodes=len(xyz), sites=sites, rows=rows, physicsnemo=version("nvidia-physicsnemo"),
        warp=version("warp-lang"), torch=torch.__version__, gpu=torch.cuda.get_device_name()), indent=2) + "\n")
    with (args.output / "neighbors.csv").open("w", newline="") as file:
        columns = [key for key in rows[0] if key != "node_ids"]
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    atlas(xyz, sites, output, args.output)
    zoom_near_wall(xyz, sites, output, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
