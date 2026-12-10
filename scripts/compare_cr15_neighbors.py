"""Plot three sampling policies on a complete CR15 MAP output grid."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from compare_data_th_neighbors import atlas, describe, query, zoom_near_wall
from cr15_point_roles import classify
from prepare_cr15_map import read_map
from tfai.benchmarks.data_th_transfer import source_checkpoint


def select_sites(xyz, roles):
    radial = np.linalg.norm(xyz[:, 1:], axis=1)
    middle = np.median(radial)
    midspan = np.abs(radial - middle) < .08 * np.ptp(radial)
    interior = np.flatnonzero((roles == 0) & midspan)
    wall = xyz[(roles == 1) & midspan]
    if not len(wall) or not len(interior):
        raise ValueError("No flagged wall and interior points in the middle-span band")
    distance, closest = cKDTree(wall).query(xyz[interior], workers=4)
    axial = xyz[interior, 0]
    lo, hi = wall[:, 0].min(), wall[:, 0].max()
    width = hi - lo
    sites = []
    for name, fraction in (("Near-wall upstream", .15), ("Near-wall middle", .50),
                           ("Near-wall downstream", .85), ("Downstream interior", None)):
        near = fraction is not None
        if near:
            score = ((axial - (lo + fraction * width)) / (.06 * width)) ** 2
            score += ((distance - .0001) / .00015) ** 2
            score[distance < 1e-8] = np.inf
        else:
            score = ((axial - np.quantile(axial, .95)) / (.06 * width)) ** 2
            score += ((distance - .003) / .003) ** 2
        selected = int(np.argmin(score))
        index = int(interior[selected])
        normal = xyz[index] - wall[closest[selected]] if near else xyz[index] * [0, 1, 1]
        normal = normal / np.linalg.norm(normal)
        axis = np.eye(3)[0 if abs(normal[0]) < .95 else 1]
        tangent = axis - axis.dot(normal) * normal
        tangent /= np.linalg.norm(tangent)
        sites.append(dict(name=name, index=index, point=xyz[index].tolist(),
                          fsi_distance_mm=float(distance[selected] * 1000),
                          normal=normal.tolist(), tangent=tangent.tolist(), near_wall=near))
    return sites


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("grid", "source", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    shapes, blocks, flags = read_map(args.grid, True)
    xyz = np.ascontiguousarray(np.concatenate(blocks), dtype=np.float32)
    has_flags = [np.full(len(b), f is not None) for b, f in zip(blocks, flags)]
    flags = [f if f is not None else np.zeros(len(b), dtype=np.int32) for b, f in zip(blocks, flags)]
    roles = np.concatenate(classify(shapes, flags, has_flags))
    checkpoint, digest = source_checkpoint(args.source, "best_velocity.pt")
    norm = checkpoint["normalization"]
    origin = np.asarray(norm["origin"], dtype=np.float32)
    length = float(norm["length"])
    sites = select_sites(xyz, roles)
    output = query(xyz, sites, origin, length)
    rows = describe(xyz, sites, output, length)
    for row in rows:
        row["candidate_wall_distance_mm"] = row.pop("fsi_distance_mm")
    for site in sites:
        site["candidate_wall_distance_mm"] = site.pop("fsi_distance_mm")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "neighbors.json").write_text(json.dumps(dict(
        sample=args.label, nodes=len(xyz), source_sha256=digest, normalization_length_m=length,
        sites=sites, rows=rows), indent=2) + "\n")
    with (args.output / "neighbors.csv").open("w", newline="") as output_file:
        columns = [key for key in rows[0] if key != "node_ids"]
        writer = csv.DictWriter(output_file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    atlas(xyz, sites, output, args.output, mesh_label=args.label)
    zoom_near_wall(xyz, sites, output, args.output)


if __name__ == "__main__":
    main()
