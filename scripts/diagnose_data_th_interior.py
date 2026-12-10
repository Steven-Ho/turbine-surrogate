"""Prepare ORI wall-node distances or diagnose an existing checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from scipy.spatial import cKDTree

from tfai.benchmarks.cr15 import CR15GeoTransolver
from tfai.benchmarks.data_th import dataset_hash, face_vertices
from tfai.benchmarks.data_th_transfer import CaseStore, Runtime, add_wall_projection, configure_neighbor_policy, source_checkpoint
from tfai.benchmarks.fann_training import atomic_json

BINS_MM = (0.0, .05, .2, 1.0, 5.0, 20.0, float("inf"))
BLOCK = 262144


def prepare(prepared, raw, output, workers):
    payload = (prepared / "manifest.json").read_bytes()
    metadata = json.loads(payload)["schemes"]["ORI"]
    xyz = np.load(prepared / "ORI" / "xyz.npy", mmap_mode="r")
    with h5py.File(raw / metadata["cases"]["1"]["source"], "r") as f:
        zone = f["Base/HPT_S1"]
        for axis in "XYZ":
            key = f"GridCoordinates/Coordinate{axis}/ data"
            if dataset_hash(zone[key]) != metadata["grid_sha256"][key]:
                raise ValueError("Raw CGNS does not match the prepared ORI mesh")
        fsi, walls = [], []
        for name in zone["ZoneBC"]:
            role = metadata["cases"]["1"]["boundaries"].get(name, {}).get("role")
            if role == "wall_fsi":
                ids = face_vertices(zone[name], len(xyz))
                walls.append(ids)
                if "fsi interface" in name.lower():
                    fsi.append(ids)
    wall_ids = np.unique(np.concatenate(walls))
    downstream = float(xyz[np.concatenate(fsi), 0].max())
    tree = cKDTree(xyz[wall_ids])
    distances = np.empty(len(xyz), dtype=np.float32)
    for start in range(0, len(xyz), BLOCK):
        block = slice(start, start + BLOCK)
        distances[block] = tree.query(xyz[block], workers=workers)[0]
    with output.open("xb") as handle:
        np.savez(handle, distance=distances, downstream_x=downstream,
                 manifest_sha256=hashlib.sha256(payload).hexdigest())
    print(json.dumps(dict(nodes=len(xyz), wall_vertices=len(wall_ids), downstream_x_m=downstream)), flush=True)


def group_metrics(x, distance, roles, squared, energy, threshold):
    interior = roles == 0
    groups = {"all": np.ones(len(x), dtype=bool), "interior": interior,
              "downstream_interior": interior & (x > threshold),
              "upstream_of_downstream_cut_interior": interior & (x <= threshold)}
    mm = distance * 1000
    for lo, hi in zip(BINS_MM[:-1], BINS_MM[1:]):
        groups[f"wall_mm_[{lo:g},{hi:g})"] = interior & (mm >= lo) & (mm < hi)
    return groups, np.array([(mask.sum(), squared[mask].sum(), energy[mask].sum())
                             for mask in groups.values()], dtype=np.float64)


def evaluate(args):
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = weights["settings"]
    if config["schemes"] != ["ORI"] or config["nodes"] != 0:
        raise ValueError("Use a whole-domain ORI checkpoint")
    torch.set_num_threads(config["threads"])
    source, digest = source_checkpoint(args.source, config["source_member"])
    runtime = Runtime(SimpleNamespace(**config))
    try:
        wall_hash = config.get("wall_features_sha256")
        store = CaseStore(SimpleNamespace(prepared=args.prepared,
                                          wall_features=args.wall_cache if wall_hash else None, **config),
                          source["normalization"], runtime)
        if wall_hash and store.wall_hash != wall_hash:
            raise ValueError("Pass the exact wall cache used by this checkpoint")
        if store.manifest_hash != config["manifest_sha256"] or digest != config["source_sha256"]:
            raise ValueError("Dataset or source checkpoint differs")
        model = CR15GeoTransolver(scale="base", amp="off", chunk=config["chunk"], point_types=True,
                                   slice_num=config.get("slice_num"))
        configure_neighbor_policy(model, config.get("neighbor_policy", "nearest"))
        if wall_hash:
            add_wall_projection(model)
        model.load_state_dict(weights["model"], strict=True)
        model.to(runtime.device).eval()
        if runtime.domain:
            runtime.domain.attach(model.net)
        with np.load(args.wall_cache) as cache:
            if str(cache["manifest_sha256"]) != store.manifest_hash:
                raise ValueError("Wall cache does not match the prepared mesh")
            distance = cache["distance"]
            threshold = float(cache["downstream_x"])
        ids, _, _ = store.geometry("ORI")
        owned = runtime.owned(torch.from_numpy(ids)).numpy()
        folder = args.prepared / "ORI"
        roles = np.load(folder / "roles.npy", mmap_mode="r")[owned]
        x = np.load(folder / "xyz.npy", mmap_mode="r")[owned, 0]
        with torch.no_grad():
            z = store.forward(model, "ORI", 6).cpu().numpy()[:, :3]
        truth = store.target("ORI", 6, owned)[:, :3].astype(np.float64)
        predicted = z * store.scale[:3] + store.mean[:3]
        if not np.isfinite(predicted).all():
            raise ValueError("Non-finite velocity prediction")
        squared = np.square(predicted - truth).sum(axis=1)
        energy = np.square(truth).sum(axis=1)
        names, values = group_metrics(x, distance[owned], roles, squared, energy, threshold)
        values = runtime.sum(torch.as_tensor(values, device=runtime.device)).cpu().numpy()
        total_nodes, total_sse, _ = values[0]
        interior_nodes, interior_sse, _ = values[1]
        rows = {}
        for name, (n, sse, reference) in zip(names, values):
            rows[name] = dict(nodes=int(n), vector_rmse_m_per_s=float(np.sqrt(sse/n)) if n else None,
                              relative_l2=float(np.sqrt(sse/reference)) if reference else None,
                              node_fraction=float(n/total_nodes), squared_error_fraction=float(sse/total_sse) if total_sse else None,
                              interior_node_fraction=float(n/interior_nodes) if name not in ("all", "interior") else None,
                              interior_error_fraction=float(sse/interior_sse) if name not in ("all", "interior") and interior_sse else None)
        if runtime.rank == 0:
            atomic_json(dict(case=6, best_epoch=weights["epoch"], distance="nearest_wall_vertex",
                             downstream_x_m=threshold, groups=rows), args.output)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    score = commands.add_parser("evaluate")
    for cmd in (prep, score):
        cmd.add_argument("--prepared", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
    prep.add_argument("--raw", type=Path, required=True)
    prep.add_argument("--workers", type=int, default=16)
    for flag in ("source", "checkpoint", "wall-cache"):
        score.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.prepared, args.raw, args.output, args.workers)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
