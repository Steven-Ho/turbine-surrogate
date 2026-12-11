"""Measure portable ISLA with nested query sets on one actual CR15 geometry."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from probe_isla_runtime import load_portable_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--queries", type=int, nargs="+", default=[16, 64, 256])
    parser.add_argument("--surfaces", nargs="+", choices=("coarse", "full"), default=["coarse", "full"])
    parser.add_argument("--chunk-pairs", type=int, default=262144)
    args = parser.parse_args()
    queries = sorted(set(args.queries))
    if min(queries) < 1 or args.chunk_pairs < 1:
        parser.error("Query counts and pair budget must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No visible accelerator")
    args.output.mkdir(parents=True, exist_ok=False)
    ISLA, Mesh = load_portable_model()

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    report = {"geometry": str(args.geometry), "torch": str(torch.__version__), "device": str(device),
              "chunk_pairs": args.chunk_pairs, "runs": [], "state": "running"}
    report_path = args.output / "status.json"

    def save():
        path = report_path.with_suffix(".tmp")
        path.write_text(json.dumps(report, indent=2) + "\n")
        path.replace(report_path)

    try:
        with np.load(args.geometry, allow_pickle=False) as data:
            pool = data["queries"]
            indices = np.random.default_rng(42).choice(len(pool), max(queries), replace=False)
            positions = torch.as_tensor(pool[indices], device=device)
            for surface in dict.fromkeys(args.surfaces):
                xyz = torch.as_tensor(data[f"{surface}_points"], device=device)
                triangles = torch.as_tensor(data[f"{surface}_triangles"], dtype=torch.long, device=device)
                boundary = {"fluid_boundary": Mesh(xyz, triangles)}
                for count in queries:
                    report["current"] = {"surface": surface, "triangles": len(triangles), "queries": count}
                    save()
                    torch.manual_seed(42)
                    model = ISLA(output_schema={"velocity": {"rank": 1}, "pressure": {"rank": 0},
                                                "temperature": {"rank": 0}},
                                 boundary_schemas={"fluid_boundary": {}}, global_schema={}, interior=True,
                                 hidden=32, n_layers=2, n_slices=8, n_boundary_tokens=len(triangles),
                                 query_chunk_pairs=args.chunk_pairs).to(device)
                    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    sync()
                    start = time.perf_counter()
                    fields = model(boundary_meshes=boundary, prediction_points=positions[:count], global_data={}).point_data
                    outputs = torch.column_stack((fields["velocity"], fields["pressure"], fields["temperature"]))
                    loss = outputs.square().mean()
                    sync()
                    forward_seconds = time.perf_counter() - start
                    start = time.perf_counter()
                    loss.backward()
                    optimizer.step()
                    sync()
                    row = dict(report["current"], forward_seconds=forward_seconds,
                               backward_update_seconds=time.perf_counter() - start,
                               synthetic_loss=float(loss.detach()))
                    if device.type == "cuda":
                        row["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
                    if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all()
                                                       for p in model.parameters()):
                        raise ValueError("Nonfinite loss or incomplete/invalid gradients")
                    report["runs"].append(row)
                    save()
                    print(json.dumps(row), flush=True)
                    del model, optimizer, fields, outputs, loss
        report.pop("current")
        report["state"] = "passed"
    except Exception as error:
        report.update(state="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
