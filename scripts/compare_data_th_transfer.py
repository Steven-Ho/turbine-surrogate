"""Compare matched transfer and random initialization runs by validation and test."""
import argparse
import json
from pathlib import Path
from statistics import median

from tfai.benchmarks.fann_training import atomic_json


def report(path):
    return json.loads((path / "report.json").read_text())


def paired(a, b, split):
    aa, bb = a[split], b[split]
    interpolation, = a[f"{split}_interpolation"]
    if a.get("samples") != b.get("samples"):
        raise ValueError("A and B have different sampling identities")
    if aa["nodes"] != bb["nodes"] or aa["nodes"] != interpolation["nodes"]:
        raise ValueError("A, B and interpolation must score the same nodes")
    v_a, v_b = [result["velocity_vector_relative_l2"] for result in (aa, bb)]
    return dict(transfer=v_a, random=v_b, interpolation=interpolation["velocity_vector_relative_l2"],
                relative_improvement_over_random=1 - v_a / v_b,
                static_pressure_rmse_change=aa["rmse"][3] / bb["rmse"][3] - 1,
                static_temperature_rmse_change=aa["rmse"][4] / bb["rmse"][4] - 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer", type=Path, nargs="+", required=True)
    parser.add_argument("--random", type=Path, nargs="+", required=True, help="may include both random LR candidates per seed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    random_runs = [(path, report(path)) for path in args.random]
    runs, seeds = [], set()
    controls = ("schemes", "holdout_scheme", "coordinates", "roles", "nodes", "chunk", "epochs", "amp",
                "manifest_sha256", "world_size", "normalization")
    for path in args.transfer:
        a = report(path)
        settings = a["settings"]
        seed = settings["seed"]
        if seed in seeds or settings["init"] != "transfer" or len(settings["schemes"]) != 1:
            raise ValueError("Expected one transfer report per seed for the fixed-geometry decision")
        seeds.add(seed)
        candidates = [(p, b) for p, b in random_runs if b["settings"]["seed"] == seed]
        if not candidates or any(b["settings"]["init"] != "random" or
                                 any(settings[key] != b["settings"][key] for key in controls) for _, b in candidates):
            raise ValueError(f"Missing or unmatched random initialization reports for seed {seed}")
        winner, b = min(candidates, key=lambda row: row[1]["validation"]["velocity_vector_relative_l2"])
        row = dict(seed=seed, transfer_report=str(path), random_report=str(winner),
                   validation=paired(a, b, "validation"))
        if "test" in a and "test" in b:
            row["test"] = paired(a, b, "test")
        runs.append(row)
    validation = {key: median(row["validation"][key] for row in runs) for key in runs[0]["validation"]}
    passed = (len(seeds) >= 3 and validation["relative_improvement_over_random"] >= .05
              and validation["transfer"] < validation["interpolation"]
              and validation["static_pressure_rmse_change"] <= .05 and validation["static_temperature_rmse_change"] <= .05)
    result = dict(validation=validation, proposed_gate_passed=passed, runs=runs)
    if all("test" in row for row in runs):
        result["test"] = {key: median(row["test"][key] for row in runs) for key in runs[0]["test"]}
    atomic_json(result, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
