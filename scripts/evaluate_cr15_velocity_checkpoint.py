"""Score a frozen GeoTransolver velocity checkpoint on every CR15 test point."""
import argparse
from pathlib import Path

import torch

from tfai.benchmarks.cr15 import CR15Normalizer, FIELDS, load_prepared
from tfai.benchmarks.cr15_models import make_model
from tfai.benchmarks.cr15_training import evaluate
from tfai.benchmarks.fann_training import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, default=Path("runs/cr15_prepared_v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()

    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    prepared = load_prepared(args.prepared)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if (checkpoint.get("schema") != "cr15-velocity-best-v1"
            or config.get("model", "GeoTransolver") != "GeoTransolver"
            or checkpoint.get("fields") != FIELDS):
        raise ValueError("Expected a GeoTransolver five-field velocity checkpoint")
    if checkpoint["cache_identity"] != prepared["identity"]:
        raise ValueError("Checkpoint and prepared dataset have different cache identities")
    norm = CR15Normalizer(prepared, config.get("point_types", False))
    if norm.state() != checkpoint["normalization"]:
        raise ValueError("Checkpoint normalization differs from the prepared dataset")
    model = make_model(prepared, config).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval_query_cap = 0
    test = evaluate(model, norm, prepared, "test", device)
    if (test["cases"] != len(prepared["paths"]["test"])
            or test["nodes"] != sum(prepared["nodes"]["test"])):
        raise RuntimeError("Full test coverage check failed")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(dict(checkpoint=str(args.checkpoint.resolve()),
                     best_epoch=checkpoint["completed_epochs"],
                     cache_identity=prepared["identity"], test=test), args.output)
    print(f"CR15 full test: cases={test['cases']} nodes={test['nodes']} "
          f"velocity_relative_L2={test['velocity_vector_relative_l2']:.8g} "
          f"normalized_MSE={test['normalized_mse']:.8g}", flush=True)


if __name__ == "__main__":
    main()
