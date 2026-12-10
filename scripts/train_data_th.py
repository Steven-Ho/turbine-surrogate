"""Run Data_TH GeoTransolver parity, capacity, or fine-tuning experiments."""
import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist

from tfai.benchmarks.data_th import SCHEMES
from tfai.benchmarks.data_th_transfer import Runtime, SOURCE_MEMBERS, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-member", choices=SOURCE_MEMBERS, default="best_velocity.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schemes", nargs="+", choices=SCHEMES, default=["ORI"])
    parser.add_argument("--holdout-scheme", choices=SCHEMES)
    parser.add_argument("--mode", choices=("fit", "capacity", "parity"), default="fit")
    parser.add_argument("--init", choices=("transfer", "random"), default="transfer")
    parser.add_argument("--coordinates", choices=("target", "source"), default="target")
    parser.add_argument("--output-init", choices=("reset", "affine"), default="reset")
    parser.add_argument("--roles", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--backend")
    parser.add_argument("--amp", choices=("off", "bf16"), default="bf16")
    parser.add_argument("--nodes", type=int, default=100000, help="0 uses the entire fluid mesh")
    parser.add_argument("--chunk", type=int, default=32768)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--updates", type=int, default=0, help="optional per-launch budget")
    parser.add_argument("--freeze", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--equal-unfreeze-lr", action="store_true",
                        help="use the adapter's current learning rate for both groups at unfreeze")
    parser.add_argument("--no-early-stop", action="store_true", help="use the full epoch budget")
    parser.add_argument("--train-case", type=int, choices=range(1, 6), help="single training case diagnostic")
    parser.add_argument("--wall-features", type=Path, help="ORI nearest-wall-vertex distance cache")
    parser.add_argument("--response-method", choices=("delta", "residual", "film", "outlet"))
    parser.add_argument("--outlet-cache", type=Path)
    parser.add_argument("--neighbor-policy", choices=("nearest", "stratified", "warp"), default="nearest")
    parser.add_argument("--model-scale", choices=("base", "large"), default="base")
    parser.add_argument("--layers", type=int, help="override the number of GALE blocks")
    parser.add_argument("--slice-num", type=int, help="override the base GeoTransolver slice count")
    parser.add_argument("--velocity-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--diagnose-velocity", action="store_true", help="evaluate and plot train/validation with an existing best.pt")
    parser.add_argument("--test", action="store_true", help="evaluate the locked test split after model selection")
    parser.add_argument("--stop-file", type=Path)
    args = parser.parse_args()
    args.schemes = list(dict.fromkeys(args.schemes))
    if args.holdout_scheme and (len(args.schemes) < 2 or args.holdout_scheme not in args.schemes):
        parser.error("Include both the held-out scheme and another scheme in --schemes")
    if min(args.nodes, args.freeze, args.updates) < 0 or min(args.threads, args.epochs, args.chunk, args.lr) <= 0:
        parser.error("Invalid budget, dimensions or learning rate")
    if (args.train_case or args.wall_features) and args.schemes != ["ORI"]:
        parser.error("Single-case and wall-feature diagnostics require --schemes ORI")
    if not 0 < args.velocity_weight < float("inf"):
        parser.error("--velocity-weight must be finite and positive")
    if args.response_method and (args.schemes != ["ORI"] or args.train_case or args.holdout_scheme):
        parser.error("Response experiments require the five standard ORI training cases")
    if (args.response_method == "outlet") != (args.outlet_cache is not None):
        parser.error("--outlet-cache is required exactly when using the outlet response method")
    if args.model_scale == "large" and args.init != "random":
        parser.error("The large preset requires --init random with the current CR15 source")
    if args.layers is not None and (args.layers < 1 or (args.layers != 4 and args.init != "random")):
        parser.error("Non-default depth requires a positive layer count and --init random")
    if args.slice_num is not None and (args.slice_num < 1 or (args.slice_num != 64 and args.init != "random")):
        parser.error("Non-default slice counts require a positive count and --init random")
    if args.neighbor_policy == "warp" and args.device != "cuda":
        parser.error("Original Warp neighborhoods require NVIDIA CUDA")
    if args.mode == "capacity" and not 1 <= args.updates < 5:
        parser.error("Capacity mode requires an update budget from 1 to 4")
    if args.mode != "fit" and args.test:
        parser.error("Only a model selected in fit mode can evaluate the test split")
    if args.diagnose_velocity and (args.resume or args.test or args.mode != "fit"
                                   or not (args.output / "best.pt").is_file()):
        parser.error("Velocity diagnostics require an existing fit best.pt and no --resume or --test")
    if args.resume and not (args.output / "last.pt").is_file():
        parser.error("Resume expects a Data_TH last.pt in the run output directory")
    # Only rank zero owns and creates the output directory.
    if (os.environ.get("RANK", "0") == "0" and not args.resume
            and not args.diagnose_velocity and args.output.exists()):
        parser.error("Use a new output directory or --resume")
    torch.set_num_threads(args.threads)
    try:
        run(args, Runtime(args))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
