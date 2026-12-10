"""Evaluate existing ORI best weights and draw native-cell S1 sections."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from tfai.benchmarks.cr15 import CR15GeoTransolver
from tfai.benchmarks.data_th_s1 import build_sections, plot_section
from tfai.benchmarks.data_th_transfer import CaseStore, Runtime, configure_neighbor_policy, source_checkpoint
from tfai.benchmarks.data_th_velocity_plots import velocity_response_metrics
from tfai.benchmarks.fann_training import atomic_json



def thermal_response_metrics(high, low):
    actual_change = high[0].astype(np.float64) - low[0]
    predicted_change = high[1].astype(np.float64) - low[1]
    fields = {}
    for i, (name, unit) in enumerate((("static_pressure", "Pa"), ("static_temperature", "K"))):
        actual, predicted = actual_change[:, i], predicted_change[:, i]
        cfd_rms = float(np.sqrt(np.mean(actual**2)))
        model_rms = float(np.sqrt(np.mean(predicted**2)))
        rmse = float(np.sqrt(np.mean((predicted - actual)**2)))
        fields[name] = dict(unit=unit, cfd_rms=cfd_rms, predicted_rms=model_rms, rmse=rmse,
                            relative_l2=rmse / cfd_rms if cfd_rms else None,
                            amplitude_ratio=model_rms / cfd_rms if cfd_rms else None,
                            cfd_mean_change=float(actual.mean()), predicted_mean_change=float(predicted.mean()))
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "source", "raw", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--thermal-response-only", action="store_true")
    args = parser.parse_args()
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = weights["settings"]
    if config["schemes"] != ["ORI"] or config["nodes"] != 0 or config["device"] != "cuda":
        raise ValueError("Select a whole-domain ORI GPU best.pt")
    torch.set_num_threads(config["threads"])
    source, digest = source_checkpoint(args.source, config["source_member"])
    runtime = Runtime(SimpleNamespace(**config))
    store = CaseStore(SimpleNamespace(prepared=args.prepared, **config), source["normalization"], runtime)
    if store.manifest_hash != config["manifest_sha256"] or digest != config["source_sha256"]:
        raise ValueError("Dataset manifest or CR15 source differs from the trained model")
    model = CR15GeoTransolver(scale="base", amp="off", chunk=config["chunk"], point_types=True)
    configure_neighbor_policy(model, config.get("neighbor_policy", "nearest"))
    model.load_state_dict(weights["model"], strict=True)
    model.to(runtime.device).eval()
    args.output.mkdir(parents=True)
    if args.thermal_response_only:
        ids, _, _ = store.geometry("ORI")
        endpoints = {}
        with torch.no_grad():
            for case in (1, 5):
                actual = store.target("ORI", case, ids)[:, 3:].copy()
                output = store.forward(model, "ORI", case)[:, 3:].cpu().numpy()
                predicted = output * store.scale[3:] + store.mean[3:]
                if not np.isfinite(predicted).all():
                    raise ValueError(f"Non-finite pressure or temperature for case{case:03}")
                endpoints[case] = (actual, predicted)
        report = dict(best_epoch=weights["epoch"], nodes=len(ids), high_case=1, low_case=5,
                      high_backpressure_pa=store.operating("ORI", 1)["outlet_backpressure"],
                      low_backpressure_pa=store.operating("ORI", 5)["outlet_backpressure"],
                      fields=thermal_response_metrics(endpoints[1], endpoints[5]))
        atomic_json(report, args.output / "metrics.json")
        print(json.dumps(report), flush=True)
        return
    radii = (0.330, 0.360, 0.390)
    mesh = args.prepared / "ORI" / "xyz.npy"
    cgns = args.raw / store.members["ORI"]["cases"]["1"]["source"]
    sections = build_sections(mesh, cgns, radii)
    ids, _, _ = store.geometry("ORI")
    endpoint_velocity = {}
    metrics = {}
    with torch.no_grad():
        for case in (1, 5, 6):
            target = store.target("ORI", case, ids)[:, :3].copy()
            out = store.forward(model, "ORI", case)[:, :3].cpu().numpy()
            predicted = (out * store.scale[:3] + store.mean[:3]).astype(np.float32)
            if not np.isfinite(predicted).all():
                raise ValueError(f"Non-finite velocity prediction for ORI case{case:03}")
            name = f"case{case:03}"
            metrics[name] = velocity_response_metrics(target, predicted)
            for radius, section in sections.items():
                mm = round(radius * 1000)
                plot_section(section, section.interpolate(target), section.interpolate(predicted),
                             args.output / f"{name}_r{mm}.png", f"ORI {name} | S1 r = {mm} mm")
            if case in (1, 5):
                endpoint_velocity[case] = (target, predicted)
            print(json.dumps(dict(case=case, **metrics[name])), flush=True)
    actual_high, predicted_high = endpoint_velocity[1]
    actual_low, predicted_low = endpoint_velocity[5]
    fields = {
        "endpoint_mean": ((actual_high + actual_low) / 2, (predicted_high + predicted_low) / 2),
        "case001_minus_case005": (actual_high - actual_low, predicted_high - predicted_low),
    }
    for name, (target, predicted) in fields.items():
        metrics[name] = velocity_response_metrics(target, predicted)
        for radius, section in sections.items():
            mm = round(radius * 1000)
            plot_section(section, section.interpolate(target), section.interpolate(predicted),
                         args.output / f"{name}_r{mm}.png", f"ORI {name.replace('_', ' ')} | S1 r = {mm} mm",
                         response=name == "case001_minus_case005")
    atomic_json(dict(best_epoch=weights["epoch"], fields=metrics,
                     sections={str(round(1000*r)): len(section.triangles) for r, section in sections.items()}),
                args.output / "metrics.json")


if __name__ == "__main__":
    main()
