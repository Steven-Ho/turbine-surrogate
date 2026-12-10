"""Evaluate fixed-mesh ORI interpolation and snapshot POD without materializing modes."""
import argparse
import json
from pathlib import Path

import numpy as np


def snapshot_statistics(snapshots, block=131072):
    count = len(snapshots[0])
    gram = np.zeros((5, len(snapshots), len(snapshots)))
    sums = np.zeros((5, len(snapshots)))
    for start in range(0, count, block):
        values = np.asarray([field[start:start + block] for field in snapshots], dtype=np.float64)
        sums += values.sum(axis=1).T
        for channel in range(5):
            rows = np.ascontiguousarray(values[:, :, channel])
            gram[channel] += rows @ rows.T
    return gram, sums, count


def scores(gram, count, estimate, truth):
    error = estimate - truth
    squared = np.maximum(np.einsum("i,cij,j->c", error, gram, error), 0)
    energy = np.einsum("i,cij,j->c", truth, gram, truth)
    rms = np.sqrt(squared / count)
    return dict(velocity_relative_l2=float(np.sqrt(squared[:3].sum() / energy[:3].sum())),
                velocity_vector_rmse_mps=float(np.linalg.norm(rms[:3])),
                pressure_rmse_pa=float(rms[3]), temperature_rmse_k=float(rms[4]))


class SnapshotModel:
    def __init__(self, train, pressures, gram, sums, count):
        self.ids = sorted(train, key=pressures.__getitem__)
        self.pressures = pressures[self.ids]
        self.samples = np.eye(len(pressures))[self.ids]
        self.mean = self.samples.mean(axis=0)
        centered = self.samples - self.mean
        variance = gram.diagonal(axis1=1, axis2=2)[:, self.ids].mean(axis=1) / count
        variance -= (sums[:, self.ids].mean(axis=1) / count) ** 2
        scale = np.maximum(np.sqrt(np.maximum(variance, 0)), [1, 1, 1, 100, 1])
        self.inner = np.sum(gram / scale[:, None, None] ** 2, axis=0) / count
        eigenvalues, eigenvectors = np.linalg.eigh(centered @ self.inner @ centered.T)
        keep = eigenvalues > eigenvalues[-1] * 1e-10
        self.modes = (eigenvectors[:, keep].T @ centered / np.sqrt(eigenvalues[keep])[:, None])[::-1]
        self.energy = (eigenvalues[keep][::-1] / eigenvalues[keep].sum()).tolist()

    def linear(self, pressure):
        high = int(np.clip(np.searchsorted(self.pressures, pressure), 1, len(self.ids) - 1))
        low = high - 1
        weight = (pressure - self.pressures[low]) / (self.pressures[high] - self.pressures[low])
        return self.samples[low] + weight * (self.samples[high] - self.samples[low])

    def project(self, snapshot, rank):
        modes = self.modes[:rank]
        return self.mean + (modes @ self.inner @ (snapshot - self.mean)) @ modes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.prepared / "manifest.json").read_text())
    source = manifest["schemes"]["ORI"]
    cases = sorted(map(int, source["cases"]))
    indices = {case: i for i, case in enumerate(cases)}
    pressures = np.array([source["cases"][str(case)]["conditions"]["outlet_backpressure"] for case in cases])
    snapshots = [np.load(args.prepared / "ORI" / f"case{case:03}.npy", mmap_mode="r") for case in cases]
    gram, sums, count = snapshot_statistics(snapshots)
    truth = np.eye(len(cases))
    train = [indices[case] for case in manifest["splits"]["train"]]

    def evaluate(model, case, ranks):
        i = indices[case]
        linear = model.linear(pressures[i])
        return dict(case=case, pressure_pa=pressures[i],
                    extrapolation=bool(pressures[i] < model.pressures[0] or pressures[i] > model.pressures[-1]),
                    linear=scores(gram, count, linear, truth[i]),
                    pod={rank: scores(gram, count, model.project(linear, rank), truth[i]) for rank in ranks},
                    oracle={rank: scores(gram, count, model.project(truth[i], rank), truth[i]) for rank in ranks})

    def fit(ids):
        return SnapshotModel(ids, pressures, gram, sums, count)

    folds = [evaluate(fit([j for j in train if j != i]), cases[i], range(1, 4)) for i in train]
    cv = {rank: np.mean([fold["pod"][rank]["velocity_relative_l2"] for fold in folds
                         if not fold["extrapolation"]]) for rank in range(1, 4)}
    selected = min(cv, key=cv.__getitem__)
    model = fit(train)
    holdouts = [evaluate(model, case, range(1, 5))
                for split in ("validation", "test") for case in manifest["splits"][split]]
    for row in holdouts:
        assert np.isclose(row["linear"]["velocity_relative_l2"],
                          row["pod"][len(model.modes)]["velocity_relative_l2"], atol=1e-9)
    response = []
    for case in (1, 6, 7):
        reference = 5 if case == 1 else 2
        a, b = indices[case], indices[reference]
        first, second = model.linear(pressures[a]), model.linear(pressures[b])
        actual = truth[a] - truth[b]
        row = dict(case=case, reference_case=reference)
        for name, predicted in [("linear", first - second)] + [
            (f"pod{rank}", model.project(first, rank) - model.project(second, rank)) for rank in range(1, 5)
        ]:
            velocity_gram = gram[:3].sum(axis=0)
            norm = np.sqrt(actual @ velocity_gram @ actual)
            amplitude = np.sqrt(max(predicted @ velocity_gram @ predicted, 0))
            row[name] = dict(**scores(gram, count, predicted, actual),
                             amplitude_ratio=float(amplitude / norm),
                             direction_cosine=float(predicted @ velocity_gram @ actual / (amplitude * norm))
                             if amplitude else None)
        response.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(nodes=count, selected_rank=selected, cv_velocity_l2=cv,
                                          modal_energy=model.energy, folds=folds, holdouts=holdouts,
                                          response=response), indent=2) + "\n")


if __name__ == "__main__":
    main()
