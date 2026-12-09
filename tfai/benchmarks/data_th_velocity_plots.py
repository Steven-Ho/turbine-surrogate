"""Speed and vector error on a cylindrical node slice of the Data_TH mesh."""
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def plot_velocity(mesh, indices, truth, prediction, output, scheme, case):
    xyz = np.load(mesh, mmap_mode="r")[indices]
    radius = 0.340
    radial = np.hypot(xyz[:, 1], xyz[:, 2])
    mask = np.abs(radial - radius) <= 0.0005
    if not mask.any():
        raise ValueError(f"No nodes in the r=340 ±0.5 mm slice for {scheme}/case{case:03}")
    x = xyz[mask, 0] * 1000
    arc = radius * np.arctan2(xyz[mask, 1], xyz[mask, 2]) * 1000
    actual = truth[mask]
    predicted = prediction[mask]
    figure = Figure(figsize=(14, 4.6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3, sharex=True, sharey=True)
    panels = (
        ("CFD speed", np.linalg.norm(actual, axis=1), 1200, "viridis"),
        ("Predicted speed", np.linalg.norm(predicted, axis=1), 1200, "viridis"),
        ("Velocity vector error", np.linalg.norm(predicted - actual, axis=1), 600, "magma"),
    )
    for axis, (title, values, upper, cmap) in zip(axes, panels):
        artist = axis.scatter(x, arc, c=values, s=2, linewidths=0, vmin=0, vmax=upper, cmap=cmap)
        axis.set(title=title, xlabel="Axial x (mm)", aspect="equal")
        figure.colorbar(artist, ax=axis, label="m/s", extend="max")
    axes[0].set_ylabel("Circumferential arc (mm)")
    figure.suptitle(f"{scheme} case{case:03} | fluid nodes at r = 340 ± 0.5 mm | n = {len(x):,}")
    figure.savefig(output, dpi=160)
