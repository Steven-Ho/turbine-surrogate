"""Speed and vector error on a cylindrical node slice of the Data_TH mesh."""
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def velocity_response_metrics(actual, predicted):
    actual = actual.astype(np.float64)
    predicted = predicted.astype(np.float64)
    reference_energy = np.einsum("ij,ij->", actual, actual)
    prediction_energy = np.einsum("ij,ij->", predicted, predicted)
    dot = np.einsum("ij,ij->", actual, predicted)
    delta = predicted - actual
    return dict(
        nodes=len(actual),
        cfd_rms_m_per_s=float(np.sqrt(reference_energy / len(actual))),
        model_rms_m_per_s=float(np.sqrt(prediction_energy / len(actual))),
        relative_l2=float(np.sqrt(np.einsum("ij,ij->", delta, delta) / reference_energy)) if reference_energy else None,
        amplitude_ratio=float(np.sqrt(prediction_energy / reference_energy)) if reference_energy else None,
        vector_alignment=float(dot / (np.sqrt(reference_energy) * np.sqrt(prediction_energy)))
        if reference_energy and prediction_energy else None,
    )


def plot_velocity(mesh, indices, truth, prediction, output, scheme, case):
    is_response = isinstance(case, str)
    case_label = case if is_response else f"{case:03}"
    speed_limit, error_limit = (400, 400) if is_response else (1200, 600)
    field = "velocity change" if is_response else "speed"
    error_label = "Response vector error" if is_response else "Velocity vector error"
    xyz = np.load(mesh, mmap_mode="r")[indices]
    radius = 0.340
    radial = np.hypot(xyz[:, 1], xyz[:, 2])
    mask = np.abs(radial - radius) <= 0.0005
    if not mask.any():
        raise ValueError(f"No nodes in the r=340 ±0.5 mm slice for {scheme}/case{case_label}")
    x = xyz[mask, 0] * 1000
    arc = radius * np.arctan2(xyz[mask, 1], xyz[mask, 2]) * 1000
    actual = truth[mask]
    predicted = prediction[mask]
    figure = Figure(figsize=(14, 4.6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3, sharex=True, sharey=True)
    panels = (
        (f"CFD {field}", np.linalg.norm(actual, axis=1), speed_limit, "viridis"),
        (f"Predicted {field}", np.linalg.norm(predicted, axis=1), speed_limit, "viridis"),
        (error_label, np.linalg.norm(predicted - actual, axis=1), error_limit, "magma"),
    )
    for axis, (title, values, upper, cmap) in zip(axes, panels):
        artist = axis.scatter(x, arc, c=values, s=2, linewidths=0, vmin=0, vmax=upper, cmap=cmap)
        axis.set(title=title, xlabel="Axial x (mm)", aspect="equal")
        figure.colorbar(artist, ax=axis, label="m/s", extend="max")
    axes[0].set_ylabel("Circumferential arc (mm)")
    figure.suptitle(f"{scheme} case{case_label} | fluid nodes at r = 340 ± 0.5 mm | n = {len(x):,}")
    figure.savefig(output, dpi=160)
