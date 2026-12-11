"""One-device official ISLA forward/backward probe with optional cross-runtime parity."""
import argparse
from copy import deepcopy
from importlib.metadata import PackageNotFoundError, version
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
import time


def fixture(device):
    import torch

    # Closed tetrahedron. Wind all faces so their normals point into the fluid.
    points = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], device=device)
    cells = torch.tensor([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]], device=device).flip(-1)
    queries = torch.tensor([[.10, .14, .20], [.22, .17, .11], [.16, .31, .12], [.34, .11, .23]],
                           device=device)
    return points, cells, queries


def installed_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def load_portable_model():
    # The synthetic probe only needs the vendored Torch backend. Importing tfai
    # would also initialize the dataset readers and their VTK/OpenGL dependencies.
    package = Path(__file__).resolve().parents[1] / "tfai/models/_vendor/isla_torch"
    spec = spec_from_file_location("_isla_probe_backend", package / "__init__.py",
                                   submodule_search_locations=[str(package)])
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load portable ISLA from {package}")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.ISLA, module.Mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("official", "portable"), default="official")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="probe.pt from a successful reference run")
    parser.add_argument("--theta", type=float, choices=(0, 1), default=0)
    parser.add_argument("--kernels", choices=("reference", "auto"), default="reference")
    args = parser.parse_args()
    if args.backend == "portable" and (args.theta != 0 or args.kernels != "reference"):
        parser.error("Portable ISLA supports --theta 0 --kernels reference")
    args.output.mkdir(parents=True, exist_ok=False)
    stage = "torch-import"
    report = dict(device=args.device, backend=args.backend, python=sys.version.split()[0],
                  packages={name: installed_version(name) for name in ("nvidia-physicsnemo", "warp-lang", "triton")},
                  theta=args.theta, kernels=args.kernels)
    try:
        import torch

        report.update(torch=str(torch.__version__), cuda_build=torch.version.cuda, hip_build=torch.version.hip)
        stage = "isla-import"
        if args.backend == "portable":
            ISLA, Mesh = load_portable_model()
        else:
            import physicsnemo
            from physicsnemo.experimental.models.isla import ISLA
            from physicsnemo.mesh import Mesh

            report["physicsnemo_source"] = physicsnemo.__file__

        stage = "setup"
        device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("No visible accelerator in this runtime")
            report["gpu"] = torch.cuda.get_device_name(device)
            torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(42)
        model = ISLA(output_schema={"velocity": {"rank": 1}, "pressure": {"rank": 0},
                                    "temperature": {"rank": 0}},
                     boundary_schemas={"wall": {}}, global_schema={"condition": {"rank": 0}},
                     interior=True, hidden=32, n_layers=2, n_slices=8, n_boundary_tokens=4,
                     tree_read_theta=args.theta, query_chunk_pairs=1024)
        if args.backend == "official":
            model.reference_kernels = args.kernels == "reference"
        if args.reference:
            reference = torch.load(args.reference, map_location="cpu", weights_only=True)
            if reference["theta"] != args.theta:
                raise ValueError("Use the same tree angle as the stored reference")
            model.load_state_dict(reference["initial"])
        initial = deepcopy(model.state_dict())
        model = model.to(device)
        points, cells, queries = fixture(device)
        mesh = Mesh(points=points, cells=cells)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        start = time.perf_counter()
        stage = "forward"
        fields = model(boundary_meshes={"wall": mesh}, prediction_points=queries,
                       global_data={"condition": torch.tensor(.5, device=device)}).point_data
        prediction = torch.column_stack((fields["velocity"], fields["pressure"], fields["temperature"]))
        if prediction.shape != (len(queries), 5) or not torch.isfinite(prediction).all():
            raise ValueError("Expected a finite five-field output for each query")
        stage = "backward"
        target = torch.linspace(-.5, .5, prediction.numel(), device=device).reshape_as(prediction)
        loss = (prediction - target).square().mean()
        loss.backward()
        gradients = {name: p.grad.detach().cpu() for name, p in model.named_parameters() if p.grad is not None}
        missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
        if missing or not all(torch.isfinite(g).all() for g in gradients.values()):
            raise ValueError(f"Invalid gradient coverage, missing={missing}")
        stage = "update"
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            report["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
        updated = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        prediction = prediction.detach().cpu()
        if not any(not torch.equal(initial[key], value) for key, value in updated.items()):
            raise ValueError("Optimizer did not change any parameters")
        if args.reference:
            stage = "compare"
            torch.testing.assert_close(prediction, reference["prediction"], rtol=2e-3, atol=1e-5)
            torch.testing.assert_close(loss.detach().cpu(), reference["loss"], rtol=2e-3, atol=1e-5)
            torch.testing.assert_close(gradients, reference["gradients"], rtol=2e-3, atol=1e-5)
            torch.testing.assert_close(updated, reference["updated"], rtol=2e-3, atol=1e-5)
        torch.save(dict(theta=args.theta, initial=initial, prediction=prediction,
                        gradients=gradients, loss=loss.detach().cpu(), updated=updated), args.output / "probe.pt")
        report.update(state="passed", loss=float(loss.detach()), parameter_tensors=len(gradients),
                      seconds=time.perf_counter() - start)
    except Exception as error:
        report.update(state="failed", stage=stage, error=f"{type(error).__name__}: {error}")
        raise
    finally:
        (args.output / "status.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
