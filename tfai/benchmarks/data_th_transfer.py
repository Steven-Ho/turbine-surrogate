"""GeoTransolver warm start and single-case distributed training for Data_TH."""
import hashlib
import io
import json
import os
import resource
import time
from contextlib import nullcontext
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.distributed as dist

from .cr15 import CR15GeoTransolver
from .data_th import BLOCK, FIELDS, SCHEMA, UNITS, sample_ids
from .fann_training import atomic_json
from tfai.models._vendor.geotransolver2.domain_parallel import Domain
from tfai.utils.torch_utils import atomic_torch_save

ADAPT_PREFIXES = ("net.model.preprocess.", "net.model.context_builder.global_tokenizer.", "net.model.ln_mlp_out.", "response_film")
ROLE_WEIGHT = "net.model.preprocess.0.layers.0.weight"
SCALE_FLOOR = np.array([1, 1, 1, 100, 1])
SOURCE_MEMBERS = ("best_velocity.pt", "best.pt")


class Runtime:
    def __init__(self, args):
        self.rank = int(os.environ.get("RANK", "0"))
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.device = torch.device(args.device)
        if self.device.type == "cuda":
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.amp = args.amp
        self.domain = None
        if self.world > 1:
            dist.init_process_group(args.backend or ("nccl" if args.device == "cuda" else "gloo"))
            self.domain = Domain(self.world)

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16) if self.amp == "bf16" else nullcontext()

    def sum(self, value):
        if self.domain:
            dist.all_reduce(value, group=self.domain.group)
        return value

    def owned(self, value):
        return self.domain.select(value) if self.domain else value

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        if self.domain:
            dist.barrier()

    def capacity(self):
        row = dict(rank=self.rank, device=str(self.device), host=os.uname().nodename,
                   process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        if self.device.type == "cuda":
            row["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated(self.device) / 1024**2
            row["cuda_peak_reserved_mib"] = torch.cuda.max_memory_reserved(self.device) / 1024**2
        if self.domain:
            values = [None] * self.world
            dist.all_gather_object(values, row)
            return values
        return [row]


def source_checkpoint(path, member):
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            entry, = [name for name in archive.namelist() if Path(name).name == member]
            raw = archive.read(entry)
    else:
        raw = path.read_bytes()
    # NumPy RNG state is present in the full CR15 training checkpoint.
    with torch.serialization.safe_globals([np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype("uint32"))]):
        state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    expected = "cr15-velocity-best-v1" if member == "best_velocity.pt" else "cr15-training-v1"
    if state.get("schema") != expected or tuple(state["fields"]) != FIELDS or not state["config"]["point_types"] or state["config"]["scale"] != "base":
        raise ValueError("Source must be a compatible CR15 base five-field role checkpoint")
    norm = state["normalization"]
    if not norm["length"] > 0 or not np.isfinite(np.r_[norm["origin"], norm["mean"], norm["scale"], norm["boundaries"], norm["boundary_scale"]]).all():
        raise ValueError("Invalid source normalizer")
    return state, hashlib.sha256(raw).hexdigest()


class CaseStore:
    def __init__(self, args, source, runtime):
        self.root = args.prepared
        raw = (self.root / "manifest.json").read_bytes()
        self.manifest_hash = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(raw)
        if manifest["schema"] != SCHEMA or tuple(manifest["fields"]) != FIELDS:
            raise ValueError("Unexpected Data_TH cache")
        self.members = manifest["schemes"]
        self.splits = {key: [(scheme, case) for scheme in args.schemes for case in values]
                       for key, values in manifest["splits"].items()}
        if args.holdout_scheme:
            self.splits["train"] = [pair for pair in self.splits["train"] if pair[0] != args.holdout_scheme]
            self.splits["validation"] = [pair for pair in self.splits["validation"] if pair[0] != args.holdout_scheme]
            self.splits["test"] = [(args.holdout_scheme, case) for cases in manifest["splits"].values() for case in cases]
        train_case = getattr(args, "train_case", None)
        if train_case is not None:
            self.splits["train"] = [pair for pair in self.splits["train"] if pair[1] == train_case]
        self.wall_distance = None
        self.wall_hash = None
        wall_features = getattr(args, "wall_features", None)
        if wall_features is not None:
            self.wall_hash = hashlib.sha256(wall_features.read_bytes()).hexdigest()
            with np.load(wall_features) as wall:
                if str(wall["manifest_sha256"]) != self.manifest_hash:
                    raise ValueError("Wall features do not match the prepared ORI mesh")
                self.wall_distance = wall["distance"]
            if (self.wall_distance.shape != (self.members["ORI"]["nodes"],)
                    or not np.isfinite(self.wall_distance).all() or (self.wall_distance < 0).any()):
                raise ValueError("Invalid ORI wall-distance features")
        train_schemes = sorted({scheme for scheme, case in self.splits["train"]})
        statistics = [self.members[scheme]["statistics"] for scheme in train_schemes]
        if any(row["source_split"] != "train" for row in statistics):
            raise ValueError("Target normalization requires train-only statistics")
        weights = np.array([row["count"] for row in statistics], dtype=float)
        means = np.array([row["mean"] for row in statistics])
        stds = np.array([row["std"] for row in statistics])
        self.mean = np.average(means, weights=weights, axis=0)
        self.scale = np.maximum(np.sqrt(np.average(stds**2 + (means - self.mean)**2, weights=weights, axis=0)), SCALE_FLOOR)
        self.response_method = getattr(args, "response_method", None)
        self.outlet = None
        self.outlet_hash = None
        self.response_reference = None
        if self.response_method in ("film", "outlet"):
            pressures = [self.operating(s, c)["outlet_backpressure"] for s, c in self.splits["train"]]
            self.pressure_center = float(np.mean(pressures))
            self.pressure_scale = float(np.std(pressures))
            if self.pressure_scale <= 0:
                raise ValueError("Training backpressures must vary")
        if self.response_method == "outlet":
            self.outlet_hash = hashlib.sha256(args.outlet_cache.read_bytes()).hexdigest()
            with np.load(args.outlet_cache) as outlet:
                if str(outlet["manifest_sha256"]) != self.manifest_hash:
                    raise ValueError("Outlet cache does not match the ORI mesh")
                ids = outlet["outlet_ids"]
            nodes = self.members["ORI"]["nodes"]
            if len(ids) == 0 or ids.min() < 0 or ids.max() >= nodes:
                raise ValueError("Invalid outlet vertices")
            self.outlet = np.zeros(nodes, dtype=bool)
            self.outlet[ids] = True
        self.outlet_owned = None
        self.source = source
        self.runtime = runtime
        self.use_roles = args.roles
        self.count = args.nodes
        self.geometry_cache = {}
        self.sample_info = {}
        if args.coordinates == "source":
            self.origin = np.array(source["origin"], dtype=np.float32)
            self.length = source["length"]
        else:
            bounds = np.array([self.members[scheme]["bounds"] for scheme in train_schemes])
            self.origin = bounds[:, 0].min(0).astype(np.float32)
            self.length = float((bounds[:, 1].max(0) - self.origin).max())

    def geometry(self, scheme):
        if scheme not in self.geometry_cache:
            folder = self.root / scheme
            xyz = np.load(folder / "xyz.npy", mmap_mode="r")
            roles = np.load(folder / "roles.npy", mmap_mode="r")
            ids = sample_ids(xyz, roles, self.count)
            geometry = torch.as_tensor((xyz[ids] - self.origin) / self.length, device=self.runtime.device)
            owners = self.runtime.owned(torch.from_numpy(roles[ids]))
            features = torch.zeros((len(owners), 5), device=self.runtime.device)
            if self.use_roles:
                features.scatter_(1, owners.long().to(self.runtime.device)[:, None], 1)
            parts = [self.runtime.owned(geometry), features]
            if self.wall_distance is not None:
                owned = self.runtime.owned(torch.from_numpy(ids)).numpy()
                scaled = np.log1p(self.wall_distance[owned] * 1000)
                parts.append(torch.as_tensor(scaled, device=self.runtime.device, dtype=geometry.dtype)[:, None])
            if self.outlet is not None:
                owned = self.runtime.owned(torch.from_numpy(ids)).numpy()
                self.outlet_owned = torch.as_tensor(self.outlet[owned], device=self.runtime.device,
                                                    dtype=geometry.dtype)[:, None]
            if self.response_method == "residual":
                owned = self.runtime.owned(torch.from_numpy(ids)).numpy()
                reference = (self.target(scheme, 3, owned) - self.mean) / self.scale
                self.response_reference = torch.as_tensor(reference, device=self.runtime.device, dtype=geometry.dtype)
            self.geometry_cache[scheme] = (ids, geometry, torch.cat(parts, dim=1))
            self.sample_info[scheme] = dict(nodes=len(ids), original_nodes=len(xyz),
                                          sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
                                          role_counts=np.bincount(roles[ids], minlength=5).tolist())
        return self.geometry_cache[scheme]

    def target(self, scheme, case, ids):
        raw = np.load(self.root / scheme / f"case{case:03}.npy", mmap_mode="r")
        return raw[ids]

    def operating(self, scheme, case):
        return self.members[scheme]["cases"][str(case)]["conditions"]

    def embedding(self, scheme, case, pressure=None):
        values = np.array(self.source["boundaries"], dtype=np.float32)
        bc = self.operating(scheme, case)
        values[[0, 1, 4]] = [bc["inlet_total_pressure"], bc["inlet_total_temperature"],
                             bc["outlet_backpressure"] if pressure is None else pressure]
        return torch.as_tensor(values / self.source["boundary_scale"], dtype=torch.float32,
                               device=self.runtime.device)[None, None, :]

    def forward(self, model, scheme, case, override_pressure=None):
        _, geometry, features = self.geometry(scheme)
        if self.runtime.domain:
            self.runtime.domain.full_xyz = geometry
        positions = features[None, :, :3].contiguous()
        modulation = None
        if self.response_method in ("film", "outlet"):
            pressure = self.operating(scheme, case)["outlet_backpressure"] if override_pressure is None else override_pressure
            condition = (pressure - self.pressure_center) / self.pressure_scale
            if self.response_method == "film":
                modulation = model.response_film * condition
            else:
                features = torch.cat((features, self.outlet_owned, self.outlet_owned * condition), dim=1)
        with self.runtime.autocast():
            output = model.net.model(features[None], local_positions=positions,
                                     global_embedding=self.embedding(scheme, case, override_pressure),
                                     geometry=positions, pressure_modulation=modulation)
        result = output[0].float()
        if self.response_reference is not None:
            result = result + self.response_reference
        return result


def warm_start(model, source, args, store):
    if args.init == "random":
        return []
    original = model.state_dict()
    role_values = original[ROLE_WEIGHT][:, 3:].clone()
    output_weight = original["net.model.ln_mlp_out.0.1.weight"].clone()
    output_bias = original["net.model.ln_mlp_out.0.1.bias"].clone()
    model.load_state_dict(source["state_dict"], strict=True)
    norm = source["normalization"]
    output = model.net.model.ln_mlp_out[0][1]
    with torch.no_grad():
        model.net.model.preprocess[0].layers[0].weight[:, 3:].copy_(role_values)
        if args.output_init == "reset":
            output.weight.copy_(output_weight)
            output.bias.copy_(output_bias)
        else:
            dtype = output.weight.dtype
            ratio = torch.as_tensor(np.asarray(norm["scale"]) / store.scale, dtype=dtype)
            offset = torch.as_tensor((np.asarray(norm["mean"]) - store.mean) / store.scale, dtype=dtype)
            output.weight.mul_(ratio[:, None])
            output.bias.mul_(ratio).add_(offset)
    return [f"{ROLE_WEIGHT}[:,3:]", f"net.model.ln_mlp_out.0.1 ({args.output_init})"]


def metrics(stat, mean, scale):
    n = int(stat[2, 0])
    if not n:
        raise ValueError("No evaluated nodes")
    err, actual = stat[:2]
    speed_energy = actual[:3].sum()
    return dict(nodes=n, rmse=np.sqrt(err / n).tolist(),
                relative_l2=[float(np.sqrt(a / b)) if b > 0 else None for a, b in zip(err, actual)],
                velocity_vector_relative_l2=float(np.sqrt(err[:3].sum() / speed_energy)) if speed_energy > 0 else None,
                normalized_mse=float(np.sum(err / scale**2) / (n * len(mean))))


def accumulate(truth, prediction):
    stat = np.zeros((3, 5))
    stat[2, 0] = len(truth)
    for start in range(0, len(truth), BLOCK):
        sl = slice(start, start + BLOCK)
        target = truth[sl].astype(np.float64)
        stat[0] += np.square(prediction[sl] - target).sum(0)
        stat[1] += np.square(target).sum(0)
    return stat


def evaluate(model, store, split, output=None, fixed_pressure=False, velocity_plots=None, velocity_pairs=None):
    runtime = store.runtime
    model.eval()
    rows, combined = [], np.zeros((3, 5))
    role_combined = np.zeros((5, 3, 5))
    with torch.no_grad():
        for scheme, case in store.splits[split]:
            ids, _, _ = store.geometry(scheme)
            owned = runtime.owned(torch.from_numpy(ids)).numpy()
            truth = store.target(scheme, case, owned)
            override = None
            if fixed_pressure:
                override = np.mean([store.operating(s, c)["outlet_backpressure"] for s, c in store.splits["train"]])
            prediction = store.forward(model, scheme, case, override).cpu().numpy()
            prediction = (prediction * store.scale + store.mean).astype(np.float32)
            if not np.isfinite(prediction).all():
                raise ValueError(f"Non-finite prediction for {scheme}/case{case:03}")
            roles = np.load(store.root / scheme / "roles.npy", mmap_mode="r")[owned]
            local = np.stack([accumulate(truth[roles == i], prediction[roles == i]) for i in range(5)])
            by_role = runtime.sum(torch.as_tensor(local, device=runtime.device)).cpu().numpy()
            result = by_role.sum(0)
            combined += result
            role_combined += by_role
            rows.append(dict(scheme=scheme, case=case, **metrics(result, store.mean, store.scale),
                             by_role={str(i): metrics(stat, store.mean, store.scale) for i, stat in enumerate(by_role) if stat[2, 0]}))
            if velocity_pairs is not None and case in (1, 5):
                velocity_pairs.setdefault(scheme, {})[case] = (owned, truth[:, :3].copy(), prediction[:, :3].copy())
            if velocity_plots is not None:
                from .data_th_velocity_plots import plot_velocity
                plot_velocity(store.root / scheme / "xyz.npy", owned, truth[:, :3], prediction[:, :3],
                              velocity_plots / f"{scheme}_case{case:03}.png", scheme, case)
            if output is not None:
                np.savez(output / f"{scheme}_case{case:03}_rank{runtime.rank:02}.npz", prediction=prediction,
                         original_node_ids=owned + 1, fields=FIELDS)
    return dict(**metrics(combined, store.mean, store.scale), cases=rows,
                by_role={str(i): metrics(stat, store.mean, store.scale) for i, stat in enumerate(role_combined) if stat[2, 0]})


def baseline(store, split):
    rows = []
    for scheme, case in store.splits[split]:
        train = sorted((store.operating(s, c)["outlet_backpressure"], c) for s, c in store.splits["train"] if s == scheme)
        pressure = store.operating(scheme, case)["outlet_backpressure"]
        lower = [(p, c) for p, c in train if p < pressure]
        upper = [(p, c) for p, c in train if p > pressure]
        if not lower or not upper:
            continue
        low, a = lower[-1]
        high, b = upper[0]
        weight = (pressure - low) / (high - low)
        ids, _, _ = store.geometry(scheme)
        total = np.zeros((3, 5))
        for start in range(0, len(ids), BLOCK):
            sub = ids[start:start + BLOCK]
            actual = store.target(scheme, case, sub)
            predicted = (1 - weight) * store.target(scheme, a, sub).astype(np.float64) + weight * store.target(scheme, b, sub)
            total += accumulate(actual, predicted)
        rows.append(dict(scheme=scheme, case=case, reference_cases=[a, b], **metrics(total, store.mean, store.scale)))
    return rows


def evaluate_response_pairs(model, store):
    runtime = store.runtime
    model.eval()
    ids, _, _ = store.geometry("ORI")
    owned = runtime.owned(torch.from_numpy(ids)).numpy()
    states = {}
    with torch.no_grad():
        for case in (1, 2, 5, 6):
            actual = store.target("ORI", case, owned)[:, :3].astype(np.float64)
            prediction = store.forward(model, "ORI", case)[:, :3].cpu().numpy() * store.scale[:3] + store.mean[:3]
            states[case] = (actual, prediction)
    output = {}
    for high, low in ((1, 5), (6, 2)):
        actual = states[high][0] - states[low][0]
        predicted = states[high][1] - states[low][1]
        squared = np.array([np.square(actual).sum(), np.square(predicted).sum(),
                            np.square(predicted - actual).sum(), (actual * predicted).sum()])
        a, p, e, dot = runtime.sum(torch.as_tensor(squared, device=runtime.device)).cpu().numpy()
        output[f"case{high:03}_minus_case{low:03}"] = dict(
            nodes=len(ids), relative_l2=float(np.sqrt(e/a)), amplitude_ratio=float(np.sqrt(p/a)),
            direction_cosine=float(dot/np.sqrt(a*p)) if p else None,
            cfd_rms_m_per_s=float(np.sqrt(a/len(ids))), predicted_rms_m_per_s=float(np.sqrt(p/len(ids))),
        )
    return output


def add_wall_projection(model, channels=1):
    layers = model.net.model.preprocess[0].layers
    previous = layers[0]
    expanded = torch.nn.Linear(previous.in_features + channels, previous.out_features)
    with torch.no_grad():
        expanded.weight[:, :-channels].copy_(previous.weight)
        expanded.weight[:, -channels:].zero_()
        expanded.bias.copy_(previous.bias)
    layers[0] = expanded


def configure_neighbor_policy(model, policy):
    from tfai.models._vendor.geotransolver2.ball_query import BQWarp
    for module in model.modules():
        if isinstance(module, BQWarp):
            if policy == "stratified" and module.backend != "kdtree":
                raise ValueError("Stratified neighborhoods require the KDTree backend")
            module.neighbor_policy = policy


def run(args, runtime):
    source, digest = source_checkpoint(args.source, args.source_member)
    store = CaseStore(args, source["normalization"], runtime)
    torch.manual_seed(args.seed)
    model = CR15GeoTransolver(scale=getattr(args, "model_scale", "base"), amp="off",
                               chunk=args.chunk, point_types=True,
                               slice_num=getattr(args, "slice_num", None),
                               n_layers=getattr(args, "layers", None))
    configure_neighbor_policy(model, getattr(args, "neighbor_policy", "nearest"))
    modified = warm_start(model, source, args, store)
    if store.wall_distance is not None:
        add_wall_projection(model)
        modified.append(f"{ROLE_WEIGHT}[:, -1] (wall distance)")
    if store.response_method == "outlet":
        add_wall_projection(model, channels=2)
        modified.append(f"{ROLE_WEIGHT}[:, -2:] (outlet identity and pressure)")
    if store.response_method == "film":
        net = model.net.model
        width = net.ln_mlp_out[0][0].normalized_shape[0]
        model.response_film = torch.nn.Parameter(torch.zeros(len(net.blocks), 2, width))
        modified.append("response_film (zero initialized)")
    model.to(runtime.device)
    if runtime.domain:
        runtime.domain.attach(model.net)
    named = list(model.named_parameters())
    adapter = [param for name, param in named if name.startswith(ADAPT_PREFIXES)]
    backbone = [param for name, param in named if not name.startswith(ADAPT_PREFIXES)]
    optimizer = torch.optim.Adam([{"params": adapter}, {"params": backbone}], lr=args.lr, betas=(.9, .95))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=8, factor=.5, min_lr=1e-7)
    normalization = dict(origin=store.origin.tolist(), length=store.length, mean=store.mean.tolist(), scale=store.scale.tolist())
    settings = {key: value for key, value in vars(args).items()
                if key not in {"output", "prepared", "source", "resume", "updates", "test", "stop_file", "diagnose_velocity"}}
    for option in ("equal_unfreeze_lr", "no_early_stop"):
        if not settings[option]:
            del settings[option]
    if settings.get("model_scale", "base") == "base":
        settings.pop("model_scale", None)
    if settings.get("layers") in (None, 4):
        settings.pop("layers", None)
    if settings.get("slice_num") in (None, 64):
        settings.pop("slice_num", None)
    if settings.get("neighbor_policy", "nearest") == "nearest":
        settings.pop("neighbor_policy", None)
    settings.pop("outlet_cache", None)
    if store.response_method is None:
        settings.pop("response_method", None)
    if store.outlet_hash is not None:
        settings["outlet_cache_sha256"] = store.outlet_hash
    settings.pop("wall_features", None)
    if store.wall_hash is not None:
        settings["wall_features_sha256"] = store.wall_hash
    if settings["train_case"] is None:
        del settings["train_case"]
    if settings["velocity_weight"] == 1.0:
        del settings["velocity_weight"]
    settings.update(normalization=normalization, manifest_sha256=store.manifest_hash,
                    source_sha256=digest, source_epoch=source["completed_epochs"], modified_parameters=modified,
                    world_size=runtime.world, torch=str(torch.__version__))
    status = dict(state="training", epoch=0, position=0, steps=0, best=None, best_epoch=None, history=[])
    root = args.output
    last = root / "last.pt"
    best = root / "best.pt"
    if args.diagnose_velocity:
        if runtime.world != 1:
            raise ValueError("Velocity diagnostics use one GPU")
        saved = torch.load(best, map_location="cpu", weights_only=True)
        differences = [key for key in settings if settings[key] != saved["settings"].get(key)]
        if differences:
            raise ValueError(f"Best checkpoint settings differ: {differences}")
        model.load_state_dict(saved["model"])
        destination = root / "velocity_diagnostics"
        destination.mkdir(exist_ok=True)
        results = {}
        velocity_pairs = {}
        for split in ("train", "validation"):
            report = evaluate(model, store, split, velocity_plots=destination,
                              velocity_pairs=velocity_pairs if split == "train" else None)
            speed_metrics = ("nodes", "velocity_vector_relative_l2")
            results[split] = {k: report[k] for k in speed_metrics}
            results[split]["cases"] = [
                {k: row[k] for k in ("scheme", "case", *speed_metrics)} for row in report["cases"]
            ]
        from .data_th_velocity_plots import plot_velocity, velocity_response_metrics
        response = {}
        for scheme, pairs in velocity_pairs.items():
            ids, truth_high, predicted_high = pairs[1]
            low_ids, truth_low, predicted_low = pairs[5]
            if not np.array_equal(ids, low_ids):
                raise ValueError(f"Unmatched mesh nodes for velocity response: {scheme}")
            actual = truth_high - truth_low
            predicted = predicted_high - predicted_low
            response[scheme] = dict(
                high_case=1, low_case=5,
                high_backpressure_pa=store.operating(scheme, 1)["outlet_backpressure"],
                low_backpressure_pa=store.operating(scheme, 5)["outlet_backpressure"],
                **velocity_response_metrics(actual, predicted),
            )
            plot_velocity(store.root / scheme / "xyz.npy", ids, actual, predicted,
                          destination / f"{scheme}_case001_minus_case005.png", scheme, "001 − 005")
        atomic_json(dict(best_epoch=saved["epoch"], backpressure_response=response, **results),
                    destination / "metrics.json")
        return
    if runtime.rank == 0:
        root.mkdir(parents=True, exist_ok=args.resume)
    runtime.sync()
    if args.resume:
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["settings"] != settings:
            raise ValueError("Resume settings differ from the experiment checkpoint")
        status = saved["status"]
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
    elif runtime.rank == 0:
        atomic_json(settings, root / "configuration.json")
    if args.mode == "parity":
        parity(args, store, runtime, model)
        return
    mean = torch.as_tensor(store.mean, device=runtime.device, dtype=torch.float32)
    scale = torch.as_tensor(store.scale, device=runtime.device, dtype=torch.float32)
    if not args.resume and args.mode == "fit":
        initial = evaluate(model, store, "validation")
        if runtime.rank == 0:
            atomic_json(dict(model=initial, interpolation=baseline(store, "validation")), root / "initial_validation.json")
    loss_weights = torch.tensor([args.velocity_weight] * 3 + [1., 1.], device=runtime.device)
    loss_weights /= loss_weights.mean()
    start_steps = status["steps"]

    def save():
        if runtime.rank == 0:
            atomic_torch_save(dict(settings=settings, status=status, model=model.state_dict(),
                                   optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()), last)
            atomic_json(status, root / "status.json")

    while status["epoch"] < args.epochs and status["state"] != "complete":
        epoch = status["epoch"]
        epoch_started = time.perf_counter()
        starting_position = status["position"]
        adapting = args.init == "transfer" and epoch < args.freeze
        for param in backbone:
            param.requires_grad_(not adapting)
        if epoch == args.freeze and status["position"] == 0 and args.init == "transfer":
            if args.equal_unfreeze_lr:
                optimizer.param_groups[1]["lr"] = optimizer.param_groups[0]["lr"]
            else:
                optimizer.param_groups[0]["lr"] = args.lr / 2
                optimizer.param_groups[1]["lr"] = args.lr / 10
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=8, factor=.5, min_lr=1e-7)
        order = np.random.default_rng(args.seed + epoch).permutation(len(store.splits["train"]))
        model.train()
        while status["position"] < len(order):
            stop = args.stop_file is not None and args.stop_file.exists()
            if stop or (args.updates and status["steps"] - start_steps >= args.updates):
                status["state"] = "stopped" if stop else "update_budget"
                if args.mode == "capacity":
                    status["validation"] = evaluate(model, store, "validation")
                status.update(capacity=runtime.capacity(), samples=store.sample_info)
                save()
                return
            scheme, case = store.splits["train"][order[status["position"]]]
            loading_started = time.perf_counter()
            ids, _, _ = store.geometry(scheme)
            owned = runtime.owned(torch.from_numpy(ids)).numpy()
            truth = torch.as_tensor(store.target(scheme, case, owned), device=runtime.device)
            optimizer.zero_grad(set_to_none=True)
            runtime.sync()
            started = time.perf_counter()
            setup_seconds = started - loading_started
            predicted = store.forward(model, scheme, case)
            loss = ((predicted - (truth - mean) / scale).square() * loss_weights).sum() / (len(ids) * len(FIELDS))
            if store.response_method == "delta":
                # Cycle through four partners per case so all unordered training pairs recur.
                partner = (case - 1 + 1 + epoch % 4) % 5 + 1
                paired_truth = torch.as_tensor(store.target(scheme, partner, owned)[:, :3], device=runtime.device)
                paired = store.forward(model, scheme, partner)
                target_delta = (truth[:, :3] - paired_truth) / scale[:3]
                model_delta = predicted[:, :3] - paired[:, :3]
                reference = runtime.sum(target_delta.square().sum()).clamp_min(1e-12)
                loss = loss + (model_delta - target_delta).square().sum() / reference
            loss.backward()
            for param in model.parameters():
                if runtime.domain and param.grad is not None:
                    runtime.sum(param.grad)
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            score = float(runtime.sum(loss.detach()))
            runtime.sync()
            status.update(state="training", steps=status["steps"] + 1, position=status["position"] + 1,
                          update=dict(scheme=scheme, case=case, loss=score, seconds=time.perf_counter() - started,
                                      gradient_norm=float(gradient), setup_seconds=setup_seconds))
            if runtime.rank == 0:
                print(json.dumps(dict(step=status["steps"], **status["update"])), flush=True)
            save()
        validation = evaluate(model, store, "validation")
        score = validation["velocity_vector_relative_l2"]
        scheduler.step(score)
        improved = status["best"] is None or score < status["best"]
        if improved:
            status.update(best=score, best_epoch=epoch + 1)
            if runtime.rank == 0:
                atomic_torch_save(dict(settings=settings, model=model.state_dict(), epoch=epoch + 1), best)
        history = dict(epoch=epoch + 1, validation=validation, learning_rates=[g["lr"] for g in optimizer.param_groups])
        if args.train_case is not None:
            history["training_velocity_l2"] = evaluate(model, store, "train")["velocity_vector_relative_l2"]
        status["history"].append(history)
        status.update(epoch=epoch + 1, position=0)
        save()
        runtime.sync()
        if runtime.rank == 0:
            print(json.dumps(dict(epoch=epoch + 1, epoch_wall_seconds=time.perf_counter() - epoch_started,
                                  starting_position=starting_position, validation_velocity_l2=score)), flush=True)
        if not args.no_early_stop and epoch + 1 - status["best_epoch"] >= 20:
            break
    status.update(state="complete", capacity=runtime.capacity(), samples=store.sample_info)
    if args.mode == "fit":
        runtime.sync()
        model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True)["model"])
        report = dict(fields=FIELDS, units=UNITS, settings=settings, best_epoch=status["best_epoch"],
                      samples=store.sample_info, validation=evaluate(model, store, "validation"),
                      validation_fixed_backpressure=evaluate(model, store, "validation", fixed_pressure=True))
        if args.train_case is not None or args.wall_features is not None or args.velocity_weight != 1:
            report["train"] = evaluate(model, store, "train")
        if args.train_case is not None:
            fitted = min(status["history"], key=lambda row: row["training_velocity_l2"])
            report["single_case_best_fit"] = dict(epoch=fitted["epoch"],
                                                  velocity_vector_relative_l2=fitted["training_velocity_l2"])
        if args.test:
            report["test"] = evaluate(model, store, "test", root)
        if store.response_method:
            report["backpressure_response"] = evaluate_response_pairs(model, store)
        if runtime.rank == 0:
            report["validation_interpolation"] = baseline(store, "validation")
            if args.test:
                report["test_interpolation"] = baseline(store, "test")
            atomic_json(report, root / "report.json")
    save()


def parity(args, store, runtime, model):
    if runtime.world < 2 or not 2 <= args.nodes <= 32768:
        raise ValueError("Parity requires at least two ranks and a small explicit sample")
    scheme, case = store.splits["train"][0]
    ids, xyz, features = store.geometry(scheme)
    truth = torch.as_tensor(store.target(scheme, case, ids), device=runtime.device)
    mean = torch.as_tensor(store.mean, device=runtime.device, dtype=torch.float32)
    scale = torch.as_tensor(store.scale, device=runtime.device, dtype=torch.float32)
    truth = (truth - mean) / scale
    reference = CR15GeoTransolver(scale=getattr(args, "model_scale", "base"), amp="off",
                               chunk=args.chunk, point_types=True,
                               slice_num=getattr(args, "slice_num", None),
                               n_layers=getattr(args, "layers", None)).to(runtime.device)
    configure_neighbor_policy(reference, getattr(args, "neighbor_policy", "nearest"))
    reference.load_state_dict(model.state_dict())
    roles = torch.zeros((len(ids), 5), device=runtime.device)
    if args.roles:
        all_roles = np.load(store.root / scheme / "roles.npy", mmap_mode="r")[ids]
        roles.scatter_(1, torch.as_tensor(all_roles, device=runtime.device).long()[:, None], 1)
    x = torch.cat((xyz, roles), dim=1)
    with runtime.autocast():
        full = reference.net.model(x[None], local_positions=xyz[None], geometry=xyz[None],
                                   global_embedding=store.embedding(scheme, case))[0].float()
    part = store.forward(model, scheme, case)
    (full - truth).square().mean().backward()
    ((part - runtime.owned(truth)).square().sum() / truth.numel()).backward()
    grad_delta, grad_reference = 0., 0.
    for left, right in zip(reference.parameters(), model.parameters()):
        if right.grad is not None:
            runtime.sum(right.grad)
            grad_delta += float((left.grad - right.grad).double().square().sum())
            grad_reference += float(left.grad.double().square().sum())
    for instance in (reference, model):
        torch.nn.utils.clip_grad_norm_(instance.parameters(), 1., error_if_nonfinite=True)
        torch.optim.Adam(instance.parameters(), lr=1e-4, betas=(.9, .95)).step()
    owned_reference = runtime.owned(full.detach()).double()
    difference = part.detach().double() - owned_reference
    output_delta = difference.abs().max()
    energies = runtime.sum(torch.stack((difference.square().sum(), owned_reference.square().sum())))
    output_relative = float((energies[0] / energies[1].clamp_min(1e-30)).sqrt())
    update_delta = max((left - right).detach().abs().max() for left, right in zip(reference.parameters(), model.parameters()))
    values = torch.stack((output_delta.double(), torch.tensor((grad_delta / max(grad_reference, 1e-30))**.5,
                                                             device=runtime.device), update_delta.double()))
    dist.all_reduce(values, op=dist.ReduceOp.MAX)
    output, gradient, update = values.tolist()
    thresholds = (.05, .05, 3e-4) if args.amp == "bf16" else (3e-5, 2e-4, 1e-5)
    output_relative_limit = 2e-5 if args.amp == "off" else None
    passed = all(v <= t for v, t in zip(values.tolist(), thresholds))
    passed = passed and np.isfinite(output_relative)
    if output_relative_limit is not None:
        passed = passed and output_relative <= output_relative_limit
    result = dict(amp=args.amp, ranks=runtime.world, nodes=len(ids), scheme=scheme, case=case,
                  output_max_abs=output, gradient_relative_l2=gradient, update_max_abs=update,
                  output_relative_l2=output_relative, output_relative_l2_limit=output_relative_limit,
                  thresholds=thresholds, passed=bool(passed))
    if runtime.rank == 0:
        atomic_json(result, args.output / "parity.json")
        print(json.dumps(result), flush=True)
    if not result["passed"]:
        raise RuntimeError("Data_TH domain parity failed")
