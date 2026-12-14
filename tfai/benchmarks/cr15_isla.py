"""CR15 volume-query adapter for NVIDIA PhysicsNeMo ISLA v2.3.0."""
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .cr15 import CR15Normalizer

UPSTREAM_VERSION = "2.3.0"
SCALES = {"small": (32, 2, 8), "base": (128, 4, 32), "large": (256, 8, 64), "matched": (104, 3, 32), "base64": (128, 4, 64)}


def read_boundary(path, patch_names):
    """Read an oriented, named fluid-boundary triangle mesh in metres."""
    with np.load(path, allow_pickle=False) as data:
        points = np.asarray(data["points"], dtype=np.float32)
        triangles = data["triangles"]
        patch_ids = data["patch_ids"]
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError(f"{path}: invalid boundary points")
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles)
            or triangles.dtype.kind not in "iu" or triangles.min() < 0 or triangles.max() >= len(points)):
        raise ValueError(f"{path}: invalid triangle connectivity")
    if (patch_ids.shape != (len(triangles),) or patch_ids.dtype.kind not in "iu"
            or not np.array_equal(np.unique(patch_ids), np.arange(len(patch_names)))):
        raise ValueError(f"{path}: every declared patch must have triangles")
    vertices = points[triangles]
    normal = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    if np.any(np.all(normal == 0, axis=1)):
        raise ValueError(f"{path}: degenerate boundary triangles")
    return points, triangles.astype(np.int64, copy=False), patch_ids


class CR15ISLA(nn.Module):
    name = "ISLA"

    def __init__(self, prepared, config):
        super().__init__()
        self.root = Path(config["isla_boundary_root"])
        names = json.loads((self.root / "patches.json").read_text())
        if (not isinstance(names, list) or not names or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names)):
            raise ValueError("patches.json must contain unique nonempty boundary names")
        self.patch_names = tuple(names)
        for paths in prepared["paths"].values():
            for path in paths:
                boundary = self.root / Path(path).name
                if not boundary.is_file():
                    raise FileNotFoundError(f"Missing ISLA boundary for {Path(path).stem}: {boundary}")
        if config.get("isla_backend", "official") == "portable":
            from tfai.models._vendor.isla_torch import ISLA, Mesh
        else:
            try:
                installed = version("nvidia-physicsnemo")
            except PackageNotFoundError:
                installed = None
            if installed != UPSTREAM_VERSION:
                raise RuntimeError(f"CR15 ISLA requires nvidia-physicsnemo=={UPSTREAM_VERSION} in a separate runtime")
            from physicsnemo.experimental.models.isla import ISLA
            from physicsnemo.mesh import Mesh

        self.mesh_type = Mesh
        self.amp = config["amp"]
        self.eval_query_cap = config.get("isla_eval_queries", 0)
        norm = CR15Normalizer(prepared)
        self.global_names = tuple(prepared["contract"]["boundary_names"])
        self.register_buffer("condition_scale", torch.tensor(norm.boundary_scale), persistent=False)
        self.register_buffer("velocity_mean", torch.tensor(norm.mean[:3]), persistent=False)
        self.register_buffer("velocity_std", torch.tensor(norm.scale[:3]), persistent=False)
        self.register_buffer("velocity_isotropic_std", self.velocity_std.square().mean().sqrt(), persistent=False)
        hidden, layers, slices = SCALES[config["scale"]]
        self.net = ISLA(
            output_schema={"velocity": {"rank": 1}, "pressure": {"rank": 0}, "temperature": {"rank": 0}},
            boundary_schemas={name: {} for name in self.patch_names},
            global_schema={name: {"rank": 0} for name in self.global_names},
            interior=True, hidden=hidden, n_layers=layers, n_slices=slices,
            n_boundary_tokens=config["isla_boundary_tokens"],
            query_chunk_pairs=config["isla_chunk_pairs"],
            **({"tree_read_theta": config["isla_tree_theta"]} if config.get("isla_tree_theta") else {}),
        )
        self._read_boundary = lru_cache(maxsize=2)(read_boundary)

    def case_input(self, sample, device):
        xyz = torch.as_tensor(sample["coordinates"], dtype=torch.float32, device=device)
        conditions = torch.as_tensor(sample["global_conditions"], dtype=torch.float32, device=device)
        points, triangles, patch_ids = self._read_boundary(self.root / Path(sample["source"]).name, self.patch_names)
        points = torch.as_tensor(points, device=device)
        boundaries = {}
        for index, name in enumerate(self.patch_names):
            ids, local = np.unique(triangles[patch_ids == index], return_inverse=True)
            boundaries[name] = self.mesh_type(
                points=points[torch.as_tensor(ids, device=device)],
                cells=torch.as_tensor(local.reshape(-1, 3), device=device),
            )
        return xyz, boundaries, dict(zip(self.global_names, (conditions / self.condition_scale).unbind()))

    def forward(self, inputs):
        xyz, boundaries, conditions = inputs
        with torch.autocast(device_type=xyz.device.type, dtype=torch.bfloat16, enabled=self.amp == "bf16"):
            fields = self.net(boundary_meshes=boundaries, prediction_points=xyz, global_data=conditions).point_data
        velocity = (fields["velocity"].float() * self.velocity_isotropic_std - self.velocity_mean) / self.velocity_std
        return torch.column_stack((velocity, fields["pressure"].float(), fields["temperature"].float()))
