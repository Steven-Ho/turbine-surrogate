"""Pure PyTorch port of the ISLA v2.3.0 exact-read volume model for CR15.

Preserves upstream parameter names for three-dimensional triangular boundaries,
scalar condition inputs, and velocity, pressure and temperature outputs.
"""
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .blocks import _QueryTokens, _RoutingLogits, _SliceBlock, _softmax_over_points
from .geometry import boundary_geometry, triangle_data

EPS = 1e-12
HEADS = 8
KEY_WIDTH = 4
VALUE_WIDTH = 64
BASIS_WIDTH = 16


@dataclass
class Mesh:
    points: torch.Tensor
    cells: torch.Tensor


class BoundaryCondition(nn.Module):
    def __init__(self, fields, width):
        super().__init__()
        self.seed = nn.Linear(1 + fields, width, bias=False)


class KernelBasis(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(),
                                 nn.Linear(64, BASIS_WIDTH, bias=False))

    def forward(self, query, query_normal, wall, boundary, boundary_normal):
        with torch.autocast(query.device.type, enabled=False):
            delta = query[:, None] - boundary
            distance = delta.norm(dim=-1)
            radius = distance.clamp_min(EPS)
            direction = delta / radius[..., None]
            log_radius = radius.log()
            invariants = torch.stack((
                distance, log_radius, log_radius - wall.clamp_min(EPS).log()[:, None],
                (direction * boundary_normal).sum(-1), (direction * query_normal[:, None]).sum(-1),
                query_normal @ boundary_normal.T,
            ), dim=-1)
        return self.net(invariants)


class BoundaryRead(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.norm_b = nn.LayerNorm(hidden)
        self.norm_q = nn.LayerNorm(hidden)
        self.value = nn.Linear(hidden, VALUE_WIDTH)
        self.key = nn.Linear(hidden, HEADS * KEY_WIDTH, bias=False)
        self.query = nn.Linear(hidden, HEADS * KEY_WIDTH, bias=False)
        self.kernel = nn.Linear(BASIS_WIDTH, HEADS, bias=False)
        self.out = nn.Linear(VALUE_WIDTH, hidden, bias=False)
        nn.init.zeros_(self.out.weight)

    def sources(self, h):
        h = self.norm_b(h)
        return self.key(h).reshape(-1, HEADS, KEY_WIDTH), self.value(h).reshape(-1, HEADS, VALUE_WIDTH // HEADS)

    def forward(self, h, source, basis, log_measure):
        query = self.query(self.norm_q(h)).reshape(-1, HEADS, KEY_WIDTH)
        key, value = source
        pair_logits = self.kernel(basis).float()
        with torch.autocast(h.device.type, enabled=False):
            logits = pair_logits + .5 * torch.einsum("qhd,bhd->qbh", query.float(), key.float())
            weights = torch.softmax(logits + log_measure[None, :, None], dim=1)
            state = torch.einsum("qbh,bhd->qhd", weights, value.float()).reshape(-1, VALUE_WIDTH)
        return self.out(state.to(h.dtype))


class ISLA(nn.Module):
    def __init__(self, *, output_schema, boundary_schemas, global_schema, interior, hidden,
                 n_layers, n_slices, n_boundary_tokens, query_chunk_pairs, tree_read_theta=0):
        super().__init__()
        if not interior or tree_read_theta != 0:
            raise ValueError("Portable ISLA v1 supports only interior queries with exact boundary reads (theta=0)")
        if output_schema != {"velocity": {"rank": 1}, "pressure": {"rank": 0}, "temperature": {"rank": 0}}:
            raise ValueError("Portable ISLA v1 requires velocity, pressure and temperature outputs")
        if any(boundary_schemas.values()) or any(spec != {"rank": 0} for spec in global_schema.values()):
            raise ValueError("Portable ISLA v1 accepts named boundary meshes and scalar global fields")
        self.output_names = tuple(output_schema)
        self.boundary_names = tuple(sorted(boundary_schemas))
        self.global_names = tuple(global_schema)
        if not self.boundary_names or n_boundary_tokens < 1 or query_chunk_pairs < 1:
            raise ValueError("Boundary names, token capacity and pair budget are required")
        self.n_boundary_tokens = n_boundary_tokens
        self.query_chunk_pairs = query_chunk_pairs
        self.boundary_conditions = nn.ModuleDict({
            name: BoundaryCondition(len(self.global_names), hidden) for name in self.boundary_names
        })
        self.embed = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList(_SliceBlock(hidden, n_slices, 0) for _ in range(n_layers))
        self.frame_assign = _RoutingLogits(hidden, n_slices, 10.)
        self.norm_out = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 5)
        self.qt = _QueryTokens(hidden, len(self.global_names) + 2)
        self.kernel_basis = KernelBasis()
        self.kernel_reads = nn.ModuleList(BoundaryRead(hidden) for _ in range(n_layers))
        self.condition_log_shares = None
        if len(self.boundary_names) > 1:
            self.condition_log_shares = nn.Module()
            self.condition_log_shares.beta = nn.Parameter(torch.zeros(len(self.boundary_names)))

    def _read_queries(self, points, triangles, gauge, conditions, r, normals, log_weights, slices, sources, frame):
        with torch.autocast(points.device.type, enabled=False):
            distance, normal = boundary_geometry(points, triangles, self.query_chunk_pairs)
            signed = (distance / gauge)[:, None]
            query = points / gauge
        seed = torch.cat([conditions.expand(len(points), -1), signed, torch.asinh(signed / 1e-6)], dim=-1)
        h = self.embed(self.qt.seed(seed))[None]
        directions = query.new_empty((1, len(points), 0, 3))
        basis = self.kernel_basis(query, normal, signed[:, 0].abs(), r, normals)
        for block, read, state, source in zip(self.blocks, self.kernel_reads, slices, sources):
            h = block.read(h, state, query[None], normal[None], directions, EPS)
            h = h + read(h[0], source, basis, log_weights)[None]
        prototypes, anchors = frame
        assignment = torch.softmax(self.frame_assign.logits(h, prototypes), dim=-1)
        radial = query - (assignment[0] @ anchors[0]).to(query.dtype)
        radial = radial / radial.norm(dim=-1, keepdim=True).clamp_min(EPS)
        polar = (radial * normal).sum(-1, keepdim=True) * radial - normal
        coeff = dict(zip(self.output_names, self.head(self.norm_out(h[0])).split(
            [3 if name == "velocity" else 1 for name in self.output_names], dim=-1)))
        velocity = (coeff["velocity"][..., None] * torch.stack((normal, radial, polar), dim=1)).sum(1)
        return torch.column_stack((velocity, coeff["pressure"], coeff["temperature"]))

    def forward(self, *, boundary_meshes, prediction_points, global_data):
        if set(boundary_meshes) != set(self.boundary_names) or set(global_data) != set(self.global_names):
            raise ValueError("Every declared ISLA boundary and global condition must be supplied")
        if prediction_points.ndim != 2 or prediction_points.shape[1] != 3 or not len(prediction_points):
            raise ValueError("ISLA requires nonempty [Q, 3] prediction points")
        if prediction_points.requires_grad or any(mesh.points.requires_grad for mesh in boundary_meshes.values()):
            raise ValueError("Portable ISLA v1 requires fixed geometry")
        surfaces = [boundary_meshes[name] for name in self.boundary_names]
        counts = [len(mesh.cells) for mesh in surfaces]
        if not all(counts) or sum(counts) > self.n_boundary_tokens:
            raise ValueError("Portable ISLA v1 requires every patch and all boundary triangles within the token budget")
        triangles = torch.cat([mesh.points[mesh.cells] for mesh in surfaces])
        if triangles.dtype != torch.float32 or prediction_points.dtype != torch.float32:
            raise ValueError("Portable ISLA v1 expects float32 boundary and query coordinates")
        with torch.autocast(triangles.device.type, enabled=False):
            centres, normals, areas, gauge = triangle_data(triangles)
        conditions = centres.new_empty((1, 0))
        if self.global_names:
            conditions = torch.stack([global_data[name].reshape(()) for name in self.global_names])[None]
        seed = torch.cat((centres.new_ones((1, 1)), conditions), dim=-1)
        h = self.embed(torch.cat([
            self.boundary_conditions[name].seed(seed).expand(count, -1)
            for name, count in zip(self.boundary_names, counts)
        ])[None])
        r = centres / gauge
        log_weights = areas.log()
        if self.condition_log_shares is not None:
            shift = torch.cat([
                (beta - patch.double().sum().log().to(beta.dtype)).expand(len(patch))
                for beta, patch in zip(self.condition_log_shares.beta, areas.split(counts))
            ])
            log_weights = log_weights + shift
        weights = log_weights[None, :, None]
        directions = r.new_empty((1, len(r), 0, 3))
        slices, sources = [], []
        for block, read in zip(self.blocks, self.kernel_reads):
            h, state = block(h, weights, r[None], normals[None], directions, EPS, slices=True)
            slices.append(state)
            sources.append(read.sources(h[0]))
        prototypes = self.frame_assign.prototypes(h, weights)
        assignment = _softmax_over_points(self.frame_assign.logits(h, prototypes) + weights)
        frame = (prototypes, assignment.transpose(1, 2) @ r[None])
        chunks = []
        group_size = max(1, self.query_chunk_pairs // len(r))
        for points in prediction_points.split(group_size):
            args = (points, triangles, gauge, conditions, r, normals, log_weights, slices, sources, frame)
            if torch.is_grad_enabled():
                chunks.append(checkpoint(self._read_queries, *args, use_reentrant=False))
            else:
                chunks.append(self._read_queries(*args))
        prediction = torch.cat(chunks)
        return SimpleNamespace(point_data={"velocity": prediction[:, :3], "pressure": prediction[:, 3],
                                           "temperature": prediction[:, 4]})
