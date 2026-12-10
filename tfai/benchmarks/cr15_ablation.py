"""CR15 GeoTransolver ablations with approximately matched parameter counts."""
import torch
from torch import nn

from tfai.models._vendor.geotransolver2.memory import chunked_apply, chunked_residual


def parameter_count(module):
    return sum(parameter.numel() for parameter in module.parameters())


class PointGeometry(nn.Module):
    """Replace the ball-query features with a per-node coordinate embedding."""

    def __init__(self, processor):
        super().__init__()
        output = processor.mlp.layers[-1].out_features
        width = max(1, round((parameter_count(processor) - output) / (4 + output)))
        self.mlp = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.Linear(width, output), nn.Tanh())

    def forward(self, _geometry, coordinates):
        return chunked_apply(self.mlp, coordinates, self.node_chunk_size)


class NodewiseGeoModel(nn.Module):
    """Use local geometry and operating conditions without cross-node attention."""

    def __init__(self, model, global_dim):
        super().__init__()
        self.preprocess = model.preprocess[0]
        self.local = model.context_builder.local_extractors[0].processors
        self.output = model.ln_mlp_out[0]
        self.condition = nn.Linear(global_dim, model.n_hidden)
        width = self.output[0].normalized_shape[0]
        depth = len(model.blocks)
        retained = sum(parameter_count(m) for m in (self.preprocess, self.local, self.output, self.condition))
        per_block = (parameter_count(model) - retained) / depth
        hidden = max(1, round((per_block - 3 * width) / (2 * width + 1)))
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))
            for _ in range(depth)
        )

    def forward(self, features, *, local_positions, global_embedding, geometry):
        chunk = self.node_chunk_size
        local = [processor(geometry, local_positions) for processor in self.local]
        nodal = chunked_apply(self.preprocess, features, chunk) + self.condition(global_embedding)
        value = torch.cat([nodal, *local], dim=-1)
        for block in self.blocks:
            value = chunked_residual(block, value, chunk)
        return chunked_apply(self.output, value, chunk)


def configure_ablation(adapter, ablation):
    if ablation not in ("no-neighbors", "no-gale", "nodewise"):
        raise ValueError(f"Unknown CR15 GeoTransolver ablation: {ablation}")
    model = adapter.model
    if ablation in ("no-neighbors", "nodewise"):
        for extractor in model.context_builder.local_extractors:
            extractor.processors = nn.ModuleList(PointGeometry(processor) for processor in extractor.processors)
    if ablation in ("no-gale", "nodewise"):
        adapter.model = NodewiseGeoModel(model, adapter.global_dim)
