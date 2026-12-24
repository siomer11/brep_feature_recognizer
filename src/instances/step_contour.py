"""Rotation-invariant context for the two through-step classes in MFInstSeg."""

import math

import torch
from torch import nn


STEP_CLASSES = (8, 10)
CONTOUR_VERSION = "step-contour-v1"
_CHANNELS = (
    "parallel_area", "orthogonal_area", "oblique_area", "tilt_area",
    "oblique_neighbors", "oblique_length", "tilt_length", "oblique_neighbor_area",
    "neighbor_length", "parallel_count", "internal_tilt",
)
FEATURES = tuple(f"{name}_{pool}" for name in _CHANNELS for pool in ("min", "max", "mean"))


def contour_features(geo, graph, masks):
    """Pool per-plane context over disjoint or overlapping [instance, face] masks.

    Compare internal normals to the other planes of this solid, and separately
    to the physical neighbors across the outline. Never use stock/bottom labels.
    """
    planar = geo[:, 0] > .5
    inside = masks.bool() & planar
    outside = (~masks.bool() & planar).float()
    area = outside * geo[:, 10]
    area = area / area.sum(1, keepdim=True).clamp_min(1e-8)
    cos = graph["pair_geo_matrix"][:, :, 1].abs().clamp_max(1)
    # Treat numerical noise below 0.1 degrees as axial. Keep continuous tilt too.
    parallel = cos >= math.cos(math.radians(.1))
    orthogonal = cos <= math.sin(math.radians(.1))
    oblique = (~parallel & ~orthogonal).float()
    tilt = 2 * cos * (1 - cos.square()).sqrt()
    i, j = graph["edge_index"]
    attr = graph["edge_attr"]
    physical = (attr[:, 0] > .5) & (i != j)
    length = torch.zeros_like(cos)
    length[i[physical], j[physical]] = attr[physical, 11]
    adjacent = (length > 0).float()

    def average(weights, values, support):
        return (weights @ (values * support).T) / (weights @ support.T).clamp_min(1e-8)

    channels = torch.stack((
        area @ parallel.float().T, area @ orthogonal.float().T, area @ oblique.T, area @ tilt.T,
        average(outside, oblique, adjacent), average(outside, oblique, length),
        average(outside, tilt, length), average(area, oblique, adjacent),
        outside @ length.T, outside @ parallel.float().T, average(inside.float(), tilt, adjacent),
    ), dim=-1)
    valid = inside.unsqueeze(-1)
    values = channels.masked_fill(~valid, 0)
    pooled = torch.stack((
        channels.masked_fill(~valid, torch.inf).amin(1),
        values.amax(1), values.sum(1) / valid.sum(1).clamp_min(1),
    ), dim=-1)
    return pooled.flatten(1).masked_fill(~inside.any(1, keepdim=True), 0)


class StepContourHead(nn.Module):
    """Conditional P(rectangular, slanted | through step) on the winning mask."""

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(len(FEATURES)))
        self.register_buffer("scale", torch.ones(len(FEATURES)))
        self.layers = nn.Sequential(
            nn.Linear(len(FEATURES), 32), nn.GELU(), nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 2),
        )

    def forward(self, features):
        return self.layers(((features - self.center) / self.scale).clamp(-8, 8))
