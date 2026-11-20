"""Train-only masked attribute reconstruction, adapted to the five-stream backbone."""
import torch
from torch import nn

MODALITIES = {"geo": 32, "loop_lrf": 36, "uv": 448, "fov": 512, "probe": 64}


def choose_mask(prep, ratio=0.7, strategy="random", generator=None):
    if not 0 < ratio < 1 or strategy not in ("random", "salient"):
        raise ValueError("Invalid masking configuration")
    n = len(prep["geo"])
    count = max(1, min(n-1, round(n*ratio))) if n > 1 else 1
    weights = torch.ones(n, device=prep["geo"].device)
    if strategy == "salient":
        curvature = prep["geo"][:, 13:18].abs().mean(-1)
        degree = prep["geo"][:, 28].abs()
        weights += curvature / curvature.mean().clamp_min(1e-6) + degree / degree.mean().clamp_min(1e-6)
    indices = torch.multinomial(weights, count, replacement=False, generator=generator)
    mask = torch.zeros(n, dtype=torch.bool, device=weights.device)
    mask[indices] = True
    return mask


def masked_inputs(prep, graph, mask):
    # All feature modalities and incident geometric attributes must be hidden.
    # Physical topology remains visible, as in graph attribute reconstruction.
    p = {key: value.masked_fill(mask.reshape((-1,) + (1,)*(value.ndim-1)), 0) for key, value in prep.items()}
    g = {key: value.clone() for key, value in graph.items()}
    incident = mask[g["edge_index"][0]] | mask[g["edge_index"][1]]
    g["edge_attr"][incident, 1:] = 0
    # Remove purely geometric edges touching masked faces, to avoid relation leakage.
    keep = ~(incident & (graph["edge_attr"][:, 0] < 0.5))
    g["edge_index"], g["edge_attr"] = g["edge_index"][:, keep], g["edge_attr"][keep]
    pair_mask = mask[:, None] | mask[None, :]
    g["pair_geo_matrix"][pair_mask] = 0
    if "coaxial_adj" in g:
        g["coaxial_adj"][pair_mask] = 0
    # Original SPD includes geometric shortcuts; use physical-only paths here.
    n = len(mask)
    spd = torch.full((n, n), 16, dtype=torch.long, device=mask.device)
    spd.fill_diagonal_(0)
    physical = graph["edge_attr"][:, 0] > .5
    edge = graph["edge_index"][:, physical]
    spd[edge[0], edge[1]] = 1
    for k in range(n):
        spd = torch.minimum(spd, spd[:, k:k+1] + spd[k:k+1, :])
    g["spd_matrix"] = spd.clamp_max(16)
    return p, g


class MaskedAttributeAutoencoder(nn.Module):
    def __init__(self, backbone, means, scales):
        super().__init__()
        self.backbone = backbone
        self.decoders = nn.ModuleDict({key: nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, dim))
                                     for key, dim in MODALITIES.items()})
        for key in MODALITIES:
            self.register_buffer("mean_"+key, means[key])
            self.register_buffer("scale_"+key, scales[key].clamp_min(1e-4))

    def forward(self, prep, graph, perm, inv, mask):
        hidden_p, hidden_g = masked_inputs(prep, graph, mask)
        # Avoid a DFS sequence derived from hidden geometric edges.
        h = self.backbone(hidden_p, hidden_g, None, None)["face_context"][mask]
        losses = {}
        for key in MODALITIES:
            target = prep[key].flatten(1)[mask]
            target = (target - getattr(self, "mean_"+key)) / getattr(self, "scale_"+key)
            losses[key] = torch.nn.functional.smooth_l1_loss(self.decoders[key](h), target)
        return sum(losses.values()) / len(losses), losses


def training_statistics(samples):
    means, scales = {}, {}
    for key in MODALITIES:
        values = torch.cat([sample["prep_inputs"][key].flatten(1) for sample in samples])
        means[key] = values.mean(0)
        scales[key] = values.std(0, unbiased=False).clamp_min(1e-4)
    return means, scales
