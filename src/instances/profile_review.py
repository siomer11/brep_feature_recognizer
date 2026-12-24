"""Learned conditional classification of already segmented machining contours."""
import numpy as np
import torch
from torch import nn

from src.holes.crosswalk import HOLE_PARENT_IDS
from .profile_features import profile_features, VERSION


class ProfileHead(nn.Module):
    """Estimate P(class | observed solid, proposed face set)."""

    def __init__(self, dim, width=192, dropout=.10):
        super().__init__()
        self.register_buffer("center", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.layers = nn.Sequential(
            nn.Linear(dim, width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width, width//2), nn.GELU(), nn.Linear(width//2, 24),
        )

    def forward(self, x):
        return self.layers(((x-self.center)/self.scale).clamp(-8,8))


@torch.no_grad()
def posterior(heads, x):
    features = torch.from_numpy(x).to(heads[0].center.device)
    return torch.stack([head(features).softmax(1) for head in heads]).mean(0).cpu().numpy()


def decisions(current, profile, scores, semantics, cfg):
    """Only alter a class on a sufficiently supported final candidate mask.

    The conditional expert can be highly confident when the proposed mask
    actually omits a wall. Check the trained mask-rejection head and the
    underlying per-face network before admitting a change.
    """
    current = np.asarray(current)
    row = np.arange(len(current))
    best = profile.argmax(1)
    confidence = profile[row, best]
    same_holes = np.isin(current, tuple(HOLE_PARENT_IDS)) & np.isin(best, tuple(HOLE_PARENT_IDS))
    target = (best != current) & (best != 23) & (current != 23) & ~same_holes
    support = np.maximum(scores[row, best], semantics[row, best])
    backed = (scores[:, 24] < cfg["reject"]) | (semantics[row, best] >= cfg["consensus"])
    accepted = target & (confidence >= cfg["accept"]) & (support >= cfg["support"]) & backed
    return np.where(accepted, best, current)
