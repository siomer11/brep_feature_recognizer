"""Classify existing masks, including remnants absent from independent proposals."""
import torch
from torch import nn

from .step_contour import contour_features


def envelope(planes, geo, masks, length, convex, concave):
    """Estimate three stock axes from opposing support planes when available.

    All coordinates below are projections relative to this solid. Corner
    counts distinguish an oblique cut across a block from one across a corner.
    No STEP entity number, reference class or global orientation is used.
    """
    from itertools import product
    n = planes[:, :3]
    points = planes[:, 3:] - planes[0, 3:]
    heights = points @ n.T
    shift = heights - heights.diag()[None]
    planar = geo[:, 0] > .5
    supports = (shift.amax(0) < 1e-5) & planar
    cos = n @ n.T
    parallel = cos > .99999999
    opposing = cos < -.99999999
    area = supports * geo[:, 10]
    weight = (parallel | opposing).float() @ area
    paired = supports & ((opposing.float() @ area) > 0)
    remaining = paired.clone()
    axes = []
    for _ in range(3):
        if not remaining.any():
            break
        idx = int((remaining * weight).argmax())
        axes.append(idx)
        remaining &= cos[idx].abs() < 1e-5
    x = masks.float()
    not_member = 1 - x
    member = masks & planar
    border = length > 0
    if len(axes) == 3:
        frame = n[axes]
        proj = points @ frame.T
        lo, hi = proj.amin(0), proj.amax(0)
        signs = points.new_tensor(list(product((0, 1), repeat=3)))
        corners = (lo + signs * (hi-lo)) @ frame
        cuts = corners @ n.T - heights.diag()
        fraction = (cuts > 1e-5).float().mean(0)
        distance = (cuts.amax(0) / (cuts.amax(0)-cuts.amin(0)).clamp_min(1e-8)).float()
        angles = (n @ frame.T).abs()
        axial = angles.amax(1) > .99999999
        tilt = angles.sort(dim=1).values[:, 1].float()
        supports &= axial
    else:
        fraction, distance, tilt = geo.new_zeros(3,len(geo))
        axial = ((parallel | opposing).float() @ area) > 0
    axial &= planar
    sloped = ~axial & planar
    coplanar = parallel & (shift.abs() < 1e-5) & planar & planar[:, None]
    total = x @ (parallel & planar & planar[:, None]).float()
    unique = member / total.clamp_min(1)
    counts = [x.sum(1)*0 + len(axes), unique.sum(1), unique @ axial.float(), unique @ sloped.float(),
              unique @ (sloped & (fraction == .5)).float(), unique @ (sloped & (fraction == .25)).float()]
    # Distinct normals and contacts, including a split into disconnected strips.
    for values in (fraction, distance, tilt, sloped * fraction, axial * distance, sloped * distance):
        counts.extend(((x*values).amax(1), (values[None].masked_fill(~member, 1)).amin(1),
                       unique @ values))
    for matrix in (border.float(), convex, concave, length, coplanar.float()):
        contacts = (not_member * supports) @ matrix.T
        other = (not_member * planar * ~supports) @ matrix.T
        for values in (contacts,other):
            counts.extend(((x * values).sum(1), (x * values).amax(1),
                           values.masked_fill(~member, 99).amin(1).masked_fill(~member.any(1),0)))
    external = ((x @ border.float()) > 0) * not_member * supports
    counts.extend([external.sum(1), ((external @ opposing.float()) * external).sum(1),
                   (x @ (sloped & (tilt < .01)).float())])
    return torch.stack(counts, 1)


def outline(prep, graph, masks, *, use_envelope=False):
    """Pool plane directions, interrupted walls, axial symmetry and exits."""
    pairs = graph["pair_geo_matrix"].cpu()
    geo = prep["geo"].cpu()
    planes = prep["step_planes"].cpu()
    i, j = graph["edge_index"].cpu()
    e = graph["edge_attr"].cpu()
    keep = (e[:, 0] > .5) & (i != j)
    edge = geo.new_zeros(len(geo), len(geo), 4)
    edge[i[keep], j[keep]] = e[keep][:, [2, 3, 4, 11]]
    concave, convex, tangent, length = edge.unbind(-1)
    planar, cylinder = geo[:, 0] > .5, geo[:, 1] > .5
    x = masks.float()
    outside = 1 - x
    pp = planar[:, None] & planar
    cc = cylinder[:, None] & cylinder
    cos = pairs[:, :, 1].clamp(-1, 1)
    same = pp & (cos > .99999)
    opposite = pp & (cos < -.99999)
    perp = pp & (cos.abs() < .001)
    oblique = pp & ~(same | opposite | perp)
    projection = planes[:, :3] @ planes[:, 3:].T
    gap = (projection - projection.diag()[:, None]).abs()
    coincident = same & (gap < 1e-5)
    coaxial = cc & (pairs[:, :, 5] > .5)
    same_radius = pairs[:, :, 4] > .9999
    aligned = cc & (pairs[:, :, 2] > .99999)
    face = torch.cat((geo[:, :4], geo[:, 10:12], geo[:, 18:]), 1)
    rows = [x @ face, (x @ face).div(x.sum(1, keepdim=True)),
            torch.stack([face[row].amax(0) for row in masks])]
    if use_envelope:
        rows.append(envelope(planes,geo,masks,length,convex,concave))
    counts = []

    def pool(v):
        counts.extend(((x * v).sum(1), (x * v).amax(1)))

    for relation in (same, coincident, opposite, perp, oblique, coaxial, aligned, coaxial & same_radius):
        total = x @ relation.float()
        pool(total)
        if relation is same or relation is coincident:
            counts.append((x * planar / total.clamp_min(1)).sum(1))
    for relation in (concave, convex, tangent, length, perp * concave, oblique * concave,
                     opposite.float() * gap.float(), pairs[:, :, 0], (same_radius & aligned).float()):
        pool(x @ relation)
    for relation in (concave, convex, tangent, length, perp * convex, oblique * convex):
        pool(outside @ relation.T)
    for border in (convex, concave):
        contacts = ((x @ border) > 0) * outside * planar
        counts.extend((contacts.sum(1), (contacts @ opposite.float() * contacts).sum(1),
                       (contacts @ oblique.float() * contacts).sum(1)))
    for relation in (same, opposite, perp, oblique):
        pool((outside * geo[:, 10]) @ relation.float())
    shape = contour_features(geo, dict(edge_index=torch.stack([i,j]), edge_attr=e,
                                       pair_geo_matrix=pairs), masks)
    return torch.cat((*rows, torch.stack(counts, 1), shape), 1)


class OutlineHead(nn.Module):
    def __init__(self, dim, use_envelope=False):
        super().__init__()
        self.use_envelope = use_envelope
        self.register_buffer("center", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.layers = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Dropout(.15),
                                    nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 24))

    def forward(self, x):
        return self.layers(((x-self.center)/self.scale).clamp(-6, 6))


def training_batch(part, *, use_envelope=False):
    batches = []
    for scope in part["scopes"]:
        lookup = {face:i for i,face in enumerate(scope["ids"])}
        truth = [item for item in part["truth"] if set(item["face_ids"]) <= lookup.keys()
                 and item["class_id"] < 24]
        if truth:
            masks = torch.zeros(len(truth), len(lookup), dtype=torch.bool)
            for k, item in enumerate(truth):
                masks[k, [lookup[f] for f in item["face_ids"]]] = True
            batches.append((outline(scope["prep"], scope["graph"], masks, use_envelope=use_envelope),
                            torch.tensor([item["class_id"] for item in truth])))
    return batches
