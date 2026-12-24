"""Learn face roles and cross-fragment affinities in one solid at a time."""
from itertools import combinations

import torch
from torch import nn


VERSION = "step-ownership-v1"
STEPS = (8, 9, 10, 20, 22)
CHAMFER = 0
ROLE_DIM, PAIR_DIM = 13, 12
OPERATIONS = {1: "separate_chamfer", 2: "recover_step_query", 4: "join_coplanar", 8: "join_across_blend"}


class OwnershipHead(nn.Module):
    """Two independent binary tasks. Probabilities refer to roles and links."""

    def __init__(self):
        super().__init__()

        def branch(dim):
            return nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))

        self.chamfer = branch(ROLE_DIM)
        self.link = branch(PAIR_DIM)

    def forward(self, role, pair):
        return self.chamfer(role).squeeze(-1), self.link(pair).squeeze(-1)


def ownership_features(prep, graph, ids):
    """Face and symmetric pair descriptors. Inputs exclude predicted and GT classes."""
    geo, planes = prep["geo"], prep["step_planes"]
    normals, centers = planes[:, :3], planes[:, 3:]
    planar = geo[:, 0] > .5
    src, dst = graph["edge_index"]
    attr = graph["edge_attr"]
    physical = (attr[:, 0] > .5) & (src != dst)
    inverse = src.new_full((len(geo),), -1)
    inverse[ids] = torch.arange(len(ids), device=src.device)
    keep = physical & (inverse[src] >= 0)
    i, j = inverse[src[keep]], dst[keep]
    adj = geo.new_zeros((len(ids), len(geo), 5))
    adj[i, j] = attr[keep][:, [2, 3, 4, 6, 11]]
    concave, convex, smooth, line, length = adj.unbind(-1)
    cos = graph["pair_geo_matrix"][ids, :, 1].clamp(-1, 1)
    # A bevel often has two convex straight supports whose outward normals
    # straddle its own. Preserve continuous residuals, including unequal bevels.
    support = (convex * line > .5) & planar & (cos > .001) & (cos < .99999)
    bevel = geo.new_zeros((len(ids), 5))
    for k in torch.where(support.sum(1) >= 2)[0].tolist():
        a, b = torch.combinations(torch.where(support[k])[0]).T
        axis = normals[a] + normals[b]
        align = (axis @ normals[ids[k]]) / axis.norm(dim=1).clamp_min(1e-12)
        best = align.argmax()
        la, lb = length[k, a[best]], length[k, b[best]]
        bevel[k] = torch.stack((align[best].float(), (align[best] > .99999).float(),
                                torch.minimum(la, lb) / torch.maximum(la, lb).clamp_min(1e-8),
                                (la + lb) / length[k].sum().clamp_min(1e-8),
                                (cos[k, a[best]] + cos[k, b[best]]) / 2))
    role = torch.cat((bevel, torch.stack((
        support.sum(1).float().clamp_max(4) / 4, (smooth > .5).any(1).float(),
        concave.sum(1).clamp_max(4) / 4, convex.sum(1).clamp_max(8) / 8,
        geo[ids, 10].sqrt(), length.amax(1), length.sum(1) / 4, planar[ids].float(),
    ), -1)), -1)

    near = length > 0
    common = near.float() @ near.float().T
    curved_smooth = smooth * (~planar).float()
    bridge = (curved_smooth @ curved_smooth.T) > .5
    c = cos[:, ids]
    xyz, n = centers[ids], normals[ids]
    delta = xyz[None] - xyz[:, None]
    gap = (delta * n[:, None]).sum(-1).abs()
    separation = torch.maximum(gap, gap.T)
    coplanar = (c > .99999) & (separation < 1e-5) & planar[ids, None] & planar[ids][None]
    pair = torch.stack((
        c, c.abs(), (c.abs() < .001).float(), coplanar.float(), bridge.float(),
        concave[:, ids], convex[:, ids], smooth[:, ids], length[:, ids],
        graph["pair_geo_matrix"][ids][:, ids, 0], common.clamp_max(4) / 4,
        (separation / delta.norm(dim=2).clamp_min(1e-10)).float(),
    ), dim=-1)
    return role, pair, coplanar, bridge


def _boundary_components(faces, joins):
    remaining = set(faces)
    while remaining:
        component = {remaining.pop()}
        stack = list(component)
        while stack:
            i = stack.pop()
            neighbors = {j for j in remaining if (i, j) in joins}
            stack.extend(neighbors)
            remaining -= neighbors
            component |= neighbors
        yield sorted(component)


def _compatible(left, right):
    return left == right or {left, right} == {8, 10}


@torch.no_grad()
def refine_ownership(head, config, prep, graph, out, probs, masks, classes, owned):
    """Partition existing step/chamfer faces. Never take stock or another family's faces.

    The face head can emit a chamfer into a free slot. For a merged pair of step
    classes we require an independently accepted Query plus semantic and cut
    evidence. Between fragments we require a learned link and geometric support.
    """
    selected = torch.isin(classes, classes.new_tensor(STEPS)) & owned.any(1)
    if not selected.any():
        return classes, owned
    ids = torch.where(owned[selected | (classes == CHAMFER)].any(0))[0]
    role, pair, same_plane, bridge = ownership_features(prep, graph, ids)
    role_logits, link_logits = head(role, pair)
    chamfer, link = role_logits.sigmoid().cpu(), link_logits.sigmoid().cpu()
    same_plane, bridge = same_plane.cpu(), bridge.cpu()
    conf, original = probs.max(-1)
    original, conf = original.cpu(), conf.cpu()
    proposal = masks[:, ids].cpu()
    assignment = owned[:, ids].cpu()
    labels = original.clone()
    action = torch.zeros_like(labels)
    quality = torch.ones_like(conf)
    active = torch.where(assignment.any(1))[0].tolist()
    # Reserve slots already allocated to any family, even if it is out of scope.
    free = set(torch.where(~owned.any(1))[0].tolist())
    slots = [q for q in active if int(labels[q]) in STEPS]
    cut = out["boundary_logits"].sigmoid().cpu()
    lookup = {face: i for i, face in enumerate(ids.tolist())}
    joins, cuts = set(), set()
    for (a, b), p in zip(out["physical_pairs"].T.tolist(), cut.tolist()):
        if a in lookup and b in lookup and (p < .1 or p > .9):
            i, j = lookup[a], lookup[b]
            (joins if p < .1 else cuts).update(((i, j), (j, i)))
    semantic = out["semantic_logits"][ids].softmax(-1).cpu()
    planar = prep["geo"][ids, 0].cpu() > .5

    def members(q):
        return torch.where(assignment[q])[0].tolist()

    def transfer(src, dst, faces, code, score):
        assignment[src, faces] = False
        assignment[dst, faces] = True
        action[src] |= code
        action[dst] |= code
        quality[src] = min(float(quality[src]), score)
        quality[dst] = min(float(quality[dst]), score)

    for q in list(slots):
        faces = members(q)
        # A thin floor can look like a bevel. Require convex supports and an
        # independent boundary prediction separating it from this very mask.
        bevels = [f for f in faces if planar[f] and chamfer[f] >= .5 and role[f, 5] >= .5
                  and any((f, g) in cuts for g in faces)]
        if len(faces) - len(bevels) < 2:
            continue
        for f in bevels:
            # Prefer a suppressed chamfer query, otherwise use a vacant no-object slot.
            eligible = [r for r in sorted(free) if original[r] == CHAMFER or original[r] == 24]
            if not eligible:
                continue
            dst = max(eligible, key=lambda r: (int(original[r]) == CHAMFER, float(proposal[r, f])))
            supported = (original[dst] == CHAMFER and conf[dst] >= config["score_threshold"]
                         and proposal[dst, f] >= config["mask_threshold"])
            if not supported and chamfer[f] < config["chamfer_threshold"]:
                continue
            free.remove(dst)
            labels[dst], conf[dst] = CHAMFER, chamfer[f]
            transfer(q, dst, [f], 1, float(chamfer[f]))

    # Recover a losing query only across a predicted internal cut. A disconnected
    # outline by itself is insufficient reason to split a step.
    for q in list(slots):
        for group in _boundary_components(members(q), joins):
            if len(group) < 2 or len(members(q)) - len(group) < 2:
                continue
            if not any((f, g) in cuts for f in group for g in members(q) if g not in group):
                continue
            score, kind = semantic[group].mean(0).max(0)
            if score < .5 or int(kind) not in STEPS or _compatible(int(kind), int(labels[q])):
                continue
            candidates = [r for r in sorted(free) if original[r] == kind and conf[r] >= config["score_threshold"]
                          and (proposal[r, group] >= config["mask_threshold"]).all()]
            if not candidates:
                continue
            dst = max(candidates, key=lambda r: float(conf[r]))
            free.remove(dst)
            slots.append(dst)
            transfer(q, dst, group, 2, min(float(score), float(conf[dst])))

    # Demand a matching plane for every face in the smaller fragment. Two
    # staircase levels sharing just their floor must remain separate.
    choices = []
    for left, right in combinations(slots, 2):
        if not _compatible(int(labels[left]), int(labels[right])):
            continue
        dst, src = sorted((left, right), key=lambda q: (-len(members(q)), -float(conf[q]), q))
        a, b = members(src), members(dst)
        if len(b) < 2:
            continue
        aligned = same_plane[a][:, b]
        if not aligned.any(1).all() or (len(a) > 1 and not aligned.any(0).all()):
            continue
        score = float(link[a][:, b].masked_fill(~aligned, 0).amax(1).amin())
        if score >= config["link_threshold"]:
            choices.append((score, src, dst, 4))

    # A later round can remove the direct step edge, leaving two orthogonal
    # planes tangent to the same curved face. Both roles must reject a bevel.
    singletons = [q for q in active if int(labels[q]) == CHAMFER and len(members(q)) == 1]
    for src in singletons:
        i, = members(src)
        for dst in slots:
            if len(members(dst)) != 1:
                continue
            j, = members(dst)
            if (bridge[i, j] and pair[i, j, 2] and planar[i] and planar[j]
                    and max(chamfer[i], chamfer[j]) < .1):
                score = float(link[i, j])
                if score >= .5:
                    choices.append((score, src, dst, 8))

    # Do not resolve ambiguous equal-support assignments by query index.
    for score, src, dst, code in sorted(choices, reverse=True):
        if not assignment[src].any() or not assignment[dst].any():
            continue
        if any(other == src and target != dst for _, other, target, _ in choices):
            continue
        transfer(src, dst, members(src), code, score)

    if not action.any():
        return classes, owned
    result = owned.clone()
    result[:, ids] = assignment.to(owned.device)
    updated = labels.to(classes.device)
    out.update(ownership_masks=result, ownership_classes=updated, ownership_scores=conf.to(probs.device),
               ownership_action=action.to(classes.device), ownership_quality=quality.to(probs.device),
               ownership_thresholds=torch.tensor([config["score_threshold"], config["mask_threshold"]],
                                                 device=classes.device, dtype=torch.float64))
    return updated, result
