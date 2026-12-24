"""Second-pass step masks from semantic, cut, and same-instance predictions."""

import torch
from torch import nn

from .step_ownership import PAIR_DIM, STEPS, _boundary_components, _compatible, ownership_features


VERSION = "step-completion-v1"
SPLIT, EXTEND, RECOVER = 16, 32, 64


class CompletionHead(nn.Sequential):
    """Learn which neighboring planes belong to a common step, including stock negatives."""

    def __init__(self):
        super().__init__(nn.Linear(PAIR_DIM + 4, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))


def completion_features(prep, graph, ids):
    _, pair, coplanar, _ = ownership_features(prep, graph, ids)
    geo = prep["geo"][ids]
    area = geo[:, 10].clamp_min(1e-10)
    ratio = torch.minimum(area[:, None], area[None]) / torch.maximum(area[:, None], area[None])
    # Symmetric per-pair context. Do not feed GT classes, bottom or absolute coordinates.
    degree, concavity = geo[:, 28], geo[:, 29]
    context = torch.stack((ratio, (degree[:, None] - degree[None]).abs(),
                           torch.minimum(concavity[:, None], concavity[None]),
                           torch.maximum(concavity[:, None], concavity[None])), -1)
    return torch.cat((pair, context), -1), coplanar


def _candidate_ids(prep, graph, owned, classes, semantic):
    """Include assigned steps and unclaimed planes only. Never take another prediction."""
    planar = prep["geo"][:, 0] > .5
    step_ids = classes.new_tensor(STEPS)
    anchors = owned[torch.isin(classes, step_ids)].any(0) & planar
    unclaimed = ~owned.any(0) & planar
    confidence, kind = semantic.max(-1)
    foreground = torch.isin(kind, step_ids) & (confidence >= .5)
    # A truncated planar strip may look like stock. Restrict its search to
    # matching orientations. The exact support and network tests follow below.
    parallel = (graph["pair_geo_matrix"][:, anchors, 1] > .99999).any(1)
    return torch.where(anchors | (unclaimed & (foreground | (parallel & (kind == 24)))))[0]


@torch.no_grad()
def complete_steps(head, prior, config, prep, graph, out, probs, classes, owned):
    """Split only on positive cut evidence, and grow masks through learned affinities.

    All face indices inside the graph are local to ids. New slots require one
    coherent semantic class. Segments from two existing slots never coalesce.
    """
    semantic = out["semantic_logits"].softmax(-1)
    ids = _candidate_ids(prep, graph, owned, classes, semantic)
    if len(ids) < 2:
        return classes, owned
    x, cp = completion_features(prep, graph, ids)
    new = head(x).squeeze(-1).sigmoid()
    old = prior.link(x[..., :PAIR_DIM]).squeeze(-1).sigmoid()
    support = torch.minimum(new, old)
    # Index the learned physical boundary predictions in the same local order.
    index = ids.new_full((len(semantic),), -1)
    index[ids] = torch.arange(len(ids), device=ids.device)
    a, b = index[out["physical_pairs"]]
    keep = (a >= 0) & (b >= 0)
    cut = support.new_full(support.shape, .5)
    cut[a[keep], b[keep]] = cut[b[keep], a[keep]] = out["boundary_logits"][keep].sigmoid()
    link = (support >= config["link_threshold"]) & (cut < .1)
    link |= cp & (support >= .75) & (cut < .9)
    link.fill_diagonal_(False)
    joins = set(map(tuple, link.nonzero().tolist()))
    if not joins:
        return classes, owned

    sem = semantic[ids].cpu()
    cp, cut, support = cp.cpu(), cut.cpu(), support.cpu()
    labels = classes.cpu().clone()
    result = owned.cpu().clone()
    faces = ids.cpu()
    original = result[:, faces]
    known = original.any(0)
    action = out.get("ownership_action", torch.zeros_like(classes)).cpu().clone()
    scores = out.get("ownership_scores", probs.amax(-1)).cpu().clone()
    quality = out.get("ownership_quality", torch.ones_like(scores)).cpu().clone()
    family = probs[:, [8, 10]].sum(-1).cpu()
    added = scores.new_zeros(len(semantic))
    available = torch.where(~result.any(1) & (labels == 24) & (action == 0))[0].tolist()
    active = torch.where(original.any(1))[0].tolist()
    proposals = {q: [] for q in active}
    unclaimed, disputed = [], set()

    def evidence(group):
        # A tiny coplanar extension can be classified as another step type.
        # Use the original surfaces to classify a split when two or more
        # anchors survive. For new proposals require consensus on every face.
        anchors = [i for i in group if known[i]]
        voters = anchors if len(anchors) >= 2 else group
        mean = sem[voters].mean(0)
        score, kind = mean.max(0)
        if int(kind) not in STEPS or score < config["semantic_threshold"]:
            return None
        if any(not _compatible(int(k), int(kind)) for k in sem[voters].argmax(1)):
            return None
        return int(kind), float(score), float(mean[[8, 10]].sum())

    def strength(group):
        # Bottleneck of the best incident learned link for each member.
        return min(max(float(support[i, j]) for j in group if (i, j) in joins) for i in group)

    def assign(q, group, code, prediction=None):
        new_faces = [i for i in group if not known[i]]
        if prediction is not None:
            labels[q], scores[q], family[q] = prediction
        confidence = strength(group)
        if new_faces:
            for i in new_faces:
                added[faces[i]] = max(float(support[i, j]) for j in group if (i, j) in joins)
            code |= EXTEND
        result[q, faces[group]] = True
        action[q] |= code
        quality[q] = min(float(quality[q]), confidence)

    for group in _boundary_components(range(len(ids)), joins):
        parents = torch.where(original[:, group].any(1))[0].tolist()
        if len(parents) > 1:
            # A disputed component must not be used to split either parent.
            disputed.update(parents)
            continue
        if not parents:
            if len(group) >= 2 and evidence(group) and not cp[group][:, group].all():
                unclaimed.append(group)
            continue
        q, = parents
        previous = [i for i in group if known[i]]
        extra = [i for i in group if not known[i]]
        stock = [i for i in extra if int(sem[i].argmax()) == 24]
        # Never annex an isolated stock plane. Require a mutually linked strip
        # on the very same support plane with a strong link back to its anchor.
        stock_ok = (not stock or (len(stock) > 1 and cp[stock][:, stock].all()
                    and cp[stock][:, previous].any(1).all()
                    and support[stock][:, previous].masked_fill(~cp[stock][:, previous], 0).max() >= .9
                    and all(any((i, j) in joins for j in stock) for i in stock)))
        compatible = all(_compatible(int(sem[i].argmax()), int(labels[q])) or cp[i, previous].any()
                         for i in extra)
        if stock_ok and compatible:
            proposals[q].append(group)
        else:
            # Removing rejected vertices could disconnect the apparent group.
            disputed.add(q)

    for q, groups in proposals.items():
        if q in disputed:
            continue
        # Do not split off an isolated fragment or an unmodelled curved face.
        full = int(result[q].sum()) == int(original[q].sum())
        split = (full and len(groups) > 1 and len(available) >= len(groups) - 1
                 and all(len(g) >= 2 and (p := evidence(g)) and p[0] == int(labels[q])
                         and not cp[g][:, g].all() for g in groups))
        if split:
            for i, g in enumerate(groups):
                for other in groups[:i]:
                    # Disconnection alone cannot split a previously truncated
                    # instance. Require a cut or a separately recovered patch.
                    recovered_patch = any(int(known[side].sum()) == 1 and len(side) >= 3 for side in (g, other))
                    if cp[g][:, other].any() or not ((cut[g][:, other] > .9).any() or recovered_patch):
                        split = False
        if split:
            groups.sort(key=lambda g: (-int(known[g].sum()), min(g)))
            result[q].zero_()
            assign(q, groups[0], SPLIT)
            for g in groups[1:]:
                assign(available.pop(0), g, SPLIT, evidence(g))
        else:
            for g in groups:
                if (~known[g]).any():
                    assign(q, g, EXTEND)

    for group in sorted(unclaimed, key=lambda g: -strength(g)):
        if available and strength(group) >= .7:
            assign(available.pop(0), group, RECOVER, evidence(group))

    if not (action & (SPLIT | EXTEND | RECOVER)).any():
        return classes, owned
    device = owned.device
    out.update(ownership_masks=result.to(device), ownership_classes=labels.to(device),
               ownership_action=action.to(device), ownership_quality=quality.to(device),
               ownership_scores=scores.to(device), ownership_added=added.to(device),
               ownership_family=family.to(device),
               ownership_thresholds=torch.tensor([config["score_threshold"], config["mask_threshold"]],
                                                 device=device, dtype=torch.float64))
    return out["ownership_classes"], out["ownership_masks"]
