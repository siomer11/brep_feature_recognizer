"""Solid-local B-Rep proposals. No queries, labels or part IDs enter proposal generation."""
from itertools import combinations

import torch
from torch import nn

from .step_contour import contour_features
from .candidate_contour import outline
from src.holes.crosswalk import HOLE_PARENT_IDS
from .step_ownership import ownership_features

VERSION = "machining-candidates-v2"
FAMILIES = {"slot": (5, 6, 7, 11, 17, 18, 19), "pocket": (13, 14, 15, 16),
            "step": (8, 9, 10, 20, 21, 22), "chamfer": (0,)}
TARGETS = frozenset(i for ids in FAMILIES.values() for i in ids)
FAMILY = {i: name for name, ids in FAMILIES.items() for i in ids}
# The last channels describe the *network* view of an independent proposal.
AUX = 25 + 4


def _components(neighbors):
    todo = set(range(len(neighbors)))
    while todo:
        seed = todo.pop()
        group = {seed}
        queue = [seed]
        while queue:
            for j in neighbors[queue.pop()]:
                if j in todo:
                    todo.remove(j)
                    queue.append(j)
                    group.add(j)
        yield group


def propose(prep, graph):
    """Emit unique, possibly overlapping local face sets and supporting context.

    Each seed is considered even when the network predicts only stock. Keep
    alternative outlines at junctions, rather than unioning every concavity.
    All geometry is in the caller's single solid.
    """
    geo = prep["geo"].cpu()
    n = len(geo)
    planar, curved = geo[:, 0] > .5, geo[:, 1] > .5
    i, j = graph["edge_index"].cpu()
    attr = graph["edge_attr"].cpu()
    physical = (attr[:, 0] > .5) & (i != j)
    edges = torch.zeros((n, n, 5))
    edges[i[physical], j[physical]] = attr[physical][:, [2, 3, 4, 6, 11]]
    concave, convex, tangent, line, length = edges.unbind(-1)
    cos = graph["pair_geo_matrix"][:, :, 1].cpu().clamp(-1, 1)
    valid = planar | curved
    conical = geo[:, 2] > .5
    link = (concave > .5) | ((tangent > .5) & (curved[:, None] | curved[None, :]))
    link &= valid[:, None] & valid[None, :]
    neighbors = [set(torch.where(row)[0].tolist()) for row in link]
    bevel = (convex > .5) & (line > .5) & planar[None, :] & (cos > .001) & (cos < .99999)
    faces = {}

    def add(group, origin):
        key = tuple(sorted(group))
        if key and len(key) <= 64:
            faces.setdefault(key, set()).add(origin)

    for k, near in enumerate(neighbors):
        if conical[k] or (planar[k] and (bevel[k].sum() >= 2 or convex[k].sum() >= 2
                                       or ((length[k]>0) & (cos[k].abs()>.001) &
                                           (cos[k].abs()<.99999)).any())):
            add({k}, "bevel")
        if curved[k]:
            add({k}, "arc")
        if not near:
            continue
        if len(near) <= 12:
            add({k} | near, "wall_fan")
            for other in near:
                add({k, other}, "edge")
            # Alternative outlines on either side of a branch or intersection.
            if 2 <= len(near) <= 6:
                for a, b in combinations(sorted(near), 2):
                    add({k, a, b}, "corner")
                if len(near) > 3:
                    for omitted in near:
                        add({k} | (near - {omitted}), "cut")
        if planar[k]:
            walls = {f for f in near if curved[f] or abs(float(cos[k, f])) < .01}
            if walls:
                add({k} | walls, "floor")
                if len(walls) <= 12:
                    extended = set(walls)
                    for w in walls:
                        extended.update(f for f in neighbors[w] if tangent[w, f] > .5)
                    add({k} | extended, "round_end")
    for group in _components(neighbors):
        if len(group) > 1:
            add(group, "component")
    # A continuous chamfer round a curved rim alternates planar strips
    # and conical sectors. Include these smooth chains as whole alternatives.
    blend = (planar | conical)
    continuous = (tangent > .5) & blend[:, None] & blend[None, :]
    for group in _components([set(torch.where(row)[0].tolist()) for row in continuous]):
        if len(group) > 1:
            add(group, "bevel_chain")
    # Disconnected remnants on a common plane can belong to one cut.
    # This proposes an alternative. It does not force any merge.
    planes = prep["step_planes"].cpu()
    if n <= 256:
        for a, b in torch.nonzero(torch.triu((cos > .99999) & planar[:, None] & planar[None, :], 1)).tolist():
            if not neighbors[a] or not neighbors[b]:
                continue
            if abs(float((planes[a, 3:] - planes[b, 3:]) @ planes[a, :3])) < 1e-5:
                add({a, b} | neighbors[a] | neighbors[b], "coplanar")
    keys = sorted(faces)
    masks = torch.zeros((len(keys), n), dtype=torch.bool)
    for k, ids in enumerate(keys):
        masks[k, list(ids)] = True
    return masks, [sorted(faces[key]) for key in keys], edges


def describe(prep, graph, masks, edges, output):
    """Pool rotation-invariant geometry and frozen neural evidence for a mask."""
    geo = prep["geo"].cpu()
    planes = prep["step_planes"].cpu()
    g = {key: graph[key].cpu() for key in ("edge_index", "edge_attr", "pair_geo_matrix")}
    x = masks.float()
    size = x.sum(1, keepdim=True)
    concave, convex, smooth, line, length = edges.unbind(-1)
    cos = g["pair_geo_matrix"][:, :, 1].clamp(-1, 1)
    angle = cos.abs()
    planar = geo[:, 0] > .5
    role, _, _, _ = ownership_features(dict(geo=geo, step_planes=planes), g, torch.arange(len(geo)))
    desc = torch.cat((geo[:, :4], geo[:, 10:12], geo[:, 18:], role), 1)
    # Relative directions to likely stock faces, independent of global pose.
    area = geo[:, 10] * planar
    orthogonal = angle < .001
    oblique = (~orthogonal) & (angle < .99999)
    face_summary = torch.stack((oblique.float() @ area, orthogonal.float() @ area,
                                (cos > .99999).float() @ area, (cos < -.99999).float() @ area), 1)
    desc = torch.cat((desc, face_summary),1)
    means = x @ desc / size
    maxima = torch.stack([desc[row].amax(0) for row in masks])
    inside, outside = [], []
    def internal(matrix):
        return ((x @ matrix) * x).sum(1,keepdim=True)
    physical = (length > 0).float()
    for matrix in (concave, convex, smooth, line, length, physical, physical * orthogonal,
                   physical * oblique, physical * (angle > .99999), physical * (line < .5),
                   physical * (cos < -.99999), physical * (cos > .99999)):
        total = x @ matrix
        inside.append((x * total).sum(1,keepdim=True))
        outside.extend(((total * (1-x)).sum(1,keepdim=True),
                        ((total > 0) * (1-x)).sum(1,keepdim=True)))
    internal_pairs = [internal(v.float()) for v in (cos < -.99999, cos > .99999, orthogonal, oblique)]
    features = torch.cat([size, means, maxima, *inside, *outside, *internal_pairs,
                          contour_features(geo, g, masks)], 1)
    probs = output["semantic_logits"].cpu().softmax(-1)
    boundary = torch.zeros_like(cos)
    a, b = output["physical_pairs"].cpu()
    boundary[a,b] = boundary[b,a] = output["boundary_logits"].cpu().sigmoid().reshape(-1)
    cross = (x @ boundary) * (1-x)
    aux = torch.cat((x @ probs / size, internal(boundary)/inside[5].clamp_min(1),
                     cross.sum(1,keepdim=True)/outside[10].clamp_min(1),
                     cross.amax(1,keepdim=True), (x @ probs).amax(1,keepdim=True)/size), 1)
    return torch.cat((features, aux), 1)


class CandidateHead(nn.Module):
    """Exact proposal classification, with class 24 rejecting the entire mask."""
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("center", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.layers = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, 80),
                                    nn.GELU(), nn.Linear(80, 25))

    def forward(self, features):
        x = ((features-self.center)/self.scale).clamp(-7, 7)
        if self.training:
            # Do not let the head rely on an overconfident semantic prediction.
            x = x.clone()
            x[:, -AUX:] *= (torch.rand((len(x), 1), device=x.device) > .5)
        return self.layers(x)


def examples(part):
    batches = []
    for scope in part["scopes"]:
        prep, graph = scope["prep"], scope["graph"]
        masks, _, edges = propose(prep, graph)
        if not len(masks):
            continue
        features = describe(prep, graph, masks, edges, scope["step"])
        truth = {tuple(sorted(t["face_ids"])):t["class_id"] for t in part["truth"]}
        target = torch.tensor([truth.get(tuple(scope["ids"][i] for i in row.nonzero().flatten().tolist()), 24)
                               for row in masks])
        batches.append((features,target))
    return batches


def hypotheses(geo, mask, sources, edges):
    """Broad alternatives only. Do not equate lateral openings with through depth."""
    ids = mask.nonzero().flatten()
    curved = int((geo[ids, 1] > .5).sum())
    planes = int((geo[ids, 0] > .5).sum())
    full = int((geo[ids, 24] > .5).sum())
    possible = set()
    if "bevel" in sources or "bevel_chain" in sources:
        possible.add(0)
    if curved:
        if full and curved >= 2 and planes:
            possible.add(11)
        if not full or planes:
            possible.update((7, 16, 18, 19, 21))
    if planes >= 2:
        possible.update((5, 6, 8, 9, 10, 17, 20, 22))
        if planes >= 4:
            possible.update((13, 14, 15))
    if planes == 1 and curved and full:
        possible.add(11)
    return sorted(possible)


@torch.no_grad()
def score_masks(heads, prep, graph, output, initial, outline_heads=()):
    """Score proposed masks plus original and residual masks for comparing partitions."""
    masks, origins, edges = propose(prep, graph)
    independent = len(masks)
    geo = prep["geo"].cpu()
    proposals = [tuple(row.nonzero().flatten().tolist()) for row in masks]
    existing = set(proposals)
    additions = []
    bevels = {ids[0] for ids, src in zip(proposals, origins) if "bevel" in src}
    for instance in initial:
        old = tuple(sorted(instance["face_ids"]))
        for key in [old] + [tuple(f for f in old if f != bevel) for bevel in sorted(bevels.intersection(old))]:
            if key and key not in existing:
                existing.add(key)
                additions.append(key)
    if additions:
        extra = torch.zeros((len(additions),len(geo)),dtype=torch.bool)
        for k, ids in enumerate(additions):
            extra[k,list(ids)] = True
        masks = torch.cat((masks,extra))
        origins.extend([["comparison"]] * len(additions))
        proposals.extend(additions)
    if not proposals:
        return []
    x = describe(prep,graph,masks,edges,output)
    posteriors = [head(x.to(head.center.device)).softmax(-1).cpu() for head in heads]
    scores = torch.stack(posteriors).mean(0)
    if outline_heads:
        shape = outline(prep, graph, masks, use_envelope=outline_heads[0].use_envelope)
        conditional = torch.stack([head(shape.to(head.center.device)).softmax(-1).cpu()
                                   for head in outline_heads]).mean(0)
        semantic = output["semantic_logits"].cpu().softmax(-1)
        pooled = masks.float() @ semantic / masks.sum(1,keepdim=True)
    result = []
    for k, (ids, source) in enumerate(zip(proposals,origins)):
        result.append(dict(face_ids=list(ids), origins=source, independent=k<independent,
                           hypotheses=hypotheses(geo,masks[k],source,edges) if k<independent else [],
                           scores=scores[k].tolist()))
        if outline_heads:
            result[-1].update(outline=conditional[k].tolist(), semantic=pooled[k].tolist())
    return result


def review_label(row, initial, config):
    """Conditional classification may correct a mask but cannot create one."""
    scores = row["scores"]
    label = max(range(24),key=scores.__getitem__)
    if "outline" not in row:
        return label, scores[label], scores[label] >= config["relabel"] and scores[label] > scores[24]
    shape = row["outline"]
    winner = max(range(24),key=shape.__getitem__)
    agreement = row["semantic"][winner]
    supported = shape[winner] >= config["conditional"] and (
        (initial["class_score"] <= config["weak_query"] and agreement >= config["support"])
        or (shape[winner] >= config["relabel"] and
            max(agreement, scores[winner]) >= config["support"])
        or scores[winner] >= config["relabel"])
    if config.get("envelope"):
        previous = initial["class_id"]
        if {previous, winner} <= set(FAMILIES["step"]):
            supported = shape[winner] >= config["step_shape"] and (
                initial["class_score"] <= config["weak_query"] or
                shape[winner] >= config["hole_shape"] or max(agreement,scores[winner]) >= config["support"])
        if previous in HOLE_PARENT_IDS or winner in HOLE_PARENT_IDS:
            supported = (max(agreement,scores[winner]) >= config["support"] and
                         (shape[winner] >= config["hole_shape"] or
                          (shape[winner] >= config["conditional"] and
                           initial["class_score"] <= config["weak_query"])))
    return winner, shape[winner], supported


def decide(initial, rows, capacity, config):
    """Compare complete partitions atomically, retaining provenance for each change.

    A net may endorse a removal only if all residual faces also have a scored
    assignment. Conflicting alternatives leave the original partition intact.
    """
    old = {frozenset(obj["face_ids"]):obj for obj in initial}
    by_mask = {frozenset(row["face_ids"]):row for row in rows}
    before = {f:key for key in old for f in key}
    accepted = dict(old)
    status = {}
    moves = []
    for row in rows:
        key = frozenset(row["face_ids"])
        scores = row["scores"]
        if key in old:
            category,confidence,eligible = review_label(row, old[key], config)
        elif row["independent"]:
            category = max(range(24),key=scores.__getitem__)
            confidence = scores[category]
        else:
            continue
        if category == 23:
            continue
        if category not in TARGETS and not (key in old and old[key]["class_id"] in TARGETS):
            continue
        touched = {before[f] for f in key if f in before}
        if key in old and category == old[key]["class_id"]:
            status[key] = "confirmed" if confidence >= .5 and scores[24]<.5 else "uncertain"
            continue
        if key in old:
            action, threshold = "reclassify",config["relabel"]
        elif not touched:
            action, threshold = "recover", config["recover"]
        elif len(touched) > 1:
            action, threshold = "merge", config["transfer"]
        elif key < next(iter(touched)):
            action, threshold = "split", config["transfer"]
        else:
            action, threshold = "redistribute",config["transfer"]
        if action != "reclassify":
            eligible = confidence >= threshold and scores[24] < confidence
        if not eligible:
            status[key] = "rejected" if scores[24] > .9 else "uncertain"
            continue
        if action != "reclassify" and config.get("classification_only"):
            continue
        # A face of another strong prediction can only move together with
        # a supported replacement for every affected instance.
        replacement = [(key, category, confidence)]
        for source in sorted(touched,key=min):
            if source == key:
                continue
            prior = by_mask[source]["scores"][old[source]["class_id"]]
            residual = source - key
            if prior >= config["protect"]:
                break
            # Absorbing a whole hole needs agreement from its semantic evidence.
            if not residual and old[source]["class_id"] in HOLE_PARENT_IDS and "semantic" in row:
                if by_mask[source]["semantic"][category] < config["absorb_hole"]:
                    break
            if residual:
                other = by_mask.get(residual)
                if not other:
                    break
                prob = other["scores"]
                winner = max(range(25),key=prob.__getitem__)
                if winner == 24 or prob[winner] < config["residual"]:
                    break
                replacement.append((residual,winner,prob[winner]))
        else:
            moves.append((min(r[2] for r in replacement),key,touched,replacement,action))
            continue
        status[key] = "protected_or_incomplete"
    moves.sort(key=lambda t:(-t[0],sorted(t[1])))
    reserved = set()
    used = {o["query_id"] for o in initial}
    conflicts = set()
    alternatives = {}
    for value, key, touched, repl, action in moves:
        signature = frozenset((mask, label) for mask,label,_ in repl)
        for face in set().union(*(mask for mask,_,_ in repl)):
            previous = alternatives.setdefault(face, (signature,value))
            if previous[0] != signature and previous[1]-value < config["ambiguity"]:
                conflicts.add(face)
    for value,key,touched,repl,action in moves:
        span = set().union(*(mask for mask,_,_ in repl))
        if span & (conflicts | reserved):
            status.setdefault(key,"conflict")
            continue
        released = sorted(old[mask]["query_id"] for mask in touched)
        available = released + sorted(set(range(capacity))-used)
        if len(available)<len(repl):
            status[key] = "no_query_capacity"
            continue
        sources = [dict(query_id=old[m]["query_id"],class_id=old[m]["class_id"],
                        face_ids=sorted(m),class_score=old[m]["class_score"])
                   for m in sorted(touched,key=min)]
        for mask in touched:
            del accepted[mask]
        used.difference_update(released)
        for (mask,label,confidence),qid in zip(repl,available):
            used.add(qid)
            row = by_mask[mask]
            conditional = action == "reclassify" and "outline" in row
            valid = old[mask]["mask_score"] if conditional else 1-row["scores"][24]
            evidence = dict(source=VERSION, action=action, initial=sources,
                            confidence=confidence, origins=row["origins"],
                            independent=row["independent"], conditional=conditional,
                            semantic_support=row["semantic"][label] if "semantic" in row else None,
                            changed_membership=mask not in old)
            accepted[mask] = dict(query_id=qid, class_id=label, face_ids=sorted(mask),
                                  score=confidence*valid if conditional else confidence,
                                  class_score=confidence if conditional else min(1.,confidence/max(valid,1e-8)),
                                  mask_score=valid, candidate_revision=evidence)
            status[mask] = action
        reserved.update(span)
    predictions = [dict(obj,instance_id=i) for i,obj in
                   enumerate(sorted(accepted.values(),key=lambda x:x["query_id"]))]
    if sum(len(mask) for mask in accepted)!=len(set().union(*accepted)):
        raise ValueError("Non-exclusive candidate ownership")
    return predictions,status
