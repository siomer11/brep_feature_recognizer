"""Deterministic instance decoding; query masks are never split by connectivity."""

from __future__ import annotations

import numpy as np
import torch


def _numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def connected_components_instances(
    semantic_probs, physical_pairs, join_probs=None, *, join_threshold=0.5, stock_id=24,
):
    """Group predicted foreground using physical edges and aggregate semantics.

    Without learned ``join_probs``, only equal-class physical neighbors are
    joined: this is the explicitly named semantic connected-component baseline.
    With learned probabilities, hard per-face semantic agreement is not imposed.
    """
    probs = _numpy(semantic_probs)
    pairs = _numpy(physical_pairs).astype(np.int64)
    if probs.ndim != 2 or probs.shape[1] != 25:
        raise ValueError("semantic_probs must have shape (N,25)")
    if pairs.ndim != 2 or pairs.shape[0] != 2:
        raise ValueError("physical_pairs must have shape (2,E)")
    if pairs.size and (pairs.min() < 0 or pairs.max() >= len(probs)):
        raise ValueError("Physical edge refers to an invalid face")
    joins = None if join_probs is None else _numpy(join_probs).reshape(-1)
    if joins is not None and len(joins) != pairs.shape[1]:
        raise ValueError("One join probability is required per physical pair")
    labels = probs.argmax(-1)
    foreground = labels != stock_id
    parent = np.arange(len(labels))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return int(node)

    for index, (first, second) in enumerate(pairs.T):
        if not foreground[first] or not foreground[second]:
            continue
        retain = labels[first] == labels[second] if joins is None else joins[index] >= join_threshold
        if retain:
            a, b = find(first), find(second)
            parent[max(a, b)] = min(a, b)
    components = {}
    for face_id in np.flatnonzero(foreground):
        components.setdefault(find(face_id), []).append(int(face_id))
    instances = []
    for face_ids in sorted(components.values(), key=lambda ids: ids[0]):
        average = probs[face_ids, :24].mean(0)
        category = int(average.argmax())
        instances.append({
            "instance_id": len(instances), "class_id": category,
            "face_ids": face_ids, "score": float(average[category]),
        })
    return instances


def decode_predictions(
    outputs, variant, score_threshold=0.5, mask_threshold=0.5, *, join_threshold=0.5,
):
    """Decode final, non-overlapping face sets with no synthetic singleton refill.

    Query masks compete using class confidence times mask probability. Query
    acceptance does not depend on semantic foreground, so a semantic error cannot
    prevent the instance head from recovering a feature. Unassigned faces remain
    unassigned; callers can distinguish semantic stock from unmatched foreground.
    """
    if not 0 <= score_threshold <= 1 or not 0 <= mask_threshold <= 1:
        raise ValueError("Score and mask thresholds must lie in [0,1]")
    if variant in {"boundary", "semantic"}:
        semantic_probs = torch.as_tensor(outputs["semantic_logits"]).softmax(-1)
        join_probs = None
        if variant == "boundary":
            join_probs = 1.0 - torch.as_tensor(outputs["boundary_logits"]).sigmoid()
        return connected_components_instances(
            semantic_probs, outputs["physical_pairs"], join_probs,
            join_threshold=join_threshold,
        )
    if variant not in {"query", "unified"}:
        raise ValueError("Unsupported recognition variant")
    class_probs = torch.as_tensor(outputs["query_class_logits"]).softmax(-1)
    mask_probs = torch.as_tensor(outputs["mask_logits"]).sigmoid()
    if class_probs.ndim != 2 or class_probs.shape[1] != 25 or mask_probs.shape[0] != len(class_probs):
        raise ValueError("Invalid query class/mask shape")
    scores, classes = class_probs.max(-1)
    valid = (classes != 24) & (scores >= score_threshold)
    query_ids = torch.where(valid)[0]
    if len(query_ids) == 0 or mask_probs.shape[1] == 0:
        return []
    candidate_masks = mask_probs[query_ids]
    eligible = candidate_masks >= mask_threshold
    competition = scores[query_ids, None] * candidate_masks
    competition = competition.masked_fill(~eligible, -1.0)
    best_score, owner = competition.max(0)
    instances = []
    for local_id, query_id in enumerate(query_ids.tolist()):
        faces = torch.where((owner == local_id) & (best_score >= 0))[0]
        if len(faces) == 0:
            continue
        mask_score = mask_probs[query_id, faces].mean()
        instance = {
            "instance_id": len(instances), "query_id": query_id,
            "class_id": int(classes[query_id]), "face_ids": faces.cpu().tolist(),
            "score": float(scores[query_id] * mask_score),
        }
        if variant == "unified":
            instance.update(class_score=float(scores[query_id]), mask_score=float(mask_score))
        instances.append(instance)
    return instances
