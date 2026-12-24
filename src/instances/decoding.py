"""Deterministic instance decoding; query masks are never split by connectivity."""

from __future__ import annotations

import numpy as np
import torch

from .step_contour import CONTOUR_VERSION, STEP_CLASSES
from .step_ownership import OPERATIONS, VERSION as OWNERSHIP_VERSION
from .step_completion import SPLIT, EXTEND, RECOVER, VERSION as COMPLETION_VERSION


_ACTIONS = {**OPERATIONS, SPLIT: "split_same_class", EXTEND: "restore_faces", RECOVER: "restore_step"}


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


def query_ownership(outputs, score_threshold, mask_threshold):
    """Resolve competition exactly once per face, before conditional classification."""
    probs = torch.as_tensor(outputs["query_class_logits"]).softmax(-1)
    masks = torch.as_tensor(outputs["mask_logits"]).sigmoid()
    if probs.ndim != 2 or probs.shape[1] != 25 or masks.ndim != 2 or masks.shape[0] != len(probs):
        raise ValueError("Invalid query class/mask shape")
    scores, classes = probs.max(-1)
    valid = (classes != 24) & (scores >= score_threshold)
    eligible = valid[:, None] & (masks >= mask_threshold)
    if len(probs):
        competition = (scores[:, None] * masks).masked_fill(~eligible, -1.)
        owner = competition.argmax(0)
        eligible &= torch.arange(len(probs), device=owner.device)[:, None] == owner
    return probs, masks, classes, eligible


def _classify_step(instance, outputs, probs, owned):
    q = instance["query_id"]
    # Custom decoding thresholds can change the winning mask. Never transfer
    # evidence from a different face set or from an unsupported mask.
    if not torch.equal(owned[q], outputs["step_contour_masks"][q]):
        return
    conditional = outputs["step_contour_logits"][q].softmax(-1)
    winner = int(conditional.argmax())
    family_prob = (outputs["ownership_family"][q] if "ownership_family" in outputs and
                   "step_ownership" in instance else probs[q, list(STEP_CLASSES)].sum())
    score = float(conditional[winner] * family_prob)
    instance["step_classification"] = dict(
        source=CONTOUR_VERSION, base_class_id=instance["class_id"],
        base_class_score=instance["class_score"], family_score=float(family_prob),
        conditional={str(k): float(v) for k, v in zip(STEP_CLASSES, conditional)},
        margin=float((conditional[0] - conditional[1]).abs()),
        disagreement=STEP_CLASSES[winner] != instance["class_id"],
    )
    if "step_branch_probs" in outputs:
        clean, augmented = outputs["step_branch_probs"][q].tolist()
        instance["step_classification"].update(
            rectangular_probability=dict(clean=clean, augmented=augmented),
            branch_disagreement=(clean >= .5) != (augmented >= .5),
        )
    instance.update(class_id=STEP_CLASSES[winner], class_score=score, score=score * instance["mask_score"])


def decode_predictions(
    outputs, variant, score_threshold=0.5, mask_threshold=0.5, *, join_threshold=0.5,
):
    """Decode final, non-overlapping face sets.

    Query masks compete using class confidence times mask probability. Query
    acceptance does not depend on semantic foreground, so a semantic error cannot
    prevent the instance head from recovering a feature. Only the optional step
    completion head can claim previously unassigned faces.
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
    class_probs, mask_probs, classes, owned = query_ownership(outputs, score_threshold, mask_threshold)
    refined = (variant == "unified" and "ownership_masks" in outputs
               and outputs["ownership_thresholds"].tolist() == [score_threshold, mask_threshold])
    if refined:
        original, original_classes = owned, classes
        owned, classes = outputs["ownership_masks"], outputs["ownership_classes"]
        added = outputs.get("ownership_added")
        allowed = original.sum(0)
        if added is not None:
            if ((added > 0) & original.any(0)).any():
                raise ValueError("Cannot restore an assigned face")
            allowed = allowed + (added > 0)
        if not torch.equal(owned.sum(0), allowed):
            raise ValueError("Ownership changed coverage or produced overlapping masks")
    instances = []
    for query_id in torch.where(owned.any(1))[0].tolist():
        faces = torch.where(owned[query_id])[0]
        class_score = class_probs[query_id, classes[query_id]]
        mask_score = mask_probs[query_id, faces].mean()
        evidence = None
        if refined and int(outputs["ownership_action"][query_id]):
            action = int(outputs["ownership_action"][query_id])
            quality = outputs["ownership_quality"][query_id]
            source = original[:, faces].long().argmax(0)
            # A transferred face belongs to its donor mask in the original logits.
            # Limit its support by the learned role or link score.
            support = mask_probs[source, faces]
            restored = ~original[:, faces].any(0)
            if restored.any():
                support = torch.where(restored, added[faces], support)
            mask_score = torch.where((source == query_id) & ~restored, support, torch.minimum(support, quality)).mean()
            class_score = outputs["ownership_scores"][query_id]
            completed = bool(action & (SPLIT | EXTEND | RECOVER))
            evidence = dict(source=COMPLETION_VERSION if completed else OWNERSHIP_VERSION, confidence=float(quality),
                            operations=[name for bit, name in _ACTIONS.items() if action & bit],
                            original_face_count=int(original[query_id].sum()),
                            source_local_queries=source.tolist(), source_classes=original_classes[source].tolist())
            if completed:
                evidence["restored_positions"] = torch.where(restored)[0].tolist()
                evidence["restored_support"] = added[faces[restored]].tolist()
                for pos in evidence["restored_positions"]:
                    evidence["source_local_queries"][pos] = None
                    evidence["source_classes"][pos] = None
        instance = {
            "instance_id": len(instances), "query_id": query_id,
            "class_id": int(classes[query_id]), "face_ids": faces.cpu().tolist(),
            "score": float(class_score * mask_score),
        }
        if variant == "unified":
            instance.update(class_score=float(class_score), mask_score=float(mask_score))
            if evidence:
                instance["step_ownership"] = evidence
            if "step_contour_logits" in outputs and instance["class_id"] in STEP_CLASSES:
                _classify_step(instance, outputs, class_probs, owned)
        instances.append(instance)
    if variant == "unified" and "candidate_rows" in outputs:
        from .feature_candidates import decide
        cfg = outputs["candidate_config"]
        if (score_threshold, mask_threshold) == (cfg["thresholds"]["score_threshold"],
                                                cfg["thresholds"]["mask_threshold"]):
            final, status = decide(instances, outputs["candidate_rows"], len(class_probs), cfg)
            outputs["candidate_review"] = (instances, status)
            return final
    return instances
