"""Hungarian set prediction and physical-boundary supervision for B-Rep faces."""

from __future__ import annotations

from collections.abc import Sequence
from operator import index as integer_index

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from src.holes.crosswalk import HOLE_PARENT_IDS
from .model import UNKNOWN_HOLE_SUBTYPE_ID


def instance_targets(instances: Sequence[dict], num_faces: int, device):
    """Build masks without using physical connectivity or changing face order."""
    masks = torch.zeros((len(instances), num_faces), dtype=torch.float32, device=device)
    classes = torch.empty(len(instances), dtype=torch.long, device=device)
    occupied = set()
    for index, instance in enumerate(instances):
        category = int(instance["class_id"])
        ids = [int(value) for value in instance["face_ids"]]
        if not 0 <= category < 24:
            raise ValueError("Instances must use feature classes 0..23; stock is not an instance")
        if not ids or len(set(ids)) != len(ids) or any(value < 0 or value >= num_faces for value in ids):
            raise ValueError("Instance has an empty, repeated, or out-of-range face set")
        if occupied.intersection(ids):
            raise ValueError("Overlapping instance targets are unsupported by the unique-face protocol")
        occupied.update(ids)
        masks[index, ids] = 1.0
        classes[index] = category
    return classes, masks


def _pairwise_mask_cost(logits: torch.Tensor, masks: torch.Tensor):
    # softplus(x) - x*y computes BCE for all QxK pairs without a QxKxN allocation.
    n_faces = logits.shape[-1]
    bce = F.softplus(logits).mean(-1, keepdim=True) - logits @ masks.T / max(n_faces, 1)
    probabilities = logits.sigmoid()
    dice = 1.0 - (2.0 * probabilities @ masks.T + 1.0) / (
        probabilities.sum(-1, keepdim=True) + masks.sum(-1).unsqueeze(0) + 1.0
    )
    return bce, dice


@torch.no_grad()
def hungarian_match(class_logits, mask_logits, target_classes, target_masks):
    """Return matched (query IDs, GT IDs) using 2*NLL + 5*BCE + 5*Dice."""
    q_count = class_logits.shape[0]
    k_count = len(target_classes)
    if k_count > q_count:
        raise ValueError(f"Instance count {k_count} exceeds query capacity {q_count}; increase num_queries")
    if k_count == 0:
        empty = torch.empty(0, dtype=torch.long, device=class_logits.device)
        return empty, empty
    bce, dice = _pairwise_mask_cost(mask_logits.float(), target_masks.float())
    class_cost = -class_logits.float().log_softmax(-1)[:, target_classes]
    cost = 2.0 * class_cost + 5.0 * bce + 5.0 * dice
    if not torch.isfinite(cost).all():
        raise ValueError("Non-finite Hungarian matching cost")
    rows, cols = linear_sum_assignment(cost.detach().cpu().numpy())
    return (
        torch.as_tensor(rows, device=class_logits.device, dtype=torch.long),
        torch.as_tensor(cols, device=class_logits.device, dtype=torch.long),
    )


def _hole_merge_penalty(matched_logits, gt_ids, classes, masks, reviewed_pairs=None):
    """Penalize each matched hole query on its most strongly predicted other hole."""
    hole_classes = classes.new_tensor(sorted(HOLE_PARENT_IDS))
    holes = (classes[:, None] == hole_classes).any(dim=1)
    distinct = gt_ids[:, None] != torch.arange(len(classes), device=classes.device)
    competitors = holes[gt_ids, None] & holes[None, :] & distinct
    if reviewed_pairs is not None:
        if not reviewed_pairs:
            return matched_logits.sum() * 0.0
        pairs = torch.as_tensor(reviewed_pairs, dtype=torch.long, device=classes.device)
        reviewed = torch.zeros((len(classes), len(classes)), dtype=torch.bool, device=classes.device)
        reviewed[pairs[:, 0], pairs[:, 1]] = True
        reviewed[pairs[:, 1], pairs[:, 0]] = True
        competitors &= reviewed[gt_ids]
    # Normalize per target instance so a small hole is not diluted by stock or an adjacent large hole.
    leak = (F.softplus(matched_logits.float()) @ masks.T) / masks.sum(dim=1).clamp_min(1.0)
    worst = leak.masked_fill(~competitors, 0.0).amax(dim=1)
    eligible = competitors.any(dim=1)
    if reviewed_pairs is not None:
        own = masks[gt_ids]
        # Balance the negative term per instance so reducing a valid hole mask
        # cannot substitute for distinguishing it from its reviewed neighbor.
        own_loss = (F.softplus(-matched_logits.float()) * own).sum(dim=1) / own.sum(dim=1).clamp_min(1.0)
        worst = worst + own_loss * eligible
    return worst.sum() / eligible.sum().clamp_min(1)


def instance_loss(
    outputs,
    semantic_labels,
    instances,
    inst_matrix=None,
    *,
    semantic_weight=1.0,
    boundary_weight=1.0,
    query_class_weight=2.0,
    query_mask_weight=5.0,
    query_dice_weight=5.0,
    no_object_weight=0.1,
    hole_subtype_weight=1.0,
    hole_separation_weight=0.0,
    reviewed_hole_pairs=None,
):
    """Loss for a single part. Every returned component retains its gradient.

    ``instances=None`` denotes semantic-only data: no instance/boundary targets
    are invented. An empty list is a real all-stock annotation and supervises
    every query as no_object. ``boundary_logits`` use 1 = different instance.
    Set ``hole_subtype_id`` only on instances with trusted subtype supervision.
    Omitting the field leaves that matched query outside the subtype loss.
    The optional separation loss uses distinct annotated hole instances, including
    instances with disconnected face sets. Reviewed pairs, when provided, are
    zero-based positions in ``instances`` and restrict the loss to those pairs.
    """
    logits = outputs["semantic_logits"]
    labels = torch.as_tensor(semantic_labels, dtype=torch.long, device=logits.device)
    if labels.shape != (logits.shape[0],) or ((labels < 0) | (labels > 24)).any():
        raise ValueError("Semantic labels must contain one class in 0..24 per face")
    semantic = F.cross_entropy(logits, labels)
    zero = logits.sum() * 0.0
    result = {"semantic": semantic, "boundary": zero, "query_class": zero, "mask_bce": zero, "mask_dice": zero}
    if hole_separation_weight:
        result["hole_separation"] = zero
    subtype_logits = outputs.get("hole_subtype_logits")
    if subtype_logits is not None:
        if subtype_logits.shape != (len(outputs["query_class_logits"]), UNKNOWN_HOLE_SUBTYPE_ID + 1):
            raise ValueError("Invalid query hole-subtype logit shape")
        result["hole_subtype"] = subtype_logits.sum() * 0.0
    if instances is not None:
        classes, masks = instance_targets(instances, len(labels), logits.device)
        instance_class_labels = torch.full_like(labels, 24)
        for k, instance in enumerate(instances):
            instance_class_labels[masks[k].bool()] = classes[k]
        if not torch.equal(instance_class_labels, labels):
            raise ValueError("Semantic labels and instance masks disagree (including foreground coverage)")
        # Derive exact pair truth from the masks, including disconnected instances.
        truth_matrix = masks.T @ masks
        if inst_matrix is not None:
            supplied = torch.as_tensor(inst_matrix, device=logits.device)
            if supplied.shape != truth_matrix.shape or not torch.equal(supplied.float(), truth_matrix):
                raise ValueError("inst_matrix does not match the supplied instance masks")
        if "boundary_logits" in outputs:
            pairs = outputs["physical_pairs"]
            boundary_logits = outputs["boundary_logits"]
            valid = (labels[pairs[0]] != 24) | (labels[pairs[1]] != 24)
            if valid.any():
                cut_targets = 1.0 - truth_matrix[pairs[0, valid], pairs[1, valid]]
                # Balance within each part; do not let abundant easy stock edges dominate.
                positive = cut_targets.sum()
                negative = cut_targets.numel() - positive
                pos_weight = (negative / positive.clamp_min(1)).clamp(0.1, 10.0)
                result["boundary"] = F.binary_cross_entropy_with_logits(
                    boundary_logits[valid], cut_targets, pos_weight=pos_weight,
                )
            else:
                result["boundary"] = boundary_logits.sum() * 0.0
        if "query_class_logits" in outputs:
            class_logits, mask_logits = outputs["query_class_logits"], outputs["mask_logits"]
            query_ids, gt_ids = hungarian_match(class_logits, mask_logits, classes, masks)
            query_targets = torch.full((len(class_logits),), 24, device=logits.device, dtype=torch.long)
            query_targets[query_ids] = classes[gt_ids]
            class_weights = torch.ones(25, device=logits.device, dtype=class_logits.dtype)
            class_weights[24] = no_object_weight
            result["query_class"] = F.cross_entropy(class_logits, query_targets, weight=class_weights)
            if len(query_ids):
                matched_logits, matched_masks = mask_logits[query_ids], masks[gt_ids]
                result["mask_bce"] = F.binary_cross_entropy_with_logits(matched_logits, matched_masks)
                probabilities = matched_logits.sigmoid()
                result["mask_dice"] = (
                    1.0 - (2.0 * (probabilities * matched_masks).sum(-1) + 1.0)
                    / (probabilities.sum(-1) + matched_masks.sum(-1) + 1.0)
                ).mean()
                if hole_separation_weight:
                    result["hole_separation"] = _hole_merge_penalty(
                        matched_logits, gt_ids, classes, masks, reviewed_hole_pairs)
                if subtype_logits is not None:
                    subtype_queries, subtype_targets = [], []
                    for query_id, gt_id in zip(query_ids.tolist(), gt_ids.tolist()):
                        value = instances[gt_id].get("hole_subtype_id")
                        if value is None:
                            continue
                        try:
                            subtype_id = integer_index(value)
                        except TypeError as exc:
                            raise ValueError("Hole subtype labels must be integer IDs") from exc
                        if isinstance(value, bool) or not 0 <= subtype_id <= UNKNOWN_HOLE_SUBTYPE_ID:
                            raise ValueError(f"Invalid hole subtype label {value}")
                        subtype_queries.append(query_id)
                        subtype_targets.append(subtype_id)
                    if subtype_targets:
                        targets = torch.tensor(subtype_targets, dtype=torch.long, device=logits.device)
                        result["hole_subtype"] = F.cross_entropy(subtype_logits[subtype_queries], targets)
            else:
                result["mask_bce"] = mask_logits.sum() * 0.0
                result["mask_dice"] = mask_logits.sum() * 0.0
    result["total"] = (
        semantic_weight * result["semantic"] + boundary_weight * result["boundary"]
        + query_class_weight * result["query_class"] + query_mask_weight * result["mask_bce"]
        + query_dice_weight * result["mask_dice"]
    )
    if subtype_logits is not None:
        result["total"] = result["total"] + hole_subtype_weight * result["hole_subtype"]
    if hole_separation_weight:
        result["total"] = result["total"] + hole_separation_weight * result["hole_separation"]
    return result
