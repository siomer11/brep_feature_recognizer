"""Face-set instance metrics with reproducible class-aware optimal matching."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def canonical_instance(item: dict, num_faces: int) -> dict:
    faces = item.get("face_ids", item.get("face_indices"))
    if faces is None:
        raise ValueError("instance requires face_ids")
    if any(not isinstance(i, (int, np.integer)) for i in faces):
        raise ValueError("face IDs must be integers")
    face_set = frozenset(int(i) for i in faces)
    if not face_set or any(i < 0 or i >= num_faces for i in face_set):
        raise ValueError("empty instance or face ID out of range")
    class_id = item.get("class_id", item.get("type_id"))
    if class_id is None or not 0 <= int(class_id) < 24:
        raise ValueError("instance class must be a non-stock class 0..23")
    return {"class_id": int(class_id), "faces": face_set}


def _match(iou: np.ndarray, valid: np.ndarray) -> list[tuple[int, int]]:
    if not iou.size:
        return []
    # One extra valid pair outweighs every possible IoU tie-break combined.
    bonus = min(iou.shape) + 1.0
    rows, columns = linear_sum_assignment(-(valid * (bonus + iou)))
    return [(int(i), int(j)) for i, j in zip(rows, columns) if valid[i, j]]


def evaluate_instances(predicted: list[dict], truth: list[dict], num_faces: int,
                       thresholds=(0.5, 0.75, 1.0), include_per_class: bool = True) -> dict:
    """Match by class and IoU, maximizing TP count then total IoU.

    F1 thresholds use >=; panoptic quality uses the standard strict IoU > .5.
    Empty/empty has F1=PQ=1; counts are retained for unbiased dataset aggregation.
    """
    if num_faces < 0:
        raise ValueError("num_faces must be nonnegative")
    pred = [canonical_instance(item, num_faces) for item in predicted]
    gt = [canonical_instance(item, num_faces) for item in truth]
    for items in (pred, gt):
        union = set()
        for item in items:
            if union.intersection(item["faces"]):
                raise ValueError("instances overlap under unique face assignment protocol")
            union.update(item["faces"])
    iou = np.zeros((len(pred), len(gt)), dtype=float)
    intersects = np.zeros_like(iou, dtype=bool)
    same_class = np.zeros_like(iou, dtype=bool)
    for i, prediction in enumerate(pred):
        for j, target in enumerate(gt):
            overlap = len(prediction["faces"] & target["faces"])
            intersects[i, j] = overlap > 0
            iou[i, j] = overlap / len(prediction["faces"] | target["faces"])
            same_class[i, j] = prediction["class_id"] == target["class_id"]
    reports = {}
    for threshold in thresholds:
        matches = _match(iou, same_class & (iou >= threshold))
        tp, fp, fn = len(matches), len(pred) - len(matches), len(gt) - len(matches)
        reports[str(threshold)] = {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else float(not gt),
            "recall": tp / (tp + fn) if tp + fn else float(not pred),
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
            "matches": [{"pred_index": i, "gt_index": j, "iou": float(iou[i, j])} for i, j in matches]}
    pq_matches = _match(iou, same_class & (iou > .5))
    tp, fp, fn = len(pq_matches), len(pred) - len(pq_matches), len(gt) - len(pq_matches)
    sum_iou = sum(float(iou[i, j]) for i, j in pq_matches)
    denominator = tp + .5 * fp + .5 * fn
    matched_pred, matched_gt = {i for i, _ in pq_matches}, {j for _, j in pq_matches}
    split_gt = np.flatnonzero(intersects.sum(axis=0) > 1).tolist()
    merge_pred = np.flatnonzero(intersects.sum(axis=1) > 1).tolist()
    result = {"num_predicted": len(pred), "num_truth": len(gt), "thresholds": reports,
        "pq": sum_iou / denominator if denominator else 1.0,
        "sq": sum_iou / tp if tp else float(not pred and not gt),
        "rq": tp / denominator if denominator else 1.0,
        "pq_counts": {"tp": tp, "fp": fp, "fn": fn, "sum_iou": sum_iou},
        "count_error": len(pred) - len(gt), "count_absolute_error": abs(len(pred) - len(gt)),
        "split_gt_indices": split_gt, "merge_pred_indices": merge_pred,
        "split_rate": len(split_gt) / len(gt) if gt else 0.0,
        "merge_rate": len(merge_pred) / len(pred) if pred else 0.0,
        "false_positive_indices": [i for i in range(len(pred)) if i not in matched_pred],
        "false_negative_indices": [j for j in range(len(gt)) if j not in matched_gt],
        "matches": [{"pred_index": i, "gt_index": j, "iou": float(iou[i, j])} for i, j in pq_matches]}
    for threshold, alias in ((.5, "f1_50"), (.75, "f1_75"), (1., "f1_exact")):
        if str(threshold) in reports:
            result[alias] = reports[str(threshold)]["f1"]
    if include_per_class:
        present = sorted({item["class_id"] for item in pred + gt})
        result["per_class"] = {
            str(class_id): evaluate_instances(
                [item for item in predicted if int(item.get("class_id", item.get("type_id"))) == class_id],
                [item for item in truth if int(item.get("class_id", item.get("type_id"))) == class_id],
                num_faces, thresholds, include_per_class=False) for class_id in present}
        result["macro_pq"] = float(np.mean([item["pq"] for item in result["per_class"].values()])) if present else 1.0
    return result


def semantic_metrics(predicted, truth, num_classes: int = 25, stock_id: int = 24) -> dict:
    pred, gt = np.asarray(predicted), np.asarray(truth)
    if pred.ndim != 1 or gt.shape != pred.shape:
        raise ValueError("semantic vectors must have identical one-dimensional shapes")
    if np.any((pred < 0) | (pred >= num_classes) | (gt < 0) | (gt >= num_classes)):
        raise ValueError("semantic class out of range")
    if np.any(pred != pred.astype(int)) or np.any(gt != gt.astype(int)):
        raise ValueError("semantic classes must be integers")
    confusion = np.bincount(gt.astype(int) * num_classes + pred.astype(int),
                            minlength=num_classes ** 2).reshape(num_classes, num_classes)
    tp = np.diag(confusion).astype(float)
    fp, fn = confusion.sum(0) - tp, confusion.sum(1) - tp
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(num_classes), where=(2 * tp + fp + fn) > 0)
    iou = np.divide(tp, tp + fp + fn, out=np.zeros(num_classes), where=(tp + fp + fn) > 0)
    present = (tp + fp + fn) > 0
    feature = present & (np.arange(num_classes) != stock_id)
    return {"face_accuracy": float(tp.sum() / len(gt)) if len(gt) else 1.0,
        "macro_f1": float(f1[feature].mean()) if feature.any() else 1.0,
        "miou": float(iou[feature].mean()) if feature.any() else 1.0,
        "macro_f1_including_stock": float(f1[present].mean()) if present.any() else 1.0,
        "miou_including_stock": float(iou[present].mean()) if present.any() else 1.0,
        "absent_classes_excluded": True, "stock_id": stock_id,
        "per_class": [{"class_id": c, "support": int(confusion[c].sum()),
                       "predicted_count": int(confusion[:, c].sum()), "f1": float(f1[c]),
                       "iou": float(iou[c])} for c in range(num_classes)],
        "confusion_matrix": confusion.tolist()}


def aggregate_instance_reports(reports: list[dict]) -> dict:
    """Micro aggregate sufficient counts, rather than averaging per-part F1/PQ."""
    pq_counts = {key: sum(report["pq_counts"][key] for report in reports)
                 for key in ("tp", "fp", "fn", "sum_iou")}
    denominator = pq_counts["tp"] + .5 * (pq_counts["fp"] + pq_counts["fn"])
    num_predicted = sum(report["num_predicted"] for report in reports)
    num_truth = sum(report["num_truth"] for report in reports)
    merge_count = sum(len(report["merge_pred_indices"]) for report in reports)
    split_count = sum(len(report["split_gt_indices"]) for report in reports)
    result = {"num_parts": len(reports), "pq": pq_counts["sum_iou"] / denominator if denominator else 1.0,
              "pq_counts": pq_counts, "thresholds": {},
              "num_predicted": num_predicted, "num_truth": num_truth,
              "merge_count": merge_count, "split_count": split_count,
              "merge_rate": merge_count / num_predicted if num_predicted else 0.0,
              "split_rate": split_count / num_truth if num_truth else 0.0,
              "count_error": num_predicted - num_truth,
              "mean_count_absolute_error": float(np.mean([r["count_absolute_error"] for r in reports])) if reports else 0.0}
    for threshold, alias in (("0.5", "f1_50"), ("0.75", "f1_75"), ("1.0", "f1_exact")):
        counts = {key: sum(r["thresholds"][threshold][key] for r in reports) for key in ("tp", "fp", "fn")}
        denominator = 2 * counts["tp"] + counts["fp"] + counts["fn"]
        counts["f1"] = 2 * counts["tp"] / denominator if denominator else 1.0
        result["thresholds"][threshold] = counts
        result[alias] = counts["f1"]
    return result


def paired_pq_bootstrap(baseline: list[dict], candidate: list[dict],
                        repeats: int = 1000, seed: int = 42) -> dict:
    """Paired part-resampling CI for candidate minus baseline micro PQ."""
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("paired reports require equally sized nonempty part lists")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    rng, differences = np.random.default_rng(seed), []
    for _ in range(repeats):
        indices = rng.integers(len(baseline), size=len(baseline))
        differences.append(aggregate_instance_reports([candidate[i] for i in indices])["pq"] -
                           aggregate_instance_reports([baseline[i] for i in indices])["pq"])
    return {"pq_delta": aggregate_instance_reports(candidate)["pq"] - aggregate_instance_reports(baseline)["pq"],
            "ci95": np.quantile(differences, [.025, .975]).tolist(), "repeats": repeats,
            "seed": seed, "resampling_unit": "part"}
