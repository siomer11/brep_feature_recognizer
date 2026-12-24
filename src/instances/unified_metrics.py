"""Evaluate hole masks and trusted subtype annotations under fixed query decoding."""
from collections import Counter

from src.holes.crosswalk import HOLE_PARENT_IDS, HOLE_UNCONFIRMED_ID, decode_hole_subtype
from .metrics import aggregate_instance_reports, evaluate_instances


def hole_metrics(predictions, samples, per_part, trained_class_ids=(), subtype_threshold=.5):
    """Match holes without using subtype, then score confirmed labels against truth."""
    reports = []
    tp, fp, fn, support = Counter(), Counter(), Counter(), Counter()
    matched_labelled = confirmed_labelled = thread_unconfirmed = thread_fp = thread_evaluated = 0
    merge_cases, split_cases, thread_cases = [], [], []

    for output, sample, part in zip(predictions, samples, per_part):
        predicted = [item for item in part["predictions"] if item["class_id"] in HOLE_PARENT_IDS]
        truth = [item for item in sample["gt_instances"] if item["class_id"] in HOLE_PARENT_IDS]
        report = evaluate_instances(
            [dict(item, class_id=1) for item in predicted],
            [dict(item, class_id=1) for item in truth],
            len(sample["gt_face_labels"]), include_per_class=False,
        )
        reports.append(report)
        part["holes"] = report
        for key, indices, cases in (
            ("predictions", part["metrics"]["merge_pred_indices"], merge_cases),
            ("ground_truth", part["metrics"]["split_gt_indices"], split_cases),
        ):
            for index in indices:
                if len(cases) < 8:
                    cases.append({"part_id": part["part_id"], "instance": part[key][index]})

        pred_subtypes = [
            decode_hole_subtype({} if "candidate_revision" in item else output, item.get("query_id"), item["class_id"],
                                trained_class_ids, subtype_threshold) for item in predicted
        ]
        part["hole_subtype_predictions"] = {
            str(item["instance_id"]): subtype for item, subtype in zip(predicted, pred_subtypes)
        }
        pairs = {match["gt_index"]: match["pred_index"] for match in report["thresholds"]["0.5"]["matches"]}
        matched_predicted = set(pairs.values())
        all_holes_reviewed = bool(truth) and all("hole_subtype_id" in item for item in truth)
        for target_index, item in enumerate(truth):
            category = item.get("hole_subtype_id")
            if category is None or category == HOLE_UNCONFIRMED_ID:
                continue
            support[category] += 1
            predicted_index = pairs.get(target_index)
            if predicted_index is None:
                fn[category] += 1
                continue
            matched_labelled += 1
            candidate = pred_subtypes[predicted_index]["subtype_id"]
            if candidate != HOLE_UNCONFIRMED_ID:
                confirmed_labelled += 1
            if candidate == category:
                tp[category] += 1
            else:
                fn[category] += 1
                if candidate != HOLE_UNCONFIRMED_ID:
                    fp[candidate] += 1
        if all_holes_reviewed:
            for predicted_index, subtype in enumerate(pred_subtypes):
                candidate = subtype["subtype_id"]
                if predicted_index not in matched_predicted and candidate != HOLE_UNCONFIRMED_ID:
                    fp[candidate] += 1

        reverse = {prediction: target for target, prediction in pairs.items()}
        for predicted_index, subtype in enumerate(pred_subtypes):
            if subtype["subtype_id"] != 10:
                continue
            target_index = reverse.get(predicted_index)
            target = truth[target_index].get("hole_subtype_id") if target_index is not None else None
            if (target is None and not all_holes_reviewed) or target == HOLE_UNCONFIRMED_ID:
                thread_unconfirmed += 1
                continue
            thread_evaluated += 1
            if target != 10:
                thread_fp += 1
                if len(thread_cases) < 8:
                    thread_cases.append({"part_id": part["part_id"], "truth_subtype_id": target,
                                         "instance": predicted[predicted_index]})

    per_class = {}
    for category in sorted(support.keys() | fp.keys()):
        denominator = 2 * tp[category] + fp[category] + fn[category]
        per_class[str(category)] = dict(support=support[category], tp=tp[category], fp=fp[category],
                                       fn=fn[category], f1=2 * tp[category] / denominator if denominator else 0.)
    head_evaluated = bool(trained_class_ids) and any("hole_subtype_logits" in output for output in predictions)
    macro_f1 = None
    if head_evaluated and support:
        macro_f1 = sum(row["f1"] for row in per_class.values()) / len(per_class)
    return {
        "instances": aggregate_instance_reports(reports),
        "subtypes": {
            "macro_f1": macro_f1, "matched_labelled": matched_labelled,
            "confirmed_labelled": confirmed_labelled, "trusted_known": sum(support.values()),
            "per_class": per_class if head_evaluated else {},
            "evaluation_protocol": "ground_truth_subtype_with_hole_mask_iou_0.5",
            "unmatched_predictions_require_subtype_review_of_all_truth_holes": True,
            "threshold": subtype_threshold if head_evaluated else None,
            "thread_predictions_evaluated": thread_evaluated if head_evaluated else None,
            "thread_false_positives": thread_fp if head_evaluated else None,
            "thread_predictions_without_trusted_truth": thread_unconfirmed if head_evaluated else None,
            "thread_class_trained": 10 in trained_class_ids,
            "thread_truth_instances": support[10],
        },
        "examples": {"merges": merge_cases, "splits": split_cases, "thread_false_positives": thread_cases},
    }
