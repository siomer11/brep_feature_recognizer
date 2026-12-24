"""Diagnose frozen Query masks without changing the official instance scoring."""
from collections import Counter, defaultdict

from src.holes.crosswalk import HOLE_PARENT_IDS
from .data import STOCK_ID
from .metrics import aggregate_instance_reports, evaluate_instances


NONHOLE_IDS = sorted(set(range(STOCK_ID)) - HOLE_PARENT_IDS)


def diagnose_part(predictions, truth, num_faces, metrics):
    """Keep hole neighbours in the matching and intersection graph.

    Event indices always refer to the original, unfiltered per-part arrays.
    A split is counted on its target, a merge on its prediction.
    """
    neutral = evaluate_instances(
        [dict(item, class_id=0) for item in predictions],
        [dict(item, class_id=0) for item in truth],
        num_faces, thresholds=(0.5,), include_per_class=False,
    )
    matches = neutral["thresholds"]["0.5"]["matches"]
    gt_sets = [set(item["face_ids"]) for item in truth]
    pred_sets = [set(item["face_ids"]) for item in predictions]
    stock = set(range(num_faces)).difference(*gt_sets)
    events = []

    def add(kind, gt_indices, pred_indices, **details):
        classes = {truth[i]["class_id"] for i in gt_indices}
        classes.update(predictions[i]["class_id"] for i in pred_indices)
        if kind == "split":
            attributed = {truth[gt_indices[0]]["class_id"]}
        elif kind == "merge":
            attributed = {predictions[pred_indices[0]]["class_id"]}
        else:
            attributed = classes
        categories = sorted(attributed.difference(HOLE_PARENT_IDS))
        if categories:
            events.append(dict(kind=kind, gt_indices=gt_indices, pred_indices=pred_indices,
                               class_ids=categories, cross_class=len(classes) > 1, **details))

    for pair in matches:
        g, p = pair["gt_index"], pair["pred_index"]
        if truth[g]["class_id"] != predictions[p]["class_id"]:
            # With disjoint masks, the only possible competing eligible match
            # is another exact half of this target or prediction.
            tied = pair["iou"] == 0.5 and (
                any(i != p and mask <= gt_sets[g] and len(mask) * 2 == len(gt_sets[g])
                    for i, mask in enumerate(pred_sets))
                or any(i != g and mask <= pred_sets[p] and len(mask) * 2 == len(pred_sets[p])
                       for i, mask in enumerate(gt_sets))
            )
            add("confusion", [g], [p], iou=pair["iou"], tied=tied)
        elif pair["iou"] < 1:
            add("partial", [g], [p], iou=pair["iou"])

    # F1 includes exact 0.5 ties. The top-level FP/FN lists in the report
    # are PQ errors (strict > 0.5), so derive the F1 indices from its matches.
    scored = metrics["thresholds"]["0.5"]["matches"]
    hit_gt = {pair["gt_index"] for pair in scored}
    hit_pred = {pair["pred_index"] for pair in scored}
    for g, faces in enumerate(gt_sets):
        if g not in hit_gt:
            add("fn", [g], [])
        if g in metrics["split_gt_indices"]:
            add("split", [g], [p for p, mask in enumerate(pred_sets) if faces & mask])
    for p, faces in enumerate(pred_sets):
        if p not in hit_pred:
            add("fp", [], [p])
        if p in metrics["merge_pred_indices"]:
            add("merge", [g for g, mask in enumerate(gt_sets) if faces & mask], [p])
        if faces & stock:
            add("stock", [], [p], stock_face_ids=sorted(faces & stock))
    return matches, events, len(stock)


def summarize(parts, records):
    """Micro-average sufficient counts. Keep unsupported categories explicit."""
    counts = defaultdict(Counter)
    per_class = defaultdict(list)
    case_parts = defaultdict(set)
    confusion, exact = Counter(), Counter()
    pair_parts = defaultdict(set)
    scoped_reports, cases = [], []
    stock_total = 0
    for part in parts:
        part_id = part["part_id"]
        n = records[part_id]["num_faces"]
        truth, pred = part["ground_truth"], part["predictions"]
        # Re-score masks independently of any cached per-class table.
        metrics = evaluate_instances(pred, truth, n)
        if metrics != part["metrics"]:
            raise ValueError(f"{part_id}: stored metrics differ from the supplied masks")
        for key, row in metrics["per_class"].items():
            per_class[int(key)].append(row)
        scoped_reports.append(evaluate_instances(
            [item for item in pred if item["class_id"] in NONHOLE_IDS],
            [item for item in truth if item["class_id"] in NONHOLE_IDS],
            n, include_per_class=False,
        ))
        matches, events, stock_faces = diagnose_part(pred, truth, n, metrics)
        stock_total += stock_faces
        for pair in matches:
            g, p = truth[pair["gt_index"]], pred[pair["pred_index"]]
            key = g["class_id"], p["class_id"]
            confusion[key] += 1
            exact[key] += pair["iou"] == 1
            pair_parts[key].add(part_id)
        for event in events:
            kind = event["kind"]
            gt = [truth[i] for i in event["gt_indices"]]
            predicted = [pred[i] for i in event["pred_indices"]]
            for category in event["class_ids"]:
                case_parts[category].add(part_id)
            if kind == "confusion":
                counts[gt[0]["class_id"]]["confused_out"] += 1
                counts[predicted[0]["class_id"]]["confused_in"] += 1
            elif kind in ("split", "merge"):
                category = (gt if kind == "split" else predicted)[0]["class_id"]
                counts[category][kind] += 1
                if event["cross_class"]:
                    counts[category]["cross_class_" + kind] += 1
            elif kind == "stock":
                counts[predicted[0]["class_id"]]["stock_faces"] += len(event["stock_face_ids"])
        if events:
            cases.append(dict(part_id=part_id, ground_truth=truth, predictions=pred, events=events))

    rows = []
    for category in NONHOLE_IDS:
        reports = per_class[category]
        total = aggregate_instance_reports(reports)
        extra = counts[category]
        rows.append(dict(
            class_id=category, truth_parts=sum(r["num_truth"] > 0 for r in reports),
            num_truth=total["num_truth"], num_predicted=total["num_predicted"],
            f1_50=total["f1_50"] if reports else None, pq=total["pq"] if reports else None,
            fp=total["thresholds"]["0.5"]["fp"], fn=total["thresholds"]["0.5"]["fn"],
            same_class_split=total["split_count"], same_class_merge=total["merge_count"],
            split=extra["split"], merge=extra["merge"],
            cross_class_split=extra["cross_class_split"], cross_class_merge=extra["cross_class_merge"],
            confused_out=extra["confused_out"], confused_in=extra["confused_in"],
            stock_faces=extra["stock_faces"], affected_parts=len(case_parts[category]),
        ))
    totals = aggregate_instance_reports(scoped_reports)
    # Keep the same whole-part intersection convention as the class table,
    # including non-hole instances that touch a hole prediction or target.
    for kind, denominator in (("split", "num_truth"), ("merge", "num_predicted")):
        count = sum(row[kind] for row in rows)
        totals[kind + "_count"] = count
        totals[kind + "_rate"] = count / totals[denominator] if totals[denominator] else None
    return dict(
        instances=totals, per_class=rows,
        confusion=[dict(truth=g, prediction=p, count=count, exact_faces=exact[g, p],
                        parts=len(pair_parts[g, p]))
                   for (g, p), count in sorted(confusion.items())],
        stock_faces=stock_total, error_parts=len(cases),
    ), cases
