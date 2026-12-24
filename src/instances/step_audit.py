"""Pair validation predictions by mask and trace through-step label boundaries."""

from collections import Counter

import numpy as np
import torch

from .metrics import aggregate_instance_reports, evaluate_instances, paired_pq_bootstrap
from .nonhole_metrics import diagnose_part
from .step_contour import FEATURES, STEP_CLASSES, contour_features


def _outline(scope, faces):
    """Audit the original annotation. All reported indices are canonical STEP faces."""
    graph, geo = scope["aag_inputs"], scope["prep_inputs"]["geo"]
    ids = scope["face_ids"]
    local = [ids.index(f) for f in faces]
    mask = torch.zeros(1, len(ids), dtype=torch.bool)
    mask[0, local] = True
    feats = dict(zip(FEATURES, contour_features(geo, graph, mask)[0].tolist()))
    bottom = scope["gt_bottom_labels"]
    i, j = graph["edge_index"]
    physical = (graph["edge_attr"][:, 0] > .5) & (i != j) & mask[0, i]
    pairs = graph["pair_geo_matrix"][:, :, 1].abs().clamp_max(1)
    angles = torch.rad2deg(torch.acos(pairs))
    outline, internal = [], []
    for a, b in graph["edge_index"][:, physical].T.tolist():
        angle = round(float(angles[a, b]), 4) if geo[a, 0] and geo[b, 0] else None
        edge = dict(face=ids[a], neighbor=ids[b], acute_normal_angle_deg=angle)
        if b not in local:
            outline.append(dict(edge, neighbor_class=int(scope["gt_face_labels"][b])))
        elif a < b:
            internal.append(edge)
    return dict(bottom_faces=None if bottom is None else [ids[i] for i in local if bottom[i]],
                internal=internal, outline=outline,
                oblique_area_max=feats["oblique_area_max"], oblique_length_max=feats["oblique_length_max"],
                parallel_count_min=feats["parallel_count_min"])


def _step_metrics(parts, samples):
    def select(items):
        return [r for r in items if r["class_id"] in STEP_CLASSES]

    return [evaluate_instances(select(part["predictions"]), select(part["ground_truth"]),
                               len(sample["face_ids"]), include_per_class=False)
            for part, sample in zip(parts, samples, strict=True)]


def _boundary_summary(rows):
    two = [r for r in rows if len(r["faces"]) == 2]
    return dict(instances=len(rows), two_faces=len(two),
                two_faces_right_angle=sum(any((e["acute_normal_angle_deg"] or 0) >= 89.9
                                              for e in r["internal"]) for r in two),
                bottom_count=dict(Counter("missing" if r["bottom_faces"] is None else str(len(r["bottom_faces"]))
                                          for r in rows)),
                no_internal_edge=sum(not r["internal"] for r in rows),
                touches_other_feature=sum(any(e["neighbor_class"] != 24 for e in r["outline"]) for r in rows),
                **{f"median_{key}": float(np.median([r[key] for r in rows])) if rows else None
                   for key in ("oblique_area_max", "oblique_length_max", "parallel_count_min")})


def compare_steps(base, candidate, samples):
    """Check all masks, including unmatched predictions, before comparing classes."""
    # The legacy holes.examples list can contain splits/merges from *all*
    # categories. Compare actual hole metrics and every per-part subtype below.
    if (any(base["holes"][k] != candidate["holes"][k] for k in ("instances", "subtypes"))
            or base["semantic"] != candidate["semantic"]):
        raise ValueError("Frozen hole or semantic output changed")
    audit, changes = [], []
    total = classified = 0
    for before, after, sample in zip(base["per_part"], candidate["per_part"], samples, strict=True):
        part = sample["manifest_part_id"]
        gt, old, new = before["ground_truth"], before["predictions"], after["predictions"]
        if before["part_id"] != part or after["part_id"] != part or gt != after["ground_truth"]:
            raise ValueError("Inconsistent part alignment")
        if before["hole_subtype_predictions"] != after["hole_subtype_predictions"]:
            raise ValueError(f"{part}: hole subtype changed")
        pairs, events, _ = diagnose_part(old, gt, len(sample["face_ids"]), before["metrics"])
        by_gt = {p["gt_index"]: p for p in pairs}
        by_pred = {p["pred_index"]: p for p in pairs}
        for i, (a, b) in enumerate(zip(old, new, strict=True)):
            total += 1
            if any(a[k] != b[k] for k in ("face_ids", "query_id", "solid_id", "mask_score")):
                raise ValueError(f"{part}: query ownership changed")
            if a["class_id"] not in STEP_CLASSES and a != b:
                raise ValueError(f"{part}: non-target prediction changed")
            classified += int("step_classification" in b)
            if a["class_id"] == b["class_id"]:
                continue
            if b["class_id"] not in STEP_CLASSES:
                raise ValueError(f"{part}: unexpected target class")
            pair = by_pred.get(i)
            truth = gt[pair["gt_index"]] if pair else None
            changes.append(dict(part_id=part, prediction=b, truth=truth, iou=pair["iou"] if pair else None))
        for g, item in enumerate(gt):
            if item["class_id"] not in STEP_CLASSES:
                continue
            faces = item["face_ids"]
            scope, = [s for s in sample["scopes"] if set(faces).issubset(s["face_ids"])]
            pair = by_gt.get(g)
            p = pair["pred_index"] if pair else None
            predicted = set(old[p]["face_ids"]) if pair else set()
            audit.append(dict(
                part_id=part, solid_id=scope["solid_id"], truth=item["class_id"], faces=faces,
                base=old[p]["class_id"] if pair else None, candidate=new[p]["class_id"] if pair else None,
                iou=pair["iou"] if pair else None, missing_faces=sorted(set(faces) - predicted),
                extra_faces=sorted(predicted - set(faces)),
                events=[e for e in events if g in e["gt_indices"] and e["kind"] in ("split", "merge")],
                intersecting_predictions=[r for r in new if set(faces).intersection(r["face_ids"])],
                **_outline(scope, faces)))

    def brief(run, key, reports):
        confused = [r for r in audit if r[key] in STEP_CLASSES and r[key] != r["truth"]]
        return dict(steps=aggregate_instance_reports(reports),
                    classes={str(r["class_id"]): r for r in run["per_class"] if r["class_id"] in STEP_CLASSES},
                    confusion=len(confused), exact_confusion=sum(r["iou"] == 1 for r in confused),
                    all_pq=run["instances"]["pq"], holes=run["holes"]["instances"])

    first, second = (_step_metrics(r["per_part"], samples) for r in (base, candidate))
    summary = dict(base=brief(base, "base", first), candidate=brief(candidate, "candidate", second),
                   step_pq_change=paired_pq_bootstrap(first, second),
                   boundary={str(k): _boundary_summary([r for r in audit if r["truth"] == k]) for k in STEP_CLASSES},
                   verified_masks=total, classified=classified, changed=len(changes),
                   fixed=sum(r["base"] != r["truth"] == r["candidate"] for r in audit),
                   regressed=sum(r["base"] == r["truth"] != r["candidate"] for r in audit))
    return summary, dict(labels=audit, changes=changes)
