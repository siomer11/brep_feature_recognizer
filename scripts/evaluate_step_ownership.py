"""Paired validation and canonical STEP review of learned mask ownership."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from urllib.parse import quote

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.report_nonhole_baseline import case_geometry, export_review, read_json, relative_path
from scripts.train_step_contour import evaluate
from src.instances.data import file_sha256
from src.instances.metrics import aggregate_instance_reports, evaluate_instances, paired_pq_bootstrap
from src.instances.nonhole_metrics import summarize
from src.instances.step_contour import STEP_CLASSES
from src.instances.step_ownership import CHAMFER, STEPS
from src.instances.training import load_manifest_samples, manifest_digest, read_manifest


def _intersections(items, faces):
    return [i for i, item in enumerate(items) if faces.intersection(item["face_ids"])]


def _signature(items):
    return sorted((item["class_id"], tuple(item["face_ids"])) for item in items)


def _unchanged(part, *, include_chamfer=False):
    # Renumbering instances after a merge may shift the instance IDs of holes.
    frozen, subtypes = [], {}
    for p in part["predictions"]:
        if p["class_id"] not in STEPS and (include_chamfer or p["class_id"] != CHAMFER):
            frozen.append({k: v for k, v in p.items() if k != "instance_id"})
            subtype = part["hole_subtype_predictions"].get(str(p["instance_id"]))
            if subtype is not None:
                subtypes[p["query_id"]] = subtype
    coverage = sorted(f for p in part["predictions"] for f in p["face_ids"])
    return frozen, subtypes, coverage


def measure(report, records):
    tables, counts = {}, Counter()
    for name, ids in (("through", STEP_CLASSES), ("steps", STEPS), ("chamfers", [CHAMFER])):
        tables[name] = [evaluate_instances(
            [p for p in part["predictions"] if p["class_id"] in ids],
            [g for g in part["ground_truth"] if g["class_id"] in ids],
            records[part["part_id"]]["num_faces"], include_per_class=False) for part in report["per_part"]]
    for part in report["per_part"]:
        gt, pred = part["ground_truth"], part["predictions"]
        for g in gt:
            if g["class_id"] not in STEPS:
                continue
            faces = set(g["face_ids"])
            hits = _intersections(pred, faces)
            counts["split_steps"] += len(hits) > 1
            counts["exact_step_masks"] += any(set(pred[i]["face_ids"]) == faces for i in hits)
        for p in pred:
            if p["class_id"] not in (*STEPS, CHAMFER):
                continue
            faces = set(p["face_ids"])
            targets = [gt[i] for i in _intersections(gt, faces)]
            counts["merged_steps"] += len(targets) > 1 and any(g["class_id"] in STEPS for g in targets)
            for g in targets:
                overlap = len(faces.intersection(g["face_ids"]))
                if p["class_id"] in STEPS and g["class_id"] == CHAMFER:
                    counts["chamfer_faces_in_steps"] += overlap
                elif p["class_id"] == CHAMFER and g["class_id"] in STEPS:
                    counts["step_faces_in_chamfers"] += overlap
    summary = {k: aggregate_instance_reports(v) for k, v in tables.items()}
    summary.update(ownership={k: counts[k] for k in ("split_steps", "exact_step_masks", "merged_steps",
                                                    "chamfer_faces_in_steps", "step_faces_in_chamfers")},
                   by_class=[r for r in report["per_class"] if r["class_id"] in (*STEPS, CHAMFER)],
                   all_pq=report["instances"]["pq"], holes=report["holes"]["instances"])
    return summary, tables["steps"]


def _restoration_audit(old, new):
    """Audit coverage independently of category and IoU on every newly assigned face."""
    previous = {f for item in old["predictions"] for f in item["face_ids"]}
    truth = {f: g for g in old["ground_truth"] for f in g["face_ids"]}
    current, restored = set(), []
    for p in new["predictions"]:
        evidence = p.get("step_ownership", {})
        positions = evidence.get("restored_positions", [])
        for i, face in enumerate(p["face_ids"]):
            if face in current or (face not in previous) != (i in positions):
                raise ValueError(f"{new['part_id']}: unverifiable ownership for face {face}")
            current.add(face)
            if i in positions:
                if p["class_id"] not in STEPS or evidence["source_local_queries"][i] is not None:
                    raise ValueError("Invalid source for a restored face")
                g = truth.get(face)
                restored.append(dict(part_id=new["part_id"], face_id=face, predicted=p["class_id"],
                                     truth=g["class_id"] if g else 24,
                                     exact_instance=bool(g and _signature([g]) == _signature([p]))))
    if not previous.issubset(current):
        raise ValueError("Lost a previously assigned face")
    return restored


def compare(before, after, records, *, completion=False):
    if (before["semantic"] != after["semantic"] or
            any(before["holes"][k] != after["holes"][k] for k in ("instances", "subtypes"))):
        raise ValueError("Frozen semantic or hole metrics changed")
    cases, changes, counts, restored = [], [], Counter(), []
    for old, new in zip(before["per_part"], after["per_part"], strict=True):
        key = new["part_id"]
        frozen_old, frozen_new = (_unchanged(part, include_chamfer=completion) for part in (old, new))
        if completion:
            restored.extend(_restoration_audit(old, new))
            frozen_old, frozen_new = frozen_old[:2], frozen_new[:2]
        if key != old["part_id"] or old["ground_truth"] != new["ground_truth"] or frozen_old != frozen_new:
            raise ValueError(f"{key}: labels, coverage, non-target predictions or subtype changed")
        gt, left, right = new["ground_truth"], old["predictions"], new["predictions"]
        events = []
        for i, g in enumerate(gt):
            if g["class_id"] not in (*STEPS, CHAMFER):
                continue
            faces = set(g["face_ids"])
            a, b = _intersections(left, faces), _intersections(right, faces)
            previous, current = [left[j] for j in a], [right[j] for j in b]
            old_hit = _signature(previous) == _signature([g])
            new_hit = _signature(current) == _signature([g])
            if _signature(previous) == _signature(current):
                if g["class_id"] == CHAMFER or new_hit:
                    continue
                if any(set(p["face_ids"]) == faces for p in current):
                    if not completion:
                        continue
                    kind = "classification"
                else:
                    kind = "remaining"
            else:
                kind = "fixed" if new_hit else "regressed" if old_hit else "changed"
                counts[kind] += 1
            events.append(dict(kind=kind, class_ids=[g["class_id"]], gt_indices=[i], pred_indices=b,
                               previous=previous))
        if _signature(left) != _signature(right):
            changes.append(dict(part_id=key, ground_truth=gt, previous=left, predictions=right))
        if events:
            cases.append(dict(part_id=key, ground_truth=gt, predictions=right, events=events))
    cases.sort(key=lambda c: not any(e["kind"] == "fixed" for e in c["events"]))
    baseline, first = measure(before, records)
    candidate, second = measure(after, records)
    return dict(base=baseline, candidate=candidate, changed_parts=len(changes),
                **(dict(restored_faces=restored) if completion else {}),
                fixed=counts["fixed"], regressed=counts["regressed"], changed=counts["changed"],
                step_pq_delta=paired_pq_bootstrap(first, second)), changes, cases


def run(args):
    torch.set_num_threads(1)
    base = torch.load(args.base, map_location="cpu", weights_only=False)
    candidate = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    completion = "step_completion" in candidate["model_config"]
    info = candidate["provenance"]["step_completion" if completion else "step_ownership"]
    if info["base_sha256"] != file_sha256(args.base) or info["manifest_digest"] != manifest_digest(args.manifest):
        raise ValueError("Wrong baseline or validation split")
    if not all(torch.equal(v, candidate["model_state_dict"][k]) for k, v in base["model_state_dict"].items()):
        raise ValueError("Frozen model changed")
    data = read_manifest(args.manifest)
    records = {r["part_id"]: r for r in data["splits"]["val"]}
    samples = load_manifest_samples(args.manifest, "val", args.cache_dir, geometry=True, assembly_scope="solid",
                                    step_geometry=True)
    before, after = evaluate(base, samples), evaluate(candidate, samples)
    summary, changes, cases = compare(before, after, records, completion=completion)
    summary.update(split="val", checkpoint_sha256=file_sha256(args.checkpoint), training=info)
    out = args.checkpoint.parent
    for name, result in (("summary", summary), ("changes", changes), ("val_parts", after["per_part"])):
        (out / (name + ".json")).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(summary["changed_parts"], summary["fixed"], summary["regressed"], summary["candidate"]["ownership"])
    if args.review:
        root = args.manifest.resolve().parent / data.get("path_base", ".")
        table, _ = summarize(after["per_part"], records)
        taxonomy = read_json(ROOT / "web/taxonomy.json")
        names = {r["class_id"]: r["cn"] for r in taxonomy}
        table["per_class"] = [dict(r, name=names[r["class_id"]]) for r in table["per_class"]
                              if r["class_id"] in (*STEPS, CHAMFER)]
        table["ownership_comparison"] = {k: summary[k]["steps"]["f1_exact"] for k in ("base", "candidate")}
        table["completion"] = completion
        meshes = case_geometry(cases, records, root)
        relative = relative_path(root, out)
        export_review(out, table, cases, meshes, taxonomy,
                      relative.as_uri() if relative.is_absolute() else quote(relative.as_posix()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "checkpoint", "manifest", "cache-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--review", action="store_true")
    run(parser.parse_args())
