"""Export an offline 3D review of the validation changes and remaining boundaries."""

import argparse
from pathlib import Path
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.report_nonhole_baseline import case_geometry, export_review, read_json, relative_path
from src.instances.data import file_sha256
from src.instances.nonhole_metrics import summarize
from src.instances.step_contour import STEP_CLASSES
from src.instances.training import manifest_digest, read_manifest


def build_review(manifest, directory):
    results = read_json(directory / "summary.json")
    if results["split"] != "val" or results["training"]["manifest_digest"] != manifest_digest(manifest):
        raise ValueError("Wrong validation manifest")
    data = read_manifest(manifest)
    base = manifest.resolve().parent / data.get("path_base", ".")
    records = {r["part_id"]: r for r in data["splits"]["val"]}
    parts = read_json(directory / "val_parts.json")
    if [p["part_id"] for p in parts] != list(records):
        raise ValueError("Validation part order changed")
    audit = read_json(directory / "boundary_audit.json")
    boundaries = {(r["part_id"], tuple(r["faces"])): r for r in audit["labels"]}
    summary, _ = summarize(parts, records)
    taxonomy = read_json(ROOT / "web/taxonomy.json")
    names = {item["class_id"]: item["cn"] for item in taxonomy}
    summary["per_class"] = [dict(r, name=names[r["class_id"]])
                            for r in summary["per_class"] if r["class_id"] in STEP_CLASSES]
    summary["step_comparison"] = {k: results[k]["steps"]["f1_50"] for k in ("base", "candidate")}
    cases = []
    for part in parts:
        key = part["part_id"]
        record = records[key]
        events = []
        gt, pred = part["ground_truth"], part["predictions"]
        for g, item in enumerate(gt):
            if item["class_id"] not in STEP_CLASSES:
                continue
            row = boundaries[key, tuple(item["face_ids"])]
            if row["base"] != row["candidate"]:
                kind = "fixed" if row["truth"] == row["candidate"] else "regressed"
            elif row["candidate"] != row["truth"] or row["iou"] != 1:
                kind = "remaining"
            elif len(row["bottom_faces"] or []) != 1 or len(item["face_ids"]) != 2 or not row["internal"]:
                kind = "boundary"
            else:
                continue
            indices = [i for i, p in enumerate(pred) if set(item["face_ids"]).intersection(p["face_ids"])]
            events.append(dict(kind=kind, gt_indices=[g], pred_indices=indices, class_ids=[item["class_id"]],
                               audit=row, iou=row["iou"]))
        for i, p in enumerate(pred):
            if p["class_id"] in STEP_CLASSES and i in part["metrics"]["false_positive_indices"]:
                indices = [g for g, item in enumerate(gt) if set(item["face_ids"]).intersection(p["face_ids"])]
                events.append(dict(kind="unmatched", gt_indices=indices, pred_indices=[i], class_ids=[p["class_id"]]))
        if events:
            for name in ("step", "label"):
                if file_sha256(base / record[name + "_path"]) != record[name + "_sha256"]:
                    raise ValueError(f"{key}: changed {name} file")
            cases.append(dict(part_id=key, ground_truth=gt, predictions=pred, events=events))
    cases.sort(key=lambda c: not any(e["kind"] == "fixed" for e in c["events"]))
    meshes = case_geometry(cases, records, base)
    relative = relative_path(base, directory)
    url = relative.as_uri() if relative.is_absolute() else quote(relative.as_posix())
    export_review(directory, summary, cases, meshes, taxonomy, url)
    print(len(cases), "validation parts in", directory / "review.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    build_review(args.manifest, args.directory)
