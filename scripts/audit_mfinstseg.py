"""Audit real MFInstSeg labels and export fixed, deduplicated experiment manifests.

No source files are deleted or modified. Missing/invalid samples are recorded.
The output states whether STEP geometry/face-order checks were requested.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.instances.data import (DATA_VERSION, class_covering_subset, file_sha256,
                                read_label_record, sanitize_splits, validate_labels)


def verify_step_geometry(record: dict) -> None:
    """Check the canonical face list without running FoV or neural features."""
    from src.parsing.step_parser import STEPParser
    from src.instances.data import validate_face_order
    parsed = STEPParser(heal_topology=False).parse(record["step_path"])
    validate_face_order(parsed)
    if parsed.num_faces != record["num_faces"]:
        raise ValueError(f"STEP/label face count mismatch: {parsed.num_faces} vs {record['num_faces']}")


def select_verified_candidates(candidates: list[dict], count: int, seed: int, split: str):
    """Parse only selected records; deterministically replace invalid selections."""
    pool = list(candidates)
    excluded, attempts = [], 0
    while True:
        chosen = class_covering_subset(pool, count, seed)
        rejected = set()
        for record in chosen:
            if record.get("face_order_verified"):
                continue
            attempts += 1
            try:
                verify_step_geometry(record)
                record["face_order_verified"] = True
            except Exception as error:
                rejected.add(record["part_id"])
                excluded.append({"part_id": record["part_id"], "excluded_split": split,
                                 "reason": "invalid_selected_geometry", "error": str(error)})
        if not rejected:
            return chosen, pool, excluded, attempts
        pool = [record for record in pool if record["part_id"] not in rejected]


def audit_dataset(dataset_root: Path, partition_dir: Path, counts: dict[str, int],
                  seed: int = 42, parse_step: bool = False, cache_dir: Path | None = None) -> dict:
    candidates, excluded = collect_official_records(dataset_root, partition_dir)
    label_valid_counts = {split: len(values) for split, values in candidates.items()}
    selected, geometry_attempts = {}, 0
    for split in ("train", "val", "test"):
        if parse_step:
            selected[split], candidates[split], invalid, attempts = select_verified_candidates(
                candidates[split], counts[split], seed, split)
            excluded.extend(invalid)
            geometry_attempts += attempts
        else:
            selected[split] = class_covering_subset(candidates[split], counts[split], seed)
    # Explicit cache generation is deferred until the final geometry-verified
    # sample is frozen. Never generate FoV features for the complete source set.
    cache_records = 0
    if parse_step and cache_dir is not None:
        from src.instances.data import load_instance_sample
        for rows in selected.values():
            for record in rows:
                load_instance_sample(record["step_path"], record["label_path"], cache_dir)
                cache_records += 1
    histograms = {split: dict(Counter(class_id for record in selected[split]
                                      for class_id in record["class_ids"])) for split in selected}
    return {"data_version": DATA_VERSION, "seed": seed, "dataset_root": str(dataset_root.resolve()),
        "source": "official_MFInstSeg", "split_priority": ["test", "val", "train"],
        "requested_counts": counts, "available_counts": {s: len(v) for s, v in candidates.items()},
        "label_valid_counts": label_valid_counts, "geometry_parse_attempts": geometry_attempts,
        "geometry_audit_scope": "selected_and_replacement_candidates_only" if parse_step else "not_performed",
        "feature_cache_records": cache_records,
        "selected_counts": {s: len(v) for s, v in selected.items()}, "class_part_counts": histograms,
        "geometry_order_audited": parse_step, "geometry_duplicate_audit": "not_performed; byte hashes only",
        "shortfall": {s: max(0, counts[s] - len(selected[s])) for s in counts},
        "splits": selected, "excluded": excluded}


def collect_official_records(dataset_root: Path, partition_dir: Path) -> tuple[dict, list]:
    """Validate all labels and content ownership in the original publisher split lists."""
    raw = {split: (partition_dir / f"{split}.txt").read_text(encoding="utf-8").splitlines()
           for split in ("train", "val", "test")}
    clean, excluded = sanitize_splits(raw)
    candidates, seen_hash = {split: [] for split in clean}, {}
    for split in ("test", "val", "train"):
        for part_id in clean[split]:
            step = dataset_root / "steps" / f"{part_id}.step"
            label = dataset_root / "labels" / f"{part_id}.json"
            try:
                if not step.is_file() or not label.is_file():
                    raise FileNotFoundError("missing STEP or label file")
                labels = validate_labels(read_label_record(label, part_id))
                step_hash, label_hash = file_sha256(step), file_sha256(label)
                if step_hash in seen_hash:
                    kept = seen_hash[step_hash]
                    excluded.append({"part_id": part_id, "excluded_split": split,
                        "reason": "duplicate_step_bytes", "kept_part_id": kept["part_id"],
                        "kept_split": kept["split"], "label_conflict": kept["label_sha256"] != label_hash})
                    continue
                record = {"part_id": part_id, "step_path": str(step.resolve()),
                    "label_path": str(label.resolve()), "step_sha256": step_hash,
                    "label_sha256": label_hash, "num_faces": len(labels["semantic"]),
                    "num_instances": len(labels["instances"]),
                    "class_ids": sorted({i["class_id"] for i in labels["instances"]}),
                    "face_order_verified": False}
                candidates[split].append(record)
                seen_hash[step_hash] = {**record, "split": split}
            except Exception as error:
                excluded.append({"part_id": part_id, "excluded_split": split,
                                 "reason": "invalid_sample", "error": str(error)})
    return candidates, excluded


def audit_fixture_manifest(path: Path, parse_step: bool = False) -> dict:
    """Audit the small local regression manifest without calling it a full dataset."""
    records = json.loads(path.read_text(encoding="utf-8"))
    valid, invalid, count = [], [], 0
    for record in records:
        try:
            labels = validate_labels(record)
            n = len(labels["semantic"])
            nonconnected = []
            if parse_step:
                from src.parsing.step_parser import STEPParser
                from src.instances.data import validate_face_order
                parsed = STEPParser(heal_topology=False).parse(record["step_path"])
                validate_face_order(parsed)
                if parsed.num_faces != n:
                    raise ValueError("STEP/label face count mismatch")
                for instance in labels["instances"]:
                    remaining = set(instance["face_ids"])
                    components = 0
                    while remaining:
                        pending = [remaining.pop()]
                        components += 1
                        while pending:
                            for neighbor, _ in parsed.face_adj_list[pending.pop()]:
                                if neighbor in remaining:
                                    remaining.remove(neighbor)
                                    pending.append(neighbor)
                    if components > 1:
                        nonconnected.append({"instance_id": instance["instance_id"], "components": components})
            valid.append({"part_id": record["part_name"], "num_faces": n,
                          "num_instances": len(labels["instances"]), "nonconnected_instances": nonconnected})
            count += len(labels["instances"])
        except Exception as error:
            invalid.append({"part_id": record.get("part_name"), "error": str(error)})
    return {"data_version": DATA_VERSION, "source": "local_regression_fixture_not_official_split",
            "num_records": len(records), "valid": valid, "invalid": invalid,
            "num_instances": count, "geometry_order_audited": parse_step}


def export_smoke_manifest(path: Path, output_dir: Path, seed: int = 42) -> Path:
    """Export 12/4/0 local regression fixtures, explicitly unsuitable for claims."""
    records = json.loads(path.read_text(encoding="utf-8"))
    if len(records) < 16:
        raise ValueError("12/4 smoke export requires at least 16 regression fixtures")
    shuffled = sorted(records, key=lambda record: record["part_name"])
    random.Random(seed).shuffle(shuffled)
    output_dir.mkdir(parents=True, exist_ok=True)
    label_dir = output_dir / "labels"
    label_dir.mkdir(exist_ok=True)
    splits = {"train": [], "val": [], "test": []}
    for index, record in enumerate(shuffled[:16]):
        labels = validate_labels(record)
        part_id = Path(record["part_name"]).stem
        label_path = label_dir / f"{part_id}.json"
        label_path.write_text(json.dumps({key: record[key] for key in ("seg", "inst", "bottom")},
                                         ensure_ascii=False, indent=2), encoding="utf-8")
        step_path = Path(record["step_path"])
        if not step_path.is_absolute():
            step_path = ROOT / step_path
        # Relative paths make this package portable to a copied project on Linux.
        try:
            step_value = step_path.resolve().relative_to(ROOT).as_posix()
            label_value = label_path.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            step_value, label_value = str(step_path.resolve()), str(label_path.resolve())
        splits["train" if index < 12 else "val"].append({
            "part_id": part_id, "step_path": step_value, "label_path": label_value,
            "step_sha256": file_sha256(step_path), "label_sha256": file_sha256(label_path),
            "num_faces": len(labels["semantic"]), "num_instances": len(labels["instances"]),
            "class_ids": sorted({item["class_id"] for item in labels["instances"]})})
    try:
        path_base = Path(os.path.relpath(ROOT, output_dir.resolve())).as_posix()
    except ValueError:
        path_base = str(ROOT)
    result = {"data_version": DATA_VERSION, "source": "local_regression_fixture_smoke_only",
              "evaluation_scope": "pipeline_smoke_only_not_generalization", "seed": seed, "path_base": path_base,
              "splits": splits, "selected_counts": {split: len(items) for split, items in splits.items()}}
    destination = output_dir / "manifest.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, help="Directory containing steps/ and labels/")
    parser.add_argument("--partition-dir", type=Path,
        default=ROOT / "data/external_benchmarks/AAGNet/AAGNet-main/MFInstseg_partition")
    parser.add_argument("--fixture-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/instance_audit")
    parser.add_argument("--train-parts", type=int, default=3000)
    parser.add_argument("--val-parts", type=int, default=500)
    parser.add_argument("--test-parts", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--parse-step", action="store_true")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--export-smoke", type=Path, help="Export local fixture 12/4/0 training manifest")
    args = parser.parse_args()
    if args.fixture_manifest:
        report = audit_fixture_manifest(args.fixture_manifest, args.parse_step)
        if args.export_smoke:
            report["smoke_manifest"] = str(export_smoke_manifest(args.fixture_manifest, args.export_smoke, args.seed))
    elif args.dataset_root:
        report = audit_dataset(args.dataset_root, args.partition_dir,
                               {"train": args.train_parts, "val": args.val_parts, "test": args.test_parts},
                               args.seed, args.parse_step, args.cache_dir)
    else:
        parser.error("provide --dataset-root or --fixture-manifest")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "manifest.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "source": report["source"],
                      "selected_counts": report.get("selected_counts"), "shortfall": report.get("shortfall"),
                      "invalid": len(report.get("invalid", [])), "excluded": len(report.get("excluded", []))}, ensure_ascii=False))
    if report.get("invalid") or any(report.get("shortfall", {}).values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
