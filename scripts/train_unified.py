"""Prepare independent synthetic labels or run the three unified ablations."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def prepare_synthetic(source, destination, seed):
    """Recover cut faces from the prior box-and-cutter construction protocol."""
    import numpy as np
    from src.holes.crosswalk import compatible_subtypes
    from src.holes.taxonomy import HOLE_CLASSES
    from src.instances.data import file_sha256
    from src.instances.training import save_json
    from src.parsing.step_parser import STEPParser

    source, destination = Path(source).resolve(), Path(destination).resolve()
    types = {row["en"]: row["class_id"] for row in HOLE_CLASSES}
    groups, excluded = defaultdict(list), Counter()
    seen = set()
    for row in json.loads(source.read_text(encoding="utf-8")):
        features = row["gt_features"]
        double = len(features) == 2 and row["part_id"] % 6 == 5
        if len(features) != 1 and not double:
            excluded["unknown_cutter_placement"] += 1
            continue
        parents = [1 if f["is_through"] else 12 for f in features]
        subtypes = [types[f["type"]] for f in features]
        if any(subtype not in compatible_subtypes(parent) or subtype == 9
               for parent, subtype in zip(parents, subtypes)):
            excluded["taxonomy_or_instance_scope"] += 1
            continue
        name = Path(row["part_name"]).name
        path = source.parent / name
        fingerprint = file_sha256(path)
        if fingerprint in seen:
            excluded["duplicate_step"] += 1
            continue
        part = STEPParser(heal_topology=False).parse(path)
        planes = [i for i, feature in enumerate(part.face_analytical_info) if feature["type_id"] == 0]
        stock_faces = set()
        for dimension in range(3):
            aligned = [i for i in planes if abs(part.face_normals[i, dimension]) > 1 - 1e-8]
            for sign in (-1, 1):
                boundary = max(aligned, key=lambda i: sign * part.face_centroids[i, dimension])
                if np.sign(part.face_normals[boundary, dimension]) == sign:
                    stock_faces.add(boundary)
        cut = sorted(set(range(part.num_faces)) - stock_faces)
        masks = [cut]
        if double:
            # The generator applies separate cutters centered at x=-22 and x=22.
            masks = [[i for i in cut if sign * part.face_centroids[i, 0] > 1e-6] for sign in (-1, 1)]
            left = set(masks[0])
            if any(j in left for i in masks[1] for j, _ in part.face_adj_list[i]):
                excluded["cutters_touch"] += 1
                continue
        if len(stock_faces) != 6 or not all(masks) or sum(map(len, masks)) != len(cut):
            excluded["unexpected_stock_or_cut_topology"] += 1
            continue
        labels = [24] * part.num_faces
        matrix = np.zeros((part.num_faces, part.num_faces), dtype=int)
        annotations = []
        for parent, subtype, mask in zip(parents, subtypes, masks):
            for i in mask:
                labels[i] = parent
            matrix[np.ix_(mask, mask)] = 1
            annotations.append(dict(subtype_id=subtype, face_ids=mask, source="parametric_generator"))
        target = destination / "labels" / f"{path.stem}.json"
        save_json(target, dict(seg=labels, inst=matrix.tolist(), hole_subtypes=annotations,
                               label_source="parametric_generator"))
        record = dict(part_id=path.stem, step_path=str(path), label_path=str(target),
                      step_sha256=fingerprint, label_sha256=file_sha256(target),
                      subtype_ids=subtypes)
        groups[tuple(subtypes) if not double else ("double",)].append(record)
        seen.add(fingerprint)

    splits = {"train": [], "val": [], "test": []}
    rng = random.Random(seed)
    for _, records in sorted(groups.items(), key=lambda item: str(item[0])):
        rng.shuffle(records)
        if len(records) >= 3:
            splits["val"].append(records.pop())
            splits["test"].append(records.pop())
        splits["train"].extend(records)
    if not all(splits.values()):
        raise ValueError("Need independently generated train, validation and test parts")
    save_json(destination / "manifest.json", dict(
        source="parametric_box_and_cutters", data_version=1, seed=seed, splits=splits,
        excluded=dict(excluded), retained={name: len(records) for name, records in splits.items()},
        subtypes_by_split={name: dict(Counter(i for r in records for i in r["subtype_ids"]))
                           for name, records in splits.items()},
        general_label_protocol="synthetic_through_or_blind_from_generator",
    ))
    return destination / "manifest.json"


def compare(args, manifest):
    from scripts.train_instances import build_parser
    from src.instances.training import evaluate_test_from_manifest, save_json, train_from_manifest

    root = Path(args.output_dir)
    baseline_args = ["--manifest", str(manifest), "--device", args.device, "--seed", str(args.seed),
                     "--epochs", str(args.epochs), "--cache-dir", str(root / "cache"), "--hole-metrics"]
    if args.compact:
        baseline_args += ["--compact", "--num-queries", "8", "--lr", ".001", "--backbone-lr", ".0003"]
    arms = {
        "query": ["--variant", "query"],
        "query_geometry": ["--variant", "unified", "--no-hole-subtypes"],
        "query_geometry_subtypes": ["--variant", "unified"],
    }
    runs = {}
    for name, flags in arms.items():
        arguments = build_parser().parse_args(baseline_args + flags + ["--output-dir", str(root / name)])
        runs[name] = (arguments, train_from_manifest(arguments))
    result = {}
    for name, (arguments, trained) in runs.items():
        arguments.checkpoint = trained["checkpoint"]
        summary = evaluate_test_from_manifest(arguments)
        report = json.loads(Path(summary["report"]).read_text(encoding="utf-8"))
        holes = report["holes"]
        result[name] = dict(pq=report["instances"]["pq"], hole_f1_50=holes["instances"]["f1_50"],
                            hole_subtype_macro_f1=holes["subtypes"]["macro_f1"],
                            subtype_metrics=holes["subtypes"], examples=holes["examples"],
                            thresholds=report["thresholds"], report=str(Path(summary["report"]).resolve()))
    save_json(root / "comparison.json", dict(
        manifest=str(Path(manifest).resolve()), seed=args.seed, epochs=args.epochs, compact=args.compact,
        split="test", ablations=result,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest")
    source.add_argument("--synthetic-manifest", help="Generator manifest alongside its STEP files")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    manifest = args.manifest or prepare_synthetic(args.synthetic_manifest, args.output_dir, args.seed)
    if args.prepare_only:
        print(manifest)
    else:
        compare(args, manifest)


if __name__ == "__main__":
    main()
