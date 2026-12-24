"""Reproduce the official frozen evaluation and index non-hole errors by STEP face."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import OCC
import scipy
import torch

from src.holes.solids import partition_solids
from src.inference import triangulate_faces
from src.instances.annotation_review import validate_instance_owners
from src.instances.data import file_sha256, read_label_record, validate_face_order, validate_labels
from src.instances.metrics import aggregate_instance_reports
from src.instances.nonhole_metrics import summarize
from src.instances.training import evaluate_test_from_manifest, manifest_digest, read_manifest, save_json
from src.parsing.step_parser import STEPParser


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def check_protocol(report, digest, winner, records):
    expected = dict(split="test", external_evaluation=False, assembly_scope="solid",
                    model_variant="unified", checkpoint_sha256=winner["checkpoint_sha256"],
                    source_manifest_digest=digest, thresholds=winner["thresholds"],
                    threshold_source="frozen_validation_selection",
                    test_step_hashes=sorted(r["step_sha256"] for r in records.values()))
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"Frozen report mismatch: {key}")
    if report["training_provenance"]["source_manifest_digest"] != digest:
        raise ValueError("Report training provenance differs from the frozen manifest")
    if sorted(row["part_id"] for row in report["per_part"]) != sorted(records):
        raise ValueError("Report does not cover the test split exactly once")
    if report["instances"] != aggregate_instance_reports([row["metrics"] for row in report["per_part"]]):
        raise ValueError("Report totals do not match its per-part metrics")


def check_files(parts, records, base):
    for part in parts:
        key = part["part_id"]
        record = records[key]
        for field in ("step", "label"):
            path = base / record[field + "_path"]
            if file_sha256(path) != record[field + "_sha256"]:
                raise ValueError(f"{key}: {field} hash mismatch")
        labels = read_label_record(base / record["label_path"], key)
        checked = validate_labels(labels, record["num_faces"])
        if checked["instances"] != part["ground_truth"]:
            raise ValueError(f"{key}: report truth differs from the verified instance matrix")


def compare_reports(report, other):
    """Compare discrete predictions and metrics separately from floating scores."""
    def masks(items):
        return {(i["solid_id"], i["class_id"], tuple(sorted(i["face_ids"]))): i["score"]
                for i in items}

    peers = {row["part_id"]: row for row in other["per_part"]}
    changed = []
    max_delta = 0.0
    for row in report["per_part"]:
        part_id = row["part_id"]
        peer = peers[part_id]
        if row["ground_truth"] != peer["ground_truth"]:
            raise ValueError(f"{part_id}: different reference labels")
        first, second = masks(row["predictions"]), masks(peer["predictions"])
        if first.keys() != second.keys():
            changed.append(part_id)
        for key in first.keys() & second.keys():
            max_delta = max(max_delta, abs(first[key] - second[key]))
    return dict(changed_parts=changed, max_common_mask_score_delta=max_delta,
                instance_metrics_identical=report["instances"] == other["instances"],
                per_class_metrics_identical=report["per_class"] == other["per_class"])


def case_geometry(cases, records, base):
    parser = STEPParser(heal_topology=False)
    meshes = {}
    for case in cases:
        key = case["part_id"]
        record = records[key]
        case.update({k: record[k] for k in ("step_path", "label_path", "step_sha256",
                                              "label_sha256", "num_faces")})
        parsed = parser.parse(base / record["step_path"])
        validate_face_order(parsed)
        if parsed.num_faces != record["num_faces"]:
            raise ValueError(f"{key}: STEP face count changed")
        owners = partition_solids(parsed)[1]
        validate_instance_owners(case["ground_truth"] + case["predictions"], owners)
        case["ground_truth"] = [
            dict(instance_id=item["instance_id"], solid_id=owners[item["face_ids"][0]],
                 class_id=item["class_id"], face_ids=item["face_ids"])
            for item in case["ground_truth"]
        ]
        meshes[key] = triangulate_faces(parsed)
        if any(not mesh["triangles"] for mesh in meshes[key]):
            raise ValueError(f"{key}: missing triangles in a review mesh")
    return meshes


def relative_path(path, root):
    try:
        return Path(os.path.relpath(path, root))
    except ValueError:  # Windows drive letters differ.
        return path.resolve()


def export_review(output, summary, cases, meshes, taxonomy, data_root):
    web = ROOT / "web"
    payload = json.dumps(dict(summary=summary, cases=cases, meshes=meshes, taxonomy=taxonomy,
                              dataRoot=data_root),
                         ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = (web / "nonhole_review.html").read_text(encoding="utf-8")
    html = html.replace("<!-- THREE license -->", "<!--\n" +
                        (web / "vendor/THREE-LICENSE.txt").read_text(encoding="utf-8") + "\n-->")
    for filename in ("three.min.js", "OrbitControls.js"):
        html = html.replace(f"/* {filename} */", (web / "vendor" / filename).read_text(encoding="utf-8"))
    html = html.replace("<!-- snapshot -->", payload.replace("<", r"\u003c"))
    (output / "review.html").write_text(html, encoding="utf-8")


def run(args, output):
    manifest = read_manifest(args.manifest)
    digest = manifest_digest(args.manifest)
    lock = read_json(args.locked_summary)
    winner = lock["winner"]
    if file_sha256(args.checkpoint) != winner["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA-256 differs from locked selection")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if (digest != checkpoint["provenance"]["source_manifest_digest"]
            or checkpoint["thresholds"] != winner["thresholds"]
            or checkpoint["assembly_scope"] != "solid" or manifest["source"] != "official_MFInstSeg"):
        raise ValueError("Checkpoint, thresholds, or source manifest differ from the frozen protocol")
    records = {r["part_id"]: r for r in manifest["splits"]["test"]}
    if len(records) != lock["test"]["official"]["parts"]:
        raise ValueError("Unexpected test split size")
    base = args.data_root or args.manifest.parent / manifest.get("path_base", ".")
    base = base.resolve()
    relative_base = relative_path(base, args.output_dir)
    if args.report is None:
        # Relocate the test files only. Keep the complete training and validation
        # lineage so the existing locked evaluator performs its normal checks.
        relocated = output / "evaluation_manifest.json"
        save_json(relocated, dict(manifest, path_base=str(base)))
        evaluation = argparse.Namespace(checkpoint=args.checkpoint, manifest=relocated,
            assembly_scope="solid", device=args.device, cache_dir=args.cache_dir,
            output_dir=output, external_evaluation=False)
        evaluate_test_from_manifest(evaluation)
        save_json(relocated, dict(manifest, path_base=relative_base.as_posix()))
    report_path = args.report or output / "test_report.json"
    report = read_json(report_path)
    check_protocol(report, digest, winner, records)
    check_files(report["per_part"], records, base)
    comparisons = []
    for path in args.compare:
        other = read_json(path)
        check_protocol(other, digest, winner, records)
        comparisons.append(dict(reference=path.as_posix(), sha256=file_sha256(path),
                                **compare_reports(report, other)))
    summary, cases = summarize(report["per_part"], records)
    taxonomy = read_json(ROOT / "web/taxonomy.json")
    names = {item["class_id"]: item["cn"] for item in taxonomy}
    for row in summary["per_class"]:
        row["name"] = names[row["class_id"]]
        original = report["per_class"][row["class_id"]]
        if row["f1_50"] is not None and any(row[k] != original[k] for k in (
                "class_id", "num_truth", "num_predicted", "f1_50", "pq")):
            raise ValueError(f"Stored class metrics differ for {row['name']}")
        # MFInstSeg stock has no reviewed class-specific exterior annotation.
        row["exterior_fp_faces"] = None
    summary.update(
        domain="official_MFInstSeg", checkpoint_sha256=winner["checkpoint_sha256"],
        test_report_sha256=file_sha256(report_path), source_manifest_digest=digest,
        all_class_pq=report["instances"]["pq"], locked_pq=lock["test"]["official"]["pq"],
        exterior_negatives=dict(status="unavailable", reviewed_faces=0), comparisons=comparisons,
    )
    freeze = dict(
        checkpoint_sha256=winner["checkpoint_sha256"], thresholds=winner["thresholds"],
        assembly_scope=checkpoint["assembly_scope"], model_config=checkpoint["model_config"],
        manifest_sha256=file_sha256(args.manifest), source_manifest_digest=digest,
        split_counts={split: len(items) for split, items in manifest["splits"].items()},
        test_report_sha256=summary["test_report_sha256"], test=manifest["splits"]["test"],
        diagnostic_command=["python", *sys.argv],
        diagnostic_environment=dict(python=platform.python_version(), torch=torch.__version__,
                                    numpy=np.__version__, scipy=scipy.__version__, occ=OCC.VERSION),
        diagnostic_sources={name: file_sha256(ROOT / name) for name in (
            "scripts/report_nonhole_baseline.py", "src/instances/nonhole_metrics.py",
            "src/instances/metrics.py", "web/nonhole_review.html", "web/taxonomy.json")},
    )
    meshes = case_geometry(cases, records, base)
    save_json(output / "freeze.json", freeze)
    save_json(output / "summary.json", summary)
    save_json(output / "cases.json", cases)
    data_url = relative_base.as_uri() if relative_base.is_absolute() else quote(relative_base.as_posix())
    export_review(output, summary, cases, meshes, taxonomy, data_url)
    return dict(parts=len(records), error_parts=len(cases), pq=summary["instances"]["pq"],
                f1_50=summary["instances"]["f1_50"], comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, help="Local root of the verified STEP and label files")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--locked-summary", type=Path, required=True)
    parser.add_argument("--report", type=Path, help="Reuse a frozen test report instead of running inference")
    parser.add_argument("--compare", type=Path, action="append", default=[], help="Additional locked report")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/instance_cache")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for this snapshot")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new --output-dir to preserve earlier snapshots")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as temp:
        output = Path(temp) / "snapshot"
        output.mkdir()
        result = run(args, output)
        output.rename(args.output_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
