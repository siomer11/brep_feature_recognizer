"""Score the same locked STEP files with four BRepStudio models, without tuning."""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.evaluate_feature_candidates import audit, metrics, TARGETS
from scripts.freeze_candidate_holdout import PREVIOUS
from src.desktop.engine import checkpoint
from src.holes.crosswalk import HOLE_PARENT_IDS
from src.inference import create_inference_engine, normalize_ground_truth
from src.instances.data import file_sha256, read_label_record, validate_face_order, validate_labels
from src.instances.training import read_manifest, save_json


def verified(path, expected):
    if not expected or file_sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def dataset(name, path, expected):
    data = read_manifest(verified(path, expected))
    rows = data["splits"]["test"]
    if len(rows) != (40 if name == "industrial" else 1000):
        raise ValueError(f"Wrong cohort size: {name}")
    if (data.get("batch") == 3) != (name == "third"):
        raise ValueError("Incorrect third holdout designation")
    base = path.parent / data.get("path_base", ".")
    for row in rows:
        for key in ("step", "label"):
            verified(base / row[key + "_path"], row[key + "_sha256"])
    return base, rows


def reference(path, row, result, industrial):
    n = result["num_faces"]
    if result["part_sha256"] != row["step_sha256"]:
        raise ValueError("STEP changed during evaluation")
    if not industrial:
        return validate_labels(read_label_record(path, row["part_id"]), n)["instances"]
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if (path.name.endswith(".draft.json") or doc.get("source") == "desktop_manual_v1"
            or doc.get("review_confirmed") is not True or "draft" in doc.get("annotation_status", "")):
        raise ValueError("Industrial scoring requires adjudicated labels")
    owners = [face["solid_id"] for face in result["per_face"]]
    return normalize_ground_truth(doc, n, row["step_sha256"], owners)["instances"]


def score(engine, model, name, base, rows, folder):
    parts, seconds, records = [], {}, {}
    coverage = {i: Counter() for i in sorted(TARGETS)}
    for row in rows:
        part = row["part_id"]
        masks = [] if model == "candidates" else None
        start = time.perf_counter()
        step = base / row["step_path"]
        prepared = engine.prepare_part(step)
        validate_face_order(prepared.prep.parsed)
        result = engine.infer_part(step, prepared=prepared, independent_masks=masks)
        seconds[part] = time.perf_counter() - start
        label = verified(base / row["label_path"], row["label_sha256"])
        truth = reference(label, row, result, name == "industrial")
        pred = [dict(class_id=p["class_id"], face_ids=p["face_ids"], solid_id=p.get("solid_id"))
                for p in result["instances"]]
        if masks is not None:
            audit(masks, pred, truth, coverage)
        records[part] = dict(num_faces=result["num_faces"])
        parts.append(dict(part_id=part, predictions=pred, ground_truth=truth))
    summary, cases, _ = metrics(parts, records)
    summary.setdefault("confused", 0)
    summary["p50_s"], summary["p95_s"] = np.percentile(list(seconds.values()), [50, 95]).tolist()
    errors = [r for r in summary["confusion"] if r["truth"] != r["prediction"]
              and not {r["truth"], r["prediction"]} <= HOLE_PARENT_IDS]
    summary["top3"] = sorted(errors, key=lambda r: -r["count"])[:3]
    if model == "candidates":
        total = sum(coverage.values(), Counter())
        summary["coverage"] = coverage
        summary["exact_coverage"] = total["exact"] / total["truth"] if total["truth"] else None
    save_json(folder / f"{model}.json", dict(seconds=seconds, cases=cases, summary=summary))
    return summary


def public_checks(baseline, candidate):
    return dict(confusion=candidate["confused"] <= 39, uncovered=candidate["uncovered"] <= 4,
                target=candidate["target"]["num_truth"] > 0 and candidate["target"]["f1_50"] >= .985,
                holes=candidate["holes"]["num_truth"] > 0 and
                candidate["holes"]["f1_50"] >= max(.9796, baseline["holes"]["f1_50"]),
                coverage=(candidate["exact_coverage"] or 0) >= .98)


def claim(path, registration):
    # The receipt lives with the sealed dataset, independent of report location.
    with (path.parent / "v1-started.json").open("x", encoding="utf-8") as stream:
        json.dump(registration, stream, indent=2)


def main(args):
    torch.set_num_threads(1)
    paths = {"18k": checkpoint("unified"), "24k": verified(args.model24, args.sha24),
             "step": checkpoint("step"), "candidates": checkpoint("candidates")}
    weights = {key: dict(path=str(path), sha256=file_sha256(path)) for key, path in paths.items()}
    if len({entry["sha256"] for entry in weights.values()}) != 4:
        raise ValueError("Expected four distinct checkpoints")
    inputs = {"public": (PREVIOUS[1], args.public_sha)}
    for name in ("industrial", "third"):
        entry = getattr(args, name)
        if entry:
            inputs[name] = (Path(entry[0]), entry[1])
    if "third" in inputs and not args.accept_once:
        raise ValueError("Pre-register the frozen configuration before --accept-once")
    datasets = {name: dataset(name, *entry) for name, entry in inputs.items()}
    if "third" in datasets:
        for field in ("part_id", "step_sha256"):
            seen = {r[field] for path in PREVIOUS for r in read_manifest(path)["splits"]["test"]}
            if any(r[field] in seen for r in datasets["third"][1]):
                raise ValueError(f"Third holdout overlap: {field}")
    registration = dict(weights=weights, manifests={k: v[1] for k, v in inputs.items()},
                        python=platform.python_version(), torch=torch.__version__, platform=platform.platform(),
                        device="cpu", threads=1, assembly_scope="solid", default="18k")
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "registration.json", registration)
    engines = {key: create_inference_engine(path, "cpu", "unified", assembly_scope="solid")
               for key, path in paths.items()}
    table = {}
    for name, (base, rows) in datasets.items():
        if name == "third":
            claim(inputs[name][0], registration)
        results = {}
        for key, engine in engines.items():
            print(name, key, flush=True)
            results[key] = score(engine, key, name, base, rows, args.output / name)
        table[name] = results
        save_json(args.output / "table.json", table)
    checks = public_checks(table["public"]["18k"], table["public"]["candidates"])
    save_json(args.output / "public_checks.json", checks)
    print("Public candidate targets", checks)
    if args.require_targets and not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--public-sha", required=True)
    parser.add_argument("--model24", type=Path, required=True)
    parser.add_argument("--sha24", required=True)
    for name in ("industrial", "third"):
        parser.add_argument("--" + name, nargs=2, metavar=("MANIFEST", "SHA256"))
    parser.add_argument("--accept-once", action="store_true")
    parser.add_argument("--require-targets", action="store_true")
    main(parser.parse_args())
