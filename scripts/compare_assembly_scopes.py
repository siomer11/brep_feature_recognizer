"""Compare unified whole-assembly and per-solid masks using identical measurements."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.holes.crosswalk import HOLE_PARENT_IDS
from src.instances.data import file_sha256


def summarize_scope(result, reference=None):
    faces = result["per_face"]
    if [item["face_id"] for item in faces] != list(range(result["num_faces"])):
        raise ValueError("Output does not preserve canonical STEP face IDs")
    owners = [item["solid_id"] for item in faces]
    seen, hole_faces = set(), set()
    cross_solid, unknown_owner = 0, 0
    counts = Counter()
    for instance in result["instances"]:
        ids = instance["face_ids"]
        if not ids or len(ids) != len(set(ids)) or any(i < 0 or i >= len(faces) for i in ids):
            raise ValueError("Empty, invalid or repeated instance face ID")
        if seen.intersection(ids):
            raise ValueError("Repeated face assignment in inference results")
        if any(faces[i]["instance_id"] != instance["instance_id"] for i in ids):
            raise ValueError("Instance and per-face assignments disagree")
        seen.update(ids)
        solids = {owners[i] for i in ids}
        cross_solid += len(solids - {None}) > 1
        unknown_owner += None in solids
        if instance["class_id"] in HOLE_PARENT_IDS:
            hole_faces.update(ids)
        counts[instance["solid_id"]] += 1
    if result["assembly_scope"] == "solid" and (cross_solid or unknown_owner):
        raise ValueError("Per-solid inference assigned a cross-solid or unowned face")
    summary = dict(instances=len(result["instances"]), assigned_faces=len(seen),
                   unassigned_faces=len(faces) - len(seen), hole_faces=len(hole_faces),
                   cross_solid_instances=cross_solid, unknown_owner_instances=unknown_owner,
                   duplicate_face_assignments=0,
                   graph_origin=result["graph_origin"], face_preprocessing_backend=result["face_preprocessing_backend"],
                   query_capacity=result["query_capacity"], per_solid=result["per_solid"],
                   faces_without_owner=result["unassigned_face_ids"],
                   instances_by_solid={str(i): count for i, count in counts.items()},
                   timings=result["timings"])
    if reference is not None:
        if result["part_sha256"] != reference["part_sha256"]:
            raise ValueError("Geometry reference SHA does not match the analyzed STEP")
        rule_faces = {i for h in reference["instances"] for i in h["face_ids"]}
        summary["rule_comparison"] = dict(rule_instances=len(reference["instances"]),
            rule_faces=len(rule_faces), intersection_faces=len(rule_faces & hole_faces),
            predicted_hole_faces_outside_rule=len(hole_faces - rule_faces),
            kind="geometry_observation")
    return summary


def canonical_predictions(result):
    """Only fields governed by the model or rule diagnostics, independent of profiling."""
    return {key: result[key] for key in ("per_face", "instances", "solids", "unassigned_face_ids")}


def compare_scopes(engine, step_path, *, reference=None, verify_71=False, repeats=1):
    from scripts.check_unified_71 import compare_observations

    observations, checks = [], None
    for _ in range(repeats):
        start = perf_counter()
        prepared = engine.prepare_part(step_path, diagnostics=verify_71)
        preparation_ms = (perf_counter() - start) * 1000
        pair = {}
        single_solid_baseline = None
        for scope in ("whole", "solid"):
            start = perf_counter()
            result = engine.infer_part(step_path, diagnostics=verify_71, prepared=prepared, assembly_scope=scope)
            row = summarize_scope(result, reference)
            if len(result["per_solid"]) == 1 and all(face["solid_id"] is not None for face in result["per_face"]):
                if scope == "whole":
                    single_solid_baseline = canonical_predictions(result)
                elif canonical_predictions(result) != single_solid_baseline:
                    raise ValueError("Per-solid inference changed single-solid predictions")
                else:
                    row["single_solid_exact_match"] = True
            row["scope_wall_ms"] = (perf_counter() - start) * 1000
            if verify_71:
                checks = compare_observations(result, reference)
                row["rule_regression"] = dict(
                    cover_ports=len(checks["checks"]["cover_ports"]),
                    stepped_bottoms=len(checks["checks"]["stepped_bottoms"]),
                    modeled_external_threads=len(checks["modeled_external_threads"]),
                    fastener_clearance=len(checks["checks"]["fastener_clearance"]),
                )
            pair[scope] = row
        observations.append(dict(shared_preparation_ms=preparation_ms, **pair))
    return dict(part=Path(step_path).name, part_sha256=file_sha256(step_path),
                thresholds=engine.thresholds, observations=observations,
                median_shared_preparation_ms=median(r["shared_preparation_ms"] for r in observations),
                median_scope_wall_ms={s: median(r[s]["scope_wall_ms"] for r in observations)
                                      for s in ("whole", "solid")})


def main():
    from src.inference import InferenceEngine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, nargs="+")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--reference-dir", type=Path, help="Directory with hole<STEP stem>_after.json reports")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--verify-71", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1 or (args.verify_71 and args.reference_dir is None):
        parser.error("Positive --repeats required; --verify-71 requires --reference-dir")
    engine = InferenceEngine(args.ckpt, args.device, "unified")
    report = dict(checkpoint_sha256=file_sha256(args.ckpt), cases=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path in map(Path, args.input):
        ref = args.reference_dir / f"hole{path.stem}_after.json" if args.reference_dir else None
        reference = json.loads(ref.read_text(encoding="utf-8")) if ref and ref.is_file() else None
        verify_71 = args.verify_71 and path.stem == "71"
        if verify_71 and reference is None:
            raise ValueError("Missing 71.step geometry reference")
        case = compare_scopes(engine, path, reference=reference, verify_71=verify_71, repeats=args.repeats)
        report["cases"].append(case)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        last = case["observations"][-1]
        print(f"{path.name}: cross-solid instances {last['whole']['cross_solid_instances']} -> "
              f"{last['solid']['cross_solid_instances']}", flush=True)


if __name__ == "__main__":
    main()
