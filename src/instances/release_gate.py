"""Independent locked-set checks for the assembly recognition release."""

import json
import math
from pathlib import Path

from src.holes.crosswalk import HOLE_PARENT_IDS
from src.holes.taxonomy import THREADED_HOLE_ID

from .annotation_review import normalize_review
from .data import file_sha256, validate_labels
from .metrics import aggregate_instance_reports, evaluate_instances
from .training import _lineage_values, manifest_digest, read_manifest


def _gate(status, **evidence):
    return {"status": status, **evidence}


def _limit(value, target, accepted):
    return _gate("passed" if accepted else "failed", value=value, target=target)


def _reviewed_labels(base, record):
    step, labels_path = (base / record[field] for field in ("step_path", "label_path"))
    for path, hash_name in ((step, "step_sha256"), (labels_path, "label_sha256")):
        if file_sha256(path) != record[hash_name]:
            raise ValueError(f"Locked source has changed: {record['part_id']} {hash_name}")
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    if labels.get("review_confirmed") is not True or labels.get("part_sha256") != record["step_sha256"]:
        raise ValueError(f"Missing explicit canonical human review: {record['part_id']}")
    return step, labels


def _record_issues(manifest_path, manifest, records):
    if manifest.get("source") != "human_annotated_industrial" or manifest.get("family_splits_confirmed") is not True:
        return ["Human-reviewed family split is required"]
    base = Path(manifest_path).resolve().parent / manifest.get("path_base", ".")
    issues = []
    for record in records:
        if record.get("label_source") != "human_confirmed_instances" or not all(
            record.get(field) for field in ("family_id", "step_sha256", "label_sha256", "num_faces")
        ):
            issues.append(f"Missing reviewed source metadata: {record['part_id']}")
            continue
        try:
            _reviewed_labels(base, record)
        except (OSError, UnicodeError, ValueError) as error:
            issues.append(f"{record['part_id']}: {error}")
    return issues


def industrial_readiness(manifest_path):
    if not Path(manifest_path).is_file():
        return _gate("unverified", reason="Independent reviewed industrial manifest is missing", parts=0, families=0)
    manifest = read_manifest(manifest_path)
    records = manifest["splits"].get("test", [])
    families = {record["family_id"] for record in records if record.get("family_id")}
    problems = _record_issues(manifest_path, manifest, records)
    if len(records) < 20 or len(families) < 5:
        problems.append("At least 20 locked parts from 5 families are required")
    return _gate("unverified" if problems else "passed", parts=len(records), families=len(families), reasons=problems)


def industrial_training_readiness(manifest_path):
    if not Path(manifest_path).is_file():
        return _gate("unverified", parts=0, families=0, reason="Reviewed industrial manifest is missing")
    # read_manifest enforces part ID, STEP fingerprint and family isolation.
    manifest = read_manifest(manifest_path)
    records = [record for split in ("train", "val") for record in manifest["splits"].get(split, [])]
    families = {record["family_id"] for record in records if record.get("family_id")}
    problems = _record_issues(manifest_path, manifest, records)
    if len(records) < 30 or len(families) < 10:
        problems.append("At least 30 training or validation parts from 10 families are required")
    return _gate("unverified" if problems else "passed", parts=len(records), families=len(families),
                 target={"parts": 30, "families": 10}, family_and_step_overlap_rejected=True, reasons=problems)


def _assert_independent(records, provenance):
    if not provenance.get("train_step_hashes") or not provenance.get("val_step_hashes"):
        raise ValueError("Candidate requires traceable training and validation sources")
    for field, record_field in (("step_hashes", "step_sha256"), ("family_ids", "family_id")):
        if _lineage_values(provenance, field).intersection(record[record_field] for record in records):
            raise ValueError("Industrial locked test overlaps the training, validation or initialization lineage")


def _thread_emitted(instance):
    subtype = instance.get("hole", {}).get("subtype", {})
    return subtype.get("subtype_id") == THREADED_HOLE_ID and subtype.get("status") == "neural_subtype"


def _modeled_thread_observed(instance):
    geometry = instance.get("hole", {}).get("geometry", {})
    return (geometry.get("source") == "brep_rule_measurement"
            and (geometry.get("thread") or {}).get("status") == "modeled_internal_thread")


def _hole_report(instances, truth, face_count):
    return evaluate_instances([dict(item, class_id=1) for item in instances],
                              [dict(item, class_id=1) for item in truth], face_count, include_per_class=False)


def evaluate_industrial(manifest_path, candidate, rule, provenance):
    """Score the two actual inference paths against identical canonical masks."""
    manifest_path = Path(manifest_path).resolve()
    manifest = read_manifest(manifest_path)
    records = manifest["splits"]["test"]
    _assert_independent(records, provenance)
    base = manifest_path.parent / manifest.get("path_base", ".")
    parts, exterior_available, negative_families = [], True, set()
    for record in records:
        step, labels = _reviewed_labels(base, record)
        face_count = record["num_faces"]
        truth = validate_labels(labels, face_count)["instances"]
        truth_holes = [item for item in truth if item["class_id"] in HOLE_PARENT_IDS]
        query = candidate.infer_part(step)
        rules = rule.infer_part(step)
        for result in (query, rules):
            if result["num_faces"] != face_count or result["part_sha256"] != record["step_sha256"]:
                raise ValueError(f"Prediction face numbering differs from locked truth: {record['part_id']}")
        review_input = {**labels,
                        "thread_truth": [row for row in labels.get("thread_truth", []) if row.get("source") == "human_reviewed"]}
        review_metadata = normalize_review(review_input, truth, face_count,
                                           owners=[face["solid_id"] for face in query["per_face"]], trusted=True)
        prediction_holes = [item for item in query["instances"] if item["class_id"] in HOLE_PARENT_IDS]
        predicted_faces = {face for item in prediction_holes for face in item["face_ids"]}
        exterior = review_metadata.get("confirmed_exterior_fastener_face_ids")
        exterior_available &= exterior is not None
        exterior = set(exterior or ())
        if exterior.intersection(face for item in truth_holes for face in item["face_ids"]):
            raise ValueError(f"Reviewed exterior/fastener negatives overlap a true hole: {record['part_id']}")
        thread_claims = [item for item in prediction_holes if _thread_emitted(item)]
        modeled_evidence = [item for item in prediction_holes if _modeled_thread_observed(item)]
        reviewed = review_metadata.get("thread_truth", [])
        positives = [item for item in reviewed if item["status"] == "modeled_internal_thread"]
        negatives = [set(item["face_ids"]) for item in reviewed if item["status"] != "modeled_internal_thread"]
        neural_claim_faces = {face for item in thread_claims for face in item["face_ids"]}
        observed_evidence_faces = {face for item in modeled_evidence for face in item["face_ids"]}
        if negatives:
            negative_families.add(record["family_id"])
        parts.append({"part_id": record["part_id"], "family_id": record["family_id"],
                      "candidate": _hole_report(prediction_holes, truth_holes, face_count),
                      "rule": _hole_report(rules["instances"], truth_holes, face_count),
                      "reviewed_exterior_faces": len(exterior), "exterior_fp": len(exterior & predicted_faces),
                      "reviewed_thread_negatives": len(negatives),
                      "internal_thread_fp": sum(bool(faces & neural_claim_faces) for faces in negatives),
                      "reviewed_thread_positives": len(positives),
                      "internal_thread_tp": _hole_report(thread_claims, positives, face_count)["thresholds"]["0.5"]["tp"],
                      "reviewed_negatives_with_modeled_evidence": sum(bool(faces & observed_evidence_faces) for faces in negatives),
                      "reviewed_positives_with_modeled_evidence": _hole_report(modeled_evidence, positives, face_count)["thresholds"]["0.5"]["tp"]})

    candidate_report = aggregate_instance_reports([row["candidate"] for row in parts])
    rule_report = aggregate_instance_reports([row["rule"] for row in parts])
    f1, rule_f1 = candidate_report["f1_50"], rule_report["f1_50"]
    support = sum(row["candidate"]["num_truth"] for row in parts)
    difference = rule_f1 - f1
    hole_f1 = _limit(f1, {"min": .85}, f1 >= .85) if support else _gate("unverified", reason="No confirmed holes")
    gap = (_limit(difference, {"max": .02}, difference <= .02 + 1e-12) if support else hole_f1.copy())
    exterior_count = sum(row["reviewed_exterior_faces"] for row in parts)
    exterior_fp = sum(row["exterior_fp"] for row in parts)
    exterior_rate = exterior_fp / exterior_count if exterior_available and exterior_count else None
    exterior_gate = (_limit(exterior_rate, {"max": .02}, exterior_rate <= .02) if exterior_rate is not None else
                     _gate("unverified", reason="Explicit exterior/fastener face reviews are required for all locked parts"))
    thread_negatives = sum(row["reviewed_thread_negatives"] for row in parts)
    thread_positives = sum(row["reviewed_thread_positives"] for row in parts)
    thread_fp = sum(row["internal_thread_fp"] for row in parts)
    thread_tp = sum(row["internal_thread_tp"] for row in parts)
    thread_gate = (_limit(thread_fp, {"max": 0}, thread_fp == 0) if thread_negatives >= 60 and len(negative_families) >= 5
                   else _gate("unverified", reason="60 independent reviewed negatives from 5 families required"))
    if THREADED_HOLE_ID not in candidate.trained_subtypes:
        thread_gate = _gate("unverified", reason="Candidate has no internal-thread subtype with trusted validation evidence")
    return {
        "industrial_hole_f1": {**hole_f1, "truth_instances": support},
        "industrial_rule_f1_drop": {**gap, "rule_f1_50": rule_f1 if support else None},
        "exterior_fastener_face_fp_rate": {**exterior_gate, "reviewed_faces": exterior_count, "false_positives": exterior_fp},
        "opt_in_internal_thread": {**thread_gate, "reviewed_negatives": thread_negatives, "families": len(negative_families),
                                   "false_positives": thread_fp, "reviewed_positives": thread_positives, "true_positives": thread_tp,
                                   "claim_source": "neural_subtype",
                                   "modeled_geometry_observation": {
                                       "source": "brep_rule_measurement",
                                       "reviewed_negatives_with_evidence": sum(row["reviewed_negatives_with_modeled_evidence"] for row in parts),
                                       "reviewed_positives_with_evidence": sum(row["reviewed_positives_with_modeled_evidence"] for row in parts),
                                   }},
    }, {"manifest_digest": manifest_digest(manifest_path), "candidate_holes": candidate_report,
        "rule_holes": rule_report, "per_part": parts}


def official_pq_gate(manifest_path, selection_path, baseline_path, candidate_path, expected_candidate_sha):
    if not all(path and Path(path).is_file() for path in (manifest_path, selection_path, baseline_path, candidate_path)):
        return _gate("unverified", reason="Official manifest, validation selection and two frozen test reports are required")
    manifest = read_manifest(manifest_path)
    if manifest.get('source') != 'official_MFInstSeg' or len(manifest['splits']['test']) != 1000:
        raise ValueError("General PQ release gate requires the official locked 1000-part MFInstSeg test")
    digest = manifest_digest(manifest_path)
    selection, baseline, candidate = [json.loads(Path(path).read_text(encoding="utf-8"))
                                      for path in (selection_path, baseline_path, candidate_path)]
    if selection.get("manifest_digest") != digest or selection.get("selection_split") != "val":
        raise ValueError("Official baseline selection does not belong to this validation split")
    baseline_jobs = [job for job in selection.get('jobs', []) if job['experiment'] == selection['winner']]
    if not any(job['checkpoint_sha256'] == baseline.get('checkpoint_sha256') and
               job['thresholds'] == baseline.get('thresholds') for job in baseline_jobs):
        raise ValueError("Baseline report must use a validation-selected official query checkpoint and thresholds")
    if not expected_candidate_sha or candidate.get('checkpoint_sha256') != expected_candidate_sha:
        raise ValueError("Candidate test report and requested release checkpoint differ")
    hashes = sorted(record["step_sha256"] for record in manifest['splits']['test'])
    for result, variant in ((baseline, 'query'), (candidate, 'unified')):
        if (result.get('split') != 'test' or result.get('model_variant') != variant or
                result.get('source_manifest_digest') != digest or result.get('test_step_hashes') != hashes or
                result.get('threshold_source') != 'frozen_validation_selection' or
                result['instances']['num_parts'] != len(hashes)):
            raise ValueError("General PQ reports must replay frozen thresholds on the same complete official test")
    if candidate.get('assembly_scope') != 'solid':
        raise ValueError("Candidate report must evaluate the frozen solid-scoped release path")
    baseline_pq, candidate_pq = (report['instances']['pq'] for report in (baseline, candidate))
    if not all(math.isfinite(score) and 0 <= score <= 1 for score in (baseline_pq, candidate_pq)):
        raise ValueError("Invalid general PQ score")
    drop = baseline_pq - candidate_pq
    return {**_limit(drop, {"max": .01}, drop <= .01 + 1e-12),
            "query_pq": baseline_pq, "candidate_pq": candidate_pq, "parts": len(hashes), "manifest_digest": digest}
