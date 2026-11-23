"""Audit and evaluate release gates for solid-scoped unified recognition."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.instances.data import file_sha256
from src.instances.release_gate import evaluate_industrial, industrial_readiness, industrial_training_readiness, official_pq_gate
from src.instances.training import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--industrial-manifest", default=ROOT / "outputs/industrial_confirmed/manifest.json")
    parser.add_argument("--official-manifest", default=ROOT / "outputs/mfinstseg_official_manifest.json")
    parser.add_argument("--official-selection", default=ROOT / "outputs/official_final/selection.json")
    parser.add_argument("--official-query-report", help="Frozen selected query test_report.json")
    parser.add_argument("--official-unified-report", help="Frozen candidate test_report.json")
    parser.add_argument("--candidate-checkpoint", type=Path, help="Trained unified checkpoint to evaluate")
    parser.add_argument("--device")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    readiness = industrial_readiness(args.industrial_manifest)
    checkpoint_sha = file_sha256(args.candidate_checkpoint) if args.candidate_checkpoint and args.candidate_checkpoint.is_file() else None
    gates = {"industrial_cohort": readiness}
    if readiness["status"] == "passed" and checkpoint_sha:
        from src.inference import create_inference_engine

        candidate = create_inference_engine(args.candidate_checkpoint, args.device, "unified", assembly_scope="solid")
        if candidate.model.variant != "unified" or candidate.training_assembly_scope != "solid":
            raise ValueError("Release validation requires a checkpoint trained and frozen in solid-scoped unified mode")
        rules = create_inference_engine(model_variant="hole")
        gate_results, details = evaluate_industrial(args.industrial_manifest, candidate, rules, candidate.provenance)
        gates.update(gate_results)
    else:
        reason = "Industrial cohort or trained solid-scoped unified checkpoint is unavailable"
        gates.update({name: {"status": "unverified", "reason": reason} for name in (
            "industrial_hole_f1", "industrial_rule_f1_drop", "exterior_fastener_face_fp_rate", "opt_in_internal_thread")})
        details = None

    gates["official_general_pq_drop"] = official_pq_gate(
        args.official_manifest, args.official_selection, args.official_query_report, args.official_unified_report, checkpoint_sha)
    scoped_statuses = {row["status"] for key, row in gates.items() if key != "opt_in_internal_thread"}
    status = "failed" if "failed" in scoped_statuses else "unverified" if "unverified" in scoped_statuses else "passed"
    report = {"release_status": status, "opt_in_internal_thread_status": gates["opt_in_internal_thread"]["status"],
              "checkpoint_sha256": checkpoint_sha, "gates": gates, "industrial_details": details,
              "industrial_training_readiness": industrial_training_readiness(args.industrial_manifest)}
    if args.output:
        save_json(args.output, report)
    summary = {key: value for key, value in report.items() if key != "industrial_details"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
