"""Run the 71.step engineering regression against saved geometric observations."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def compare_observations(result, reference):
    if result["model_variant"] != "unified" or result["part_sha256"] != reference["part_sha256"]:
        raise ValueError("Expected a unified prediction for the STEP used in the rule comparison")
    trace = result["diagnostics"]
    rule_summary = trace["rule_geometry_summary"]
    by_face = {row["face_id"]: row.get("hole_rule_observation") for row in trace["faces"]}
    categories = {
        "cover_ports": [h for h in reference["instances"] if h["solid_id"] in (0, 1)
                        and h["class_en"] == "counterbore_hole" and h["parameters"]["is_through"]],
        "stepped_bottoms": [h for h in reference["instances"] if h["class_en"] == "stepped_bottom_blind_hole"],
        "fastener_clearance": [h for h in reference["instances"] if
                               h.get("fastener_relation", {}).get("status") == "coaxial_fastener_clearance"],
    }
    assert [len(items) for items in categories.values()] == [2, 4, 24]
    checks = {}
    for name, holes in categories.items():
        checks[name] = []
        for hole in holes:
            face_ids = hole["face_ids"]
            expected_status = hole.get("fastener_relation", {}).get("status")
            assert all(by_face[i]["subtype"] == hole["class_cn"] and
                       by_face[i]["fastener_status"] == expected_status for i in face_ids)
            checks[name].append(dict(face_ids=face_ids, solid_id=hole["solid_id"],
                neural_instance_ids=sorted({result["per_face"][i]["instance_id"] for i in face_ids
                                            if result["per_face"][i]["instance_id"] is not None})))
    profiles = [profile for solid in result["solids"] for profile in solid.get("external_threads", [])]
    modeled = [profile for profile in profiles if profile["evidence"] == "modeled_external_thread"]
    assert [p["solid_id"] for p in modeled] == [0, 1]
    assert sum(p["evidence"] == "periodic_coaxial_external_profile" for p in profiles) == 8
    assert rule_summary["detected_holes"] == reference["num_holes"] == 31
    assert rule_summary["thread_status_counts"].get("modeled_internal_thread", 0) == 0
    return dict(part=result["part"], mode=result["model_variant"], capabilities=result["capabilities"],
                reference="saved_rule_engine_observations", timings=result["timings"],
                rule_geometry_summary=rule_summary, checks=checks, modeled_external_threads=modeled,
                query_instance_count=len(result["instances"]),
                query_instances=[dict(instance_id=i["instance_id"], class_en=i["class_en"],
                    face_count=len(i["face_ids"]), solid_id=i["solid_id"], class_score=i["class_score"],
                    hole=i.get("hole")) for i in result["instances"]])


def main():
    from src.inference import infer_part

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--reference", default=str(ROOT / "outputs/hole71_after.json"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    result = infer_part(args.input, args.ckpt, model_variant="unified", diagnostics=True)
    report = compare_observations(result, reference)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{report['query_instance_count']} query masks; all geometry observations passed")


if __name__ == "__main__":
    main()
