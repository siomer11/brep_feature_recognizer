"""Compare ten pinned public cases via CLI, web upload handler and packaged worker."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.freeze_candidate_holdout import PREVIOUS
from src.desktop.engine import checkpoint
from src.inference import create_inference_engine
from src.instances.data import file_sha256
from src.instances.training import read_manifest, save_json
from web_25class import run_upload

ACTIONS = {"recover", "redistribute", "reclassify", "merge", "split"}


def signature(result):
    faces = [(f["face_id"], f["solid_id"], f["class_id"], f["instance_id"]) for f in result["per_face"]]
    if [f[0] for f in faces] != list(range(result["num_faces"])):
        raise ValueError("Incomplete face map")
    instances = sorted((p["instance_id"], p["solid_id"], p["class_id"], sorted(p["face_ids"]),
                        p.get("candidate_revision", {}).get("action")) for p in result["instances"])
    candidates = sorted((p["solid_id"], p["category_id"], sorted(p["face_ids"]), p["geometry_status"])
                        for p in result.get("feature_candidates", []))
    holes = sorted((p["id"], p["solid_id"], p["category_id"], sorted(p["face_ids"]), p.get("geometry_status"))
                   for p in result["semantic_graph"]["features"] if p["source"] == "geometry")
    return result["part_sha256"], faces, instances, candidates, holes


def compare(exe, mode, steps):
    weights = checkpoint(mode)
    digest = file_sha256(weights)
    engine = create_inference_engine(weights, "cpu", "unified", assembly_scope="solid")
    actions = set()
    for step in steps:
        web = run_upload(engine, Lock(), step.name, step.read_bytes())
        with TemporaryDirectory() as directory:
            output = Path(directory) / "cli.json"
            subprocess.run([sys.executable, str(ROOT / "scripts/infer_step_mfcadpp.py"),
                            "--input", str(step), "--studio", mode, "--device", "cpu",
                            "--output", str(output), "--diagnostics", "--mesh"], check=True, timeout=180)
            subprocess.run([str(exe.resolve()), "--worker", directory, str(step), mode, "cpu", "", "1"],
                           check=True, timeout=180)
            cli = json.loads(output.read_text(encoding="utf-8"))
            desktop = json.loads((Path(directory) / "result.json").read_text(encoding="utf-8"))
        if (desktop["desktop_profile"]["checkpoint_sha256"] != digest or
                not signature(cli) == signature(web) == signature(desktop)):
            raise ValueError(f"{step.name}: entry point mismatch")
        actions.update(p["candidate_revision"]["action"] for p in cli["instances"] if "candidate_revision" in p)
    if mode == "candidates" and not ACTIONS <= actions:
        raise ValueError(f"Missing actions: {sorted(ACTIONS - actions)}")
    return dict(sha256=digest, matched=len(steps), actions=sorted(actions))


def main(args):
    manifest = PREVIOUS[1]
    data = read_manifest(manifest)
    records = {r["part_id"]: r for r in data["splits"]["test"]}
    if len(set(args.ids)) != 10:
        raise ValueError("Select ten distinct public IDs")
    steps = []
    for part in args.ids:
        row = records[part]
        path = (manifest.parent / data.get("path_base", ".") / row["step_path"]).resolve()
        if file_sha256(path) != row["step_sha256"]:
            raise ValueError(f"Changed STEP: {part}")
        steps.append(path)
    report = dict(exe_sha256=file_sha256(args.exe), manifest_sha256=file_sha256(manifest), ids=args.ids)
    for mode in ("unified", "candidates"):
        report[mode] = compare(args.exe, mode, steps)
    save_json(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("ids", nargs=10)
    main(parser.parse_args())
