"""Audit one frozen candidate package without modifying defaults or selecting new thresholds."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts.report_nonhole_baseline import read_json
from src.instances.data import file_sha256
from src.instances.training import save_json
from src.checkpoints import FEATURE_CANDIDATE_CHECKPOINT, FEATURE_CANDIDATE_SHA256


def verify_worker(exe, folder, steps, digest):
    checks = []
    for case in read_json(folder/"parity.json"):
        if case["split"] != "acceptance":
            continue
        name = case["part"]
        ref = read_json(folder/(name+".json"))
        with tempfile.TemporaryDirectory() as output:
            subprocess.run([str(exe), "--worker", output, str((steps/(name+".step")).resolve()),
                            "candidates", "cpu", "", "1"], timeout=120,check=True)
            result = read_json(Path(output)/"result.json")
        if result["desktop_profile"]["checkpoint_sha256"]!=digest or result["part_sha256"]!=ref["part_sha256"]:
            raise ValueError(f"{name}: desktop checkpoint or STEP mismatch")
        def masks(r):
            return sorted((i["solid_id"],i["class_id"],i["face_ids"]) for i in r["instances"])
        def candidates(r):
            return sorted((i["solid_id"],i["category_id"],i["face_ids"],i["geometry_status"])
                          for i in r["feature_candidates"])
        if masks(ref)!=masks(result) or candidates(ref)!=candidates(result):
            raise ValueError(f"{name}: packaged and direct predictions differ")
        checks.append(name)
        print("desktop",name,flush=True)
    if not checks:
        raise ValueError("No desktop cases")
    return dict(exe_sha256=file_sha256(exe), matched=checks)


def verify(args):
    folder=(ROOT/FEATURE_CANDIDATE_CHECKPOINT).parent
    root=folder.parent
    digest=file_sha256(ROOT/FEATURE_CANDIDATE_CHECKPOINT)
    if digest!=FEATURE_CANDIDATE_SHA256:
        raise ValueError("Changed checkpoint")
    dev=read_json(ROOT/"data/MFInstSeg_frozen/manifest.json")["splits"]
    hold=read_json(root/"holdout/manifest.json")["splits"]["test"]
    prior=read_json(args.previous)["splits"]["test"]
    overlap={}
    for field in ("part_id","step_sha256"):
        ids={r[field] for r in hold}
        earlier={r[field] for pool in (*dev.values(),prior) for r in pool}
        if len(hold)!=len(ids) or ids & earlier:
            raise ValueError("Duplicate or overlapping "+field)
        overlap[field]=len(ids & earlier)
    checks={}
    reports={}
    for name in ("selected","replay","acceptance"):
        data=read_json(root/name/"summary.json")
        manifest = root/"holdout/manifest.json" if name=="acceptance" else ROOT/"data/MFInstSeg_frozen/manifest.json"
        if digest!=data["checkpoint_sha256"] or data["manifest_sha256"]!=file_sha256(manifest):
            raise ValueError(f"{name}: unexpected model or manifest")
        if name=="selected":
            config=data["config"]
            continue
        if data["config"]!=config:
            raise ValueError("Test config differs from validation")
        counts=read_json(root/name/"confusion_changes.json")
        if counts["checkpoint_sha256"]!=digest or counts["manifest_sha256"]!=data["manifest_sha256"]:
            raise ValueError("Inconsistent transition audit")
        base,final=data["original"],data["final"]
        tests=dict(half=final["confused"]*2<=base["confused"],
                   uncovered=final["uncovered"]<base["uncovered"],
                   target=final["target"]["f1_exact"]>base["target"]["f1_exact"],
                   holes=all(final["holes"][m]>=base["holes"][m] for m in ("f1_50","f1_exact")))
        if tests!=data["checks"] or any(counts["totals"][k]!=data[k]["confused"]
                                       for k in ("original","step","final")):
            raise ValueError("Inconsistent release checks")
        checks[name]=tests
        reports[name]=dict(parts=data["parts"],baseline=base["confused"],limit=base["confused"]//2,
                           observed=final["confused"],reduction=1-final["confused"]/base["confused"],
                           changes=counts["transitions"]["original"])
    controls=read_json(folder/"controls.json")
    smoke=read_json(folder/"industrial_smoke.json")
    if any(row["checkpoint_sha256"]!=digest for row in (controls,smoke)):
        raise ValueError("Control checkpoint mismatch")
    controls_ok=controls["correct"]==len(controls["rows"])==44
    runtime_ok=smoke["passed"]==len(smoke["records"])==120
    result=dict(checkpoint_sha256=digest,overlap=overlap,public_tests=reports,checks=checks,
                controls=controls_ok,runtime_passed=smoke["passed"],runtime_complete=runtime_ok,
                industrial_accuracy="unverified",
                public_targets_met=all(all(v.values()) for v in checks.values()),default_changed=False)
    if args.exe:
        result["desktop"]=verify_worker(args.exe,folder,root/"holdout/steps",digest)
    save_json(root/"verification.json",result)
    print(result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous",type=Path,default=ROOT/"outputs/feature_candidates_20261223/holdout/manifest.json")
    parser.add_argument("--exe",type=Path)
    verify(parser.parse_args())
