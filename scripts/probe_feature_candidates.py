"""Verify the frozen end-to-end candidate checkpoint and the existing step controls."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
from scripts.probe_step_ownership import score
from src.inference import create_inference_engine
from src.instances.data import file_sha256
from src.instances.training import save_json


def audit(result):
    graph=result["semantic_graph"]
    features={f["id"]:f for f in graph["features"]}
    candidates=[f for f in features.values() if f["source"]=="candidate"]
    assert len(candidates)==len(result["feature_candidates"])
    assigned=set()
    for item in result["instances"]:
        assert not assigned.intersection(item["face_ids"])
        assigned.update(item["face_ids"])
        if "candidate_revision" in item and item.get("hole"):
            assert item["hole"]["subtype"]["status"]=="recheck_after_revision"
            assert not item["hole"].get("machining_suggestion")
    for candidate in candidates:
        assert all(result["per_face"][f]["solid_id"]==candidate["solid_id"] for f in candidate["face_ids"])
        for match in candidate["evidence"]["final"]:
            assert set(candidate["face_ids"]).intersection(features["query:"+str(match["instance_id"])]["face_ids"])
    return len(candidates)


def run(args):
    torch.set_num_threads(1)
    model=create_inference_engine(args.checkpoint,args.device,"unified")
    rows=[]
    folders=[ROOT/"outputs"/name/"probes" for name in
             ("step_completion_20261214","step_ownership_20261214","step_contour_20261214/ensemble")]
    original=json.loads((folders[0]/"results.json").read_text(encoding="utf-8"))
    for ref in original["rows"]:
        path=next(folder/ref["file"] for folder in folders if (folder/ref["file"]).is_file())
        if file_sha256(path)!=ref["sha256"]:
            raise ValueError(f"{path}: changed probe")
        result=model.infer_part(path)
        outcome=score(result["instances"],[(c,ids) for c,ids in ref["targets"]])
        rows.append(dict(file=path.name,family=ref["family"],candidates=audit(result),**outcome))
    output=args.checkpoint.parent/"controls.json"
    save_json(output,dict(checkpoint_sha256=file_sha256(args.checkpoint),rows=rows,
                          correct=sum(int(row["correct"]) for row in rows)))
    print("controls",len(rows),"errors",[r["file"] for r in rows if not r["correct"]])
    for name in args.examples:
        path=ROOT/"data/MFInstSeg_frozen/steps"/(name+".step")
        result=model.infer_part(path,diagnostics=True,include_mesh=True)
        print(name,audit(result),[(i["class_id"],i["face_ids"]) for i in result["instances"]])
        save_json(output.parent/(name+".json"), result)
    if args.compare:
        comparisons = []
        holdout = args.manifest or output.parent.parent/"holdout/manifest.json"
        for folder, manifest in (("replay", ROOT/"data/MFInstSeg_frozen/manifest.json"),
                                 ("acceptance", holdout)):
            reports = output.parent.parent/folder
            changes = json.loads((reports/"changes.json").read_text(encoding="utf-8"))
            summary = json.loads((reports/"summary.json").read_text(encoding="utf-8"))
            if summary["checkpoint_sha256"] != file_sha256(args.checkpoint):
                raise ValueError("Comparison report is for a different checkpoint")
            if summary["manifest_sha256"] != file_sha256(manifest):
                raise ValueError("Comparison report is for a different split")
            data = json.loads(manifest.read_text(encoding="utf-8-sig"))
            base = manifest.parent / data.get("path_base", ".")
            files = {r["part_id"]:r for r in data["splits"]["test"]}
            seen = set()
            for record in changes:
                actions = {i["revision"]["action"] for i in record["final"] if i.get("revision")}
                if actions <= seen:
                    continue
                name = record["part_id"]
                step = base/files[name]["step_path"]
                if file_sha256(step) != files[name]["step_sha256"]:
                    raise ValueError(f"{name}: STEP file changed")
                result = model.infer_part(step,diagnostics=True,include_mesh=True)
                audit(result)
                def signature(rows):
                    return sorted((i["solid_id"],i["class_id"],sorted(i["face_ids"])) for i in rows)
                if signature(record["final"]) != signature(result["instances"]):
                    raise ValueError(f"{name}: cached and actual inference differ")
                comparisons.append(dict(part=name,split=folder,actions=sorted(actions),
                                        fixed=record["fixed"],regressed=record["regressed"]))
                save_json(output.parent/(name+".json"), result)
                seen.update(actions)
        print("verified changed parts",len(comparisons))
        save_json(output.parent/"parity.json",comparisons)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--device",default="cpu")
    p.add_argument("--manifest",type=Path)
    p.add_argument("--compare",action="store_true",help="Compare direct STEP inference with cached test decisions")
    p.add_argument("--examples",nargs="*",default=["20221121_154648_21083","20221123_142528_6311",
                                                   "20221124_154714_51","20221121_154648_15014"])
    run(p.parse_args())
