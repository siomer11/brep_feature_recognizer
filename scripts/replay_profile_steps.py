"""Verify every acceptance prediction by reading each original STEP without caches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
import numpy as np
from src.inference import create_inference_engine
from src.desktop.engine import checkpoint
from src.instances.data import file_sha256, read_label_record, validate_labels
from src.instances.training import save_json
from scripts.probe_feature_candidates import audit


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def init(path,device):
    global engine
    torch.set_num_threads(1)
    engine=create_inference_engine(path,device,"unified",assembly_scope="solid")


def signature(items,truth=False):
    if truth:
        return sorted((int(x["class_id"]),tuple(sorted(x["face_ids"]))) for x in items)
    return sorted((x["solid_id"],x["class_id"],tuple(sorted(x["face_ids"]))) for x in items)


def predict(step):
    # The worker receives only one STEP path. No labels or expected results.
    result=engine.infer_part(step)
    candidates=audit(result)
    rows=result["instances"]
    current=signature(rows)
    owners={f:x["instance_id"] for x in rows for f in x["face_ids"]}
    for index,face in enumerate(result["per_face"]):
        if face["face_id"]!=index or owners.get(index)!=face["instance_id"]:
            raise ValueError(f"{step}: face ownership disagrees with instance list")
    return dict(sha256=result["part_sha256"],faces=result["num_faces"],instances=len(rows),
                branch=result["profile_route"]["branch"],elapsed_ms=round(result["elapsed_ms"],3),
                signature=current,candidates=candidates,
                warnings=[sorted(x["face_ids"]) for x in rows if x.get("profile_review",{}).get("needs_review")])


def verify(pool,root,dataset,device):
    source=root/dataset
    manifest=(root/"holdout/manifest.json" if dataset=="acceptance" else
              ROOT/"data/MFInstSeg_frozen/manifest.json" if dataset=="replay" else root/"dev/manifest.json")
    split="val" if dataset=="selected" else "test"
    db=read(manifest)
    records=db["splits"][split]
    base=manifest.parent/db.get("path_base",".")
    summary=read(source/"summary.json")
    expected=read(source/"parts.json")
    if (summary["manifest_sha256"]!=file_sha256(manifest) or
        summary["checkpoint_sha256"]!=file_sha256(checkpoint("profiles")) or
        [r["part_id"] for r in records]!=[p["part_id"] for p in expected]):
        raise ValueError("Frozen sources do not match")
    rows=[]
    matched=0
    actions=Counter()
    for part,record,actual in zip(expected,records,pool.map(predict,(base/r["step_path"] for r in records))):
        name=record["part_id"]
        actual["part_id"]=name
        label=base/record["label_path"]
        if (file_sha256(label)!=record["label_sha256"] or actual["sha256"]!=record["step_sha256"]
            or actual["faces"]!=record["num_faces"]):
            raise ValueError(f"{name}: mismatched STEP or label file")
        truth=validate_labels(read_label_record(label,name),actual["faces"])["instances"]
        if signature(truth,True)!=signature(part["ground_truth"],True):
            raise ValueError(f"{name}: mismatched truth")
        found=actual.pop("signature")
        wanted=signature(part["predictions"])
        if found==wanted and actual["branch"]=="general":
            matched+=1
        else:
            actual.update(expected=wanted,predicted=found)
            print("difference",name,actual["branch"],flush=True)
        actions[actual["branch"]]+=1
        rows.append(actual)
        if len(rows)%100==0 or len(rows)==len(records):
            print(dataset,len(rows),matched,flush=True)
            data=dict(checkpoint_sha256=summary["checkpoint_sha256"],manifest_sha256=summary["manifest_sha256"],
                      seen=len(rows),matches=matched,branches=actions,device=device,
                      median_ms=float(np.median([x["elapsed_ms"] for x in rows])),parts=rows)
            save_json(source/f"live_step_{device}.json",data)
    return matched==len(records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--datasets",nargs="+",choices=["acceptance","replay","selected"],default=["acceptance","replay"])
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(checkpoint("profiles"),args.device)) as pool:
        outcome=[verify(pool,args.root,dataset,args.device) for dataset in args.datasets]
    if not all(outcome):
        raise SystemExit(1)
