"""Mask-preserving profile ablations on official validation data only."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
import numpy as np
from src.instances.profile_geometry import local_geometry
from src.instances.profile_features import profile_features,VERSION
from src.instances.profile_review import ProfileHead,posterior
from src.instances.metrics import evaluate_instances
from src.instances.data import file_sha256
from src.holes.crosswalk import HOLE_PARENT_IDS
from src.checkpoints import FEATURE_CANDIDATE_SHA256
from scripts.collect_profiles import observations,fingerprint
from scripts.profile_baselines import records_for


def shapes(root,split,records):
    name="frozen" if split=="replay" else split
    seen=set()
    for path in sorted((root/"shapes"/name).glob("*.npz")):
        with np.load(path,allow_pickle=False) as z:
            data=dict(z)
        for key,digest,faces,edges,_ in observations(data):
            if key not in records:
                continue
            if key in seen or digest!=records[key]["step_sha256"] or len(faces)!=records[key]["num_faces"]:
                raise ValueError(f"{key} invalid profile geometry")
            seen.add(key)
            yield key,faces,edges
    if seen!=records.keys():
        raise ValueError("Incomplete observation archive")


def baseline(root,split):
    records,_,digest=records_for(root,split)
    prior=torch.load(root/("prior_"+split)/"base.pt",map_location="cpu",weights_only=True)
    metadata=prior["source"]
    if (metadata["split"]!=split or metadata["manifest_sha256"]!=digest or
            metadata["checkpoint_sha256"]!=FEATURE_CANDIDATE_SHA256 or
            list(records)!=[x["part_id"] for x in prior["parts"]]):
        raise ValueError("Stale baseline")
    return records,{x["part_id"]:x for x in prior["parts"]}


def descriptors(faces,edges,scope,items):
    f,e=local_geometry(faces[scope["ids"]],edges)
    masks=np.zeros((len(items),len(f)),dtype=bool)
    for k,item in enumerate(items):
        masks[k,item["face_ids"]]=True
    return profile_features(f,e,masks)


def validation(root,split):
    if split not in ("dev","frozen"):
        raise ValueError("No tuning outside validation")
    torch.set_num_threads(1)
    records,prior=baseline(root,split)
    rows=[]
    for name,f,e in shapes(root,split,records):
        part=prior[name]
        gt=part["truth"]
        guesses=[]
        features=[]
        for scope in part["scopes"]:
            items=scope["final"]
            if not items:
                continue
            xs=descriptors(f,e,scope,items)
            for x,item,ev in zip(xs,items,scope["features"]):
                mask=[scope["ids"][i] for i in item["face_ids"]]
                guesses.append(dict(face_ids=mask,class_id=0))
                features.append(dict(part=name,faces=",".join(map(str,mask)),x=x,score=ev["scores"],
                                     sem=ev["semantic"],outline=ev["outline"],q=item["class_id"],
                                     prob=item["class_score"],mask=item["mask_score"]))
        matches=evaluate_instances(guesses,[dict(item,class_id=0) for item in gt],len(f),
                                   thresholds=(.5,),include_per_class=False)["thresholds"]["0.5"]["matches"]
        lookup={m["pred_index"]:m for m in matches}
        for i,row in enumerate(features):
            m=lookup.get(i)
            rows.append(dict(row,y=-1 if not m else gt[m["gt_index"]]["class_id"],
                             iou=m["iou"] if m else 0))
    path=root/("prior_"+split)
    values={k:np.asarray([row[k] for row in rows]) for k in rows[0]}
    np.savez(path/"profiles.npz",**values,code=fingerprint(),source=file_sha256(path/"base.pt"))
    print(split,len(values["x"]),summary(values,values["q"]),flush=True)
    return values


def summary(data,result):
    y=data["y"]
    exact=data["iou"]==1
    change=result!=data["q"]
    hole=np.isin(y,tuple(HOLE_PARENT_IDS))
    either=(~hole|~np.isin(result,tuple(HOLE_PARENT_IDS))) & (y>=0)
    wrong=(y!=result)&either
    return dict(changed=int(change.sum()),confused=int(wrong.sum()),exact_wrong=int((exact&wrong).sum()),
                exact_fixed=int((change&exact&(y==result)).sum()),
                exact_lost=int((change&exact&(y==data["q"])).sum()),
                hole_wrong=int(((y!=result)&hole&exact).sum()))


def validation_data(root,split):
    if split not in ("dev","frozen"):
        raise ValueError("Validation only")
    path=root/("prior_"+split)
    with np.load(path/"profiles.npz",allow_pickle=False) as z:
        data=dict(z)
    if str(data["code"])!=fingerprint() or str(data["source"])!=file_sha256(path/"base.pt"):
        raise ValueError("Stale profile rows")
    return data


def load_heads(directory,seeds):
    heads=[]
    hashes=[]
    training=None
    for seed in seeds:
        path=directory/f"head_{seed}.pt"
        payload=torch.load(path,map_location="cpu",weights_only=True)
        if (payload["seed"]!=seed or payload["version"]!=VERSION or
                payload["training"]["code"]!=fingerprint() or
                training and training!=payload["training"]):
            raise ValueError("Incompatible profile head")
        training=payload["training"]
        head=ProfileHead(**payload["spec"])
        head.load_state_dict(payload["state"])
        heads.append(head.eval())
        hashes.append(file_sha256(path))
    return heads,dict(training=training,sha256=hashes,seeds=seeds,spec=payload["spec"],version=VERSION)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--split",nargs="+",default=["frozen","dev"],choices=["dev","frozen"])
    args=p.parse_args()
    for split in args.split:
        validation(args.root,split)
