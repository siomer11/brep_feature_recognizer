"""Apply successive contour heads to the original VP baseline, without references."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
import numpy as np
from src.instances.profile_geometry import observed_geometry
from src.instances.feature_candidates import score_masks,decide
from src.instances.decoding import decode_predictions
from src.instances.candidate_review import label
from src.instances.data import file_sha256,validate_face_order
from src.instances.profile_review import decisions,posterior,profile_features
from src.instances.training import save_json
from src.parsing.step_parser import STEPParser
from scripts.profile_baselines import candidate_model
from scripts.profile_validation import load_heads
from src.checkpoints import FEATURE_CANDIDATE_SHA256


def run(step,base,root):
    torch.set_num_threads(2)
    raw=STEPParser(heal_topology=False).parse(step)
    validate_face_order(raw)
    old=json.loads((base/"candidates.json").read_text(encoding="utf-8-sig"))
    inputs=torch.load(base/"inputs.pt",map_location="cpu",weights_only=True)
    out=torch.load(base/"candidates.pt",map_location="cpu",weights_only=True)
    sha=file_sha256(step)
    if (sha!=old["part_sha256"] or sha!=inputs["sha256"] or
            old["checkpoint_sha256"]!=FEATURE_CANDIDATE_SHA256):
        raise ValueError("Mismatched STEP or candidate checkpoint")
    model=candidate_model()
    cfg=model.config["candidate_refiner"]
    initial=decode_predictions(out,"unified")
    rows=score_masks(model.candidate_heads,inputs["p"],inputs["g"],out,initial,model.outline_heads)
    final,_=decide(initial,rows,len(out["mask_logits"]),cfg)
    def pair(x):
        return sorted((sorted(p["face_ids"]),p["class_id"]) for p in x)
    if pair(final)!=pair(old["instances"]):
        raise ValueError("Frozen masks changed")
    by_mask={tuple(x["face_ids"]):x for x in rows}
    evidence=[by_mask[tuple(item["face_ids"])] for item in final]
    masks=np.zeros((len(final),raw.num_faces),dtype=bool)
    for k,item in enumerate(final):
        masks[k,item["face_ids"]]=True
    x=profile_features(*observed_geometry(raw),masks)
    before=np.array([item["class_id"] for item in final])
    for folder,seeds in (("pilot",[42]),("trained",[42,43,44])):
        heads,source=load_heads(root/folder,seeds)
        config=json.loads((root/folder/"dev/summary.json").read_text(encoding="utf-8"))["config"]
        scores=posterior(heads,x)
        labels=decisions(before,scores,np.array([e["scores"] for e in evidence]),
                         np.array([e["semantic"] for e in evidence]),config)
        result=[]
        for item,idx,dist in zip(final,labels,scores):
            info=dict(class_id=int(idx),class_cn=label(int(idx)),face_ids=item["face_ids"],
                      score=float(dist[idx] if idx!=item["class_id"] else item["class_score"]),
                      original=item["class_id"],profile=int(dist.argmax()))
            result.append(info)
        print(folder,"changed",int((labels!=before).sum()),flush=True)
        save_json(root/folder/"reference/prediction.json",dict(part_sha256=sha,num_faces=raw.num_faces,
                  checkpoint=source,thresholds=config,instances=result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",type=Path)
    p.add_argument("base",type=Path)
    p.add_argument("root",type=Path)
    args=p.parse_args()
    run(args.step,args.base,args.root)
