"""Replay locked candidate decisions and retain posteriors for profile validation."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
from src.checkpoints import (FEATURE_CANDIDATE_CHECKPOINT, FEATURE_CANDIDATE_SHA256,
                             DEFAULT_UNIFIED_CHECKPOINT_SHA256)
from src.instances.data import file_sha256
from src.instances.model import InstanceRecognizer
from src.instances.decoding import decode_predictions
from src.instances.feature_candidates import score_masks,decide
from src.instances.training import save_json,read_manifest
from scripts.evaluate_feature_candidates import canonical,metrics,audit
from collections import Counter, defaultdict


def records_for(root,split):
    if split in ("frozen","replay"):
        manifest=ROOT/"data/MFInstSeg_frozen/manifest.json"
        inputs=ROOT/"outputs/feature_candidates_20261223"/("val" if split=="frozen" else "test")
    else:
        manifest=root/split/"manifest.json"
        inputs=root/("validation" if split=="dev" else "independent")
    items=read_manifest(manifest)["splits"]["val" if split in ("frozen","dev") else "test"]
    return {i["part_id"]:i for i in items},inputs,file_sha256(manifest)


def candidate_model():
    path=ROOT/FEATURE_CANDIDATE_CHECKPOINT
    if file_sha256(path)!=FEATURE_CANDIDATE_SHA256:
        raise ValueError("Pinned candidate checkpoint mismatch")
    state=torch.load(path,map_location="cpu",weights_only=False)
    model=InstanceRecognizer(**state["model_config"])
    model.load_state_dict(state["model_state_dict"],strict=True)
    return model.eval()


@torch.no_grad()
def replay(root,split):
    torch.set_num_threads(1)
    model=candidate_model()
    cfg=model.config["candidate_refiner"]
    records,inputs,digest=records_for(root,split)
    identity={"step":file_sha256(ROOT/"outputs/step_completion_20261214/step_completion.pt"),
              "original":DEFAULT_UNIFIED_CHECKPOINT_SHA256}
    dest=root/("prior_"+split)
    dest.mkdir(parents=True,exist_ok=True)
    runs={k:[] for k in ("original","step","candidates")}
    evidence=[]
    coverage=defaultdict(Counter)
    for name,r in records.items():
        part=torch.load(inputs/(name+".pt"),map_location="cpu",weights_only=True)
        if part["record"]!=r or part["models"]!=identity:
            raise ValueError(f"{name} invalid record for frozen models")
        groups={k:[] for k in runs}
        scopes=[]
        proposals=[]
        for scope in part["scopes"]:
            out=scope["step"]
            original=decode_predictions(scope["original"],"unified")
            initial=decode_predictions(out,"unified")
            rows=score_masks(model.candidate_heads,scope["prep"],scope["graph"],out,initial,model.outline_heads)
            final,_=decide(initial,rows,len(out["mask_logits"]),cfg)
            proposals.extend({scope["ids"][i] for i in x["face_ids"]} for x in rows if x["independent"])
            for k,objs in zip(groups,(original,initial,final)):
                groups[k].extend(canonical(objs,scope))
            by_mask={frozenset(x["face_ids"]):x for x in rows}
            features=[by_mask[frozenset(p["face_ids"])] for p in final]
            accepted={frozenset(p["face_ids"]) for p in final}
            features.extend(dict(face_ids=row["face_ids"],origins=row["origins"],independent=True)
                            for key,row in by_mask.items() if row["independent"] and key not in accepted)
            scopes.append(dict(ids=scope["ids"],solid_id=scope["solid_id"],final=final,features=features))
        audit(proposals,groups["step"],part["truth"],coverage)
        for k,items in groups.items():
            runs[k].append(dict(part_id=name,predictions=items,ground_truth=part["truth"]))
        evidence.append(dict(part_id=name,scopes=scopes,truth=part["truth"]))
        if len(evidence)%200==0:
            print(split,len(evidence),flush=True)
    summary=dict(split=split,manifest_sha256=digest,checkpoint_sha256=FEATURE_CANDIDATE_SHA256,
                 parts=len(records),models=identity)
    torch.save(dict(source=summary.copy(),parts=evidence),dest/"base.pt")
    summary.update(base_sha256=file_sha256(dest/"base.pt"),coverage=coverage)
    for key,parts in runs.items():
        entry,cases,counts=metrics(parts,records)
        summary[key]=entry
        print(key,entry.get("confused",0),entry.get("correct_faces_wrong_class",0),entry["uncovered"],
              entry["target"]["f1_exact"],entry["holes"]["f1_exact"],flush=True)
        save_json(dest/(key+"_cases.json"),cases)
        save_json(dest/(key+"_counts.json"),counts.tolist())
    save_json(dest/"summary.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--split",choices=("dev","frozen","replay","holdout"),default="dev")
    p.add_argument("--lock",type=Path)
    a=p.parse_args()
    if a.split in ("replay","holdout") and not a.lock:
        p.error("Freeze a deployment checkpoint before test replay")
    if a.lock:
        from scripts.evaluate_profile_candidates import locked
        locked(a.lock,a.root,a.split)
    replay(a.root,a.split)
