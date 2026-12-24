"""Visualize intact-mask corrections and compare mask safeguards on validation only."""
import argparse
from itertools import product
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch
from scripts.profile_validation import load_heads,validation_data,summary,posterior,baseline
from src.instances.profile_review import decisions
from src.instances.training import save_json
from src.holes.crosswalk import HOLE_PARENT_IDS


def views(root,split,data,result,output):
    records,prior=baseline(root,split)
    before=data["q"]
    sets={k:[] for k in ("fixed","lost","remaining")}
    for i,(truth,pred,old) in enumerate(zip(data["y"],result,before)):
        if truth<0 or (truth==pred==old):
            continue
        if truth in HOLE_PARENT_IDS and pred in HOLE_PARENT_IDS and old in HOLE_PARENT_IDS:
            continue
        mask=list(map(int,data["faces"][i].split(",")))
        name=str(data["part"][i])
        gt=prior[name]["truth"]
        best=max((len(set(mask)&set(g["face_ids"]))/len(set(mask)|set(g["face_ids"])),k)
                 for k,g in enumerate(gt) if g["class_id"]==truth)
        if abs(data["iou"][i]-best[0])>1.e-6:
            raise ValueError(f"{name} inconsistent matched mask")
        items=[]
        if pred==truth:
            items.append(("fixed",old))
        else:
            if old==truth:
                items.append(("lost",pred))
            items.append(("remaining",pred))
        for kind,index in items:
            sets[kind].append(dict(part_id=name,ground_truth=[gt[best[1]]],
                  predictions=[dict(class_id=int(index),face_ids=mask)],
                  events=[dict(kind="confusion",pred_indices=[0],gt_indices=[0],iou=best[0])]))
    for key,rows in sets.items():
        save_json(output/(key+".json"),rows)


def evaluate(root,folder,seeds,split,selected,save_views=True):
    torch.set_num_threads(1)
    data=validation_data(root,split)
    heads,meta=load_heads(folder,seeds)
    output=folder/split
    output.mkdir(exist_ok=True,parents=True)
    probability=posterior(heads,data["x"])
    np.save(output/"posterior.npy",probability)
    base=data["q"]
    def result(cfg):
        return decisions(base,probability,data["score"],data["sem"],cfg)
    variants=[]
    for accept,support,reject in product((.75,.8,.85,.9,.95,.975,.99),(.005,.02,.05,.1),(.7,.95,.99)):
        cfg=dict(accept=accept,support=support,reject=reject,consensus=.3)
        variants.append(dict(config=cfg,**summary(data,result(cfg))))
    final=result(selected)
    report=dict(meta=meta,config=selected,prior=summary(data,base),
                unfiltered=summary(data,result(dict(accept=0.,support=0.,reject=1.,consensus=0.))),
                selected=summary(data,final),trials=variants)
    print(split,report["prior"],report["unfiltered"],report["selected"],flush=True)
    save_json(output/"summary.json",report)
    if save_views:
        views(root,split,data,final,output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("--split",nargs="+",default=["frozen","dev"],choices=["dev","frozen"])
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--accept",type=float,default=.9)
    p.add_argument("--support",type=float,default=.02)
    p.add_argument("--reject",type=float,default=.99)
    p.add_argument("--consensus",type=float,default=.3)
    p.add_argument("--no-views",action="store_true")
    args=p.parse_args()
    for split in args.split:
        cfg={k:getattr(args,k) for k in ("accept","support","reject","consensus")}
        evaluate(args.root,args.folder,args.seeds,split,cfg,not args.no_views)
