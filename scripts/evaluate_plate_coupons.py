"""Evaluate the frozen end-to-end plate recognizer, including stock and grouping errors."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
from src.instances.plate_graph import PlateGraph
from src.instances.plate_review import PlateRecognizer, PLATE_FAMILY


def audit(rows,labels,owners):
    masks=[frozenset(r["face_ids"]) for r in rows]
    claimed=set().union(*masks)
    if len(claimed)!=sum(map(len,masks)) or not claimed<=set(range(len(owners))) or not all(masks):
        raise ValueError("Invalid prediction")
    truth=[frozenset(i for i,o in enumerate(owners) if o==k) for k in range(1,len(labels))]
    mapping={faces:item for faces,item in zip(masks,rows)}
    counts=Counter(parts=1,truth=len(truth),predicted=len(masks),faces=len(owners),
                   stock_fp=sum(owners[i]==0 for i in claimed),
                   missed_faces=sum(o>0 and i not in claimed for i,o in enumerate(owners)),
                   merged=sum(len({owners[f] for f in faces}-{0})>1 for faces in masks),
                   flagged=sum(r.get("plate_evidence",{}).get("needs_review",False) for r in rows))
    classes=defaultdict(Counter)
    details=[]
    for row in rows:
        classes[row["plate_label"]]["predicted"]+=1
    for faces,kind in zip(truth,labels[1:],strict=True):
        item=mapping.get(faces)
        name=item["plate_label"] if item else None
        stats=Counter(truth=1,matched=int(name==kind))
        counts["mask"]+=int(item is not None)
        counts["family"]+=int(PLATE_FAMILY.get(name)==PLATE_FAMILY[kind])
        counts["matched"]+=stats["matched"]
        classes[kind].update(stats)
        if name!=kind:
            overlap=[(r["plate_label"],len(faces & m),len(m)) for m,r in zip(masks,rows) if faces&m]
            counts["split"]+=len(overlap)>1
            counts["missed"]+=not overlap
            details.append(dict(truth=kind,face_ids=sorted(faces),predicted=name,overlap=overlap))
    counts["perfect_parts"]=int(not details and len(masks)==len(truth))
    return counts,classes,details


def evaluate(model,source,split,dest):
    torch.set_num_threads(1)
    net=PlateRecognizer(torch.load(model,weights_only=True,map_location="cpu"))
    by_class,by_recipe=defaultdict(Counter),defaultdict(Counter)
    total=Counter()
    failures=[]
    used=set()
    files=sorted((source/split).glob("*.pkl.gz"))
    if not files:
        raise ValueError("Missing coupon split")
    for path in files:
        # Only read trusted local caches produced by build_plate_coupons.py.
        with gzip.open(path,"rb") as stream:
            d=pickle.load(stream)
        if d["seed"] in used or d["seed"]//10000!={"dev":2027,"test":2028}[split]:
            raise ValueError("Overlapping train/development or duplicate seeds")
        used.add(d["seed"])
        rows,_=net.predict(PlateGraph.from_solid(d["raw"]))
        counts,classes,errors=audit(rows,d["labels"],d["owners"])
        total.update(counts)
        by_recipe[d["recipe"]].update(counts)
        for k,r in classes.items():
            by_class[k].update(r)
        if not counts["perfect_parts"]:
            failures.append(dict(recipe=d["recipe"],seed=d["seed"],errors=errors,counts=counts))
    stats={key+"_f1":2*total[key]/(total["predicted"]+total["truth"])
           for key in ["mask","family","matched"]}
    report=dict(checkpoint_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),split=split,
                seed_range=[min(used),max(used)],total=total,metrics=stats,classes=by_class,recipes=by_recipe,
                failures=failures)
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    print(total,stats,len(failures),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--split",choices=("dev","test"),default="test")
    evaluate(**vars(p.parse_args()))
