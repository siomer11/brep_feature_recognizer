"""Run plate stage ablations on a single STEP without reading annotations."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
from scripts.plate_training_data import frozen_state
from src.instances.plate_features import associate, propose_links, class_evidence
from src.instances.plate_graph import PlateGraph, PlateGeometryError
from src.instances.plate_network import Panel, ContourPrior
from src.instances.candidate_review import label


def parse_step(step):
    from src.parsing.step_parser import STEPParser
    from src.holes.solids import partition_solids
    from src.instances.data import validate_face_order
    p=STEPParser(heal_topology=False).parse(step)
    validate_face_order(p)
    regions,ownership=partition_solids(p)
    if len(regions)!=1 or None in ownership:
        raise PlateGeometryError("A single solid with canonical face order is required")
    return PlateGraph.from_solid(p)


def load(path):
    return torch.load(path,weights_only=True,map_location="cpu")


def run(g,sha,base,stages,check_cache=False):
    from src.instances.plate_review import PLATE_FAMILY, PLATE_NAMES, PlateRecognizer
    patches,pairs=propose_links(g,context=False)
    prior=ContourPrior(frozen_state())
    for tag in stages:
        directory=base/tag
        directory.mkdir(parents=True,exist_ok=True)
        if tag=="08_bridge":
            recognizer=PlateRecognizer(load(base/"model"/"plate_v1.pt"))
            items,_=recognizer.predict(g)
            data=dict(instances=items,part_sha256=sha,num_faces=g.raw.num_faces)
            (directory/"prediction.json").write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),
                                                     encoding="utf-8")
            print(tag,len(items),flush=True)
            continue
        if tag=="04_depth":
            prob=[0.]*len(pairs)
            threshold=1.
        else:
            link=Panel(load(base/"model"/("links.pt" if tag=="05_links" else "links_v2.pt")))
            prob=link.predict([pair[-1] for pair in pairs])[:,0].tolist()
            threshold=link.threshold
        grouped=list(associate(patches,pairs,prob,threshold))
        groups=[f for f,idx in grouped]
        frozen=prior(g,groups)
        if check_cache:
            d=load(base/"baseline"/"inputs.pt")
            assert d["sha256"]==sha
            torch.testing.assert_close(frozen,prior(g,groups,(d["p"],d["g"])),rtol=1.e-5,atol=1.e-5)
        items=[]
        for (faces,ids),row in zip(grouped,frozen):
            accepted=[dict(a=i,b=j,score=pr) for (i,j,_),pr in zip(pairs,prob)
                      if i in ids and j in ids and pr>=threshold]
            items.append(dict(class_id=int(row.argmax()),face_ids=sorted(faces),class_cn=label(int(row.argmax())),
                              score=float(row.max()),plate_evidence=dict(patches=ids,links=accepted)))
        if tag=="07_review":
            review=Panel(load(base/"model"/"class.pt"))
            features=list(class_evidence(g,groups,frozen.tolist()))
            post=review.predict([x for x,m in features])
            for item,row,(_,measures) in zip(items,post,features):
                name=review.labels[int(row.argmax())]
                item["plate_evidence"].update(prior=item["class_cn"],prior_score=item["score"],measures=measures)
                item.update(class_cn=name,class_id=PLATE_NAMES.index(name),plate_label=name,family=PLATE_FAMILY[name],
                            score=float(row.max()))
        data=dict(instances=items,part_sha256=sha,num_faces=g.raw.num_faces)
        (directory/"prediction.json").write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),
                                                 encoding="utf-8")
        print(tag,len(items),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",type=Path)
    p.add_argument("base",type=Path)
    p.add_argument("--check-cache",action="store_true")
    stages=["04_depth","05_links","06_context","07_review","08_bridge"]
    p.add_argument("--stages",nargs="+",choices=stages,default=stages)
    args=p.parse_args()
    torch.set_num_threads(3)
    run(parse_step(args.step),hashlib.sha256(args.step.read_bytes()).hexdigest(),args.base,args.stages,args.check_cache)
