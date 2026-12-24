"""Turn locally generated, trusted CAD coupon caches into numeric learning examples."""
import argparse
from collections import Counter
import gzip
from pathlib import Path
import pickle
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
import numpy as np
from src.instances.plate_graph import PlateGraph
from src.instances.plate_features import class_evidence, propose_links
from src.instances.plate_network import ContourPrior


def frozen_state():
    from src.desktop.engine import checkpoint
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        data=torch.load(checkpoint("candidates"),map_location="cpu",weights_only=True)
    return {k.removeprefix("outline_heads."):v for k,v in data["model_state_dict"].items()
            if k.startswith("outline_heads.")}


def class_samples(prior):
    def generate(g,owners,labels):
        groups=[{f for f,k in enumerate(owners) if k==i} for i in range(1,len(labels))]
        for (record,_),label in zip(class_evidence(g,groups,prior(g,groups).tolist()),labels[1:],strict=True):
            yield record,label
    return generate


def read_coupon(path):
    with gzip.open(path,"rb") as stream:
        d=pickle.load(stream)
    return PlateGraph.from_solid(d["raw"]),d["owners"],d["labels"]


def link_samples(g, owners, labels,context=True):
    patches,pairs=propose_links(g,context=context)
    if {i for i,o in enumerate(owners) if not o}!=g.stock:
        raise ValueError("stock")
    ids=[]
    for p in patches:
        target={owners[f] for f in p.faces}
        if len(target)!=1:
            raise ValueError("mixed")
        ids.append(target.pop())
    for i,j,features in pairs:
        yield features,int(ids[i]==ids[j])


def extract(source,split,dest,sample=link_samples,limit=24):
    seen=Counter()
    X,Y,origin=[],[],[]
    names=None
    for path in sorted((source/split).glob("*.pkl.gz")):
        with gzip.open(path,"rb") as stream:
            data=pickle.load(stream)
        if data["seed"]%100>=limit:
            continue
        g=PlateGraph.from_solid(data["raw"])
        owners,labels=data["owners"],data["labels"]
        try:
            records=list(sample(g,owners,labels))
        except ValueError as ex:
            if str(ex) not in ("stock","mixed"):
                raise
            seen[str(ex)]+=1
            continue
        seen["used"]+=1
        for features,y in records:
            if names is None:
                names=list(features)
            assert names==list(features)
            X.append(list(features.values()))
            Y.append(y)
            origin.append(data["seed"])
    if not X:
        raise ValueError(f"No data in {source/split}")
    dest.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dest/(split+".npz"),X=np.asarray(X,dtype=np.float32),y=Y,names=names,origin=origin)
    print(split,seen,len(Y),Counter(Y),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("--head",choices=("link","link2","class","link3","class2"),default="link")
    args=parser.parse_args()
    base=args.base
    torch.set_num_threads(1)
    from functools import partial
    sample=(class_samples(ContourPrior(frozen_state())) if args.head.startswith("class")
            else partial(link_samples,context=args.head=="link3"))
    limit={"link":14,"link2":20,"class":20,"link3":24,"class2":24}[args.head]
    for split in ("train","dev"):
        extract(base/"coupons",split,base/(args.head+"_data"),sample,limit)
