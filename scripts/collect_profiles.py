"""Cache invariant descriptors of annotated instances in the official train split only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
from src.instances.profile_features import VERSION, profile_features


def fingerprint():
    return hashlib.sha256((ROOT/"src/instances/profile_features.py").read_bytes()).hexdigest()


def observations(data):
    for i,name in enumerate(data["names"]):
        a,b = data["face_ptr"][i:i+2]
        c,d = data["edge_ptr"][i:i+2]
        yield str(name), str(data["digests"][i]), data["faces"][a:b], data["edges"][c:d], slice(a,b)


def process(args):
    path,dest,code,identities = args
    with np.load(path,allow_pickle=False) as src:
        data = dict(src)
    if list(zip(data["names"],data["digests"])) != identities:
        raise ValueError(f"{path} training identities changed")
    source = hashlib.sha256(path.read_bytes()).hexdigest()
    if dest.exists():
        with np.load(dest,allow_pickle=False) as z:
            if str(z["code"]) != code or str(z["source"]) != source:
                raise ValueError(f"{dest} descriptor changed. Use a new folder")
            return len(identities),len(z["y"]),json.loads(str(z["excluded"]))
    rows,targets,owner=[],[],[]
    excluded = json.loads(str(data.get("excluded","{}")))
    for idx,(name,_,f,e,sl) in enumerate(observations(data)):
        groups = data["owner"][sl]
        labels = data["labels"][sl]
        if name in excluded:
            if (groups != -2).any():
                raise ValueError(f"{name} incomplete quarantine")
            continue
        if not (groups >= 0).any():
            excluded[name]="No foreground instance"
            continue
        masks = np.arange(groups.max()+1)[:,None] == groups
        y = labels[masks.argmax(1)]
        if (y < 0).any() or (y >= 24).any() or (masks & (labels != y[:,None])).any():
            raise ValueError(f"{name}: inconsistent mask classes")
        rows.append(profile_features(f,e,masks))
        targets.append(y)
        owner.extend([idx]*len(y))
    tmp=dest.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez(stream,x=np.vstack(rows),y=np.concatenate(targets),part=owner,
                 names=data["names"],source=source,code=code,version=VERSION,
                 excluded=json.dumps(excluded,sort_keys=True))
    tmp.replace(dest)
    return len(identities),len(owner),excluded


def collect(args):
    records=json.loads((args.root/"train_manifest.json").read_text(encoding="utf-8"))["train"]
    dest=args.root/args.folder
    dest.mkdir(exist_ok=True,parents=True)
    jobs=[]
    code=fingerprint()
    for i in range(0,len(records),args.batch):
        if args.limit and len(jobs)>=args.limit:
            break
        path=args.root/"shapes/train"/f"{i:05d}.npz"
        if not path.exists():
            raise ValueError(f"Missing observation chunk {path}")
        ids=[(row["part_id"],row["step_sha256"]) for row in records[i:i+args.batch]]
        jobs.append((path,dest/path.name,code,ids))
    total=instances=0
    excluded={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,(n,m,rejected) in enumerate(pool.map(process,jobs)):
            total+=n
            instances+=m
            excluded.update(rejected)
            if (i+1)%25==0 or i+1==len(jobs):
                print("train",total,"excluded",len(excluded),"instances",instances,flush=True)
    report=dict(version=VERSION,code=code,parts=total-len(excluded),instances=instances,
                excluded=excluded,files=[p.name for p,_,_,_ in jobs],
                manifest=hashlib.sha256((args.root/"train_manifest.json").read_bytes()).hexdigest())
    (dest/"training.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--limit",type=int)
    p.add_argument("--folder",default="profiles")
    p.add_argument("--batch",type=int,default=100)
    collect(p.parse_args())
