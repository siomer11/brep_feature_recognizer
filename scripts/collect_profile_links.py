"""Collect supervised per-solid graphs from a validated official train manifest."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
from src.instances.profile_links import LINK_VERSION,link_features
from scripts.collect_profiles import observations
from src.instances.data import file_sha256


def code_hash():
    digest=sha256()
    for module in ("profile_features","profile_links","profile_geometry"):
        digest.update((ROOT/"src/instances"/(module+".py")).read_bytes())
    return digest.hexdigest()


def job(args):
    src,dest,identity,code,excluded=args
    digest=file_sha256(src)
    if dest.exists():
        with np.load(dest,allow_pickle=False) as z:
            if str(z["code"])!=code or str(z["source"])!=digest or list(z["names"])!=[
                    name for name,_ in identity if name not in excluded]:
                raise ValueError(f"{dest} stale link cache")
            return len(z["names"]),int(z["sizes"].sum())
    with np.load(src,allow_pickle=False) as z:
        data=dict(z)
    if list(zip(data["names"],data["digests"]))!=identity:
        raise ValueError(f"{src} does not match the official training subset")
    nodes,relations,labels,owners=[],[],[],[]
    names=[]
    for name,_,faces,edges,sl in observations(data):
        if name in excluded:
            continue
        x,p=link_features(faces,edges)
        y,groups=data["labels"][sl],data["owner"][sl]
        if (y<0).any() or ((groups>=0)!=(y!=24)).any():
            raise ValueError(f"{name} invalid foreground membership")
        nodes.append(x)
        relations.append(p.reshape(-1,p.shape[-1]))
        names.append(name)
        labels.append(y)
        owners.append(groups)
    tmp=dest.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez(stream,names=names,sizes=np.array(list(map(len,nodes))),
                 x=np.vstack(nodes),p=np.vstack(relations),labels=np.concatenate(labels),
                 groups=np.concatenate(owners),source=digest,code=code)
    tmp.replace(dest)
    return len(nodes),sum(map(len,nodes))


def collect(root,workers):
    meta=root/"profiles/training.json"
    rec=json.loads(meta.read_text(encoding="utf-8"))
    path=root/"train_manifest.json"
    if file_sha256(path)!=rec["manifest"]:
        raise ValueError("Training manifest changed")
    records=json.loads(path.read_text(encoding="utf-8"))["train"]
    code=code_hash()
    dest=root/"links"
    dest.mkdir(parents=True,exist_ok=True)
    jobs=[]
    files=rec["files"]
    for i,filename in enumerate(files):
        end=int(Path(files[i+1]).stem) if i+1<len(files) else len(records)
        ids=[(row["part_id"],row["step_sha256"]) for row in records[int(Path(filename).stem):end]]
        jobs.append((root/"shapes/train"/filename,dest/filename,ids,code,set(rec["excluded"])))
    count=faces=0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,(n,m) in enumerate(pool.map(job,jobs)):
            count+=n
            faces+=m
            if (i+1)%50==0 or i+1==len(jobs):
                print("train",count,faces,flush=True)
    if count!=rec["parts"]:
        raise ValueError("Training part counts disagree")
    report=dict(version=LINK_VERSION,code=code,manifest=rec["manifest"],
                training=file_sha256(meta),parts=count,faces=faces,files=files)
    (dest/"training.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args()
    collect(args.root,args.workers)
