"""Build small numeric archives of geometry-only observations from official STEP files."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
from src.instances.profile_geometry import observed_geometry
from src.instances.data import validate_labels, validate_face_order
from src.parsing.step_parser import STEPParser

ARCHIVE=ROOT/"data/external_benchmarks/MFInstSeg/data2.zip"


def init():
    global book
    book=zipfile.ZipFile(ARCHIVE)


def chunk(job):
    path,rows=job
    names=[r["part_id"] for r in rows]
    if path.exists():
        with np.load(path,allow_pickle=False) as data:
            if data["names"].tolist()!=names or data["digests"].tolist()!=[r["step_sha256"] for r in rows]:
                raise ValueError(f"{path} identity mismatch")
        return len(rows)
    all_faces,all_edges,truth,owners=[],[],[],[]
    excluded={}
    parser=STEPParser(heal_topology=False)
    with tempfile.TemporaryDirectory() as tmp:
        step=Path(tmp)/"source.step"
        for r in rows:
            name=r["part_id"]
            content=book.read("steps/"+name+".step")
            if hashlib.sha256(content).hexdigest()!=r["step_sha256"]:
                raise ValueError(f"{name} STEP mismatch")
            step.write_bytes(content)
            raw=parser.parse(step)
            validate_face_order(raw)
            faces,edges=observed_geometry(raw)
            all_faces.append(faces)
            all_edges.append(edges)
            # Supervision is loaded only for the official train archive.
            member=r.get("label_path") if "num_faces" not in r else None
            if member:
                obj=json.loads(book.read(member))
                try:
                    labels=validate_labels(obj[0][1] if isinstance(obj,list) else obj,raw.num_faces)
                except ValueError as exc:
                    # Preserve archive order, quarantine the complete training
                    # part and keep the reason. No imputed supervision.
                    excluded[name]=str(exc)
                    owners.append(np.full(raw.num_faces,-2,dtype=np.int32))
                    truth.append(np.full(raw.num_faces,-1,dtype=np.int32))
                    print("Excluded training part",name,exc,flush=True)
                    continue
                ids=np.full(raw.num_faces,-1,dtype=np.int32)
                for k,v in enumerate(labels["instances"]):
                    ids[v["face_ids"]]=k
                owners.append(ids)
                truth.append(labels["semantic"].astype(np.int32))
            elif r["num_faces"]!=raw.num_faces:
                raise ValueError(f"{name} geometry length mismatch")
    payload=dict(names=names,digests=[r["step_sha256"] for r in rows],
                 face_ptr=np.cumsum([0]+[len(a) for a in all_faces]),
                 edge_ptr=np.cumsum([0]+[len(a) for a in all_edges]),
                 faces=np.concatenate(all_faces),edges=np.concatenate(all_edges))
    if truth:
        payload.update(owner=np.concatenate(owners),labels=np.concatenate(truth),
                       excluded=json.dumps(excluded,sort_keys=True))
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream,**payload)
    tmp.replace(path)
    return len(rows)


def run(args):
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as pool:
        for split in args.splits:
            if split=="train":
                rows=json.loads((args.root/"train_manifest.json").read_text(encoding="utf-8"))["train"]
            else:
                manifest=args.root/split/"manifest.json" if split!="frozen" else ROOT/"data/MFInstSeg_frozen/manifest.json"
                records=json.loads(manifest.read_text(encoding="utf-8"))["splits"]
                rows=records["val" if split=="dev" else "test"]
                if split=="frozen":
                    rows=records["val"]+rows
            jobs=[(args.root/"shapes"/split/f"{k:05d}.npz",rows[k:k+args.batch])
                  for k in range(0,len(rows),args.batch)]
            if args.limit:
                jobs=jobs[:args.limit]
            done=0
            for n in pool.map(chunk,jobs):
                done+=n
                if done%(args.batch*3)==0 or done==len(rows):
                    print(split,done,len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--splits",nargs="+",default=["frozen","dev","train","holdout"],
                   choices=["frozen","dev","train","holdout"])
    p.add_argument("--batch",type=int,default=100)
    p.add_argument("--limit",type=int)
    run(p.parse_args())
