"""Dev-only study of raw geometric partition proposals and a STEP-only reference run."""
import argparse
import hashlib
import io
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
import numpy as np
from src.instances.profile_geometry import observed_geometry,local_geometry
from src.instances.profile_links import LINK_VERSION,link_features
from src.instances.profile_network import ProfileLinks,link_posterior
from src.instances.profile_partition import connected_masks
from src.instances.training import save_json
from src.instances.candidate_review import label
from scripts.collect_profile_links import code_hash
from scripts.profile_validation import baseline,shapes
from scripts.evaluate_feature_candidates import metrics


def load_links(folder,seeds):
    models=[]
    hashes=[]
    training=None
    spec=None
    epoch=None
    for seed in seeds:
        raw=(folder/f"links_{seed}.pt").read_bytes()
        cp=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
        if (cp["seed"]!=seed or cp["version"]!=LINK_VERSION or cp["training"]["code"]!=code_hash() or
                training and (training!=cp["training"] or epoch!=cp["epoch"]) or spec and spec!=cp["spec"]):
            raise ValueError(f"{folder} incompatible link models")
        epoch=cp["epoch"]
        training=cp["training"]
        spec=cp["spec"]
        model=ProfileLinks(**spec)
        model.load_state_dict(cp["state"])
        models.append(model.eval())
        hashes.append(hashlib.sha256(raw).hexdigest())
    meta=dict(seeds=seeds,version=LINK_VERSION,spec=spec,training=training,epoch=cp["epoch"],sha256=hashes)
    return models,meta


def propose(f,e,models):
    semantic,links=link_posterior(models,link_features(f,e))
    rows=[]
    for mask in connected_masks(semantic,links):
        pooled=semantic[list(mask)].mean(0)
        index=int(pooled[:24].argmax())
        rows.append(dict(face_ids=list(mask),class_id=index,class_cn=label(index),
                         score=float(pooled[index]),instance_id=len(rows)))
    return rows,semantic,links


def reference(step,models,meta,output):
    from src.parsing.step_parser import STEPParser
    from src.instances.data import validate_face_order,file_sha256
    from src.holes.solids import partition_solids
    raw=STEPParser(heal_topology=False).parse(step)
    validate_face_order(raw)
    regions,ownership=partition_solids(raw)
    if len(regions)!=1 or None in ownership:
        raise ValueError("Reference must be a single solid")
    f,e=observed_geometry(raw)
    print("reference",len(f),len(e),flush=True)
    rows,semantic,links=propose(f,e,models)
    print("predictions",len(rows),flush=True)
    save_json(output/"prediction.json",dict(part_sha256=file_sha256(step),num_faces=raw.num_faces,
                                            model=meta,instances=rows))
    np.savez(output/"links.npz",semantic=semantic,links=links)


def study(root,split,models,meta,output):
    records,prior=baseline(root,split)
    parts=[]
    sizes,post,affinity=[],[],[]
    for name,f,e in shapes(root,split,records):
        part=prior[name]
        guesses=[]
        for scope in part["scopes"]:
            ids=scope["ids"]
            faces,edges=local_geometry(f[ids],e)
            rows,semantic,links=propose(faces,edges,models)
            for x in rows:
                x["face_ids"]=[ids[i] for i in x["face_ids"]]
            guesses.extend(rows)
            post.append(semantic)
            affinity.append(links.ravel())
            sizes.append(len(ids))
        parts.append(dict(part_id=name,predictions=guesses,ground_truth=part["truth"]))
    output.mkdir(exist_ok=True,parents=True)
    np.savez(output/"links.npz",names=[p["part_id"] for p in parts],sizes=sizes,
             semantic=np.concatenate(post),links=np.concatenate(affinity))
    report,cases,counts=metrics(parts,records)
    print(split,report["confused"],report["correct_faces_wrong_class"],report["uncovered"],
          report["target"]["f1_exact"],report["holes"]["f1_exact"],flush=True)
    save_json(output/"summary.json",dict(report,model=meta))
    save_json(output/"cases.json",cases)
    save_json(output/"counts.json",counts.tolist())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("models",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",default=[42])
    p.add_argument("--step",type=Path)
    p.add_argument("--split",nargs="*",default=["frozen","dev"],choices=["dev","frozen"])
    args=p.parse_args()
    torch.set_num_threads(1)
    models,meta=load_links(args.models,args.seeds)
    print("epochs",meta["epoch"],flush=True)
    if args.step:
        reference(args.step,models,meta,args.dest/"reference")
    for split in args.split:
        study(args.root,split,models,meta,args.dest/split)
