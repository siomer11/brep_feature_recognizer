"""Evaluate solid profile review on frozen scopes using the public confusion protocol."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
import numpy as np
from src.checkpoints import FEATURE_CANDIDATE_CHECKPOINT,FEATURE_CANDIDATE_SHA256,PLATE_SHA256
from src.instances.profile_geometry import local_geometry
from src.instances.profile_refiner import refine
from src.instances.model import InstanceRecognizer
from src.instances.data import file_sha256
from src.instances.training import save_json
from scripts.evaluate_feature_candidates import canonical,metrics,audit as measure_coverage
from scripts.profile_baselines import records_for
from scripts.profile_validation import baseline,shapes,load_heads
from scripts.study_profile_links import load_links


def configuration(a):
    heads,contour=load_heads(a.heads,a.seeds)
    networks,links=load_links(a.links,a.link_seeds)
    if links["epoch"]!=links["training"]["epochs"]:
        raise ValueError("Unfinished link training")
    if contour["training"]["manifest"]!=links["training"]["manifest"]:
        raise ValueError("Unexpected corpus change between tasks")
    thresholds=dict(relation=a.relation,stock=a.stock,contour_weight=a.contour_weight,
                    confidence=a.confidence,new_class=a.new_class,
                    conditional=dict(accept=.9,support=.02,reject=.99,consensus=.3))
    cfg=dict(contour=contour,links=links,thresholds=thresholds,
             base_sha256=FEATURE_CANDIDATE_SHA256,max_review_faces=256,plate_sha256=PLATE_SHA256)
    path=ROOT/FEATURE_CANDIDATE_CHECKPOINT
    if file_sha256(path)!=FEATURE_CANDIDATE_SHA256:
        raise ValueError("Pinned source checkpoint changed")
    payload=torch.load(path,map_location="cpu",weights_only=False)
    payload["model_config"]["profile_refiner"]=cfg
    payload["provenance"]["profile_refiner"]=cfg
    for name,layers in (("profile_heads",heads),("link_heads",networks)):
        payload["model_state_dict"].update({
            name+"."+k:v for k,v in torch.nn.ModuleList(layers).state_dict().items()})
    return payload


def code_fingerprints():
    modules=["profile_features","profile_geometry","profile_links","profile_network","profile_refiner",
             "profile_partition","profile_review","feature_candidates","candidate_contour","decoding",
             "nonhole_metrics","metrics","model","candidate_review","plate_engine","plate_graph",
             "plate_features","plate_review","step_geometry"]
    files=["src/instances/"+key+".py" for key in modules]
    files+=["src/inference.py","src/semantics/graph.py","scripts/profile_baselines.py",
            "scripts/evaluate_feature_candidates.py","scripts/evaluate_profile_candidates.py",
            "scripts/profile_validation.py","scripts/collect_profiles.py","scripts/cache_profile_shapes.py"]
    return {key:file_sha256(ROOT/key) for key in files}


def sources(root,split):
    """Lock the exact observations and model outputs, including order and identity."""
    records,inputs,digest=records_for(root,split)
    geometry=root/"shapes"/("frozen" if split=="replay" else split)
    def fingerprint(paths):
        state=hashlib.sha256()
        for path in paths:
            state.update(path.name.encode())
            state.update(bytes.fromhex(file_sha256(path)))
        return state.hexdigest()
    return dict(manifest=digest,parts=len(records),geometry=fingerprint(sorted(geometry.glob("*.npz"))),
                queries=fingerprint(inputs/(name+".pt") for name in records))


def freeze(path,payload,root):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() or path.with_suffix(".json").exists():
        raise ValueError("Choose a new lock destination")
    identities={key:sources(root,key) for key in ("frozen","dev","replay","holdout")}
    code=code_fingerprints()
    if file_sha256(root/"train_manifest.json")!=payload["model_config"]["profile_refiner"]["contour"]["training"]["manifest"]:
        raise ValueError("Training manifest changed")
    torch.save(payload,path)
    save_json(path.with_suffix(".json"),dict(sha256=file_sha256(path),manifests=identities,
                                             config=payload["model_config"]["profile_refiner"],
                                             code=code))


def locked(path,root,split):
    record=json.loads(path.with_suffix(".json").read_text(encoding="utf-8-sig"))
    if (record["sha256"]!=file_sha256(path) or record["code"]!=code_fingerprints() or
            record["manifests"][split]!=sources(root,split) or
            record["config"]["base_sha256"]!=FEATURE_CANDIDATE_SHA256 or
            record["config"]["plate_sha256"]!=PLATE_SHA256 or
            record["config"]["contour"]["training"]["manifest"]!=file_sha256(root/"train_manifest.json")):
        raise ValueError("Checkpoint, input manifest or scoring code differs from the validation lock")
    payload=torch.load(path,map_location="cpu",weights_only=False)
    if payload["model_config"]["profile_refiner"]!=record["config"]:
        raise ValueError("Validation configuration mismatch")
    return payload


def cached_links(path,metadata):
    report=json.loads((path/"summary.json").read_text(encoding="utf-8"))
    if metadata!=report["model"]:
        raise ValueError("Stale validation posteriors")
    with np.load(path/"links.npz",allow_pickle=False) as z:
        names,sizes,sem,links=(z[k] for k in ("names","sizes","semantic","links"))
    if len(names)!=len(sizes):
        raise ValueError("Cached review only supports single solids")
    i=j=0
    for key,n in zip(names,sizes):
        yield key,(sem[i:i+n],links[j:j+n*n].reshape(n,n))
        i+=n
        j+=n*n


def signature(rows):
    return {(tuple(sorted(x["face_ids"])),x["class_id"]) for x in rows}


def evaluate(root,split,model,output,cache=None,checkpoint=None):
    records,prior=baseline(root,split)
    cfg=model.config["profile_refiner"]
    outputs,changes,elapsed=[],[],[]
    actions=Counter()
    observations=Counter()
    membership=defaultdict(Counter)
    review=Counter()
    flags=Counter()
    expected=records_for(root,split)[2]
    selected=cached_links(cache/split,cfg["links"]) if cache else None
    for name,f,e in shapes(root,split,records):
        original=[]
        after=[]
        proposals=[]
        entry=prior[name]
        for scope in entry["scopes"]:
            before=scope["final"]
            original.extend(canonical(before,scope))
            data=local_geometry(f[scope["ids"]],e)
            cached=None
            if selected is not None:
                key,cached=next(selected)
                if name!=key or len(cached[0])!=len(scope["ids"]):
                    raise ValueError(f"{name} invalid validation order")
            start=time.perf_counter()
            if len(data[0])>cfg["max_review_faces"]:
                raise ValueError("Out-of-range public part needs a raw STEP replay")
            final,audit=refine(before,scope["features"],*data,model,model.num_queries,cached=cached)
            elapsed.append((time.perf_counter()-start)*1000)
            actions.update(p["profile_review"]["decision"] for p in final)
            observations.update(p["decision"] for p in audit.values())
            proposals.extend({scope["ids"][i] for i in mask} for mask,data in audit.items() if data["proposed"])
            for item in final:
                status=item["profile_review"]
                flags.update(status["review_reasons"])
                if status["needs_review"]:
                    review["flagged"]+=1
            after.extend(canonical(final,scope))
        measure_coverage(proposals,original,entry["truth"],membership)
        old,new,gt=map(signature,(original,after,entry["truth"]))
        if old!=new:
            changes.append(dict(part_id=name,fixed=len((new-old)&gt),lost=len((old-new)&gt),
                                regressed=len((old-new)&gt),
                                previous=original,final=after,truth=entry["truth"]))
        outputs.append(dict(part_id=name,ground_truth=entry["truth"],predictions=after))
        if len(outputs)%500==0:
            print(split,len(outputs),flush=True)
    if [p["part_id"] for p in outputs]!=list(records):
        raise ValueError("Scored part order does not match the manifest")
    result,cases,counts=metrics(outputs,records)
    prefix=root/("prior_"+split)
    previous=json.loads((prefix/"summary.json").read_text(encoding="utf-8-sig"))
    prior_digest=file_sha256(prefix/"base.pt")
    if (previous["manifest_sha256"]!=expected or previous["parts"]!=len(records) or
            previous["checkpoint_sha256"]!=FEATURE_CANDIDATE_SHA256 or
            (split in ("holdout","replay") and previous.get("base_sha256")!=prior_digest)):
        raise ValueError("Baseline hash or summary mismatch")
    report=dict(parts=len(records),split=split,manifest_sha256=expected,config=cfg,
                checkpoint_sha256=file_sha256(checkpoint) if checkpoint else None,actions=actions,
                baseline_sha256=prior_digest,coverage=previous.get("coverage"),link_coverage=membership,
                needs_review=review["flagged"],review_reasons=flags,
                proposals=observations,changes=len(changes),fixed=sum(v["fixed"] for v in changes),
                lost=sum(v["lost"] for v in changes),cached_links=bool(cache),
                median_ms=float(np.median(elapsed)),final=result)
    for k in ("original","step","candidates"):
        report[k]=previous[k]
    old=report["original"]["confused"]
    new=report["final"].get("confused",0)
    report["reduction"]=1-new/old
    print(split,"prior",old,report["candidates"]["confused"],"final",new,
          result.get("correct_faces_wrong_class",0),result["uncovered"],
          "exact F1",result["target"]["f1_exact"],result["holes"]["f1_exact"],
          "fixed/lost",report["fixed"],report["lost"],flush=True)
    for filename,obj in (("summary",report),("cases",cases),("changes",changes),("counts",counts.tolist())):
        save_json(output/(filename+".json"),obj)
    save_json(output/"parts.json",[{k:v for k,v in x.items() if k!="metrics"} for x in outputs])
    return report


def main(args):
    torch.set_num_threads(1)
    if args.split in ("holdout","replay") and not args.lock or args.lock and args.cache:
        raise ValueError("Test requires a locked release and fresh profile scoring")
    if args.freeze and (args.lock or args.split!="dev" or args.cache):
        raise ValueError("Only fresh development evaluation can freeze a release")
    if args.lock:
        payload=locked(args.lock,args.root,args.split)
    else:
        payload=configuration(args)
    model=InstanceRecognizer(**payload["model_config"])
    model.load_state_dict(payload["model_state_dict"],strict=True)
    report=evaluate(args.root,args.split,model.eval(),args.output,args.cache,args.lock)
    if args.freeze:
        freeze(args.freeze,payload,args.root)
        report["checkpoint_sha256"]=file_sha256(args.freeze)
        save_json(args.output/"summary.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--split",default="dev",choices=["dev","frozen","replay","holdout"])
    p.add_argument("--heads",type=Path)
    p.add_argument("--links",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--link-seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--relation",type=float,default=.75)
    p.add_argument("--stock",type=float,default=.95)
    p.add_argument("--contour-weight",type=float,default=.25)
    p.add_argument("--confidence",type=float,default=.65)
    p.add_argument("--new-class",type=float,default=.4)
    p.add_argument("--cache",type=Path)
    p.add_argument("--lock",type=Path)
    p.add_argument("--freeze",type=Path)
    main(p.parse_args())
