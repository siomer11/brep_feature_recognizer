"""Paired validation, ablations and frozen test evaluation of candidate decisions."""
from collections import Counter
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.holes.crosswalk import HOLE_PARENT_IDS
from src.instances.data import file_sha256
from src.instances.decoding import decode_predictions
from src.instances.feature_candidates import VERSION, TARGETS, CandidateHead, score_masks, decide
from src.instances.candidate_contour import OutlineHead
from src.instances.metrics import evaluate_instances, aggregate_instance_reports
from src.instances.nonhole_metrics import summarize
from src.instances.training import save_json, read_manifest
from src.checkpoints import DEFAULT_UNIFIED_CHECKPOINT_SHA256


def load_heads(args):
    nets, hashes = [], []
    for seed in args.seeds:
        path = args.heads/f"head_{seed}.pt"
        payload = torch.load(path,weights_only=True,map_location="cpu")
        if payload["version"] != VERSION or payload["seed"] != seed:
            raise ValueError("Invalid head version or seed")
        if payload["training"]["base_sha256"] != file_sha256(args.base):
            raise ValueError("Candidate head needs matching frozen model")
        net = CandidateHead(payload["dim"])
        net.load_state_dict(payload["state"])
        nets.append(net.eval())
        hashes.append(file_sha256(path))
    cfg = dict(version=VERSION, dim=payload["dim"],seeds=args.seeds,head_sha256=hashes,
               thresholds={"score_threshold":.5,"mask_threshold":.5},
               relabel=args.relabel, recover=args.recover, transfer=args.transfer,
               protect=args.protect, residual=args.residual, ambiguity=args.ambiguity)
    outlines = []
    if args.outline:
        digests = []
        for seed in args.seeds:
            path = args.outline/f"head_{seed}.pt"
            extra = torch.load(path,weights_only=True,map_location="cpu")
            if not extra["outline"] or extra["version"] != VERSION or extra["seed"] != seed or any(
                extra["training"][k] != payload["training"][k] for k in ("parts","manifest_digest","base_sha256")
            ):
                raise ValueError("Incompatible outline training")
            net = OutlineHead(extra["dim"], extra.get("envelope",False))
            if outlines and net.use_envelope != outlines[0].use_envelope:
                raise ValueError("Mixed outline feature sets")
            net.load_state_dict(extra["state"])
            outlines.append(net.eval())
            digests.append(file_sha256(path))
        cfg.update(outline_dim=extra["dim"],outline_sha256=digests, conditional=args.conditional,
                   weak_query=args.weak_query, support=args.support, absorb_hole=args.absorb_hole)
        if outlines[0].use_envelope:
            cfg.update(envelope=True, step_shape=args.step_shape, hole_shape=args.hole_shape)
    return nets,outlines,cfg,payload["training"]


def pack(args,nets,outlines,cfg,training):
    state = torch.load(args.base,weights_only=False,map_location="cpu")
    state["model_config"]["candidate_refiner"] = cfg
    for name,value in torch.nn.ModuleList(nets).state_dict().items():
        state["model_state_dict"]["candidate_heads."+name] = value
    for name,value in torch.nn.ModuleList(outlines).state_dict().items():
        state["model_state_dict"]["outline_heads."+name] = value
    state["provenance"]["candidate_refiner"] = {**training,**cfg}
    from src.instances.model import InstanceRecognizer
    InstanceRecognizer(**state["model_config"]).load_state_dict(state["model_state_dict"],strict=True)
    torch.save(state,args.output/"candidates.pt")


def canonical(items,scope):
    for p in items:
        yield dict(class_id=p["class_id"],face_ids=[scope["ids"][i] for i in p["face_ids"]],
                   score=p["score"],solid_id=scope["solid_id"],query_id=p["query_id"],
                   revision=p.get("candidate_revision"))


def audit(rows, pred, gt, counts):
    covered = {f for item in pred for f in item["face_ids"]}
    for item in gt:
        k = item["class_id"]
        if k not in TARGETS:
            continue
        target = set(item["face_ids"])
        best = max((len(t&target)/len(t|target) for t in rows),default=0)
        counts[k].update(truth=1,exact=best==1,iou50=best>=.5,
                         missed=not covered&target,recoverable=not covered&target and best==1)


def validation_trials(cfg):
    """Vary one decision boundary at a time, never sweep a test split."""
    for key in ("relabel","recover","transfer"):
        for value in (.75, .9, .97, .99, .995, .999, .9999, 1.):
            yield key+"_"+str(value), {**cfg,key:value}


def validation_changes(previous, after, truth):
    def signature(items):
        return {(tuple(x["face_ids"]), x["class_id"]) for x in items}
    old, new, ref = map(signature, (previous, after, truth))
    lost = (old-new)&ref
    fixed = (new-old)&ref
    return Counter(fixed=len(fixed), regressed=len(lost), added_fp=len((new-old)-ref),
                   removed_fp=len((old-new)-ref), lost_holes=sum(k in HOLE_PARENT_IDS for _,k in lost))


def metrics(parts, records):
    errors = Counter()
    stats = {"target":[], "holes":[], "all":[]}
    by_part = []
    for part in parts:
        name = part["part_id"]
        n = records[name]["num_faces"]
        gt, pred = part["ground_truth"],part["predictions"]
        part["metrics"] = evaluate_instances(pred,gt,n)
        stats["all"].append(part["metrics"])
        for label, kinds in (("target",TARGETS),("holes",HOLE_PARENT_IDS)):
            stats[label].append(evaluate_instances(
                [p for p in pred if p["class_id"] in kinds], [g for g in gt if g["class_id"] in kinds],
                n,include_per_class=False))
        occupied = {f for p in pred for f in p["face_ids"]}
        if len(occupied)!=sum(len(p["face_ids"]) for p in pred):
            raise ValueError("Overlap in predictions")
        missed = sum(g["class_id"] in TARGETS and not occupied.intersection(g["face_ids"]) for g in gt)
        errors["uncovered"] += missed
        by_part.append([0,missed,stats["target"][-1]["thresholds"]["1.0"]["tp"]])
    summary,cases = summarize(parts,records)
    lookup = {p["part_id"]:i for i,p in enumerate(parts)}
    for case in cases:
        for event in case["events"]:
            if event["kind"]=="confusion":
                by_part[lookup[case["part_id"]]][0]+=1
                errors["confused"]+=1
                errors["correct_faces_wrong_class"]+=event["iou"]==1
    totals = {k:aggregate_instance_reports(v) for k,v in stats.items()}
    return {**errors, **totals, "confusion":summary["confusion"],"classes":summary["per_class"],
            "stock":summary["stock_faces"]}, cases, np.array(by_part)


def main(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    nets,outlines,cfg,training=load_heads(args)
    if args.pack:
        if args.split != "val":
            raise ValueError("Freeze model on validation only")
        pack(args,nets,outlines,cfg,training)
    if args.split=="test":
        if not args.lock or not args.lock.is_file():
            raise ValueError("Provide the frozen validation checkpoint")
        locked = torch.load(args.lock,map_location="cpu",weights_only=False)
        if cfg != locked["model_config"]["candidate_refiner"]:
            raise ValueError("Refusing evaluation after a config or head change")
        base = torch.load(args.base,map_location="cpu",weights_only=False)
        expected_state = dict(base["model_state_dict"])
        for prefix, modules in (("candidate_heads", nets), ("outline_heads", outlines)):
            expected_state.update({prefix+"."+k:v for k,v in torch.nn.ModuleList(modules).state_dict().items()})
        actual = locked["model_state_dict"]
        if (locked["model_config"] != dict(base["model_config"],candidate_refiner=cfg)
                or expected_state.keys() != actual.keys()
                or any(not torch.equal(v,actual[k]) for k,v in expected_state.items())):
            raise ValueError("Test weights differ from selected checkpoint")
    expected = read_manifest(args.manifest)["splits"][args.split]
    records = {r["part_id"]:r for r in expected}
    base_hash = file_sha256(args.base)
    coverage = {i:Counter() for i in sorted(TARGETS)}
    runs = {k:[] for k in ("original","step","class_only","final")}
    changes, elapsed, counts = [], [], []
    trials = {key:(params,Counter()) for key,params in validation_trials(cfg)} if args.split=="val" else {}
    for name,record in records.items():
        path=args.inputs/(name+".pt")
        part=torch.load(path,map_location="cpu",weights_only=True)
        if part["record"]!=record or part["models"]!={"step":base_hash,"original":DEFAULT_UNIFIED_CHECKPOINT_SHA256}:
            raise ValueError(f"{name}: mismatch with frozen record")
        truth=part["truth"]
        groups={k:[] for k in runs}
        candidates=[]
        for scope in part["scopes"]:
            out=scope["step"]
            original=decode_predictions(scope["original"],"unified")
            initial=decode_predictions(out,"unified")
            start=time.perf_counter()
            rows=score_masks(nets,scope["prep"],scope["graph"],out,initial,outlines)
            final,status=decide(initial,rows,len(out["mask_logits"]),cfg)
            elapsed.append((time.perf_counter()-start)*1000)
            only,_=decide(initial,rows,len(out["mask_logits"]),dict(cfg,classification_only=True))
            for params, count in trials.values():
                trial,_=decide(initial,rows,len(out["mask_logits"]),params)
                count.update(validation_changes(list(canonical(initial,scope)),list(canonical(trial,scope)),truth))
            for key,objs in zip(groups,(original,initial,only,final)):
                groups[key].extend(canonical(objs,scope))
            candidates.extend({scope["ids"][i] for i in row["face_ids"]} for row in rows if row["independent"])
        counts.append(len(candidates))
        audit(candidates,groups["step"],truth,coverage)
        for key,pred in groups.items():
            runs[key].append(dict(part_id=name,predictions=pred,ground_truth=truth))
        def signature(items):
            return {(tuple(x["face_ids"]),x["class_id"]) for x in items}
        before,after,ref=map(signature,[groups["step"],groups["final"],truth])
        if before!=after:
            changes.append(dict(part_id=name,fixed=len((after-before)&ref),regressed=len((before-after)&ref),
                                step=groups["step"],final=groups["final"],truth=truth))
    save_json(args.output/"changes.json",changes)
    if trials:
        save_json(args.output/"sweep.json",{k:v[1] for k,v in trials.items()})
    report = dict(split=args.split, manifest_sha256=file_sha256(args.manifest),parts=len(records),config=cfg,
                  coverage=coverage,mean_candidates=float(np.mean(counts)),median_ms=float(np.median(elapsed)),
                  changes=len(changes),fixed=sum(p["fixed"] for p in changes),
                  regressed=sum(p["regressed"] for p in changes))
    arrays={}
    checkpoint = args.output/"candidates.pt" if args.pack else args.lock
    if checkpoint:
        report["checkpoint_sha256"] = file_sha256(checkpoint)
    for key,parts in runs.items():
        entry,cases,arrays[key]=metrics(parts,records)
        report[key]=entry
        print(key,entry.get("confused",0),entry["uncovered"],entry["target"]["f1_exact"],
              entry["holes"]["f1_50"],entry["holes"]["f1_exact"],flush=True)
        if key=="final":
            save_json(args.output/"cases.json",cases)
            for row in parts:
                del row["metrics"]
            save_json(args.output/"parts.json",parts)
    rng=np.random.default_rng(42)
    indices=rng.integers(len(records),size=(1000,len(records)))
    for key in ("original","step"):
        deltas=(arrays["final"]-arrays[key])[indices].sum(1)
        report[key+"_delta_95"] = dict(zip(("confused","uncovered","exact_hits"),
                                          np.percentile(deltas,[2.5,97.5],axis=0).T.tolist()))
    base,new=report["original"],report["final"]
    report["checks"]=dict(half=bool(base.get("confused") and new.get("confused",0)*2<=base["confused"]),
         uncovered=new["uncovered"]<base["uncovered"],target=new["target"]["f1_exact"]>base["target"]["f1_exact"],
         holes=all(new["holes"][m]>=base["holes"][m] for m in ("f1_50","f1_exact")))
    print("changed",len(changes),"fixed",report["fixed"],"regressed",report["regressed"],report["checks"])
    save_json(args.output/"summary.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=Path("outputs/step_completion_20261214/step_completion.pt"))
    p.add_argument("--manifest",type=Path,default=Path("data/MFInstSeg_frozen/manifest.json"))
    p.add_argument("--inputs",required=True,type=Path)
    p.add_argument("--heads",required=True,type=Path)
    p.add_argument("--outline",type=Path)
    p.add_argument("--step_shape",type=float,default=.95)
    p.add_argument("--hole_shape",type=float,default=.999)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--split",choices=["val","test"],default="val")
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--pack",action="store_true")
    p.add_argument("--lock",type=Path)
    for name,default in dict(relabel=.999,recover=.9,transfer=.985,protect=.15,residual=.8,ambiguity=.03,
                             conditional=.75,weak_query=.9,support=.1,absorb_hole=.9).items():
        p.add_argument("--"+name,type=float,default=default)
    main(p.parse_args())
