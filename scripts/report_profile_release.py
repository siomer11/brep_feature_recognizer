"""Paired class errors, proposal coverage and visual review for frozen profile inference."""
import argparse
from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path
import sys
from urllib.parse import quote

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
import numpy as np
from scripts.audit_candidate_confusion import compare,pair
from scripts.evaluate_feature_candidates import canonical
from scripts.report_nonhole_baseline import case_geometry,export_review,read_json,relative_path
from scripts.profile_baselines import records_for
from src.instances.data import file_sha256
from src.instances.decoding import decode_predictions
from src.instances.feature_candidates import FAMILIES,TARGETS
from src.instances.training import save_json
from src.checkpoints import DEFAULT_UNIFIED_CHECKPOINT_SHA256, PROFILE_CANDIDATE_SHA256


def csv_rows(path,rows):
    if not rows:
        return
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def isolation(root):
    train=read_json(root/"train_manifest.json")
    holdout=read_json(root/"holdout/manifest.json")["splits"]["test"]
    frozen=read_json(ROOT/"data/MFInstSeg_frozen/manifest.json")["splits"]
    groups=dict(train=train["train"],dev=read_json(root/"dev/manifest.json")["splits"]["val"],
                frozen=frozen["val"],replay=frozen["test"],holdout=holdout)
    for i,tag in enumerate(("feature_candidates_20261223","feature_candidates_confirm_20261223")):
        groups["prior_"+str(i+1)]=read_json(ROOT/"outputs"/tag/"holdout/manifest.json")["splits"]["test"]
    result={}
    for key in ("step_sha256","part_id"):
        sets={k:{r[key] for r in v} for k,v in groups.items()}
        result[key]={a+"_"+b:len(sets[a]&sets[b]) for a,b in combinations(groups,2)}
        if len(sets["holdout"])!=len(holdout) or any(
                n for pair_name,n in result[key].items() if "holdout" in pair_name or "train" in pair_name):
            raise ValueError(f"{key} overlap in training or independent split")
    save_json(root/"isolation.json",dict(groups={k:len(v) for k,v in groups.items()},overlaps=result,
              level="part_id and STEP byte identity, no family information"))


def resample(prior,final,n=10000,seed=20261224):
    """Resample entire parts with replacement and preserve each paired outcome."""
    rng=np.random.default_rng(seed)
    data=np.stack((prior,final),axis=1).astype(np.int64)
    totals=[]
    for start in range(0,n,100):
        indices=rng.integers(len(data),size=(min(100,n-start),len(data)))
        totals.append(data[indices].sum(1))
    a,b=np.concatenate(totals).transpose(1,2,0)
    def interval(x):
        return np.quantile(x,[.025,.975]).tolist()
    valid=a[0]>0
    return dict(samples=n,seed=seed,parts=len(data),fewer_confusions=interval(a[0]-b[0]),
                relative_reduction=interval(1-b[0,valid]/a[0,valid]),fewer_uncovered=interval(a[1]-b[1]),
                more_exact_target_matches=interval(b[2]-a[2]))


def mask(item):
    return tuple(sorted(item["face_ids"]))


def audit(root,split,output,rows,changes,report):
    records,inputs,digest=records_for(root,split)
    prior=root/("prior_"+split)
    if (digest!=report["manifest_sha256"] or report["checkpoint_sha256"]!=PROFILE_CANDIDATE_SHA256 or
        report["baseline_sha256"]!=file_sha256(prior/"base.pt") or
        list(records)!=[x["part_id"] for x in rows]):
        raise ValueError("Frozen sources do not match")
    baseline=torch.load(prior/"base.pt",map_location="cpu",weights_only=True)
    by_name={r["part_id"]:r for r in baseline["parts"]}
    transitions={k:Counter() for k in ("original","step","candidates")}
    counts=Counter()
    details=[]
    before_after={k:[] for k in ("fixed","lost")}
    for row in rows:
        name=row["part_id"]
        gt=row["ground_truth"]
        cached=torch.load(inputs/(name+".pt"),map_location="cpu",weights_only=True)
        if (cached["truth"]!=gt or cached["record"]!=records[name] or by_name[name]["truth"]!=gt or
                cached["models"]["original"]!=DEFAULT_UNIFIED_CHECKPOINT_SHA256):
            raise ValueError(f"{name} invalid reference")
        groups={kind:[item for s in cached["scopes"] for item in canonical(decode_predictions(s[kind],"unified"),s)]
                for kind in ("original","step")}
        groups["candidates"]=[item for s in by_name[name]["scopes"] for item in canonical(s["final"],s)]
        groups["final"]=row["predictions"]
        pairs={key:pair(pred,gt,records[name]["num_faces"]) for key,pred in groups.items()}
        for i,item in enumerate(gt):
            values={key:matches[i] for key,matches in pairs.items()}
            if not any(match["confused"] for match in values.values()):
                continue
            entry=dict(part_id=name,truth=item["class_id"],truth_faces=item["face_ids"])
            for key,match in values.items():
                counts[key]+=match["confused"]
                entry.update({key+"_"+k:match[k] for k in ("label","iou","faces")})
            for key,events in transitions.items():
                event=compare(values[key],values["final"],item["class_id"])
                entry[key+"_to_final"]=event
                if event:
                    events[event]+=1
            details.append(entry)
            for tag,source,target in (("fixed","candidates","final"),("lost","final","candidates")):
                if (values[source]["confused"] and values[target]["label"]==item["class_id"]
                        and values[target]["iou"]==1):
                    index=next(k for k,p in enumerate(groups[source]) if mask(p)==tuple(sorted(values[source]["faces"])))
                    before_after[tag].append(dict(part_id=name,ground_truth=gt,predictions=groups[source],
                              events=[dict(kind="confusion",gt_indices=[i],pred_indices=[index])]))
    for k in groups:
        if counts[k]!=report[k].get("confused",0):
            raise ValueError(f"{k} inconsistent paired counts")
    for tag,events in before_after.items():
        save_json(output/(tag+"_cases.json"),events)
    final=np.array(read_json(output/"counts.json"))
    paired={}
    for key in transitions:
        old=np.array(read_json(prior/(key+"_counts.json")))
        for counts_array,layer in ((old,key),(final,"final")):
            if list(counts_array.sum(0))!=[report[layer].get("confused",0),report[layer]["uncovered"],
                                          report[layer]["target"]["thresholds"]["1.0"]["tp"]]:
                raise ValueError(f"{layer} invalid paired rows")
        paired[key]=resample(old,final)
    eligibility=dict(half_confusions=counts["final"]*2<=counts["original"],
                     fewer_or_equal_uncovered=report["final"]["uncovered"]<=report["candidates"]["uncovered"])
    for group in ("target","holes"):
        for metric in ("f1_50","f1_exact","pq"):
            eligibility[group+"_"+metric]=report["final"][group][metric]>=report["candidates"][group][metric]
    csv_rows(output/"confusion_changes.csv",details)
    summary=dict(totals=counts,transitions=transitions,paired=paired,gates=eligibility,
                 checkpoint_sha256=report["checkpoint_sha256"],manifest_sha256=digest)
    save_json(output/"confusion_changes.json",summary)
    print(split,counts,transitions,eligibility,flush=True)
    return all(eligibility.values())


def by_class(out,report,rows,names):
    hits=Counter()
    for part in rows:
        def sig(items):
            return {(i["class_id"],mask(i)) for i in items}
        hits.update(k for k,_ in sig(part["ground_truth"])&sig(part["predictions"]))
    results=[]
    for row in report["final"]["classes"]:
        k=row["class_id"]
        if k not in TARGETS:
            continue
        geometry=report["coverage"][str(k)]
        neural=report["link_coverage"][str(k)]
        if row["num_truth"]!=geometry["truth"] or row["num_truth"]!=neural["truth"]:
            raise ValueError(f"{k} unexpected truth support")
        denominator=row["num_truth"]+row["num_predicted"]
        results.append(dict(name=names[k],**row,geometry_exact=geometry["exact"],geometry_50=geometry["iou50"],
                            neural_exact=neural["exact"],neural_50=neural["iou50"],uncovered_prior=neural["missed"],
                            recoverable=neural["recoverable"],exact_hits=hits[k],
                            f1_exact=2*hits[k]/denominator if denominator else None))
    if len(results)!=18:
        raise ValueError("Missing classes")
    csv_rows(out/"classes.csv",results)
    families={}
    for layer in ("original","step","candidates","final"):
        families[layer]={}
        for family,ids in FAMILIES.items():
            group=[r for r in report[layer]["classes"] if r["class_id"] in ids]
            metric={k:sum(r[k] for r in group) for k in ("num_truth","num_predicted","confused_out","confused_in",
                    "same_class_split","same_class_merge","split","merge","fn","fp")}
            metric["f1_50"]=2*(metric["num_truth"]-metric["fn"])/(metric["num_truth"]+metric["num_predicted"])
            families[layer][family]=metric
    save_json(out/"families.json",families)
    return results


def changed(record):
    """Separate unrelated changes on a part, so a second correction can't hide a regression."""
    from src.instances.profile_partition import differences
    before={mask(i):i for i in record["previous"]}
    after={mask(i):i for i in record["final"]}
    by_mask={mask(i):idx for idx,i in enumerate(record["final"])}
    truth=record["truth"]
    groups=list(differences(before,after))
    groups.extend(([m],[m]) for m in sorted(before.keys() & after.keys())
                  if before[m]["class_id"]!=after[m]["class_id"])
    events=[]
    for old,new in groups:
        faces={i for m in old+new for i in m}
        refs=[i for i,row in enumerate(truth) if faces.intersection(row["face_ids"])]
        correct={(mask(truth[i]),truth[i]["class_id"]) for i in refs}
        prev={(k,before[k]["class_id"]) for k in old}
        current={(k,after[k]["class_id"]) for k in new}
        kind="regressed" if prev & correct else "fixed" if current & correct else "changed"
        classes=sorted({k for _,k in prev|current|correct})
        events.append(dict(kind=kind,gt_indices=refs,pred_indices=[by_mask[k] for k in new],
                           previous=[before[k] for k in old],class_ids=classes))
    if not events:
        raise ValueError(f"{record['part_id']} has no changed instances")
    return dict(part_id=record["part_id"],ground_truth=truth,predictions=record["final"],events=events)


def export(root,folder,report,classes,changes,taxonomy,manifest_path):
    out=root/folder
    manifest=read_json(manifest_path)
    records={r["part_id"]:r for r in manifest["splits"]["test"]}
    base=manifest_path.resolve().parent/manifest.get("path_base",".")
    grouped={row["part_id"]:changed(row) for row in changes}
    for case in read_json(out/"cases.json"):
        if case["part_id"] not in grouped:
            grouped[case["part_id"]]=case
        else:
            group=grouped[case["part_id"]]
            if group["predictions"]!=case["predictions"]:
                raise ValueError("Mismatched paired predictions")
            group["events"].extend(case["events"])
    cases=list(grouped.values())
    for case in cases:
        row=records[case["part_id"]]
        for kind in ("step","label"):
            if file_sha256(base/row[kind+"_path"])!=row[kind+"_sha256"]:
                raise ValueError("Review input changed: "+row["part_id"])
    def order(case):
        first=case["events"][0]
        return (first["kind"]!="fixed",first.get("previous",[])==[],
                not any(k in FAMILIES["step"] for k in first["class_ids"]),case["part_id"])
    cases.sort(key=order)
    meshes=case_geometry(cases,records,base)
    rel=relative_path(base,out)
    summary=dict(instances=report["final"]["target"],per_class=classes,
                 candidate_comparison=dict(profile=True,split="独立验收" if folder=="acceptance" else "历史回放",
                 before=report["candidates"]["target"]["f1_exact"],previous=report["candidates"]["confused"],
                 final=report["final"]["confused"]))
    export_review(out,summary,cases,meshes,taxonomy,rel.as_uri() if rel.is_absolute() else quote(rel.as_posix()))
    save_json(out/"review_index.json",[dict(part_id=case["part_id"],events=case["events"]) for case in cases])
    print(folder,len(cases),"review parts",flush=True)


def run(root,folders,only):
    torch.set_num_threads(1)
    isolation(root)
    ok=True
    taxonomy=read_json(ROOT/"web/taxonomy.json")
    names={row["class_id"]:row["cn"] for row in taxonomy}
    for folder in folders:
        out=root/folder
        report=read_json(out/"summary.json")
        changes=read_json(out/"changes.json")
        rows=read_json(out/"parts.json")
        split=report["split"]
        manifest=(root/"holdout/manifest.json" if split=="holdout" else ROOT/"data/MFInstSeg_frozen/manifest.json")
        if file_sha256(manifest)!=report["manifest_sha256"] or report["checkpoint_sha256"]!=PROFILE_CANDIDATE_SHA256:
            raise ValueError("Frozen sources do not match report")
        classes=by_class(out,report,rows,names)
        if only!="viewer":
            ok=audit(root,split,out,rows,changes,report) and ok
        if only!="audit":
            export(root,folder,report,classes,changes,taxonomy,manifest)
    if not ok:
        raise SystemExit(1)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--folders",nargs="+",choices=["acceptance","replay"],default=["acceptance","replay"])
    parser.add_argument("--only",choices=["audit","viewer"])
    run(**vars(parser.parse_args()))
