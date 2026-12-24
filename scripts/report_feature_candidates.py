"""Build the offline STEP viewer and a table of per-class candidate recall."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts.report_nonhole_baseline import case_geometry, export_review, read_json, relative_path
from src.instances.data import file_sha256
from src.instances.feature_candidates import TARGETS


def changed_case(record):
    before, after, truth = record["step"], record["final"], record["truth"]
    key = lambda item: (item["class_id"],tuple(sorted(item["face_ids"])))
    signatures = {key(i) for i in after}
    previous = [i for i in before if key(i) not in signatures]
    selected = [k for k,i in enumerate(after) if i.get("revision")]
    changed = previous + [after[k] for k in selected]
    faces = {f for item in changed for f in item["face_ids"]}
    matched = [k for k,i in enumerate(truth) if faces.intersection(i["face_ids"])]
    classes = {i["class_id"] for i in changed} | {truth[k]["class_id"] for k in matched}
    kind = "regressed" if record["regressed"] else "fixed" if record["fixed"] else "changed"
    event = dict(kind=kind,gt_indices=matched,pred_indices=selected,previous=previous,class_ids=sorted(classes))
    return dict(part_id=record["part_id"],ground_truth=truth,predictions=after,events=[event])


def report(out, manifest, label):
    data = read_json(out/"summary.json")
    if data["manifest_sha256"] != file_sha256(manifest):
        raise ValueError("Manifest has changed")
    source = read_json(manifest)
    records = {r["part_id"]:r for r in source["splits"][data["split"]]}
    base = manifest.resolve().parent / source.get("path_base",".")
    taxonomy = read_json(ROOT/"web/taxonomy.json")
    names = {item["class_id"]:item["cn"] for item in taxonomy}
    per_class = [dict(row,name=names[row["class_id"]]) for row in data["final"]["classes"]
                 if row["class_id"] in TARGETS]
    assert len(per_class) == len(TARGETS)
    def signature(items):
        return {(i["class_id"],tuple(sorted(i["face_ids"]))) for i in items}
    hits = Counter()
    for part in read_json(out/"parts.json"):
        hits.update(k for k,_ in signature(part["ground_truth"]) & signature(part["predictions"]))
    rows = []
    for row in per_class:
        k = row["class_id"]
        coverage = data["coverage"][str(k)]
        assert coverage["truth"] == row["num_truth"]
        count = row["num_predicted"]+row["num_truth"]
        rows.append(dict(**row,proposal_exact=coverage["exact"],proposal_50=coverage["iou50"],
                         f1_exact=2*hits[k]/count if count else None,
                         step_uncovered=coverage["missed"],recoverable=coverage["recoverable"]))
    with (out/"classes.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    cases = {r["part_id"]:changed_case(r) for r in read_json(out/"changes.json")}
    for case in read_json(out/"cases.json"):
        if case["part_id"] in cases:
            current=cases[case["part_id"]]
            assert current["predictions"] == case["predictions"]
            current["events"].extend(case["events"])
        else:
            cases[case["part_id"]] = case
    for name in cases:
        row=records[name]
        for kind in ("step","label"):
            if file_sha256(base/row[kind+"_path"]) != row[kind+"_sha256"]:
                raise ValueError("Review input changed: "+name)
    case_list=list(cases.values())
    meshes=case_geometry(case_list,records,base)
    rel=relative_path(base,out)
    summary=dict(instances=data["final"]["target"],per_class=per_class,
                 candidate_comparison=dict(split=label,before=data["step"]["target"]["f1_exact"]))
    export_review(out,summary,case_list,meshes,taxonomy,rel.as_uri() if rel.is_absolute() else quote(rel.as_posix()))
    print(out,len(case_list),"parts",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--manifest",type=Path)
    opt=parser.parse_args()
    report(opt.root/"acceptance",opt.manifest or opt.root/"holdout/manifest.json","独立验收")
    report(opt.root/"replay",ROOT/"data/MFInstSeg_frozen/manifest.json","历史回放")
