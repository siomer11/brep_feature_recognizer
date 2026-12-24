"""Pair class errors by true instance. Separate genuine fixes from lost matches."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
from scripts.evaluate_feature_candidates import canonical
from src.checkpoints import DEFAULT_UNIFIED_CHECKPOINT_SHA256
from src.holes.crosswalk import HOLE_PARENT_IDS
from src.instances.data import file_sha256
from src.instances.decoding import decode_predictions
from src.instances.metrics import evaluate_instances
from src.instances.training import save_json
from scripts.report_nonhole_baseline import read_json


def pair(pred, truth, size):
    def neutral(items):
        return [dict(item,class_id=0) for item in items]
    metrics = evaluate_instances(neutral(pred), neutral(truth), size, thresholds=(.5,),include_per_class=False)
    mapping = {p["gt_index"]:p for p in metrics["thresholds"]["0.5"]["matches"]}
    rows = []
    for k,item in enumerate(truth):
        match = mapping.get(k)
        label, iou, faces = None, 0, []
        if match:
            guess = pred[match["pred_index"]]
            label, iou, faces = guess["class_id"], match["iou"], guess["face_ids"]
        gt=item["class_id"]
        wrong = label is not None and label!=gt and not {label,gt} <= set(HOLE_PARENT_IDS)
        rows.append(dict(label=label,iou=iou,faces=faces,confused=wrong))
    return rows


def compare(before, after, correct):
    if before["confused"]:
        if after["confused"]:
            return "persistent"
        if after["label"] is None:
            return "lost_match"
        return "corrected" if after["label"]==correct else "other_hole"
    if after["confused"]:
        return "introduced" if before["label"]==correct else "new_mismatch"
    return ""


def audit(folder, inputs, manifest):
    summary = read_json(folder/"summary.json")
    if summary["manifest_sha256"] != file_sha256(manifest):
        raise ValueError("Wrong manifest")
    records = {r["part_id"]:r for r in read_json(manifest)["splits"][summary["split"]]}
    counters = {name:Counter() for name in ("original","step")}
    entries=[]
    totals=Counter()
    for part in read_json(folder/"parts.json"):
        name = part["part_id"]
        cached = torch.load(inputs/(name+".pt"),map_location="cpu",weights_only=True)
        gt = part["ground_truth"]
        if (cached["truth"]!=gt or cached["record"]!=records[name] or
            cached["models"]["original"]!=DEFAULT_UNIFIED_CHECKPOINT_SHA256):
            raise ValueError("Mismatched cache record: "+name)
        groups = dict(final=part["predictions"])
        for layer in counters:
            groups[layer] = [row for s in cached["scopes"]
                             for row in canonical(decode_predictions(s[layer],"unified"),s)]
        pairs = {key:pair(pred,gt,records[name]["num_faces"]) for key,pred in groups.items()}
        for k,item in enumerate(gt):
            values = {key:rows[k] for key,rows in pairs.items()}
            if not any(row["confused"] for row in values.values()):
                continue
            entry = dict(part_id=name,truth=item["class_id"],truth_faces=item["face_ids"])
            for key, row in values.items():
                totals[key]+=row["confused"]
                entry.update({key+"_"+f:row[f] for f in ("label","iou","faces")})
            for key, count in counters.items():
                event = compare(values[key],values["final"],item["class_id"])
                entry[key+"_to_final"]=event
                if event:
                    count[event]+=1
            entries.append(entry)
    for name in totals:
        if totals[name] != summary[name].get("confused",0):
            raise ValueError("Inconsistent error count: "+name)
    if entries:
        with (folder/"confusion_changes.csv").open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=entries[0].keys())
            writer.writeheader()
            writer.writerows(entries)
    save_json(folder/"confusion_changes.json",dict(totals=totals,transitions=counters,
              checkpoint_sha256=summary["checkpoint_sha256"],manifest_sha256=summary["manifest_sha256"]))
    print(folder,counters,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--inputs",required=True,type=Path)
    parser.add_argument("--manifest",type=Path,default=ROOT/"data/MFInstSeg_frozen/manifest.json")
    args=parser.parse_args()
    torch.set_num_threads(1)
    audit(args.folder,args.inputs,args.manifest)
