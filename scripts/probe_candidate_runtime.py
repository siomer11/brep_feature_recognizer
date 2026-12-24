"""Exercise web uploads on local industrial proxies. No reference accuracy is inferred."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from scripts.probe_feature_candidates import audit
from src.inference import create_inference_engine
from src.instances.data import file_sha256
from src.instances.training import save_json
from web_25class import run_upload


def init(checkpoint):
    global model
    torch.set_num_threads(1)
    model = create_inference_engine(checkpoint, "cpu", "unified", assembly_scope="solid",
                                    direct_local_graph=True, fast_face_preprocessing=True)


def check(job):
    dataset, row = job
    path = ROOT/"data"/dataset/row["step"]
    try:
        result = run_upload(model, Lock(), path.name, path.read_bytes())
        assert result["num_faces"] == row["face_count"] == len(result["per_face"])
        assert result["part_sha256"] == row["sha256"]
        assert [v["face_id"] for v in result["mesh"]] == list(range(result["num_faces"]))
        changes = Counter(i["candidate_revision"]["action"] for i in result["instances"]
                          if "candidate_revision" in i)
        record = dict(passed=True, candidates=audit(result), changes=changes,
                      instances=len(result["instances"]), elapsed_ms=result["elapsed_ms"])
        if "profile_route" in result:
            record.update(profile_route=result["profile_route"],
                          flagged=sum(bool(i.get("profile_review",{}).get("needs_review"))
                                      for i in result["instances"]))
    except Exception as error:
        record = dict(passed=False, error=repr(error))
    return dict(dataset=dataset, part=row["id"], sha256=row["sha256"], **record)


def run(checkpoint, workers):
    records = []
    jobs = []
    output = checkpoint.parent / "industrial_smoke.json"
    digest = file_sha256(checkpoint)
    for dataset in ("industrial-single-100-v1", "industrial-thinwall-prototypes-10-v1",
                    "industrial-thinwall-prototypes-batch02-v1"):
        root = ROOT/"data"/dataset
        manifest = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
        jobs.extend((dataset,row) for row in manifest["parts"])
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(checkpoint,)) as pool:
        for record in pool.map(check,jobs):
            records.append(record)
            if len(records) % 10 == 0 or not record["passed"] or len(records)==len(jobs):
                print(len(records),record["part"],record["passed"],flush=True)
                save_json(output, dict(checkpoint_sha256=digest, records=records,
                                       passed=sum(r["passed"] for r in records)))
    if not all(r["passed"] for r in records):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--workers",type=int,default=3)
    args = parser.parse_args()
    run(args.checkpoint,args.workers)
