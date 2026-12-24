"""Cross-check one STEP in a packaged desktop worker and the web upload route."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Lock

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
from src.desktop.engine import checkpoint
from src.checkpoints import PLATE_SHA256
from src.inference import create_inference_engine
from web_25class import run_upload


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,doc):
    path.write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False),encoding="utf-8")


def signature(result):
    def link(r):
        ev=r["plate_evidence"]
        return (r["class_id"],r["class_cn"],r["face_ids"],ev["patches"],ev["measures"],
                [(x["a"],x["b"]) for x in ev["links"]],ev["needs_review"])
    return dict(instances=[link(r) for r in result["instances"]],
                faces=[(r["face_id"],r["class_id"],r["instance_id"]) for r in result["per_face"]],
                relations=result["semantic_graph"]["relations"],
                candidates=[(v["id"],v["kind"],v["face_ids"]) for v in result["feature_candidates"]])


def verify(step,out,exe=None):
    torch.set_num_threads(3)
    out.mkdir(exist_ok=True,parents=True)
    net=create_inference_engine(checkpoint("plate"),"cpu","plate")
    direct=net.infer_part(step,diagnostics=True,include_mesh=True)
    by_web=run_upload(net,Lock(),"renamed.stp",step.read_bytes())
    views={"web":by_web}
    report=dict(part_sha256=sha(step),checkpoint_sha256=PLATE_SHA256)
    if exe:
        with tempfile.TemporaryDirectory() as output:
            copy=Path(output)/"unlabelled.step"
            copy.write_bytes(step.read_bytes())
            cmd=[str(exe.resolve()),"--worker",output,str(copy),"plate","cpu","","1"]
            status=subprocess.run(cmd,timeout=140,check=False)
            if status.returncode:
                error=Path(output)/"error.json"
                if error.is_file():
                    raise RuntimeError(error.read_text(encoding="utf-8"))
                status.check_returncode()
            views["desktop"]=json.loads((Path(output)/"result.json").read_text(encoding="utf-8"))
        report["exe_sha256"]=sha(exe)
    for name,result in {"direct":direct,**views}.items():
        if (result["part_sha256"]!=report["part_sha256"] or signature(result)!=signature(direct)
            or result["provenance"]["checkpoint_sha256"]!=PLATE_SHA256
            or len(result["mesh"])!=result["num_faces"] or len(result["diagnostics"]["faces"])!=result["num_faces"]
            or result["taxonomy_id"]!=direct["taxonomy_id"]):
            raise ValueError(f"{name} failed plate parity")
        report[name]=dict(instances=len(result["instances"]),fragments=len(result["feature_candidates"]),
                          faces=result["num_faces"],ms=round(result["elapsed_ms"],1),
                          links=sum(len(i["plate_evidence"]["links"]) for i in result["instances"]))
        print(name,report[name],flush=True)
    write(out/"web_reply.json",by_web)
    folder=out/"09_inference"
    folder.mkdir(exist_ok=True)
    direct.pop("mesh")
    direct.pop("diagnostics")
    write(folder/"prediction.json",direct)
    write(out/"verification.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--exe",type=Path)
    verify(**vars(p.parse_args()))
