"""Cross-check a renamed plate and general STEP files on both application entry points."""
import argparse
from collections import Counter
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
from src.checkpoints import PROFILE_CANDIDATE_SHA256, PLATE_SHA256
from src.inference import create_inference_engine
from src.instances.data import file_sha256
from src.semantics.candidate_view import prepare_workbench_result
from scripts.probe_feature_candidates import audit
from scripts.verify_plate_release import signature as plate_signature
from scripts.review_plate_stages import compare,reference,predictions
from web_25class import run_upload


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path,doc):
    path.write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(",",":")),encoding="utf-8")


def desktop(exe,step):
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        local=folder/"unknown.step"
        local.write_bytes(step.read_bytes())
        proc=subprocess.run([str(exe.resolve()),"--worker",str(folder),str(local),"profiles","cpu","","1"],
                            timeout=150,check=False)
        if proc.returncode:
            if (folder/"error.json").exists():
                raise RuntimeError(read(folder/"error.json"))
            proc.check_returncode()
        return read(folder/"result.json")


def signature(result):
    if result["model_variant"]=="plate":
        return plate_signature(result), result["plate_inspection"]
    return dict(instances=[(x["class_id"],x["solid_id"],x["face_ids"],x["query_id"],
                           x.get("profile_review",{}).get("decision"),x.get("profile_review",{}).get("needs_review"))
                           for x in result["instances"]],
                candidates=[(x["id"],x["kind"],x["category_id"],x["face_ids"],x.get("geometry_status"))
                            for x in result["semantic_graph"]["features"] if x["source"] in ("geometry","candidate")],
                faces=[(r["face_id"],r["class_id"],r["instance_id"]) for r in result["per_face"]],
                relations=result["semantic_graph"]["relations"])


def compare_plate_evidence(expected, actual, path=()):
    """Only neural scores admit CPU reduction noise. All decision fields,
    dimension values, faces, alternatives and contact memberships are exact.
    """
    if expected == actual:
        return 0.
    if isinstance(expected, dict) and isinstance(actual, dict) and expected.keys() == actual.keys():
        return max(compare_plate_evidence(expected[k], actual[k], (*path, k)) for k in expected)
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        return max(compare_plate_evidence(a, b, (*path, i)) for i, (a, b) in enumerate(zip(expected, actual)))
    if path and path[-1] in ("score", "prior_score") and isinstance(expected, float) and isinstance(actual, float):
        delta = abs(expected - actual)
        if delta <= 1e-7:
            return delta
    raise ValueError(f"Different plate evidence at {path}: {expected!r} vs {actual!r}")


def selections(result):
    groups={}
    candidates=[x for x in result["semantic_graph"]["features"] if x["source"] in ("geometry","candidate")]
    for name in sorted({x["kind"] for x in candidates}|{"all"}):
        rows=[x for x in candidates if name=="all" or x["kind"]==name]
        ids=sorted({f for x in rows for f in x["face_ids"]})
        groups[name]=dict(count=len(rows),face_count=len(ids),face_ids=ids)
    return groups


def examples(root):
    yield "plate",ROOT/"data/VP-01/VP-01.step"
    yield "general",root/"dev/steps/20221123_142528_12537.step"
    yield "uncertain",root/"dev/steps/20221123_142528_12886.step"
    used=set()
    for change in read(root/"acceptance/changes.json"):
        actions={r["revision"]["action"] for r in change["final"] if (r.get("revision") or {}).get("source")=="profile-links-v1"}
        if not change["lost"] and change["fixed"] and actions-used:
            yield "sample_"+change["part_id"],root/"holdout/steps"/(change["part_id"]+".step")
            used.update(actions)
    if used!={"recover","merge","reclassify","redistribute","split"}:
        raise AssertionError(used)


def verify(root,exe=None):
    torch.set_num_threads(3)
    out=root/"verification"
    out.mkdir(exist_ok=True,parents=True)
    net=create_inference_engine(checkpoint("profiles"),"cpu","unified")
    expected={row["part_id"]:row["predictions"] for name in ("selected","acceptance")
              for row in read(root/name/"parts.json")}
    cache,rules={},{}
    lock=Lock()
    results=[]
    for tag,step in examples(root):
        sha=file_sha256(step)
        direct=net.infer_part(step,diagnostics=True,include_mesh=True)
        prepare_workbench_result(direct)
        if tag=="plate":
            doc=reference()
            stats,*_=compare(doc,predictions(doc,direct))
            assert stats["exact"]==stats["fine"]==146 and not stats["stock"]
            assert direct["provenance"]["checkpoint_sha256"]==PLATE_SHA256
        else:
            def masks(rows):
                return sorted((x["class_id"],sorted(x["face_ids"])) for x in rows)
            assert masks(direct["instances"])==masks(expected[step.stem])
        data=step.read_bytes()
        reply=run_upload(net,lock,"upload.stp",data)
        views=dict(direct=direct,web=reply)
        for hit in (False,True):
            cached=run_upload(net,lock,"renamed.step",data,preprocessing_cache=cache,rule_cache=rules)
            assert cached["server_preprocessing_cache_hit"]==cached["server_rule_cache_hit"]==hit
            views["cached" if hit else "initial"]=cached
        if exe:
            views["desktop"]=desktop(exe,step)
            profile=views["desktop"]["desktop_profile"]
            assert profile["mode"]=="profiles" and profile["router_checkpoint_sha256"]==PROFILE_CANDIDATE_SHA256
            assert len(profile["classes"])==(27 if tag=="plate" else 25)
            assert profile["checkpoint_sha256"]==(PLATE_SHA256 if tag=="plate" else PROFILE_CANDIDATE_SHA256)
        groups=selections(direct)
        if tag=="general":
            assert {"hole","step","chamfer","slot","pocket"}<=groups.keys()
        deviations = {}
        for key,result in views.items():
            n=result["num_faces"]
            if (result["part_sha256"]!=sha or len(result["diagnostics"]["faces"])!=n
                    or [x["face_id"] for x in result["mesh"]]!=list(range(n))
                    or signature(result)!=signature(direct) or result["profile_route"]!=direct["profile_route"]
                    or selections(result)!=groups):
                raise ValueError(f"{key} inconsistent on {step}")
            if tag == "plate":
                def evidence(r):
                    return ([x["plate_evidence"] for x in r["instances"]] +
                            [x["evidence"]["plate_review"] for x in r["semantic_graph"]["features"]])
                deviations[key] = compare_plate_evidence(evidence(direct), evidence(result))
            audit(result)
        actions=Counter(i.get("profile_review",{}).get("decision","plate") for i in direct["instances"])
        results.append(dict(tag=tag,step=step.name,sha256=sha,route=direct["profile_route"],groups=groups,
                            actions=actions,plate_score_max_delta=deviations,
                            ms={k:round(obj["elapsed_ms"],1) for k,obj in views.items()}))
        print(tag,{k:(v["count"],v["face_count"]) for k,v in groups.items()},flush=True)
        write(out/(tag+".json"),reply)
        write(out/"checks.json",dict(parts=results,checkpoint_sha256=PROFILE_CANDIDATE_SHA256,
                                    exe_sha256=file_sha256(exe) if exe else None))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--exe",type=Path)
    verify(**vars(p.parse_args()))
