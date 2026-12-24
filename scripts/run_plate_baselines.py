"""Run the frozen recognizers on a single solid. This stage never opens annotations."""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
from src.desktop.engine import checkpoint
from src.inference import create_inference_engine
from src.instances.data import file_sha256, validate_face_order
from src.instances.step_geometry import plane_data
from src.instances.training import save_json


def run(step, directory):
    torch.set_num_threads(4)
    start = time.perf_counter()
    directory.mkdir(exist_ok=True,parents=True)
    prepared = rules = None
    for mode in ("unified","step","candidates"):
        path = checkpoint(mode)
        net = create_inference_engine(path, "cpu", "unified", assembly_scope="solid",
                                      direct_local_graph=True, fast_face_preprocessing=True)
        print(mode, net.config["num_queries"],net.config["backbone_kwargs"], flush=True)
        if prepared is None:
            prepared=net.prepare_part(step)
            parsed=prepared.prep.parsed
            validate_face_order(parsed)
            if len(prepared.partition[0])!=1 or any(k is None for k in prepared.partition[1]):
                raise ValueError("This benchmark requires exactly one solid with canonical face order")
            print("prepared",prepared.timings,flush=True)
            p=prepared.prep.to_tensor_dict("cpu")
            p["step_planes"]=plane_data(parsed)
            g=prepared.aag.to_tensor_dict("cpu")
            for name,array in (prepared.geometry_evidence or {}).items():
                g[name]=torch.as_tensor(array)
            torch.save(dict(sha256=prepared.part_sha256,p=p,g=g,perm=torch.as_tensor(prepared.perm),
                            inv=torch.as_tensor(prepared.inverse)),directory/"inputs.pt")
            rules=net.measure_assembly_rules(prepared)
            print("rules",round(time.perf_counter()-start,1),flush=True)
        def record(module, inputs, out):
            torch.save({k:v.cpu() for k,v in out.items() if isinstance(v,torch.Tensor)}, directory/(mode+".pt"))
        hook=net.model.register_forward_hook(record)
        result=net.infer_part(step,prepared=prepared,measured_rules=rules)
        hook.remove()
        result["checkpoint_sha256"]=file_sha256(path)
        result["query_capacity"]=net.config["num_queries"]
        save_json(directory/(mode+".json"), result)
        print(mode,len(result["instances"]),len(result.get("feature_candidates",[])),
              result["class_counts"],round(time.perf_counter()-start,1),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",type=Path)
    parser.add_argument("directory",type=Path)
    opt=parser.parse_args()
    run(opt.step,opt.directory)
