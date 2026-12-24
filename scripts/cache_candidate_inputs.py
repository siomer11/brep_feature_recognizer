"""Cache unmodified local networks for candidate training, never passing labels to forward."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from src.instances.data import file_sha256, load_instance_sample
from src.instances.model import InstanceRecognizer
from src.instances.scoped_training import solid_samples
from src.instances.step_geometry import add_step_geometry
from src.instances.training import _cpu_predictions, forward_sample, read_manifest
from src.instances.unified_data import add_geometry_evidence


def init(checkpoints, root, cache, out):
    global models, base, directory, dest
    torch.set_num_threads(1)
    base, directory, dest = root, cache, out
    models = {}
    for key, path in checkpoints.items():
        state = torch.load(path, map_location="cpu", weights_only=False)
        model = InstanceRecognizer(**state["model_config"])
        model.load_state_dict(state["model_state_dict"])
        models[key] = model.eval(), file_sha256(path)


@torch.no_grad()
def extract(row):
    name = row["part_id"]
    target = dest / (name + ".pt")
    paths = [base / row[k+"_path"] for k in ("step", "label")]
    for path, key in zip(paths, ("step", "label")):
        if path.stem != name or file_sha256(path) != row[key + "_sha256"]:
            raise ValueError(f"{name} invalid {key}")
    identity = {k: v[1] for k, v in models.items()}
    if target.exists():
        existing = torch.load(target, map_location="cpu", weights_only=True)
        if existing["models"] != identity or existing["record"] != row:
            raise ValueError(f"Stale {name} cache, choose another directory")
        return name
    sample = load_instance_sample(*paths, directory)
    add_geometry_evidence(sample, directory)
    add_step_geometry(sample, directory)
    scopes = []
    for part in solid_samples(sample):
        scoped = dict(solid_id=part["solid_id"], ids=part["face_ids"],
                      prep={k:part["prep_inputs"][k] for k in ("geo","step_planes")},
                      graph={k:part["aag_inputs"][k] for k in ("edge_index","edge_attr","pair_geo_matrix","coaxial_adj")})
        for key,(model,_) in models.items():
            output = forward_sample(model, part, "cpu")
            scoped[key] = _cpu_predictions(output)
        scopes.append(scoped)
    tmp = target.with_suffix(".partial")
    torch.save(dict(scopes=scopes, record=row, models=identity, truth=sample["gt_instances"]), tmp)
    tmp.replace(target)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/MFInstSeg_frozen/manifest.json"))
    parser.add_argument("--split", choices=["train","val","test"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/instance_cache"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    data = read_manifest(args.manifest)
    records = data["splits"][args.split][:args.limit]
    base = args.manifest.resolve().parent / data.get("path_base",".")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoints = dict(step=ROOT / "outputs/step_completion_20261214/step_completion.pt")
    if args.split != "train":
        from src.checkpoints import DEFAULT_UNIFIED_CHECKPOINT
        checkpoints["original"] = ROOT / DEFAULT_UNIFIED_CHECKPOINT
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init,
                             initargs=(checkpoints,base,args.cache,args.output)) as exe:
        for i,name in enumerate(exe.map(extract,records,chunksize=8),1):
            if i%100==0 or i==len(records):
                print(i,name,flush=True)


if __name__ == "__main__":
    main()
