"""Recheck interrupted cuts and independently generated chamfer and two-step controls."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakePrism
from OCC.Core.gp import gp_Pnt, gp_Vec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.probe_step_contour import build
from src.dataset.assembly_benchmark import _write_step
from src.inference import create_inference_engine
from src.instances.data import file_sha256, validate_face_order


def controls(directory, engine):
    for index, (width, length, floor) in enumerate(((15., 50., 14.), (19., 80., 17.),
                                                  (21., 65., 21.), (25., 45., 23.))):
        for family in ("bevel", "same_level", "different_levels"):
            part, _, _ = build("plain", width, length, floor, 0)
            if family == "bevel":
                size = 1. + .5 * index
                wire = BRepBuilderAPI_MakePolygon()
                for x, z in ((width - 1, 32 - size - 1), (width + size + 1, 33), (width - 1, 33)):
                    wire.Add(gp_Pnt(x, -1, z))
                wire.Close()
                cutter = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire.Wire()).Face(),
                                               gp_Vec(0, length + 2, 0)).Shape()
            else:
                other = floor if family == "same_level" else floor - 4.
                cutter = BRepPrimAPI_MakeBox(gp_Pnt(82 - width, -1, other), width + 4, length + 2, 35).Shape()
            part = BRepAlgoAPI_Cut(part, cutter).Shape()
            if not BRepCheck_Analyzer(part).IsValid():
                raise ValueError("Invalid control solid")
            path = directory / f"{family}_{index}.step"
            _write_step(part, path)
            prepared = engine.prepare_part(path)
            parsed = prepared.prep.parsed
            validate_face_order(parsed)
            centers, normals = parsed.face_centroids, parsed.face_normals

            def identify(condition):
                matches = np.flatnonzero(condition).tolist()
                if len(matches) != 1:
                    raise ValueError(f"{path}: ambiguous plane identity")
                return matches[0]

            x, _, z = centers.T
            nx, _, nz = normals.T
            first = sorted([identify((abs(x - width) < 1e-5) & (nx < -.999)),
                            identify((abs(z - floor) < 1e-5) & (nz > .999) & (x < width))])
            if family == "bevel":
                second = [identify((nx < -.6) & (nz > .6))]
            else:
                second = sorted([identify((abs(x - (82 - width)) < 1e-5) & (nx > .999)),
                                 identify((abs(z - other) < 1e-5) & (nz > .999) & (x > 82 - width))])
            yield path, family, [(8, first), (0 if family == "bevel" else 8, second)], prepared


def cases(directory, previous, engine):
    manifest = json.loads((previous / "probe.json").read_text(encoding="utf-8"))
    for item in manifest["rows"]:
        path = previous / item["file"]
        yield path, item["family"], [(item["truth"], item["faces"])], engine.prepare_part(path)
    yield from controls(directory, engine)


def score(predictions, targets):
    touched = [(p["class_id"], p["face_ids"]) for p in predictions
               if any(set(faces).intersection(p["face_ids"]) for _, faces in targets)]
    return dict(correct=all(t in touched for t in targets),
                split=any(sum(bool(set(faces).intersection(p)) for _, p in touched) > 1 for _, faces in targets),
                merged=any(sum(bool(set(faces).intersection(p)) for _, faces in targets) > 1 for _, p in touched),
                predictions=touched)


def run(args):
    torch.set_num_threads(1)
    previous = json.loads((args.probes / "probe.json").read_text(encoding="utf-8"))
    if previous["checkpoint_sha256"] != file_sha256(args.base):
        raise ValueError("Previous probe set did not use this baseline")
    engines = [create_inference_engine(path, "cpu", "unified") for path in (args.base, args.checkpoint)]
    out = args.checkpoint.parent / "probes"
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for path, family, targets, prepared in cases(out, args.probes, engines[0]):
        base, new = [score(engine.infer_part(path, prepared=prepared)["instances"], targets) for engine in engines]
        rows.append(dict(file=path.name, family=family, sha256=file_sha256(path), targets=targets,
                         base=base, candidate=new))
    summary = {}
    for family in sorted({r["family"] for r in rows}):
        subset = [r for r in rows if r["family"] == family]
        summary[family] = dict(parts=len(subset), **{
            key: {metric: sum(r[key][metric] for r in subset) for metric in ("correct", "split", "merged")}
            for key in ("base", "candidate")})
    payload = dict(checkpoint_sha256=file_sha256(args.checkpoint), base_sha256=file_sha256(args.base),
                   summary=summary, rows=rows)
    (out / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "checkpoint", "probes"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(parser.parse_args())
