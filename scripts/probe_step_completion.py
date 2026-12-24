"""Recheck the previous 36 controls and two adjacent cuts of the same type."""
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

from scripts.probe_step_ownership import score
from src.dataset.assembly_benchmark import _write_step
from src.inference import create_inference_engine
from src.instances.data import file_sha256, validate_face_order


def adjacent(path, engine, kind, width, span, z):
    """Two cuts at different heights. Match original planes after STEP round trip."""
    shape = BRepPrimAPI_MakeBox(90., span, 42.).Shape()
    planes = []
    for w, y, h in ((width, span * .7, z), (width * .48, span * .35, z * .5)):
        if kind == 22:
            tool = BRepPrimAPI_MakeBox(gp_Pnt(-1, -1, h), w + 1, y + 1, 45.).Shape()
            sides = [(np.array([1., 0, 0]), w), (np.array([0., 1, 0]), y)]
        else:
            # A pentagonal profile spanning the blank with two sloped walls.
            slope = .6 * w / span
            x = .7 * w - slope
            poly = BRepBuilderAPI_MakePolygon()
            for a, b in ((-1, -1), (x, -1), (w, span/2), (x, span+1), (-1, span+1)):
                poly.Add(gp_Pnt(a, b, h))
            poly.Close()
            tool = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(poly.Wire()).Face(), gp_Vec(0, 0, 45.)).Shape()
            sides = [(np.array([1., -slope, 0]), .7 * w), (np.array([1., slope, 0]), 1.3 * w)]
        shape = BRepAlgoAPI_Cut(shape, tool).Shape()
        planes.append([*sides, (np.array([0., 0, 1]), h)])
    if not BRepCheck_Analyzer(shape).IsValid():
        raise ValueError(f"{path}: invalid control")
    _write_step(shape, path)
    parsed = engine.prepare_part(path).prep.parsed
    validate_face_order(parsed)
    targets = []
    for surfaces in planes:
        ids = []
        for normal, offset in surfaces:
            aligned = np.abs(parsed.face_normals @ normal) / np.linalg.norm(normal) > .999999
            matched = aligned & (abs(parsed.face_centroids @ normal - offset) < 1e-5)
            face, = np.flatnonzero(matched).tolist()
            ids.append(face)
        targets.append((kind, sorted(ids)))
    if len(set(targets[0][1] + targets[1][1])) != 6:
        raise ValueError("Overlapping round-trip face identities")
    return targets


def run(args):
    torch.set_num_threads(1)
    engines = [create_inference_engine(path, "cpu", "unified") for path in (args.base, args.checkpoint)]
    previous = args.base.parent / "probes"
    prior = json.loads((previous / "results.json").read_text(encoding="utf-8"))
    if prior["checkpoint_sha256"] != file_sha256(args.base):
        raise ValueError("Probe baseline changed")
    out = args.checkpoint.parent / "probes"
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    def check(path, family, targets):
        prepared = engines[0].prepare_part(path)
        left, right = [score(m.infer_part(path, prepared=prepared)["instances"], targets) for m in engines]
        rows.append(dict(file=path.name, family=family, sha256=file_sha256(path), targets=targets,
                         base=left, candidate=right))

    for row in prior["rows"]:
        path = previous / row["file"]
        if not path.exists():
            path = args.probes / row["file"]
        if file_sha256(path) != row["sha256"]:
            raise ValueError(f"{path}: previous probe changed")
        check(path, row["family"], [(k, faces) for k, faces in row["targets"]])
    for kind in (9, 22):
        for i, dims in enumerate(((35., 60., 22.), (47., 53., 26.), (40., 82., 18.), (50., 70., 30.))):
            path = out / f"adjacent_{kind}_{i}.step"
            check(path, f"adjacent_{kind}", adjacent(path, engines[0], kind, *dims))
    summary = {}
    for family in sorted({r["family"] for r in rows}):
        group = [r for r in rows if r["family"] == family]
        summary[family] = dict(parts=len(group), **{
            k: {m: sum(r[k][m] for r in group) for m in ("correct", "split", "merged")}
            for k in ("base", "candidate")})
    payload = dict(checkpoint_sha256=file_sha256(args.checkpoint), base_sha256=file_sha256(args.base),
                   summary=summary, rows=rows)
    (out / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "checkpoint", "probes"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(parser.parse_args())
