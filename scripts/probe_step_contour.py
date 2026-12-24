"""Paired CAD checks on a fixed checkpoint. Only the step is annotated."""

import argparse
import json
from pathlib import Path
import sys

import torch
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset.assembly_benchmark import _write_step
from src.inference import create_inference_engine
from src.instances.data import file_sha256, validate_face_order
from src.instances.step_contour import STEP_CLASSES, contour_features


def build(family, width, length, floor, shift):
    """Same blank and cut depth within each pair. Shift only one sketch endpoint."""
    stock = BRepPrimAPI_MakeBox(85., length, 32.).Shape()
    start = width * (1 + min(shift, 0))
    slope = -width * shift / length
    wire = BRepBuilderAPI_MakePolygon()
    for x, y in ((-1., -1.), (start - slope, -1.), (start + slope * (length + 1), length + 1), (-1., length + 1)):
        wire.Add(gp_Pnt(x, y, floor))
    wire.Close()
    profile = BRepBuilderAPI_MakeFace(wire.Wire()).Face()
    tool = BRepPrimAPI_MakePrism(profile, gp_Vec(0, 0, 34. - floor)).Shape()
    part = BRepAlgoAPI_Cut(stock, tool).Shape()
    if family == "drilled":
        axis = gp_Ax2(gp_Pnt(5., .5 * length, -1.), gp_Dir(0., 0., 1.))
        part = BRepAlgoAPI_Cut(part, BRepPrimAPI_MakeCylinder(axis, 2.5, 35.).Shape()).Shape()
    elif family == "interrupted":
        tool = BRepPrimAPI_MakeBox(gp_Pnt(-1., .45 * length, floor - 5), width + 10., .1 * length, 35.).Shape()
        part = BRepAlgoAPI_Cut(part, tool).Shape()
    if not BRepCheck_Analyzer(part).IsValid():
        raise ValueError("Invalid probe solid")
    return part, start, slope


@torch.no_grad()
def probe(checkpoint, out):
    torch.set_num_threads(1)
    engine = create_inference_engine(checkpoint, "cpu", "unified")
    model = engine.model
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    configs = [(22., 63., 21., .30), (32., 48., 12., -.45), (29., 80., 17., .60), (38., 55., 24., -.35)]
    for family in ("plain", "drilled", "interrupted"):
        for index, (width, length, floor, offset) in enumerate(configs):
            for category, shift in zip(STEP_CLASSES, (0., offset)):
                path = out / f"{family}_{index}_{category}.step"
                part, start, slope = build(family, width, length, floor, shift)
                _write_step(part, path)
                prepared = engine.prepare_part(path)
                parsed = prepared.prep.parsed
                validate_face_order(parsed)
                # Locate surviving pieces of the two known cutting planes after
                # STEP round trip. Ignore all other operations when scoring.
                floor_ids, wall_ids = [], []
                for i, (x, y, z) in enumerate(parsed.face_centroids):
                    if not parsed.geo_features[i, 0]:
                        continue
                    if abs(z - floor) < 1e-5 and abs(parsed.face_normals[i, 2]) > .99999:
                        floor_ids.append(i)
                    if abs(x - start - slope * y) < 1e-5 and abs(parsed.face_normals[i, 0]) > .5:
                        wall_ids.append(i)
                count = 2 if family == "interrupted" else 1
                if len(floor_ids) != count or len(wall_ids) != count:
                    raise ValueError(f"{path}: unexpected boundary after export")
                faces = sorted(floor_ids + wall_ids)
                mask = torch.zeros(1, parsed.num_faces, dtype=torch.bool)
                mask[0, faces] = True
                x = contour_features(prepared.prep.to_tensor_dict()["geo"], prepared.aag.to_tensor_dict(), mask)
                prob = (model.step_contour_head(x).softmax(-1) + model.step_boundary_head(x).softmax(-1)) / 2
                result = engine.infer_part(path, prepared=prepared)
                overlaps = [p for p in result["instances"] if set(p["face_ids"]).intersection(faces)]
                exact = next((p for p in overlaps if sorted(p["face_ids"]) == faces), None)
                candidate = exact["class_id"] if exact else None
                original = exact.get("step_classification", {}).get("base_class_id", candidate) if exact else None
                rows.append(dict(file=path.name, family=family, shift=shift, truth=category, faces=faces,
                                 floor_faces=floor_ids, on_true_faces=STEP_CLASSES[int(prob.argmax())],
                                 base_exact=original, candidate_exact=candidate,
                                 intersecting=[(p["face_ids"], p["class_id"]) for p in overlaps]))
    report = dict(checkpoint_sha256=file_sha256(checkpoint), rows=rows)
    (out / "probe.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for key in ("on_true_faces", "base_exact", "candidate_exact"):
        print(key, sum(r[key] == r["truth"] for r in rows), "/", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    probe(args.checkpoint, args.output_dir)
