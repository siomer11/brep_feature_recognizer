"""Check routing, segmentation, dimensions and connectivity on freshly exported STEP copies."""
import argparse
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

from scripts.verify_plate_roundtrip import face_map
from scripts.verify_profile_release import checkpoint, write, create_inference_engine, prepare_workbench_result
from src.dataset.assembly_benchmark import _write_step
from src.parsing.step_parser import STEPParser


def check(base, current, mapping, transform):
    if current["profile_route"]["branch"] != "plate":
        raise ValueError("Did not select the axial model")
    scale = abs(transform.ScaleFactor())
    def key(row, f):
        return row["class_en"], tuple(sorted(f[i] for i in row["face_ids"]))
    expected = {key(r, range(base["num_faces"])): r for r in base["instances"]}
    match = {r["instance_id"]: expected[key(r, mapping)] for r in current["instances"]}
    assert len(match) == len(expected) == len({r["instance_id"] for r in match.values()})
    m = np.array([[transform.Value(i, j) for j in range(1, 5)] for i in range(1, 4)])
    err = 0.
    count = 0
    for row in current["instances"]:
        ref = match[row["instance_id"]]["plate_evidence"]
        ev = row["plate_evidence"]
        linked = sorted(match[i]["instance_id"] for i in ev["connected_instance_ids"])
        assert linked == ref["connected_instance_ids"]
        assert ev["depth_source"] == ref["depth_source"] and ev["measurement_notes"] == ref["measurement_notes"]
        assert {mapping[i] for e in ev["limiting_floors"] for i in e["floor_faces"]} == {
            i for e in ref["limiting_floors"] for i in e["floor_faces"]}
        dims, original = ev["dimensions"], ref["dimensions"]
        assert dims.keys() == original.keys(), (row["class_en"], dims.keys() ^ original.keys())
        for name, value in dims.items():
            a, b = np.asarray(value), np.asarray(original[name])
            assert a.shape == b.shape
            if name.endswith("_xyz_mm"):
                delta = cdist(np.atleast_2d(a), np.atleast_2d(b @ m[:, :3].T + m[:, 3]))
                maximum = delta[linear_sum_assignment(delta)].max()
            else:
                maximum = np.max(np.abs(a - scale * b))
            if maximum > 1e-4:
                raise ValueError((row["class_en"], name, maximum))
            err = max(err, float(maximum))
            count += 1
    return dict(instances=len(match), groups=len(current["plate_inspection"]["groups"]),
                dimension_fields=count, max_error_mm=err, sha256=current["part_sha256"])


def verify(dest):
    torch.set_num_threads(3)
    dest.mkdir(exist_ok=True, parents=True)
    file = ROOT / "data/VP-01/VP-01.step"
    engine = create_inference_engine(checkpoint("profiles"), "cpu", "unified")
    infer = lambda p: prepare_workbench_result(engine.infer_part(p, include_mesh=True, diagnostics=False))
    base = infer(file)
    parser = STEPParser(heal_topology=False)
    raw = parser.parse(file)
    log = []
    for tag, angle, scale, shift in (
        ("tilt", 1.214, 1., (274., -882., 390.)),
        ("small", 2.048, .63, (-527., 390., 44.)),
        ("large", -1.2, 1.87, (1250., -470., -122.)),
    ):
        t = gp_Trsf()
        t.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(3., -5., 2.)), angle)
        t.SetScaleFactor(scale)
        t.SetTranslationPart(gp_Vec(*shift))
        shape = BRepBuilderAPI_Transform(raw.shape, t, True).Shape()
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "rotated.step"
            _write_step(shape, copy)
            current = infer(copy)
            transformed = parser.parse(copy)
        mapping, delta = face_map(raw, transformed, t)
        stats = check(base, current, mapping, t)
        log.append(dict(variant=tag, angle_rad=angle, scale=scale, translation_mm=shift,
                        max_centroid_delta_mm=delta, **stats))
        write(dest / "transformed.json", log)
        print(tag, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    verify(p.parse_args().dest)
