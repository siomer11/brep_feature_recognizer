"""Rebuild two geometrically different, synthetic controls without touching data/VP-01.

These are recognition probes only. Neither design is rated for manufacture.
Only the STEP is passed to the frozen recognizer. Boolean provenance is used
afterwards to establish the new face sets, including interrupted slot walls.
"""
from pathlib import Path
import argparse
from collections import Counter
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import numpy as np
from scripts import generate_vacuum_plate as cad
from scripts.audit_profile_plate import compare_parameters
from scripts.review_plate_stages import FAMILY, compare, predictions, render, write
from src.dataset.assembly_benchmark import _shape_map, _write_step, match_roundtrip_faces
from src.desktop.engine import checkpoint
from src.inference import create_inference_engine
from src.instances.data import validate_face_order, file_sha256
from src.parsing.step_parser import STEPParser
from src.semantics.candidate_view import prepare_workbench_result


def modify(part, thickness):
    # Two additional horizontal cuts interrupt five narrow vertical passages.
    # Place four more bores between existing openings in the central web.
    for y in (43.5, 64.5):
        a, b = (-35., y), (35., y)
        part.cut(cad.oval(a, b, 1.4, thickness - 1.12, 2.12), "圆端盲槽",
                 xy_mm=[0., y], zone="B", side="正面", group="分流",
                 depth_mm=1.12, width_mm=2.8, ends_mm=[a, b])
    for x in (-117.5, -95., 95., 117.5):
        part.cut(cad.cylinder(x, 0., -1., 2.35, thickness + 2.), "直通孔",
                 xy_mm=[x, 0.], zone="中梁", side="正面", group="孔系",
                 depth_mm=thickness, diameter_mm=4.7)


def audit(engine, folder, tag, title, *, parameters, extra=False):
    output = folder / tag
    output.mkdir(exist_ok=True, parents=True)
    with patch.multiple(cad, **parameters):
        part = cad.build()
        if extra:
            modify(part, cad.T)
    original_volume, _ = cad.solid_metrics(part.shape)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "control.step"
        solids = _shape_map(part.shape, cad.TopAbs_SOLID)
        assert solids.Extent() == 1
        _write_step(solids.FindKey(1), path)
        result = prepare_workbench_result(engine.infer_part(path, include_mesh=True, diagnostics=True))
        assert result["profile_route"]["branch"] == "plate"
        parsed = STEPParser(heal_topology=False).parse(path)
        validate_face_order(parsed)
        imported_volume, _ = cad.solid_metrics(parsed.shape)
        assert abs(original_volume - imported_volume) < original_volume * 1e-6
        sha = file_sha256(path)
        (output / (tag + ".step")).write_bytes(path.read_bytes())
    mapping = match_roundtrip_faces([f for f, _ in part.faces], parsed.faces)
    owners = [part.faces[i][1] for i in mapping]
    features = [dict(feature_id=i, **feature, face_ids=[j for j, owner in enumerate(owners) if owner == i],
                     family=FAMILY[feature["kind"].replace(" ", "")] if i else "base")
                for i, feature in enumerate(part.features)]
    assert all(f["face_ids"] for f in features)
    doc = dict(features=features, face_count=len(owners), face_to_operation=owners, sha256=sha)
    write(output / "history.json", doc)
    rows = predictions(doc, result)
    stats, ops, status, assignment = compare(doc, rows)
    checks = Counter()
    dimensions = []
    for op in ops:
        if not op["fine"]:
            continue
        ev = rows[op["best"]]["evidence"]
        fields = compare_parameters(features[op["id"]]["parameters"], ev["dimensions"])
        checks.update(item["status"] for item in fields)
        dimensions.extend(dict(**item, operation=op["id"]) for item in fields
                          if item["status"] in ("mismatch", "unresolved"))
    summary = dict(sha256=sha, parameters=parameters, route=result["profile_route"], stats=stats,
                   faces=len(owners), dimension_checks=dict(checks), dimension_differences=dimensions,
                   discrepancies=[item for item in ops if not item["fine"]])
    write(output / "audit.json", summary)
    family = [rows[p]["family"] if p >= 0 else "empty" for p in assignment]
    pack = dict(title=title, summary=stats, operations=ops, status=status, family=family)
    mesh = [[np.ravel(m["vertices"]).tolist(), np.ravel(m["triangles"]).tolist(), owners[m["face_id"]]]
            for m in result["mesh"]]
    render(doc, pack, output, face_mesh=mesh)
    print(tag, stats["count"], stats["truth"], stats["exact"], stats["fine"], checks, flush=True)
    return summary


def run(root):
    torch.set_num_threads(3)
    engine = create_inference_engine(checkpoint("profiles"), "cpu", "unified")
    folder = root / "structure_controls"
    params = dict(T=11.4, G=2.67, GD=2.18, PORT=4.4, FLOW=1.18,
                  FEEDS=dict(cad.FEEDS, A=(0, 28), B=(14, 21), E=(0, -24), F=(-25, -22)))
    results = [audit(engine, folder, "depth", "变体 1 · 改板厚、槽宽、槽深和孔位", parameters=params),
               audit(engine, folder, "crossings", "变体 2 · 增加十个槽交点和四个通孔",
                     parameters=dict(T=cad.T), extra=True)]
    write(folder / "checks.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
