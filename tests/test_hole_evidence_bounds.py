from pathlib import Path

import numpy as np
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Shell, TopoDS_Solid, topods

from src.holes import evidence
from src.holes.solids import SolidRegion, bounded_material_probe
from src.parsing.step_parser import STEPParser


DATA = Path(__file__).resolve().parents[1] / 'data' / 'synthetic_steps'


def test_bounded_material_probe_preserves_near_boundary_classification(monkeypatch):
    tolerance = 1e-4
    solid = BRepPrimAPI_MakeBox(10, 10, 10).Solid()
    region = SolidRegion(0, solid, ())
    points = [(2., 2., 2.), (10. + tolerance / 2, 2., 2.), (11., 2., 2.)]
    expected = [region.contains(p, tolerance) for p in points]
    original = region.contains
    calls = []

    def classify(point, tol):
        calls.append(point)
        return original(point, tol)

    monkeypatch.setattr(region, 'contains', classify)
    inside = bounded_material_probe(region, tolerance)
    assert [inside(p) for p in points] == expected
    assert calls == points[:2]


def test_reversed_and_open_solids_use_original_classifier(monkeypatch):
    solid = BRepPrimAPI_MakeBox(10, 10, 10).Solid()
    builder = BRep_Builder()
    shell, open_solid = TopoDS_Shell(), TopoDS_Solid()
    builder.MakeShell(shell)
    builder.MakeSolid(open_solid)
    builder.Add(shell, TopExp_Explorer(solid, TopAbs_FACE).Current())
    builder.Add(open_solid, shell)

    for shape in (topods.Solid(solid.Reversed()), open_solid):
        region = SolidRegion(0, shape, ())
        # An untrusted orientation/topology is never short-circuited, even
        # when its delegated classification considers a far point material.
        monkeypatch.setattr(region, 'contains', lambda point, tolerance: True)
        assert bounded_material_probe(region, 1e-4)((20., 20., 20.))


def test_bounded_probe_preserves_real_step_evidence_bytes(monkeypatch):
    parsed = STEPParser(heal_topology=False).parse(DATA / 'part_033.step')
    edges = np.asarray([(i, j) for i, row in enumerate(parsed.face_adj_list) for j, _ in row]).T
    accelerated = evidence.extract_hole_evidence(parsed, edges)
    monkeypatch.setattr(evidence, 'bounded_material_probe', lambda region, tol: lambda p: region.contains(p, tol))
    reference = evidence.extract_hole_evidence(parsed, edges)
    assert all(accelerated[key].tobytes() == reference[key].tobytes() for key in reference)
