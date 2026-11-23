"""Verify sleeve continuity and material obstructions using independent revolved solids."""

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from src.holes.bore_profile import nested_bore_profiles
from src.holes.solids import partition_solids
from src.parsing.step_parser import STEPParser


def make_part(with_bar=False, diaphragm=False):
    def axis(z):
        return gp_Ax2(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1))

    stock = BRepPrimAPI_MakeCylinder(axis(0), 14, 20).Shape()
    cone = BRepPrimAPI_MakeCone(axis(8), 8, 12 + 1/3, 13).Shape()
    shape = BRepAlgoAPI_Cut(stock, cone).Shape()
    sleeve = BRepPrimAPI_MakeCylinder(axis(0), 8, 10).Shape()
    shape = BRepAlgoAPI_Fuse(shape, sleeve).Shape()
    inner = BRepPrimAPI_MakeCylinder(axis(-1), 3, 8 if diaphragm else 23).Shape()
    shape = BRepAlgoAPI_Cut(shape, inner).Shape()
    if with_bar:
        # A transverse web crosses the otherwise clear centerline while both mouths stay open.
        web = BRepPrimAPI_MakeBox(gp_Pnt(-13, -.5, 15), 26, 1, .5).Shape()
        shape = BRepAlgoAPI_Fuse(shape, web).Shape()
    clean = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
    clean.Build()
    parsed = STEPParser(heal_topology=False).parse(clean.Shape())
    (solid,), _ = partition_solids(parsed)
    surfaces = parsed.face_analytical_info
    inner, = [i for i, s in enumerate(surfaces) if s['type_id'] == 1 and s['is_concave_rotational']]
    outer = [i for i, s in enumerate(surfaces) if s['type_id'] == 2 and s['is_concave_rotational']]
    assert outer
    return parsed, solid, [dict(face_ids=[inner]), dict(face_ids=outer)]


def test_sleeve_has_distinct_material_and_through_faces():
    part, solid, candidates = make_part()
    row, = nested_bore_profiles(part, solid, candidates, solid.face_ids)
    assert set(row['member_indices']) == {0, 1}
    assert row['parameters']['is_through']
    assert row['parameters']['depth_mm'] == pytest.approx(20.)
    assert row['parameters']['min_diameter_mm'] == pytest.approx(6.)
    assert row['parameters']['max_diameter_mm'] == pytest.approx(24.)
    assert row['evidence']['unobstructed_axial_rays'] == 5
    shoulder, = row['evidence']['shoulder_face_ids']
    assert set(row['face_ids']) == {shoulder, *candidates[0]['face_ids'], *candidates[1]['face_ids']}
    assert set(row['face_ids']).isdisjoint(row['evidence']['convex_sleeve_face_ids'])
    # A third candidate already owning the joining shoulder precludes an exclusive new mask.
    assert nested_bore_profiles(part, solid, candidates + [dict(face_ids=[shoulder])], solid.face_ids) == []


def test_aligned_mouths_with_centerline_blocked_by_web_stay_separate():
    part, solid, candidates = make_part(with_bar=True)
    assert nested_bore_profiles(part, solid, candidates, solid.face_ids) == []


def test_coaxial_blind_recesses_separated_by_material_stay_separate():
    # The cone and the cylindrical recess open toward opposite ends of the same body.
    # The lower drilling stops below the top of the sleeve, leaving a solid diaphragm.
    part, solid, candidates = make_part(diaphragm=True)
    assert nested_bore_profiles(part, solid, candidates, solid.face_ids) == []
