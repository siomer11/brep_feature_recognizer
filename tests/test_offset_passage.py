"""Exercise eccentric shoulder connectivity on independently constructed solids."""

import math

from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf
import pytest

from src.holes.assembly import recognize_hole_assembly
from src.holes.unified import hole_geometry_view
from src.parsing.step_parser import STEPParser


def _part(has_aperture, angle):
    def cut(shape, z, y, radius, depth):
        axis = gp_Ax2(gp_Pnt(0, y, z), gp_Dir(0, 0, 1))
        return BRepAlgoAPI_Cut(shape, BRepPrimAPI_MakeCylinder(axis, radius, depth).Shape()).Shape()

    stock = BRepPrimAPI_MakeBox(gp_Pnt(-15, -15, 0), 30, 30, 16).Shape()
    recessed = cut(cut(stock, 10, 0, 6, 7), 14, 0, 8, 3)
    # Both parts have the same radial projection. The shorter drilling leaves
    # an intact 0.1 mm web between the two air volumes.
    drilled = cut(recessed, -1, 3, 1, 11.5 if has_aperture else 10.9)
    rotation = gp_Trsf()
    rotation.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 2, 3)), angle)
    return STEPParser(heal_topology=False).parse(BRepBuilderAPI_Transform(drilled, rotation, True).Shape())


@pytest.mark.parametrize('angle', [0., math.pi / 3])
def test_open_eccentric_aperture_preserves_source_axes(angle):
    rows, _, owners = recognize_hole_assembly(_part(True, angle))
    assert len(rows) == 2
    candidate, = hole_geometry_view(rows, [], {})['candidates']
    assert candidate['subtype_id'] is None
    assert candidate['parameters']['is_through'] is None
    assert candidate['parameters']['axis_offset_mm'] == pytest.approx(3.)
    assert candidate['parameters']['min_diameter_mm'] == pytest.approx(2.)
    assert candidate['parameters']['max_diameter_mm'] == pytest.approx(16.)
    assert {owners[i] for i in candidate['face_ids']} == {0}
    evidence = candidate['evidence']
    assert evidence['unobstructed_offset_rays'] == 5
    assert [part['face_ids'] for part in evidence['component_faces']] == [
        row['face_ids'] for row in sorted(rows, key=lambda row: len(row['face_ids']), reverse=True)
    ]
    shoulder, = evidence['transition_face_ids']
    assert shoulder in candidate['face_ids']
    connection, = evidence['connection_evidence']
    assert connection['relation'] == 'opens_into'
    assert connection['target_face_ids']
    assert set(connection['target_face_ids']).isdisjoint(candidate['face_ids'])


def test_offset_drillings_separated_by_thin_solid_web_stay_separate():
    rows, _, _ = recognize_hole_assembly(_part(False, 0.))
    assert len(rows) == 2
    candidates = hole_geometry_view(rows, [], {})['candidates']
    assert len(candidates) == 2
    assert all('connection_evidence' not in row['evidence'] for row in candidates)
    assert all(row['parameters'].get('is_through') is False for row in candidates)
