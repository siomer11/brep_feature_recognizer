import math

from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.Precision import precision
from OCC.Core.gp import gp_Ax3, gp_Cylinder, gp_Dir, gp_Pnt

from src.parsing.step_parser import STEPParser
from src.utils import geo_utils


def test_cylindrical_trim_keeps_large_parameter_offsets():
    cylinder = gp_Cylinder(gp_Ax3(gp_Pnt(0, 0, 500000), gp_Dir(0, 0, 1)), 3.3)
    intervals = ((-500031.350, -500015.475), (500015.475, 500031.350))
    for low, high in intervals:
        face = BRepBuilderAPI_MakeFace(cylinder, 0.0, math.tau, low, high).Face()
        _, _, vmin, vmax = geo_utils.get_face_uv_bounds(face)
        assert math.isclose(vmin, low, rel_tol=0, abs_tol=1e-8)
        assert math.isclose(vmax, high, rel_tol=0, abs_tol=1e-8)
        surface = BRepAdaptor_Surface(face, True)
        span = surface.Value(0.0, vmin).Distance(surface.Value(0.0, vmax))
        assert math.isclose(span, 15.875, abs_tol=1e-8)


def test_open_cascade_infinite_bounds_get_ordered_finite_fallbacks(monkeypatch):
    infinite = precision.Infinite()
    monkeypatch.setattr(geo_utils.breptools, 'UVBounds', lambda _face: (-infinite, infinite, 500000., infinite))
    assert geo_utils.get_face_uv_bounds(None) == (-10000., 10000., 500000., 500001.)


def test_dihedral_uses_centroid_only_for_near_edge_probes(monkeypatch):
    integrate = geo_utils.compute_face_area_and_centroid
    calls = []

    def count(face):
        calls.append(face)
        return integrate(face)

    monkeypatch.setattr(geo_utils, 'compute_face_area_and_centroid', count)
    parser = STEPParser(heal_topology=False)
    ordinary = parser.parse(BRepPrimAPI_MakeBox(10, 10, 10).Shape())
    assert not calls

    tiny = parser.parse(BRepPrimAPI_MakeBox(5e-5, 5e-5, 5e-5).Shape())
    assert calls
    for parsed in (ordinary, tiny):
        assert len(parsed.edge_info_list) == 12
        assert all(edge['convexity_name'] == 'convex' and math.isclose(edge['dihedral_angle'], 1.5 * math.pi)
                   for edge in parsed.edge_info_list)
