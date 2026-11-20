import math

import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace,
                                    BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeWire)
from OCC.Core.BRepLib import breplib
from OCC.Core.BRepOffsetAPI import BRepOffsetAPI_MakePipeShell
from OCC.Core.BRepPrimAPI import (BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder,
                                 BRepPrimAPI_MakeRevol)
from OCC.Core.Geom import Geom_CylindricalSurface
from OCC.Core.Geom2d import Geom2d_Line
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Dir, gp_Dir2d, gp_Pnt, gp_Pnt2d

from src.holes.assembly import recognize_hole_assembly
from src.holes.solids import partition_solids
from src.holes.taxonomy import THREADED_HOLE_ID
from src.holes.thread_geometry import (annotate_mating_threads, detect_external_threads,
                                       recognize_modeled_internal_threads)
from src.parsing.step_parser import STEPParser


def _polygon(points):
    polygon = BRepBuilderAPI_MakePolygon()
    for x, z in points:
        polygon.Add(gp_Pnt(x, 0, z))
    polygon.Close()
    return polygon.Wire()


def _block_with_hole(radius, z, height, x=0):
    blank = BRepPrimAPI_MakeBox(gp_Pnt(x-6, -6, z), 12, 12, height).Shape()
    axis = gp_Ax2(gp_Pnt(x, 0, z-1), gp_Dir(0, 0, 1))
    tool = BRepPrimAPI_MakeCylinder(axis, radius, height+2).Shape()
    return BRepAlgoAPI_Cut(blank, tool).Shape()


def _helical_cutter(start=2.):
    radius, lead, turns = 2., .85, 4
    axial = gp_Dir(0, 0, 1)
    surface = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 0, 0), axial), radius)
    slope = lead/math.tau
    curve = Geom2d_Line(gp_Pnt2d(0, start), gp_Dir2d(1, slope))
    edge = BRepBuilderAPI_MakeEdge(curve, surface, 0, turns * math.tau * math.hypot(1, slope)).Edge()
    breplib.BuildCurves3d(edge)
    sweep = BRepOffsetAPI_MakePipeShell(BRepBuilderAPI_MakeWire(edge).Wire())
    sweep.SetMode(axial)
    sweep.Add(_polygon([(1.85, start-.23), (2.35, start-.06), (2.35, start+.06), (1.85, start+.23)]))
    sweep.Build()
    assert sweep.IsDone() and sweep.MakeSolid()
    return sweep.Shape()


def test_modeled_helix_in_a_bore_requires_helical_edges_and_inward_material(tmp_path):
    parser = STEPParser(heal_topology=False)
    blank = _block_with_hole(2., 0, 8)
    smooth = parser.parse(blank)
    assert recognize_modeled_internal_threads(smooth, partition_solids(smooth)[0][0]) == []

    threaded = BRepAlgoAPI_Cut(blank, _helical_cutter()).Shape()
    path = tmp_path / 'modeled_thread.step'
    writer = STEPControl_Writer()
    assert writer.Transfer(threaded, STEPControl_AsIs) == IFSelect_RetDone
    assert writer.Write(str(path)) == IFSelect_RetDone
    threads, _, _ = recognize_hole_assembly(STEPParser().parse(path))
    assert len(threads) == 1
    instance = threads[0]
    assert instance['class_id'] == THREADED_HOLE_ID
    assert instance['thread']['status'] == 'modeled_internal_thread'
    assert instance['thread']['major_diameter_mm'] == pytest.approx(4.7, abs=1e-4)
    assert instance['thread']['minor_diameter_mm'] == pytest.approx(4.0, abs=1e-4)
    assert instance['thread']['lead_mm'] == pytest.approx(.85, abs=1e-4)
    assert len(instance['evidence']['helical_edge_ids']) >= 2


def test_two_threaded_blind_holes_separated_on_one_axis():
    workpiece = BRepPrimAPI_MakeBox(gp_Pnt(-6, -6, 0), 12, 12, 20).Shape()
    for base, start in [(-1., 2.), (12., 14.)]:
        axis = gp_Ax2(gp_Pnt(0, 0, base), gp_Dir(0, 0, 1))
        bore = BRepPrimAPI_MakeCylinder(axis, 2., 9.).Shape()
        workpiece = BRepAlgoAPI_Cut(workpiece, bore).Shape()
        workpiece = BRepAlgoAPI_Cut(workpiece, _helical_cutter(start)).Shape()
    part = STEPParser(heal_topology=False).parse(workpiece)
    holes, solids, _ = recognize_hole_assembly(part)
    assert len(solids) == 1
    assert [hole['class_id'] for hole in holes] == [THREADED_HOLE_ID, THREADED_HOLE_ID]
    assert not set(holes[0]['face_ids']).intersection(holes[1]['face_ids'])


def test_modeled_external_thread_on_a_hollow_port():
    outer = BRepPrimAPI_MakeCylinder(2.2, 8.).Shape()
    axis = gp_Ax2(gp_Pnt(0, 0, -1), gp_Dir(0, 0, 1))
    bore = BRepPrimAPI_MakeCylinder(axis, 1., 10.).Shape()
    tube = BRepAlgoAPI_Cut(outer, bore).Shape()
    port = BRepAlgoAPI_Cut(tube, _helical_cutter()).Shape()
    part = STEPParser(heal_topology=False).parse(port)
    regions, _ = partition_solids(part)
    profiles = detect_external_threads(part, regions)
    assert len(profiles) == 1
    profile = profiles[0]
    assert profile['evidence'] == 'modeled_external_thread'
    assert profile['major_diameter_mm'] == pytest.approx(4.4, abs=1e-4)
    assert profile['minor_diameter_mm'] == pytest.approx(3.7, abs=1e-4)
    assert profile['lead_mm'] == pytest.approx(.85, abs=1e-4)
    assert 'pitch_mm' not in profile
    assert not recognize_modeled_internal_threads(part, regions[0])


def _annular_screw():
    path = [(0, 0)]
    for turn in range(7):
        z = .65 * turn
        path.extend([(1.37, z), (1.75, z+.24), (1.75, z+.4)])
    end = .65 * 7
    path.extend([(1.37, end), (0, end)])
    face = BRepBuilderAPI_MakeFace(_polygon(path)).Face()
    axis = gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    return BRepPrimAPI_MakeRevol(face, axis, math.tau, True).Shape()


def test_fastener_geometry_separates_clearance_mating_and_offset_holes():
    assembly = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(assembly)
    for shape in (_annular_screw(), _block_with_hole(2.1, .6, 1.2),
                  _block_with_hole(1.6, 2., 1.2), _block_with_hole(1.6, 2., 1.2, x=12)):
        builder.Add(assembly, shape)
    part = STEPParser(heal_topology=False).parse(assembly)
    regions, _ = partition_solids(part)
    threads = detect_external_threads(part, regions)
    assert len(threads) == 1 and threads[0]['solid_id'] == 0
    assert threads[0]['major_diameter_mm'] == pytest.approx(3.50, abs=1e-4)
    assert threads[0]['pitch_mm'] == pytest.approx(.65, abs=1e-4)
    assert all(not recognize_modeled_internal_threads(part, region) for region in regions)
    holes = [dict(solid_id=region.solid_id, face_ids=region.face_ids, parameters={'axis_vector': [0, 0, 1]})
             for region in regions[1:]]
    annotate_mating_threads(part, holes, threads)
    assert holes[0]['fastener_relation']['status'] == 'coaxial_fastener_clearance'
    assert 'thread' not in holes[0]
    assert holes[1]['thread']['status'] == 'possible_mating_thread'
    assert 'fastener_relation' not in holes[2]
