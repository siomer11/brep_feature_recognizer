"""Analytic hole recognition on independently constructed CAD shapes."""

import math

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeRevol
from OCC.Core.Geom import Geom_BezierCurve
from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCC.Core.TColgp import TColgp_Array1OfPnt
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt

from src.dataset.step_generator import ParametricHoleSTEPGenerator as Generator
from src.holes.recognizer import recognize_holes
from src.parsing.step_parser import STEPParser
from src.utils.geo_utils import apply_so3_transform_to_shape, random_so3_rotation_matrix
from src.utils.taxonomy import FeatureType


def stock():
    return BRepPrimAPI_MakeBox(gp_Pnt(-25, -25, 0), 50, 50, 25).Shape()


def cylinder(center, direction, radius, length):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*center), gp_Dir(*direction)), radius, length).Shape()


def parse(shape):
    return STEPParser(heal_topology=False).parse(shape)


def test_independent_coaxial_blind_holes_stay_separate_across_material():
    part = Generator._cut_tool(stock(), cylinder((0, 0, -1), (0, 0, 1), 5, 9))
    part = Generator._cut_tool(part, cylinder((0, 0, 26), (0, 0, -1), 5, 9))
    instances = recognize_holes(parse(part))

    assert [item['class_id'] for item in instances] == [FeatureType.FLAT_BLIND_HOLE] * 2
    assert not set(instances[0]['face_ids']).intersection(instances[1]['face_ids'])
    assert [item['parameters']['depth_mm'] for item in instances] == [8., 8.]


@pytest.mark.parametrize('both_ends', [False, True], ids=['single', 'double'])
def test_counterbore_depth_only_spans_continuous_enlargement(both_ends):
    part = Generator._cut_tool(stock(), cylinder((0, 0, -1), (0, 0, 1), 3, 27))
    part = Generator._cut_tool(part, cylinder((0, 0, -1), (0, 0, 1), 5, 3))
    if both_ends:
        part = Generator._cut_tool(part, cylinder((0, 0, 26), (0, 0, -1), 5, 4))

    instance, = recognize_holes(parse(part))
    assert instance['class_id'] == FeatureType.COUNTERBORE_HOLE
    params = instance['parameters']
    assert params['is_through']
    assert params['diameter_mm'] == 6.
    assert params['depth_mm'] == 25.
    assert params['counterbore_diameter_mm'] == 10.
    sections = params['counterbore_sections']
    assert all(section['diameter_mm'] == 10. for section in sections)
    assert sorted(section['depth_mm'] for section in sections) == ([2., 3.] if both_ends else [2.])
    if both_ends:
        assert 'counterbore_depth_mm' not in params
        first, second = sections
        assert first['start_mm'] == 0.
        assert second['end_mm'] == 25.
        assert second['start_mm'] - first['end_mm'] == 20.
    else:
        assert params['counterbore_depth_mm'] == 2.


def test_orthogonal_crossing_joins_both_sides_of_a_split_bore():
    part = Generator._cut_tool(stock(), cylinder((0, 0, -1), (0, 0, 1), 5, 28))
    part = Generator._cut_tool(part, cylinder((-26, 0, 12), (1, 0, 0), 3, 52))
    instances = recognize_holes(parse(part))

    assert len(instances) == 1
    assert instances[0]['class_id'] == FeatureType.INTERSECTING_HOLE
    assert instances[0]['evidence']['opening_count'] == 4
    params = instances[0]['parameters']
    assert params['scope'] == 'reference_bore_only'
    assert sorted((a['diameter_mm'], a['depth_mm'], a['is_through']) for a in params['axes']) == [
        (6., 50., True), (10., 25., True),
    ]
    small, large = sorted(instances[0]['axis_candidates'], key=lambda c: c['parameters']['diameter_mm'])
    assert len(small['face_ids']) == 2 and len(large['face_ids']) == 1
    assert set(small['face_ids']).isdisjoint(large['face_ids'])
    assert set(small['face_ids'] + large['face_ids']) == set(instances[0]['face_ids'])
    assert [(c['class_id'], c['parameters']['depth_mm'], c['parameters']['is_through']) for c in (small, large)] == [
        (FeatureType.THROUGH_HOLE, 50., True), (FeatureType.THROUGH_HOLE, 25., True),
    ]
    assert small['evidence']['intersection_wall_face_ids'] == large['face_ids']
    assert large['evidence']['intersection_wall_face_ids'] == small['face_ids']


def test_crossing_branches_separated_by_material_have_distinct_axis_candidates():
    # Independent coaxial blind holes, each communicating with a different transverse passage.
    part = stock()
    for center, direction, radius, depth in (
        ((0, 0, -1), (0, 0, 1), 4, 10), ((0, 0, 26), (0, 0, -1), 4, 10),
        ((-26, 0, 4), (1, 0, 0), 2, 52), ((-26, 0, 21), (1, 0, 0), 2, 52),
    ):
        part = Generator._cut_tool(part, cylinder(center, direction, radius, depth))
    systems = recognize_holes(parse(part))
    candidates = [candidate for system in systems for candidate in system['axis_candidates']]
    blind = [c for c in candidates if c['class_id'] == FeatureType.FLAT_BLIND_HOLE]
    assert len(systems) == len(blind) == 2
    assert len(candidates) == 4
    assert all(not c['parameters']['is_through'] and c['parameters']['depth_mm'] == 9. for c in blind)
    assert set(blind[0]['face_ids']).isdisjoint(blind[1]['face_ids'])


@pytest.mark.parametrize('island', [False, True], ids=['blind-slot', 'annular-slot-with-inner-drilling'])
def test_obround_candidate_distinguishes_a_raised_island(island):
    outer, _ = Generator.make_hole_cutter('obround_slot_hole', 0, 0, 25, 25, dict(radius=6, depth=7))
    if island:
        core, _ = Generator.make_hole_cutter('obround_slot_hole', 0, 0, 25, 25, dict(radius=4, depth=15))
        outer = Generator._cut_tool(outer, core)
    part = Generator._cut_tool(stock(), outer)
    if island:
        part = Generator._cut_tool(part, cylinder((-5, 0, -1), (0, 0, 1), 2, 28))
    unified = ShapeUpgrade_UnifySameDomain(part, True, True, False)
    unified.Build()
    observations = recognize_holes(parse(unified.Shape()))
    obround, = [h for h in observations if h['class_id'] == FeatureType.OBROUND_SLOT_HOLE]
    if island:
        assert obround['axis_candidates'] == []
        assert obround['evidence']['axis_candidate_exclusion_reason'] == 'annular_slot_floor_with_raised_island'
        drilled, = [h for h in observations if h['class_id'] == FeatureType.THROUGH_HOLE]
        assert drilled['parameters']['diameter_mm'] == 4.
    else:
        assert 'axis_candidates' not in obround and obround['parameters']['depth_mm'] == 7.


@pytest.mark.parametrize('conical_main', [False, True], ids=['cylinder-cone', 'cone-cone'])
def test_side_taper_opening_into_main_bore_includes_both_axes(conical_main):
    axis = gp_Ax2(gp_Pnt(0, 0, -1), gp_Dir(0, 0, 1))
    main_tool = (BRepPrimAPI_MakeCone(axis, 6, 10, 27) if conical_main
                 else BRepPrimAPI_MakeCylinder(axis, 6, 27)).Shape()
    side_axis = gp_Ax2(gp_Pnt(-26, 0, 12), gp_Dir(1, 0, 0))
    side_tool = BRepPrimAPI_MakeCone(side_axis, 4, 2, 28).Shape()
    part = Generator._cut_tool(Generator._cut_tool(stock(), main_tool), side_tool)
    parsed = parse(part)
    bore_faces = {i for i, info in enumerate(parsed.face_analytical_info)
                  if info['type_id'] in (1, 2) and info['is_concave_rotational']}

    instance, = recognize_holes(parsed)
    assert instance['class_id'] == FeatureType.INTERSECTING_HOLE
    assert set(instance['face_ids']) == bore_faces
    assert instance['evidence']['opening_count'] == 3
    main, side = sorted(instance['parameters']['axes'], key=lambda branch: abs(branch['axis_vector'][0]))
    assert abs(np.dot(main['axis_vector'], side['axis_vector'])) < 1e-6
    assert set(main['face_ids']).isdisjoint(side['face_ids'])
    assert set(main['face_ids']) | set(side['face_ids']) == bore_faces
    for branch in (main, side):
        assert 0 < branch['min_diameter_mm'] <= branch['max_diameter_mm']
        assert branch['depth_mm'] > 0
        assert branch['segments']
    assert all(segment['surface'] == 'cone' for segment in side['segments'])
    assert side['min_diameter_mm'] < side['max_diameter_mm']
    assert main['is_through']


def _part_with_internal_taper(top_depth):
    part = BRepPrimAPI_MakeBox(gp_Pnt(-10, -10, 0), 20, 20, 10).Shape()
    lower = cylinder((0, 0, -1), (0, 0, 1), 3, 5)
    transition_axis = gp_Ax2(gp_Pnt(0, 0, 4), gp_Dir(0, 0, 1))
    transition = BRepPrimAPI_MakeCone(transition_axis, 3, 2, 2).Shape()
    upper = cylinder((0, 0, 6), (0, 0, 1), 2, top_depth - 6)
    for tool in (lower, transition, upper):
        part = Generator._cut_tool(part, tool)
    return part


@pytest.mark.parametrize(('top_depth', 'through', 'depth'), [(11, True, 10), (9, False, 9)],
                         ids=['through', 'blind'])
def test_internal_conical_transition_keeps_both_cylindrical_sections(top_depth, through, depth):
    parsed = parse(_part_with_internal_taper(top_depth))
    hole, = recognize_holes(parsed)

    assert hole['class_id'] == FeatureType.MULTISTEP_HOLE
    assert hole['parameters']['is_through'] is through
    assert hole['parameters']['diameter_mm'] == pytest.approx(4)
    assert hole['parameters']['depth_mm'] == pytest.approx(depth)
    assert hole['evidence']['opening_count'] == (2 if through else 1)
    cone, = hole['evidence']['internal_conical_transition_face_ids']
    assert hole['face_roles'][cone] == 'conical_transition_wall'
    assert 'coaxial_cylinders_connected_by_internal_conical_transition' in hole['evidence']['notes']
    segments = hole['parameters']['segments']
    assert [segment['surface'] for segment in segments] == ['cylinder', 'cone', 'cylinder']
    assert sorted(segment['min_diameter_mm'] for segment in segments if segment['surface'] == 'cylinder') == [4, 6]
    assert segments[1]['min_diameter_mm'] == pytest.approx(4)
    assert segments[1]['max_diameter_mm'] == pytest.approx(6)
    assert segments[1]['included_angle_deg'] == pytest.approx(2 * math.degrees(math.atan(.5)))
    expected_faces = {i for i, info in enumerate(parsed.face_analytical_info) if info['is_concave_rotational']}
    assert expected_faces <= set(hole['face_ids'])


def test_internal_taper_survives_rotation_and_step_reexport(tmp_path):
    shape = _part_with_internal_taper(11)
    rotation = random_so3_rotation_matrix(seed=364)
    moved = apply_so3_transform_to_shape(shape, rotation, translation=np.array([-17., 38., 24.]))
    path = tmp_path / 'internal_taper.step'
    Generator.save_step(moved, path)
    hole, = recognize_holes(parse(path))

    assert hole['class_id'] == FeatureType.MULTISTEP_HOLE
    assert hole['parameters']['is_through']
    assert hole['parameters']['diameter_mm'] == pytest.approx(4)
    assert hole['parameters']['depth_mm'] == pytest.approx(10)
    assert len(hole['evidence']['internal_conical_transition_face_ids']) == 1
    cone, = [segment for segment in hole['parameters']['segments'] if segment['surface'] == 'cone']
    assert cone['min_diameter_mm'] == pytest.approx(4)
    assert cone['max_diameter_mm'] == pytest.approx(6)
    assert cone['included_angle_deg'] == pytest.approx(2 * math.degrees(math.atan(.5)))


def test_toroidal_round_mouth_and_analytic_dimension():
    part, _ = Generator.create_single_hole_part('through_hole')
    parsed = parse(part)
    top_edge = next(edge for edge, info in zip(parsed.edges, parsed.edge_info_list)
                    if info['curve_type_id'] == 1 and info['center'][2] > 20)
    fillet = BRepFilletAPI_MakeFillet(part)
    fillet.Add(.6, top_edge)
    fillet.Build()
    assert fillet.IsDone()

    instance, = recognize_holes(parse(fillet.Shape()))
    assert instance['class_id'] == FeatureType.CHAMFERED_FILLETED_HOLE
    assert instance['parameters']['fillet_radius_mm'] == pytest.approx(.6)
    assert 'entry_chamfer_fillet' in instance['face_roles'].values()


def test_external_cylinder_and_open_arc_groove_are_not_holes():
    pin = cylinder((0, 0, 0), (0, 0, 1), 5, 25)
    open_groove = Generator._cut_tool(stock(), cylinder((-25, 0, -1), (0, 0, 1), 5, 27))
    assert recognize_holes(parse(pin)) == []
    assert recognize_holes(parse(open_groove)) == []


def test_revolved_blend_connects_both_openings_of_a_stepped_bore():
    # Revolve a radial section with a smooth blend between the cylinder and cone.
    rim_points = [(2, 0), (2, 3), (2.5, 4), (4, 6), (4.6, 6), (4.6, 8), (8, 8), (8, 0)]
    points = [gp_Pnt(r, 0, z) for r, z in rim_points]
    poles = TColgp_Array1OfPnt(1, 3)
    for i, point in enumerate((points[1], gp_Pnt(2, 0, 3.5), points[2]), 1):
        poles.SetValue(i, point)
    outline = BRepBuilderAPI_MakeWire()
    for i, start in enumerate(points):
        if i == 1:
            edge = BRepBuilderAPI_MakeEdge(Geom_BezierCurve(poles)).Edge()
        else:
            edge = BRepBuilderAPI_MakeEdge(start, points[(i + 1) % len(points)]).Edge()
        outline.Add(edge)
    section = BRepBuilderAPI_MakeFace(outline.Wire()).Face()
    ring = BRepPrimAPI_MakeRevol(section, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 2 * math.pi).Shape()
    block = BRepPrimAPI_MakeBox(gp_Pnt(-5, -5, -1), 10, 10, 10).Shape()
    shape = BRepAlgoAPI_Common(ring, block).Shape()

    hole, = recognize_holes(parse(shape))
    assert hole['class_id'] == FeatureType.COUNTERBORE_HOLE
    assert hole['parameters']['is_through']
    assert hole['parameters']['depth_mm'] == pytest.approx(8.)
    assert hole['evidence']['opening_count'] == 2
    assert len(hole['face_ids']) == 5
    transition, = hole['evidence']['blend_transition_face_ids']
    segment, = [s for s in hole['parameters']['segments'] if s['surface'] == 'axisymmetric_blend']
    assert hole['face_roles'][transition] == 'bore_transition_wall'
    assert segment['face_ids'] == [transition]


def test_rotation_and_step_reexport_preserve_hole_types_and_dimensions(tmp_path):
    shape, _ = Generator.create_complex_benchmark_part()
    rotation = random_so3_rotation_matrix(seed=29)
    moved = apply_so3_transform_to_shape(shape, rotation, translation=np.array([37., 19., -55.]))
    step_path = tmp_path / 'rotated.step'
    Generator.save_step(moved, step_path)

    reference = {item['class_id']: item['parameters'] for item in recognize_holes(parse(shape))}
    restored = {item['class_id']: item['parameters'] for item in recognize_holes(parse(step_path))}
    assert sorted(reference) == sorted(restored) == [2, 3, 4, 9]
    for kind, parameters in reference.items():
        for field in ('diameter_mm', 'depth_mm'):
            assert restored[kind][field] == pytest.approx(parameters[field], abs=1e-5)
