from collections import Counter
import json
from pathlib import Path

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from src.dataset.step_generator import ParametricHoleSTEPGenerator
from src.holes.taxonomy import HOLE_CLASSES, HOLE_METHODS
from src.inference import HoleInferenceEngine


def test_hole_mode_groups_instances_and_keeps_background_unclassified(tmp_path):
    shape, _ = ParametricHoleSTEPGenerator.create_single_hole_part('through_hole')
    path = tmp_path / 'part.step'
    ParametricHoleSTEPGenerator.save_step(shape, path)

    engine = HoleInferenceEngine()
    result = engine.infer_part(path, diagnostics=True, include_mesh=True)
    plain = engine.infer_part(path)

    assert result['taxonomy_id'] == 'hole_geometry_v2'
    assert [c['class_id'] for c in HOLE_CLASSES] == list(range(12))
    assert sorted(c for method in HOLE_METHODS for c in method['subtypes']) == list(range(12))
    assert result['num_holes'] == 1
    assert plain['instances'] == result['instances']
    assert 'diagnostics' not in plain
    hole = result['instances'][0]
    assert hole['class_en'] == 'through_hole'
    assert result['method_groups'] == [{
        'method_id': 'drilling', 'method_cn': '钻削', 'instance_count': 1, 'subtype_counts': {'直通孔': 1},
    }]
    assert {f['face_id'] for f in result['per_face'] if f['instance_id'] == 0} == set(hole['face_ids'])
    assert all(f['conf'] is None for f in result['per_face'])
    assert any(f['en'] == 'non_hole' for f in result['per_face'])
    assert result['class_counts'] == {'直通孔': 1}
    assert [f['face_id'] for f in result['mesh']] == list(range(result['num_faces']))
    assert result['diagnostics']['faces'][0]['probe_rays']
    assert result['diagnostics']['encoding_kind'] == 'geometry_topology'
    assert np.isfinite(sum(result['timings'].values()))


def test_hole_mode_rejects_old_annotation_taxonomy_before_loading_geometry(tmp_path):
    with pytest.raises(ValueError, match='人工标注'):
        HoleInferenceEngine().infer_part(tmp_path/'missing.step', ground_truth={'semantic_labels': []})


def _cutter(z, height, radius=2):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1)), radius, height).Shape()


def test_inserted_solid_does_not_obstruct_through_hole_during_recognition(tmp_path):
    blank = BRepPrimAPI_MakeBox(gp_Pnt(-6, -6, 0), 12, 12, 8).Shape()
    block = BRepAlgoAPI_Cut(blank, _cutter(-1, 10)).Shape()
    builder = BRep_Builder()
    assembly = TopoDS_Compound()
    builder.MakeCompound(assembly)
    builder.Add(assembly, block)
    builder.Add(assembly, _cutter(-1, 10, radius=1.8))
    path = tmp_path / 'inserted.step'
    ParametricHoleSTEPGenerator.save_step(assembly, path)

    result = HoleInferenceEngine().infer_part(path)
    assert result['num_holes'] == 1
    hole = result['instances'][0]
    assert hole['class_en'] == 'through_hole'
    assert sorted(solid['num_holes'] for solid in result['solids']) == [0, 1]
    assert all(result['per_face'][face_id]['solid_id'] == hole['solid_id'] for face_id in hole['face_ids'])
    assert all(probe['outside_clear'] for probe in hole['evidence']['axial_probe'])


def test_blind_hole_with_connected_planar_bottom_at_two_depths(tmp_path):
    blank = BRepPrimAPI_MakeBox(gp_Pnt(-6, -6, 0), 12, 12, 10).Shape()
    half_space = BRepPrimAPI_MakeBox(gp_Pnt(0, -4, 1), 4, 8, 6).Shape()
    lower_half = BRepAlgoAPI_Common(_cutter(2, 4), half_space).Shape()
    stepped_cutter = BRepAlgoAPI_Fuse(_cutter(5, 6), lower_half).Shape()
    path = tmp_path / 'stepped_bottom.step'
    ParametricHoleSTEPGenerator.save_step(BRepAlgoAPI_Cut(blank, stepped_cutter).Shape(), path)

    result = HoleInferenceEngine().infer_part(path)
    assert result['num_holes'] == 1
    hole = result['instances'][0]
    assert hole['class_en'] == 'stepped_bottom_blind_hole'
    assert hole['parameters']['bottom_depth_min_mm'] == pytest.approx(5)
    assert hole['parameters']['bottom_depth_max_mm'] == pytest.approx(8)


def test_existing_synthetic_steps_match_declared_hole_subtype_counts():
    directory = Path(__file__).resolve().parents[1] / 'data' / 'synthetic_steps'
    manifest = json.loads((directory / 'dataset_manifest.json').read_text(encoding='utf-8'))
    engine = HoleInferenceEngine()
    mismatches = []
    for part in manifest:
        path = directory / part['part_name']
        expected = Counter(f['type'] for f in part['gt_features'])
        detections = engine.infer_part(path)['instances']
        actual = Counter(f['class_en'] for f in detections)
        if actual != expected:
            mismatches.append((path.name, expected, actual))
    assert not mismatches
