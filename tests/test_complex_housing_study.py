import json

import numpy as np
import torch

from scripts.evaluate_cad_semantics import _input_for, answer_schema, score
from src.dataset.complex_assembly_benchmark import generate_complex_case
from src.encoding.transformer_encoder import physical_attention_reach
from src.instances.data import validate_labels
from src.parsing.face_tokenizer import solid_normalized_geo
from src.parsing.step_parser import STEPParser
from src.holes.solids import partition_solids


def test_high_detail_rotated_housing_keeps_boolean_evidence_and_solid_geometry(tmp_path):
    row = generate_complex_case(tmp_path, 14, 1, 42)
    assert 450 <= row['num_faces'] <= 600
    assert row['num_instances'] == 29
    labels = json.loads((tmp_path / row['label_path']).read_text(encoding='utf-8'))
    evidence = labels['assembly_benchmark']
    assert len(validate_labels(labels)['instances']) == 29
    assert len(evidence['connection_truth']) == 3
    assert evidence['clearance_truth']['axial_overlap_mm'] > .9
    assert set(evidence['designed_helical_lead_mm']) == {'internal', 'external'}
    assert any(item['role'] == 'seal_groove' and item['class_id'] == 11 for item in evidence['feature_truth'])
    assert all(labels['seg'][face_id] == 24 for face_id in evidence['verified_exterior_face_ids'])

    part = STEPParser(heal_topology=False).parse(tmp_path / row['step_path'])
    _, owners = partition_solids(part)
    local = solid_normalized_geo(part, owners)
    for solid in set(owners):
        solid_mask = np.array(owners) == solid
        assert np.isclose(local[solid_mask, 10].sum(), 1.)
    assert np.allclose(part.geo_features[:, 10].sum(), 1.)
    assert np.isfinite(local).all()


def test_physical_attention_reach_excludes_virtual_edges():
    edges = torch.tensor([[0, 1, 2, 3, 0], [1, 2, 3, 4, 4]])
    attributes = torch.tensor([[1., 0.]] * 4 + [[0., 1.]])
    near, far = physical_attention_reach(edges, attributes, 5)
    assert near[0].tolist() == [True, True, False, False, False]
    assert far[0].tolist() == [True, True, True, True, False]
    assert far.diagonal().all()


def test_qa_ablation_removes_nested_relations_and_rejects_cross_slot_faces():
    common = dict(source='geometry', parameters={'diameter_mm': 3.}, surface_counts={'1': 1})
    features = [
        dict(common, id='geometry:0', face_ids=[10], evidence={
            'connection_evidence': [{'target_face_ids': [11]}], 'intersection_wall_face_ids': [11]}),
        dict(common, id='geometry:1', face_ids=[11], evidence={}),
    ]
    result = {'semantic_graph': dict(features=features, relations=[
        dict(type='opens_into', source='geometry:0', target='geometry:1', target_face_ids=[11], verified=True)])}
    case = dict(kind='relation', expected=dict(relation='connected', face_ids=[10, 11]))
    turn = dict(question='通向哪里？', selected_faces=[10])
    visible = {}
    for arm in ('graph_without_relations', 'semantic_graph'):
        context, visible[arm] = _input_for({'current': result}, arm, case, turn, [])
        assert 'connection_evidence' not in context and 'intersection_wall_face_ids' not in context
    assert visible['graph_without_relations']['current']['relations'] == []
    assert len(visible['semantic_graph']['current']['relations']) == 1
    answer = dict(status='answer', relation='connected', citations=[{'slot': 'current', 'face_ids': [10, 11]}],
                  value=None, unit='none', focus=[], matches=[])
    assert score(case, answer, visible['semantic_graph'])['face_iou'] == 1.
    answer['citations'][0]['slot'] = 'reference'
    assert score(case, answer, visible['semantic_graph'])['valid_references'] is False


def test_task_specific_qa_binds_active_slots_and_omits_irrelevant_actions():
    schema = answer_schema('insufficient', ('current',), final_turn=True, protocol='task-specific')
    assert schema['properties']['citations']['items']['properties']['slot']['enum'] == ['current']
    assert 'matches' not in schema['properties'] and 'focus' not in schema['properties']
    case = dict(kind='insufficient', expected={'face_ids': []})
    visible = {'current': {'features': [{'face_ids': [7]}]}}
    answer = dict(status='insufficient', value=None, unit='none', citations=[])
    assert score(case, answer, visible, schema)['appropriate_abstention'] is True
    answer['citations'].append({'slot': 'reference', 'face_ids': [7]})
    assert score(case, answer, visible, schema)['valid_references'] is False
