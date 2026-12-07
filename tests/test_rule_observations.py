from copy import deepcopy
from pathlib import Path

from src.holes import unified
from src.holes.assembly import recognize_hole_assembly
from src.parsing.step_parser import STEPParser


PART = Path(__file__).resolve().parents[1] / 'data' / 'synthetic_steps' / 'part_010.step'


def test_cached_rule_observations_are_equivalent_and_isolated(monkeypatch):
    parsed = STEPParser(heal_topology=False).parse(PART)
    measurements = recognize_hole_assembly(parsed)
    snapshot = deepcopy(measurements)
    hole, = measurements[0]

    def compare(observations=None):
        predictions = [dict(face_ids=hole['face_ids'].copy(), class_id=1, query_id=0)]
        result = unified.attach_hole_diagnostics(
            parsed, predictions, {}, set(), .5, diagnostics=True, rule_observations=observations,
        )
        return predictions, result

    expected = compare()

    def unexpected_recognition(*args, **kwargs):
        raise AssertionError('Rule evidence was measured again')

    monkeypatch.setattr(unified, 'recognize_hole_assembly', unexpected_recognition)
    predictions, measured = first = compare(measurements)
    assert first == expected
    solids, owners, (_, by_face, view) = measured
    candidate, = view['candidates']
    assert view['suggested'] is False and candidate['face_ids'] == hole['face_ids']
    assert candidate['query_overlaps'] == [
        dict(instance_id=0, class_id=1, iou=1., intersection_faces=len(hole['face_ids']))
    ]
    predictions[0]['hole']['geometry']['parameters']['segments'].clear()
    solids[0]['face_ids'].clear()
    owners.clear()
    by_face[hole['face_ids'][0]]['face_ids'].clear()
    assert measurements == snapshot
    assert compare(measurements) == expected


def test_unresolved_masks_use_measured_axes_for_diagnostic_view_only():
    parent = dict(class_id=6, solid_id=3, face_ids=[0, 1, 2, 3, 4],
                  parameters={}, evidence={}, face_roles={})
    axes = [dict(parent, class_id=None, face_ids=[0, 1]), dict(parent, class_id=0, face_ids=[2, 3])]
    parent['axis_candidates'] = axes
    query = [dict(class_id=12, solid_id=3, face_ids=list(range(20)))]
    original = deepcopy(query)

    def view(predictions):
        assignment = {f: i for i, row in enumerate(predictions) for f in row['face_ids']}
        return unified.hole_geometry_view([parent], predictions, assignment)

    result = view(query)
    assert query == original
    assert result['reason'] == 'unresolved_round_hole_masks'
    assert [row['face_ids'] for row in result['candidates']] == [[0, 1], [2, 3]]
    assert result['candidates'][0]['subtype_label'] == '孔型未确认'
    assert result['candidates'][1]['query_overlaps'][0]['iou'] == .1
    assert view([])['reason'] == 'no_query_instances'
    aligned = view([dict(query[0], face_ids=[0, 1])])
    assert not aligned['suggested']
    assert aligned['alignment'] == dict(candidate_count=2, matched_count=1, matched_candidate_ids=[0])
    mixed = view([dict(query[0], face_ids=[0, 1, 2, 3]), dict(class_id=11, solid_id=3, face_ids=[4])])
    assert not mixed['suggested']
    assert mixed['alignment']['matched_count'] == 0
    for general_class in (2, 3, 4, 11):
        assert not view([dict(query[0], class_id=general_class)])['suggested']
    parent['axis_candidates'] = []
    assert view(query)['candidates'] == [] and not view(query)['suggested']
