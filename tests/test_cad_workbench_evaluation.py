import pytest

from scripts.evaluate_cad_workbench import BASELINE, CANDIDATE, _comparison_checkpoints, score_response


def test_workbench_accepts_a_frozen_industrial_comparison():
    frozen = dict(selection_split='val', status='frozen_for_locked_evaluation',
                  checkpoints={'deployed': {'sha256': 'current'}, 'candidate': {'sha256': 'new'}})
    assert _comparison_checkpoints(frozen, 42) == {
        BASELINE: frozen['checkpoints']['deployed'], CANDIDATE: frozen['checkpoints']['candidate'],
    }
    with pytest.raises(ValueError, match='validation-selected candidate'):
        _comparison_checkpoints(dict(frozen, status='seed_confirmation_failed'), 42)


def test_production_recall_scores_ranked_canonical_faces_in_the_reference_slot():
    case = dict(kind='similar', expected=dict(face_ids=[1], reference_face_ids=[2, 3]))
    current = dict(scope='current', part_sha256='current', face_ids=[1], feature_id='geometry:0')
    reference = dict(scope='reference', part_sha256='reference', face_ids=[2, 3], feature_id='geometry:0')
    graphs = {slot: dict(part_sha256=slot, face_count=4) for slot in ('current', 'reference')}
    answer = dict(status='ok', action='similar', citations=[current, reference], focus_face_ids=[1],
                  facts=dict(similarities=[dict(scope='reference', feature_id='geometry:0')]))
    assert score_response(case, answer, graphs)['grounded_correct']

    wrong_part = dict(answer, citations=[current, dict(reference, part_sha256='current')])
    result = score_response(case, wrong_part, graphs)
    assert not result['valid_references'] and not result['recall_at_3']


def test_production_connection_requires_verified_passage_evidence():
    case = dict(kind='relation', expected=dict(face_ids=[1, 2], relation='connected'))
    graphs = {'current': dict(part_sha256='current', face_count=4)}
    display = dict(scope='current', part_sha256='current', face_ids=[1, 2])
    response = dict(status='ok', action='inspect', citations=[display],
                    facts=dict(features=[dict(relations=[dict(type='face_overlap', verified=False)])]))
    assert not score_response(case, response, graphs)['grounded_correct']
    response['facts']['features'][0]['relations'] = [dict(type='opens_into', verified=True)]
    assert score_response(case, response, graphs)['grounded_correct']
