from scripts.regress_industrial_holes import (REFERENCE_364, REFERENCE_HASHES, compare_face_sets,
                                             landmark_checks)


def test_face_comparison_reports_both_directions_and_multiple_mask_overlaps():
    queries = [dict(instance_id=7, face_ids=[0, 1, 2]), dict(instance_id=8, face_ids=[3, 4])]
    observations = [dict(observation_id=0, face_ids=[1, 3]), dict(observation_id=1, face_ids=[2, 5])]

    result = compare_face_sets(queries, observations)

    assert result['query_only_face_ids'] == [0, 4]
    assert result['rule_only_face_ids'] == [5]
    assert result['shared_face_ids'] == [1, 2, 3]
    assert result['query_ids_overlapping_multiple_rules'] == [7]
    assert result['rule_ids_overlapping_multiple_queries'] == [0]
    assert result['instance_overlaps'][0] == dict(query_instance_id=7, rule_observation_id=0,
                                                   intersection_faces=1, iou=.25)


def test_landmarks_require_the_step_revision_used_for_face_numbering():
    assert landmark_checks('364.step', 'another_hash', [], []) == dict(
        status='different_step_revision', expected_sha256=REFERENCE_HASHES['364'], checks={})
    assert landmark_checks('candidate.step', REFERENCE_HASHES['364'], [], [])['status'] == 'not_applicable'


def test_explicit_transition_regression_records_a_missing_hole():
    holes = [dict(face_ids=ids, subtype_id=5, parameters=dict(is_through=True, segments=[
        {'surface': 'cylinder'}, {'surface': 'cone', 'included_angle_deg': 60}, {'surface': 'cylinder'}]))
             for ids in REFERENCE_364.values()]
    assert landmark_checks('364.step', REFERENCE_HASHES['364'], holes, [])['status'] == 'passed'
    result = landmark_checks('364.step', REFERENCE_HASHES['364'], holes[:-1], [])
    assert result['status'] == 'changed'
    assert result['checks']['internal_conical_transition_888']['observed']['face_ids'] == []
