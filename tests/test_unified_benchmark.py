from scripts.train_unified import engineering_recommendation
from src.instances.assembly_metrics import assembly_challenge_metrics


def test_assembly_error_denominators_include_missed_negative_holes():
    ground_truth = [{'class_id': 1, 'face_ids': [0]}, {'class_id': 12, 'face_ids': [2]}]
    predictions = [{'class_id': 1, 'instance_id': 4, 'face_ids': [0]},
                   {'class_id': 1, 'instance_id': 5, 'face_ids': [3]}]
    part = dict(part_id='one', ground_truth=ground_truth, predictions=predictions,
                hole_subtype_predictions={'4': {'subtype_id': 10}},
                holes={'thresholds': {'0.5': {'matches': [{'gt_index': 0, 'pred_index': 0}]}}})
    label = {'one': {'assembly_benchmark': {'scenario': 'coaxial', 'verified_external_fastener_face_ids': [3, 4]},
                     'thread_truth': [{'status': 'coaxial_fastener_clearance', 'face_ids': [0]},
                                      {'status': 'smooth_hole', 'face_ids': [2]}]}}
    scores = assembly_challenge_metrics([part], label)['coaxial']
    assert scores['negative_holes'] == 2 and scores['negative_hole_thread_fp_rate'] == .5
    assert scores['clearance_holes'] == scores['clearance_holes_with_thread_false_positive'] == 1
    assert scores['verified_fastener_faces'] == 2 and scores['fastener_face_hole_fp_rate'] == .5


def test_engineering_recommendation_requires_both_locked_domains():
    primary = {'query': {'pq': .90}, 'query_geometry_subtypes': {'pq': .89}}
    synthetic = {'query': {'hole_f1_50': .80},
                 'query_geometry_subtypes': {'hole_f1_50': .85, 'assembly_challenges': {'all': {'parts': 4}}}}
    selection = {'domains': {'primary': {'source': 'official_MFInstSeg', 'parts': {'train': 8, 'val': 3, 'test': 4}}}}
    assert engineering_recommendation(selection, primary, synthetic)['status'] == 'unverified'
    selection['domains']['primary']['parts'] = {'train': 3000, 'val': 500, 'test': 1000}
    assert engineering_recommendation(selection, primary, None)['status'] == 'unverified'
    assert engineering_recommendation(selection, primary, synthetic)['status'] == 'recommended'
    primary['query_geometry_subtypes']['pq'] = .887
    assert engineering_recommendation(selection, primary, synthetic)['status'] == 'criteria_not_met'
