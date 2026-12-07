from copy import deepcopy

import pytest

from src.semantics.graph import build_semantic_graph
from src.semantics.query import execute_query


def sample_graph(part='a', diameter=8):
    result = dict(
        part_sha256=part * 64, model_variant='unified', instance_method='unified', num_faces=8,
        per_face=[dict(face_id=i, solid_id=0 if i != 7 else 1, surface_type=1 if i not in (3, 7) else 0,
                       class_id=24, class_cn='毛坯基面') for i in range(8)],
        solids=[dict(solid_id=0, name='主体', kind='workpiece', face_ids=list(range(7)), external_threads=[]),
                dict(solid_id=1, name='紧固件', kind='fastener', face_ids=[7], external_threads=[dict(
                    face_ids=[7], evidence='periodic_coaxial_external_profile', major_diameter_mm=5.5, pitch_mm=1)])],
        instances=[dict(instance_id=0, class_id=12, class_cn='盲孔', class_en='blind_hole', solid_id=0,
                        face_ids=[0, 1, 2], hole=dict(geometry_status='partial_overlap',
                            geometry=dict(iou=1 / 3, parameters=dict(diameter_mm=diameter, is_through=False)),
                            conflicts=['face_set_difference']))],
    )
    geometry = dict(suggested=True, candidates=[
        dict(candidate_id=0, subtype_id=0, solid_id=0, face_ids=[0], subtype_label='直通孔',
             parameters=dict(diameter_mm=diameter, depth_mm=10, is_through=True),
             evidence=dict(opening_face_ids=[3, 4], opening_count=2, connection_evidence=[dict(
                 relation='opens_into', target_face_ids=[2], transition_face_ids=[5], opening_face_ids=[3])]),
             query_overlaps=[dict(instance_id=0, iou=1 / 3)],
             fastener_relation=dict(status='coaxial_fastener_clearance', fastener_solid_id=1, hole_face_id=0,
                                    fastener_major_diameter_mm=5.5, fastener_pitch_mm=1)),
        dict(candidate_id=1, subtype_id=None, solid_id=0, face_ids=[2],
             parameters=dict(diameter_mm=diameter / 2, depth_mm=4, is_through=None), evidence={}),
        dict(candidate_id=2, subtype_id=6, solid_id=0, face_ids=[6],
             parameters=dict(diameter_mm=diameter, depth_mm=6, is_through=False, scope='reference_bore_only'),
             evidence={}),
    ])
    return build_semantic_graph(result, geometry)


def test_source_separation_and_unknown_measurements():
    graph = sample_graph()
    overview = execute_query(graph, {'action': 'overview'})
    assert overview['facts']['count'] == 3
    assert overview['facts']['counts_by_source'] == {'query': 1, 'geometry': 3, 'external': 1}
    query = execute_query(graph, {'action': 'inspect', 'feature_ids': ['query:0']})
    fact, = query['facts']['features']
    assert fact['parameters'] == {} and fact['operation'] is None
    assert fact['conflicts'] == ['face_set_difference']
    assert query['focus_face_ids'] == [0, 1, 2]
    assert '面集部分重叠' in query['answer']
    through = execute_query(graph, {'action': 'find', 'is_through': True})
    assert [item['feature_id'] for item in through['citations']] == ['geometry:0']
    assert execute_query(graph, {'action': 'find', 'is_through': False})['status'] == 'no_match'
    assert execute_query(graph, {'action': 'find', 'diameter_min_mm': 7})['facts']['count'] == 1
    detail = execute_query(graph, {'action': 'inspect'}, selected_face_ids=[0])
    assert detail['facts']['features'][0]['operation']['method_id'] == 'drilling'
    assert '开口支撑面为 #3、#4' in detail['answer']
    assert '关联面 #2' in detail['answer']
    assert any(row['face_ids'] == [2, 3, 5] for row in detail['citations'])


def test_measured_relation_resolves_candidate_and_keeps_face_proof():
    graph = sample_graph()
    relations = {edge['type']: edge for edge in graph['relations']}
    assert relations['face_overlap']['target'] == 'query:0'
    assert relations['face_overlap']['verified'] is False
    assert relations['opens_into']['target'] == 'geometry:1'
    assert relations['opens_into']['target_face_ids'] == [2]
    assert relations['opens_into']['evidence']['transition_face_ids'] == [5]
    assert relations['coaxial_fastener_clearance']['target'] == 'external:1:0'
    answer = execute_query(graph, {'action': 'focus', 'relation': 'opens_into'})
    assert answer['focus_face_ids'] == [0, 2]
    assert answer['facts']['features'][0]['relations'][0]['type'] == 'opens_into'
    without_relations = dict(graph, relations=[])
    assert execute_query(without_relations, {'action': 'find', 'relation': 'opens_into'})['status'] == 'no_match'
    thread = execute_query(graph, {'action': 'inspect', 'feature_ids': ['external:1:0']})
    assert thread['facts']['features'][0]['evidence']['profile_type'] == 'periodic_coaxial_external_profile'


def test_numeric_category_filters_in_the_requested_taxonomy_and_keeps_uncapped_faces():
    graph = sample_graph()
    query = next(row for row in graph['features'] if row['source'] == 'query')
    graph['features'].append(dict(query, id='query:1', face_ids=[5]))
    general = execute_query(graph, {'action': 'find', 'category_id': 12, 'limit': 1})
    assert general['facts']['source'] == 'query' and general['facts']['count'] == 2
    assert general['facts']['matched_face_ids'] == [0, 1, 2, 5]
    assert [item['feature_id'] for item in general['citations']] == ['query:0']
    geometry = execute_query(graph, {'action': 'find', 'source': 'geometry', 'category_id': 0})
    assert geometry['facts']['count'] == 1 and geometry['facts']['matched_face_ids'] == [0]
    assert [item['feature_id'] for item in geometry['citations']] == ['geometry:0']


def test_hole_summary_excludes_pockets_and_separates_class_labels_from_measurements():
    graph = sample_graph()
    query = next(row for row in graph['features'] if row['source'] == 'query')
    graph['features'].extend([
        dict(query, id='query:1', category_id=16, kind='feature', label='圆端腔', face_ids=[5]),
        dict(query, id='query:2', category_id=2, label='三角形通孔', face_ids=[4]),
    ])
    result = execute_query(graph, {'action': 'hole_summary'})
    assert result['status'] == 'ok' and 'count' not in result['facts']
    assert result['facts']['counts_by_source'] == {'query': 2, 'geometry': 3}
    assert 5 not in result['facts']['matched_face_ids_by_source']['query']
    assert result['facts']['unknown_geometry_count'] == 2
    through = execute_query(graph, {'action': 'hole_summary', 'hole_state': 'through'})
    assert through['facts']['counts_by_source'] == {'query': 1, 'geometry': 1}
    assert through['facts']['matched_face_ids_by_source'] == {'query': [4], 'geometry': [0]}
    blind = execute_query(graph, {'action': 'hole_summary', 'source': 'geometry', 'hole_state': 'blind'})
    assert blind['facts']['count'] == 0 and blind['facts']['unknown_geometry_count'] == 2
    excluded_solid = execute_query(graph, {'action': 'hole_summary', 'solid_id': 1})
    assert excluded_solid['facts']['counts_by_source'] == {'query': 0, 'geometry': 0}


def test_face_info_reports_canonical_stock_and_feature_membership():
    graph = sample_graph()
    stock = execute_query(graph, {'action': 'face_info'}, selected_face_ids=[3])
    face, = stock['facts']['faces']
    assert (face['face_id'], face['surface_label'], face['class_cn']) == (3, '平面', '毛坯基面')
    assert face['solid_id'] == 0 and face['memberships'] == []
    assert stock['focus_face_ids'] == [3]
    cite, = stock['citations']
    assert (cite['feature_id'], cite['scope'], cite['face_ids']) == ('face:3', 'current', [3])
    feature = execute_query(graph, {'action': 'face_info', 'face_ids': [0]}, selected_face_ids=[3])
    assert [row['feature_id'] for row in feature['facts']['faces'][0]['memberships']] == ['query:0', 'geometry:0']
    with pytest.raises(ValueError, match='requested face'):
        execute_query(graph, {'action': 'face_info', 'face_ids': [8]})


def test_alignment_uses_both_source_masks_and_shared_face_citation():
    graph = sample_graph()
    plan = {'action': 'inspect', 'detail': 'alignment', 'feature_ids': ['query:0']}
    result = execute_query(graph, plan)
    row, = result['facts']['alignment']
    assert row['counterpart_feature_id'] == 'geometry:0' and row['iou'] == 1 / 3
    assert row['intersection_face_ids'] == [0] and row['identical_face_set'] is False
    assert [item['face_ids'] for item in result['citations']] == [[0, 1, 2], [0], [0]]
    absent = execute_query(graph, dict(plan, feature_ids=['geometry:1']))
    assert absent['status'] == 'insufficient_evidence' and absent['facts']['alignment'] == []


def test_connectivity_between_checks_only_verified_edges_with_both_requested_endpoints():
    graph = sample_graph()
    plan = {'action': 'inspect', 'detail': 'connectivity', 'feature_ids': ['geometry:1', 'geometry:0']}
    result = execute_query(graph, plan)
    edge, = result['facts']['connectivity']
    assert (edge['type'], edge['source'], edge['target']) == ('opens_into', 'geometry:0', 'geometry:1')
    assert any(item['face_ids'] == [2, 3, 5] for item in result['citations'])
    other = execute_query(graph, dict(plan, feature_ids=['geometry:1', 'geometry:2']))
    assert other['status'] == 'insufficient_evidence' and other['facts']['connectivity'] == []
    overlap = execute_query(graph, dict(plan, feature_ids=['geometry:0', 'query:0']))
    assert overlap['status'] == 'insufficient_evidence' and overlap['facts']['connectivity'] == []


def test_inspection_abstains_for_unmeasured_tolerance_or_passage():
    graph = sample_graph()
    tolerance = execute_query(graph, {'action': 'inspect', 'detail': 'design_tolerance', 'feature_ids': ['geometry:0']})
    assert tolerance['status'] == 'insufficient_evidence'
    assert '缺少设计公差' in tolerance['answer'] and tolerance['focus_face_ids'] == []
    passage = dict(action='inspect', detail='connectivity', feature_ids=['geometry:0'])
    evidenced = execute_query(graph, passage)
    assert evidenced['status'] == 'ok' and '关联面 #2' in evidenced['answer']
    assert '同轴间隙' not in evidenced['answer']
    absent = execute_query(graph, dict(passage, feature_ids=['geometry:2']))
    assert absent['status'] == 'insufficient_evidence'
    assert '未确认' in absent['answer'] and absent['focus_face_ids'] == []


def test_similarity_and_comparison_keep_each_parts_faces_and_measure_coverage():
    graph, reference = sample_graph(), sample_graph('b', 10)
    snapshot = deepcopy((graph, reference))
    similar = execute_query(graph, {'action': 'similar', 'feature_ids': ['geometry:0']}, reference_graph=reference)
    ranked = similar['facts']['similarities']
    best_covered, = ranked
    assert best_covered['feature_id'] == 'geometry:0'
    assert (best_covered['scope'], best_covered['coverage'], best_covered['score']) == ('reference', 1., .9)
    assert best_covered['components'] == {'dimensions': .8, 'face_profile': 1., 'relations': 1.}
    assert best_covered['compared_dimensions'] == ['depth_to_diameter']
    filtered = execute_query(graph, {'action': 'similar', 'diameter_min_mm': 9},
                             selected_face_ids=[0], reference_graph=reference)
    assert filtered['facts']['similarities'] == ranked
    no_edges = execute_query(graph, {'action': 'similar', 'feature_ids': ['geometry:0']},
                             reference_graph=dict(reference, relations=[]))
    no_edges_match = next(item for item in no_edges['facts']['similarities'] if item['feature_id'] == 'geometry:0')
    assert no_edges_match['coverage'] == .8
    assert no_edges_match['score'] == .875
    assert no_edges_match['weighted_support'] == .7
    compare = execute_query(graph, {'action': 'compare', 'feature_ids': ['geometry:0'],
                                    'reference_feature_ids': ['geometry:1']}, reference_graph=reference)
    assert compare['facts']['differences_mm'] == {'diameter_mm': 3, 'depth_mm': 6}
    assert [item['part_sha256'] for item in compare['citations']] == ['a' * 64, 'b' * 64]
    assert [item['face_ids'] for item in compare['citations']] == [[0], [2]]
    assert compare['focus_face_ids'] == [0]
    assert (graph, reference) == snapshot


def test_similar_prefers_same_source_then_can_fall_back_to_active_source():
    graph, reference = sample_graph(), sample_graph('b', 10)
    reference['active_source'] = 'query'
    plan = {'action': 'similar', 'feature_ids': ['geometry:0']}
    same_source = execute_query(graph, plan, reference_graph=reference)
    assert same_source['facts']['target_source'] == 'geometry'
    reference['features'] = [dict(row, category_id=1) for row in reference['features'] if row['source'] == 'query']
    reference['relations'] = []
    fallback = execute_query(graph, plan, reference_graph=reference)
    assert fallback['facts']['target_source'] == 'query'
    assert [item['source'] for item in fallback['citations']] == ['geometry', 'query']
    chosen_source = execute_query(graph, dict(plan, source='geometry'), reference_graph=reference)
    assert chosen_source['status'] == 'no_match'


@pytest.mark.parametrize('plan', [
    {'action': 'modify'}, {'action': 'inspect', 'feature_ids': ['geometry:100']},
    {'action': 'focus', 'face_ids': [0]}, {'action': 'find', 'diameter_min_mm': float('nan')},
    {'action': 'find', 'solid_id': True}, {'action': 'compare', 'reference_feature_ids': ['geometry:0']},
    {'action': 'find', 'category_id': True}, {'action': 'find', 'category_id': 25},
    {'action': 'find', 'source': 'geometry', 'category_id': 12},
    {'action': 'find', 'source': 'external', 'category_id': 0},
    {'action': 'find', 'hole_state': 'through'}, {'action': 'hole_summary', 'source': 'external'},
    {'action': 'face_info', 'face_ids': [True]},
])
def test_invalid_plans_cannot_make_up_operations_faces_or_features(plan):
    with pytest.raises(ValueError):
        execute_query(sample_graph(), plan)
    with pytest.raises(ValueError, match='selected face'):
        execute_query(sample_graph(), {'action': 'inspect'}, selected_face_ids=[999])
