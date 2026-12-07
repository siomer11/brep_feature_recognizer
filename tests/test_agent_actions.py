from copy import deepcopy
import json

import pytest

from src.agent_actions import (build_agent_reports, execute_agent_action, prepare_agent_plan,
                               validate_draft_patch)
from src.cad_chat import CadChatError
from src.semantics.graph import build_semantic_graph


def _bore(id, faces, *, through, diameter=8, opening_faces=None):
    openings = opening_faces or ([4, 5] if through else [5])
    return dict(candidate_id=id, solid_id=0, subtype_id=0 if through else 1,
                subtype_label='直通孔' if through else '平底盲孔', face_ids=faces,
                face_roles={str(face): 'flat_bottom' if not through and face == faces[-1] else 'main_bore_wall'
                            for face in faces},
                parameters=dict(diameter_mm=diameter, depth_mm=12, is_through=through),
                evidence=dict(probe_method='occt_solid_classification', radial_material_support=.95,
                              opening_count=len(openings), opening_face_ids=openings, aperture_edge_ids=[20, 21],
                              axial_probe=[dict(outside_clear=True, aperture_supported=True),
                                           dict(outside_clear=through, aperture_supported=through)]))


def _instance(id, faces, class_id=1, solid_id=0):
    label, name = {1: ('通孔', 'through_hole'), 12: ('盲孔', 'blind_hole'), 16: ('圆端腔', 'round_end_pocket')}[class_id]
    return dict(instance_id=id, class_id=class_id, class_cn=label, class_en=name,
                solid_id=solid_id, face_ids=faces)


def _graph(part='a', diameter=8, *, mode='split', connected=False):
    instances = [_instance(0, [0, 1, 2]), _instance(8, [7], 16)]
    bores = [_bore(0, [0], through=True, diameter=diameter), _bore(1, [1, 2], through=False)]
    if mode == 'merge':
        instances = [_instance(0, [0]), _instance(1, [1, 2])]
        bores = [_bore(0, [0, 1, 2], through=True, diameter=diameter)]
    elif mode == 'class':
        instances = [_instance(0, [0, 1, 2], 12)]
        bores = [_bore(0, [0, 1, 2], through=True, diameter=diameter)]
    if connected:
        bores[0]['evidence']['connection_evidence'] = [dict(relation='opens_into', target_face_ids=[1, 2],
                                                         opening_face_ids=[4], transition_face_ids=[6])]
    result = dict(part_sha256=part * 64, num_faces=12, model_variant='unified', instance_method='unified',
                  taxonomy_id='mfinstseg25_hole12_v1', ckpt='fixture', instances=instances,
                  solids=[dict(solid_id=0, face_ids=list(range(10)), name='主体', kind='workpiece'),
                          dict(solid_id=1, face_ids=[10, 11], name='另一件', kind='workpiece')],
                  per_face=[dict(face_id=i, solid_id=int(i >= 10), class_id=24, class_cn='毛坯基面',
                                 surface_type=int(i < 4)) for i in range(12)])
    return build_semantic_graph(result, dict(candidates=bores, suggested=True))


def test_typed_recipes_keep_feature_sources_and_citations_scoped():
    graph, reference = _graph(connected=True), _graph('b', 6)
    snapshot = deepcopy((graph, reference))
    overview = execute_agent_action(graph, {'action': 'overview'})
    assert overview['facts']['counts_by_source'] == {'query': 2, 'geometry': 2, 'external': 0}
    count = execute_agent_action(graph, {'action': 'count'})
    assert count['facts']['counts_by_source'] == {'query': 1, 'geometry': 2}
    assert execute_agent_action(graph, {'action': 'count', 'category_id': 16})['facts']['count'] == 1
    face = execute_agent_action(graph, {'action': 'face_info'}, selected_face_ids=[4])
    assert face['facts']['faces'][0]['memberships'] == []
    assert face['citations'][0]['face_ids'] == [4]
    passage = execute_agent_action(graph, {'action': 'passage', 'feature_ids': ['geometry:0', 'geometry:1']})
    assert passage['facts']['connectivity'][0]['verified'] is True
    assert any(citation['face_ids'] == [1, 2, 4, 6] for citation in passage['citations'])
    compare = execute_agent_action(graph, {'action': 'compare', 'feature_ids': ['geometry:0'],
                                           'reference_feature_ids': ['geometry:0']}, reference_graph=reference)
    assert compare['facts']['differences_mm']['diameter_mm'] == 2
    assert [(row['scope'], row['part_sha256']) for row in compare['citations']] == [('current', 'a' * 64),
                                                                                 ('reference', 'b' * 64)]
    reference_face = execute_agent_action(graph, {'action': 'face_info', 'scope': 'reference', 'face_ids': [4]},
                                         reference_graph=reference, selected_face_ids=[6])
    assert reference_face['citations'][0]['scope'] == 'reference' and not reference_face['focus_face_ids']
    similarity = execute_agent_action(graph, {'action': 'similar', 'feature_ids': ['geometry:0']},
                                      reference_graph=reference)
    assert similarity['facts']['similarities'][0]['scope'] == 'reference'
    assert (graph, reference) == snapshot


def test_agent_planner_uses_catalog_only_and_falls_back_to_canonical_intent():
    graph = _graph()
    observed = []

    def fake_planner(question, context, schema):
        observed.append(question)
        assert 'split_review' not in schema['properties']['action']['enum']
        assert 'diameter_mm' not in json.dumps(context)
        return {'action': 'find', 'category': '直通孔', 'source': 'geometry'}

    planned = prepare_agent_plan('找直通孔', graph, planner=fake_planner)
    assert execute_agent_action(graph, planned)['facts']['matched_face_ids'] == [0]
    assert observed == ['找直通孔']
    literal = prepare_agent_plan('实体 #0 有多少个盲孔？', graph, planner=fake_planner)
    assert literal == {'action': 'hole_summary', 'hole_state': 'blind', 'solid_id': 0, 'scope': 'current'}

    def offline(*_):
        raise CadChatError(503, 'planner_unavailable', '离线')

    stock = prepare_agent_plan('面 #4 是什么？', graph, planner=offline)
    assert execute_agent_action(graph, stock)['focus_face_ids'] == [4]
    assert prepare_agent_plan('执行脚本', graph, planner=lambda *_: {'action': 'split_review'}) == {'action': 'clarify'}
    assert prepare_agent_plan('请在当前件生成 query:0 拆分草稿', graph, planner=fake_planner) == {
        'action': 'split_review', 'feature_ids': ['query:0']}
    no_draft = prepare_agent_plan('不要生成 query:0 的拆分草稿，只分析孔掩码。', graph, planner=fake_planner)
    assert 'proposal' not in execute_agent_action(graph, no_draft)
    assert prepare_agent_plan('查看 geometry:0 尺寸', graph, planner=lambda *_: {
        'action': 'inspect', 'feature_ids': ['geometry:99'], 'detail': 'design_tolerance'})['feature_ids'] == ['geometry:0']
    with pytest.raises(ValueError, match='不支持'):
        execute_agent_action(graph, {'action': 'open_file', 'path': 'elsewhere'})


def test_planning_provenance_distinguishes_accepted_model_from_override_and_offline():
    graph = _graph()

    def fake(*_):
        return {'action': 'find', 'category': '直通孔', 'source': 'geometry'}

    fake.model = 'local:fixture'
    plan, origin = prepare_agent_plan('找直通孔', graph, planner=fake, include_provenance=True)
    assert plan['action'] == 'find' and origin == {'source': 'local_model', 'provider_attempted': True,
                                                   'reason': 'accepted', 'model': 'local:fixture'}
    plan, origin = prepare_agent_plan('一共有多少个孔？', graph, planner=fake, include_provenance=True)
    assert plan['action'] == 'hole_summary' and origin['source'] == 'deterministic'
    assert origin['provider_attempted'] and origin['reason'] == 'literal_override'

    def offline(*_):
        raise TimeoutError('no provider')

    plan, origin = prepare_agent_plan('面 #4 是什么？', graph, planner=offline, include_provenance=True)
    assert plan['action'] == 'face_info' and origin == {'source': 'deterministic', 'provider_attempted': True,
                                                        'reason': 'provider_unavailable'}
    assert prepare_agent_plan('请生成 query:0 拆分草稿', graph, planner=offline, include_provenance=True)[1] == {
        'source': 'deterministic', 'provider_attempted': False, 'reason': 'deterministic_recipe'}


def test_historical_references_require_a_single_bound_anchor_and_prefer_explicit_selection():
    graph = _graph()

    def speculative(*_):
        return {'action': 'focus', 'feature_ids': ['geometry:1']}

    unique = prepare_agent_plan('定位刚才那组', graph, recent_feature_ids=['geometry:0'], planner=speculative)
    assert unique == {'action': 'focus', 'feature_ids': ['geometry:0'], 'scope': 'current'}
    assert prepare_agent_plan('定位刚才那组', graph, planner=speculative) == {'action': 'clarify'}
    assert prepare_agent_plan('定位刚才那组', graph, recent_feature_ids=['geometry:0', 'geometry:1'],
                              planner=speculative) == {'action': 'clarify'}
    assert prepare_agent_plan('定位刚才的 geometry:1', graph, recent_feature_ids=['geometry:0'])['feature_ids'] == [
        'geometry:1']
    assert prepare_agent_plan('定位刚才那组', graph, selected_face_ids=[1],
                              recent_feature_ids=['geometry:0'])['feature_ids'] == ['geometry:1']
    assert prepare_agent_plan('定位对照件刚才那组', graph, reference_graph=_graph('b'),
                              recent_feature_ids=['geometry:0'], planner=speculative) == {'action': 'clarify'}


def test_capability_questions_describe_workspace_and_only_claim_model_configuration():
    graph = _graph()

    def unused(*_):
        raise AssertionError('Identity response should not call a model')

    unused.model = 'local:fixture'
    for question in ('你是谁？', '你是大模型吗？', '你用的是什么模型？'):
        plan, provenance = prepare_agent_plan(question, graph, planner=unused, include_provenance=True)
        result = execute_agent_action(graph, plan)
        assert plan == {'action': 'about'} and result['status'] == 'ok' and not result['citations']
        assert provenance == {'source': 'deterministic', 'provider_attempted': False,
                              'reason': 'deterministic_recipe', 'configured_model': 'local:fixture'}


@pytest.mark.parametrize('question', [
    '请把孔径与深度用毫米列给我看', '列出选中孔的直径和轴向深度', '请量一下这个孔在径向上有多大',
])
def test_selected_bore_dimension_requests_do_not_become_generic_count_or_model_filters(question):
    graph = _graph()
    fallback, provenance = prepare_agent_plan(question, graph, selected_face_ids=[0],
                                               planner=lambda *_: {'action': 'clarify'}, include_provenance=True)
    assert provenance['reason'] == 'provider_clarified' and provenance['source'] == 'deterministic'
    assert fallback == {'action': 'inspect', 'scope': 'current', 'feature_ids': ['geometry:0']}
    result = execute_agent_action(graph, fallback, selected_face_ids=[0])
    parameters = result['facts']['features'][0]['parameters']
    assert (parameters['diameter_mm'], parameters['depth_mm']) == (8, 12)
    assert result['citations'][0]['face_ids'] == [0]
    assert prepare_agent_plan(question, graph, selected_face_ids=[0]) == fallback
    hypothetical = prepare_agent_plan(question, graph, selected_face_ids=[0], planner=lambda *_: {
        'action': 'find', 'diameter_min_mm': 20, 'source': 'query'})
    assert hypothetical == fallback


@pytest.mark.parametrize(('explicit', 'expected', 'predicted'), [
    ('需要以几何测量为准', 'geometry', None),
    ('只看几何候选', 'geometry', 'query'),
    ('只看原始查询', 'query', 'geometry'),
])
def test_search_keeps_model_numeral_range_but_binds_explicit_evidence_source(explicit, expected, predicted):
    graph = _graph()
    graph['active_source'] = 'query'
    graph['features'][0]['parameters'] = {'diameter_mm': 8, 'is_through': True}
    graph['features'][3]['parameters']['diameter_mm'] = 4
    question = f'在六毫米至九毫米之间的圆孔有哪些？{explicit}。'
    candidate = {'action': 'find', 'diameter_min_mm': 6, 'diameter_max_mm': 9}
    if predicted:
        candidate['source'] = predicted
    plan, origin = prepare_agent_plan(question, graph, planner=lambda *_: candidate, include_provenance=True)
    assert plan['source'] == expected and (plan['diameter_min_mm'], plan['diameter_max_mm']) == (6, 9)
    assert origin['source'] == 'local_model'
    result = execute_agent_action(graph, plan)
    assert result['facts']['source'] == expected
    assert [row['feature_id'] for row in result['citations']] == [f'{expected}:0']


def test_source_bound_hole_summaries_and_search_id_conflicts():
    graph = _graph()
    counts = prepare_agent_plan('孔有几个？请以几何测量为准。', graph,
                                planner=lambda *_: {'action': 'hole_summary', 'source': 'query'})
    assert execute_agent_action(graph, counts)['facts']['counts_by_source'] == {'geometry': 2}
    source = '在六毫米至九毫米之间的圆孔有哪些？以几何测量为准。'
    candidate = {'action': 'find', 'diameter_min_mm': 6, 'diameter_max_mm': 9}
    for question, proposed in ((source, dict(candidate, feature_ids=['query:0'])),
                               (source + '只选 query:0。', candidate)):
        plan, origin = prepare_agent_plan(question, graph, planner=lambda *_: proposed, include_provenance=True)
        assert plan == {'action': 'clarify'} and origin['reason'] == 'source_conflict'
    same = prepare_agent_plan(source + '只选 geometry:0。', graph, planner=lambda *_: candidate)
    assert same['feature_ids'] == ['geometry:0'] and same['source'] == 'geometry'


@pytest.mark.parametrize(('kind', 'ids', 'expected_before', 'expected_after'), [
    ('split', ['query:0'], [([0, 1, 2], 1)], [([0], 1), ([1, 2], 12)]),
    ('merge', ['query:1', 'query:0'], [([0], 1), ([1, 2], 1)], [([0, 1, 2], 1)]),
    ('class', ['query:0'], [([0, 1, 2], 12)], [([0, 1, 2], 1)]),
])
def test_proposals_are_recomputed_as_exact_single_solid_patches(kind, ids, expected_before, expected_after):
    graph = _graph(mode=kind)
    context = {'revision': 'approved_previous', 'protected_face_ids': [9]}
    result = execute_agent_action(graph, {'action': f'{kind}_review', 'feature_ids': ids}, annotation=context)
    assert result['status'] == 'proposal'
    patch = result['proposal']
    assert patch['base_revision'] == context['revision'] and patch['base_annotation_revision'] is None
    assert patch['solid_id'] == 0 and patch['query_feature_ids'] == sorted(ids)
    assert [(row['face_ids'], row['class_id']) for row in patch['before']] == expected_before
    assert [(row['face_ids'], row['class_id']) for row in patch['after']] == expected_after
    assert patch['evidence'] == result['citations']
    assert validate_draft_patch(graph, patch, annotation=context) == patch
    tampered = deepcopy(patch)
    tampered['after'][0]['class_id'] = True
    with pytest.raises(ValueError, match='变化'):
        validate_draft_patch(graph, tampered, annotation=context)
    with pytest.raises(ValueError, match='变化'):
        validate_draft_patch(graph, patch, annotation={'revision': 'newer'})
    with pytest.raises(ValueError, match='绑定'):
        validate_draft_patch(_graph('b', mode=kind), patch, annotation=context)


def test_diagnosis_shows_iou_without_writing_or_conflating_verified_passages():
    graph = _graph()
    row, = execute_agent_action(graph, {'action': 'diagnose'})['facts']['diagnosis']
    assert row['change_ready'] and row['kind'] == 'split'
    assert [edge['iou'] for edge in row['overlaps']] == [1 / 3, 2 / 3]
    assert all(edge['verified_geometry'] for edge in row['overlaps'])
    connected = execute_agent_action(_graph(connected=True), {'action': 'split_review'}, selected_face_ids=[0])
    assert connected['status'] == 'insufficient_evidence' and '连接' in connected['answer']
    assert 'proposal' not in connected
    graph['features'][-1]['evidence']['probe_method'] = 'unmeasured'
    weak = execute_agent_action(graph, {'action': 'split_review'}, selected_face_ids=[0])
    assert weak['status'] == 'insufficient_evidence' and 'proposal' not in weak
    with pytest.raises(ValueError, match='当前件'):
        execute_agent_action(graph, {'action': 'split_review', 'scope': 'reference'}, reference_graph=graph)


def test_passage_uses_measured_candidate_for_selection_and_exact_query_alias():
    graph = _graph(connected=True)
    graph['active_source'] = 'query'
    measured = execute_agent_action(graph, {'action': 'passage'}, selected_face_ids=[0])
    assert measured['status'] == 'ok' and measured['citations'][0]['feature_id'] == 'geometry:0'
    blocked = execute_agent_action(graph, {'action': 'passage', 'feature_ids': ['query:0']})
    assert blocked['status'] == 'insufficient_evidence' and blocked['citations'][0]['source'] == 'query'
    graph['features'][0]['face_ids'] = [0]
    equivalent = execute_agent_action(graph, {'action': 'passage', 'feature_ids': ['query:0', 'geometry:1']})
    assert equivalent['status'] == 'ok'
    assert [row['feature_id'] for row in equivalent['citations'][:2]] == ['query:0', 'geometry:0']


def test_split_proposal_accepts_real_occt_aperture_and_bottom_evidence():
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

    from src.holes.assembly import recognize_hole_assembly
    from src.holes.unified import hole_geometry_view
    from src.parsing.step_parser import STEPParser

    stock = BRepPrimAPI_MakeBox(40, 30, 20).Shape()
    for x, depth in ((10, 25), (30, 12)):
        axis = gp_Ax2(gp_Pnt(x, 15, 22), gp_Dir(0, 0, -1))
        stock = BRepAlgoAPI_Cut(stock, BRepPrimAPI_MakeCylinder(axis, 3, depth).Shape()).Shape()
    parsed = STEPParser(heal_topology=False).parse(stock)
    holes, solids, owners = recognize_hole_assembly(parsed)
    assert sorted(row['parameters']['is_through'] for row in holes) == [False, True]
    merged_faces = sorted({face for hole in holes for face in hole['face_ids']})
    predicted = [_instance(0, merged_faces)]
    graph = build_semantic_graph(dict(
        part_sha256='e' * 64, num_faces=len(owners), model_variant='unified', instance_method='unified',
        taxonomy_id='mfinstseg25_hole12_v1', ckpt='fixture', instances=predicted, solids=solids,
        per_face=[dict(face_id=i, surface_type=info['type_id'], solid_id=owners[i])
                  for i, info in enumerate(parsed.face_analytical_info)],
    ), hole_geometry_view(holes, predicted, dict.fromkeys(merged_faces, 0)))
    result = execute_agent_action(graph, {'action': 'split_review', 'feature_ids': ['query:0']})
    assert result['status'] == 'proposal', result['answer']
    assert sorted(row['class_id'] for row in result['proposal']['after']) == [1, 12]
    assert validate_draft_patch(graph, result['proposal']) == result['proposal']


def test_manual_and_prior_approved_boundaries_block_overlapping_proposals():
    graph = _graph()
    action = {'action': 'split_review', 'feature_ids': ['query:0']}
    truth = {'part_sha256': graph['part_sha256'], 'semantic_labels': [-1] * 12, 'ignored_face_ids': [9]}
    result = execute_agent_action(graph, action, annotation={'ground_truth': truth})
    patch = result['proposal']
    assert len(patch['base_annotation_revision']) == 64
    revised = deepcopy(truth)
    revised['semantic_labels'][8] = 24  # Unrelated manual edit still changes the approved base.
    with pytest.raises(ValueError, match='变化'):
        validate_draft_patch(graph, patch, annotation={'ground_truth': revised})
    revised['ignored_face_ids'].append(1)
    blocked = execute_agent_action(graph, action, annotation={'ground_truth': revised})
    assert blocked['status'] == 'insufficient_evidence' and '人工标注' in blocked['answer']
    with pytest.raises(ValueError, match='人工标注'):
        validate_draft_patch(graph, patch, annotation={'protected_face_ids': [2]})
    with pytest.raises(ValueError, match='不匹配'):
        execute_agent_action(graph, action, annotation={'ground_truth': dict(truth, part_sha256='b' * 64)})


def test_finite_reports_include_latest_result_and_exact_snapshot_citations():
    graph = _graph()
    result = execute_agent_action(graph, {'action': 'face_info', 'face_ids': [4]})
    result['citations'][0]['artifact_id'] = 'snapshot_key'
    result['plan_provenance'] = {'source': 'deterministic', 'provider_attempted': False, 'reason': 'typed_action'}
    reports = build_agent_reports({'id': 'task42', 'title': '报告 <script>', 'question': '面 #4 是什么？',
                                   'result': result, 'run_id': 'run7'},
                                  [{'id': i, 'stage': '规划', 'data': {'question': '查看面'}} for i in range(61)])
    payload = reports['json']
    assert payload['omitted_event_count'] == 1 and len(payload['events']) == 60
    assert payload['summary']['answer'] == result['answer'] and payload['task']['run_id'] == 'run7'
    assert payload['summary']['citations'][0]['artifact_id'] == 'snapshot_key'
    assert payload['summary']['plan_provenance'] == result['plan_provenance']
    assert '规划使用确定性工具' in reports['markdown'] and '规划使用本地模型' not in reports['markdown']
    assert 'snapshot\\_key' in reports['markdown'] and '<script>' not in reports['markdown']

    faces = list(range(800))
    result['citations'][0]['face_ids'] = faces
    many_faces = build_agent_reports({'title': '大面集', 'result': result}, [])
    assert many_faces['json']['summary']['citations'][0]['face_ids'] == faces
