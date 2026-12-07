"""Confirm that local intent planning cannot substitute its own CAD facts."""
import io
import json
from types import SimpleNamespace

import pytest

from src.cad_chat import CadChatError, CadChatService, OllamaPlanner
from web_25class import Handler


def graph_result(part_sha256='a' * 64, diameter=8.0, face=1):
    return {'semantic_graph': {
        'schema_version': 'brep-semantic-graph-v1', 'part_sha256': part_sha256,
        'active_source': 'geometry', 'face_count': 3, 'solids': [{'solid_id': 0}], 'relations': [],
        'features': [{'id': 'geometry:0', 'source': 'geometry', 'kind': 'hole',
                      'label': '直通孔', 'solid_id': 0, 'face_ids': [face], 'surface_counts': {'1': 1},
                      'parameters': {'diameter_mm': diameter, 'is_through': True}, 'evidence': {}}],
    }}


def test_chat_compares_same_local_ids_scoped_to_original_step_and_reuses_history():
    calls = []

    def plan(question, context, schema):
        calls.append(context)
        assert 'clarify' in schema['properties']['action']['enum']
        assert 'diameter_mm' not in json.dumps(context)
        return {'action': 'compare', 'feature_ids': ['geometry:0'], 'reference_feature_ids': ['geometry:0']}

    service = CadChatService(plan)
    primary = graph_result()
    current = service.register_result(primary)
    reference = service.register_result(graph_result('b' * 64, 6., face=2))
    primary['semantic_graph']['features'][0]['parameters']['diameter_mm'] = 99
    request = {'snapshot_id': current, 'reference_snapshot_id': reference, 'question': '比较孔径', 'selected_face_ids': [1]}
    first = service.ask(request)
    assert first['action'] == 'compare'
    assert first['facts']['differences_mm'] == {'diameter_mm': 2.0}
    assert first['focus_face_ids'] == [1]
    assert [(citation['scope'], citation['part_sha256'], citation['face_ids']) for citation in first['citations']] == [
        ('current', 'a' * 64, [1]), ('reference', 'b' * 64, [2]),
    ]
    request['conversation_id'] = first['conversation_id']
    service.ask(request)
    assert calls[0]['history'] == []
    assert calls[1]['history'][0]['citations'][1]['scope'] == 'reference'
    with pytest.raises(CadChatError, match='上下文已失效'):
        service.ask({**request, 'reference_snapshot_id': None})
    with pytest.raises(CadChatError, match='选面不属于'):
        service.ask({**request, 'selected_face_ids': [3]})
    del service.snapshots[reference]
    with pytest.raises(CadChatError) as expired:
        service.ask(request)
    assert expired.value.code == 'reference_expired'


@pytest.mark.parametrize('plan', [
    {'action': 'inspect', 'feature_ids': ['geometry:99']},
    {'action': 'inspect', 'feature_ids': ['geometry:0'], 'diameter_mm': 90},
    {'action': 'edit', 'feature_ids': ['geometry:0']},
])
def test_chat_rejects_fabricated_features_dimensions_and_actions(plan):
    service = CadChatService(lambda *_: plan)
    snapshot = service.register_result(graph_result())
    with pytest.raises(CadChatError) as exc:
        service.ask({'snapshot_id': snapshot, 'question': '查看孔道'})
    assert exc.value.code == 'invalid_plan'
    assert not service.conversations


def test_chat_binds_user_named_feature_and_followup_before_extra_model_filters():
    plans = iter((
        {'action': 'inspect', 'feature_ids': ['query:0', 'geometry:0'], 'is_through': False,
         'detail': 'design_tolerance'},
        {'action': 'find', 'feature_ids': ['query:0'], 'diameter_min_mm': 100},
        {'action': 'inspect', 'feature_ids': ['query:0'], 'source': 'query'},
        {'action': 'compare', 'feature_ids': ['geometry:0', 'query:0']},
    ))
    service = CadChatService(lambda *_: next(plans))
    primary = graph_result()
    graph = primary['semantic_graph']
    stock_shape = dict(graph['features'][0], id='query:0', source='query', parameters={})
    graph['features'].append(stock_shape)
    graph['active_source'] = 'query'
    request = {'snapshot_id': service.register_result(primary),
               'reference_snapshot_id': service.register_result(graph_result('b' * 64, 6.))}
    first = service.ask(dict(request, question='查看几何候选geometry:0的尺寸', selected_face_ids=[1]))
    assert first['facts']['features'][0]['parameters']['diameter_mm'] == 8.
    selected = service.ask(dict(request, question='所选的孔是什么尺寸', selected_face_ids=[1]))
    assert selected['facts']['features'][0]['feature_id'] == 'geometry:0'
    second = service.ask(dict(request, question='定位刚才这组孔',
                              conversation_id=first['conversation_id']))
    assert second['focus_face_ids'] == [1]
    assert second['citations'][0]['source'] == 'geometry'
    compare = service.ask(dict(request, question='比较当前件 geometry:0 和对照件 geometry:0'))
    assert compare['facts']['differences_mm'] == {'diameter_mm': 2.}


def test_explicit_tolerance_question_returns_specific_missing_evidence():
    service = CadChatService(lambda *_: {'action': 'clarify'})
    result = service.ask(dict(snapshot_id=service.register_result(graph_result()),
                              question='当前件 geometry:0 的孔径公差是多少？'))
    assert result['status'] == 'insufficient_evidence'
    assert result['focus_face_ids'] == []


def test_explicit_general_category_binds_query_source_and_removes_unasked_filters():
    wrong_plan = dict(action='find', source='geometry', category='盲孔', category_id=0,
                      diameter_min_mm=99, is_through=False, limit=1, feature_ids=['geometry:0'])
    service = CadChatService(lambda *_: wrong_plan)
    primary = graph_result()
    graph = primary['semantic_graph']
    graph['features'].extend(dict(graph['features'][0], id=f'query:{index}', source='query',
                                  category_id=1, face_ids=[index]) for index in (1, 2))
    snapshot = service.register_result(primary)
    result = service.ask(dict(snapshot_id=snapshot, question='按通用类别 1 统计，这个零件有多少组直通孔？'))
    assert result['status'] == 'ok' and result['facts']['source'] == 'query'
    assert result['facts']['category_id'] == 1 and result['facts']['count'] == 2
    assert result['facts']['matched_face_ids'] == [1, 2]
    absent = service.ask(dict(snapshot_id=snapshot, question='这个零件有几个矩形盲槽（类别 17）？'))
    assert absent['status'] == 'no_match' and absent['facts']['count'] == 0
    assert absent['facts']['source'] == 'query' and absent['facts']['matched_face_ids'] == []


@pytest.mark.parametrize('question', ['这条孔和别的孔相连吗？', '这个孔接着另一个孔吗？', '这个孔连接到什么位置？'])
def test_selected_connectivity_variations_respect_missing_evidence(question):
    service = CadChatService(lambda *_: {'action': 'clarify'})
    result = service.ask(dict(snapshot_id=service.register_result(graph_result()),
                              question=question, selected_face_ids=[1]))
    assert result['action'] == 'inspect' and result['status'] == 'insufficient_evidence'
    assert result['focus_face_ids'] == []


def test_unrequested_connectivity_detail_cannot_hide_measurement():
    service = CadChatService(lambda *_: {'action': 'inspect', 'detail': 'connectivity'})
    result = service.ask(dict(snapshot_id=service.register_result(graph_result()),
                              question='所选孔的直径是多少？', selected_face_ids=[1]))
    assert result['status'] == 'ok'
    assert result['facts']['features'][0]['parameters']['diameter_mm'] == 8.0


def test_chat_similarity_searches_the_requested_scope_and_ignores_a_preselected_match():
    service = CadChatService(lambda *_: {
        'action': 'similar', 'feature_ids': ['geometry:0'], 'reference_feature_ids': ['geometry:9'],
    })
    current = service.register_result(graph_result())
    reference = service.register_result(graph_result('b' * 64, 6.))
    request = dict(snapshot_id=current, reference_snapshot_id=reference, selected_face_ids=[1])
    result = service.ask(dict(request, question='找和选中孔相似的孔'))
    assert result['status'] == 'no_match'
    result = service.ask(dict(request, question='在对照件找与选中孔最相似的孔'))
    assert result['status'] == 'ok'
    assert result['facts']['similarities'][0]['scope'] == 'reference'


def test_plain_hole_count_excludes_pockets_and_capability_question_skips_cad_plan():
    plans = []

    def planner(*args):
        plans.append(args)
        return {'action': 'find'}

    service = CadChatService(planner)
    result = graph_result()
    graph = result['semantic_graph']
    graph['features'].extend([
        dict(graph['features'][0], id='query:0', source='query', category_id=1),
        dict(graph['features'][0], id='query:1', source='query', kind='feature', category_id=11),
    ])
    snapshot = service.register_result(result)
    response = service.ask({'snapshot_id': snapshot, 'question': '这个模型有多少个孔？'})
    assert response['action'] == 'hole_summary'
    assert response['facts']['counts_by_source'] == {'query': 1, 'geometry': 1}
    assert 'query:1' not in [item['feature_id'] for item in response['citations']]
    about = service.ask({'snapshot_id': snapshot, 'question': '你是大模型吗？'})
    assert about['action'] == 'about'
    assert 'STEP' in about['answer']
    assert len(plans) == 1


def test_reference_measurement_uses_reference_graph_and_never_highlights_current():
    service = CadChatService(lambda *_: {'action': 'find'})
    current = service.register_result(graph_result(diameter=8))
    reference = service.register_result(graph_result('b' * 64, diameter=6, face=2))
    response = service.ask(dict(snapshot_id=current, reference_snapshot_id=reference,
                                question='对照件 geometry:0 的孔径是多少？'))
    assert response['status'] == 'ok' and response['facts']['features'][0]['parameters']['diameter_mm'] == 6
    assert response['citations'][0]['scope'] == 'reference'
    assert response['citations'][0]['face_ids'] == [2]
    assert response['focus_face_ids'] == []


def test_local_answer_selects_server_facts_and_falls_back_on_invented_fact(monkeypatch):
    planner = OllamaPlanner()
    requests = []

    def complete(prompt, content, schema, **_):
        requests.append(json.loads(content))
        return {'action': 'inspect'} if 'action' in schema['properties'] else {
            'sections': [{'title': '尺寸依据', 'fact_ids': ['f2']}],
        }

    monkeypatch.setattr(planner, 'complete', complete)
    service = CadChatService(planner)
    snapshot = service.register_result(graph_result())
    request = {'snapshot_id': snapshot, 'question': '这个孔的直径多大？', 'selected_face_ids': [1]}
    response = service.ask(request)
    explanation = response['explanation']
    assert explanation['mode'] == 'local_model' and explanation['model'] == planner.model
    assert '8 mm' in explanation['paragraphs'][0]['text']
    assert explanation['paragraphs'][0]['citation_ids'] == ['current:geometry:0']
    assert any('8 mm' in card['text'] for card in requests[-1]['facts'].values())

    def invented(prompt, content, schema, **_):
        return {'action': 'inspect'} if 'action' in schema['properties'] else {
            'sections': [{'title': '结论', 'fact_ids': ['not_a_real_fact']}],
        }

    monkeypatch.setattr(planner, 'complete', invented)
    recovered = service.ask(request)
    assert recovered['facts']['features'][0]['parameters']['diameter_mm'] == 8
    assert recovered['explanation'] == {'mode': 'grounded', 'paragraphs': []}


def test_ollama_planner_uses_loopback_and_structured_output(monkeypatch):
    class Connection:
        def __init__(self, host, port, timeout):
            assert (host, port, timeout) == ('127.0.0.1', 11434, 30)

        def request(self, method, path, body, headers):
            assert (method, path, headers) == ('POST', '/api/chat', {'Content-Type': 'application/json'})
            request = json.loads(body)
            assert request['model'] == 'qwen3:8b-q4_K_M'
            assert request['format'] == {'type': 'object'}
            assert request['think'] is request['stream'] is False
            assert request['options']['num_ctx'] == 8192

        def getresponse(self):
            answer = {'message': {'content': '{"action":"overview"}'}, 'done': True}
            return SimpleNamespace(status=200, read=lambda _limit: json.dumps(answer).encode())

        def close(self):
            pass

    monkeypatch.setattr('src.cad_chat.HTTPConnection', Connection)
    assert OllamaPlanner()('概览', {}, {'type': 'object'}) == {'action': 'overview'}


def test_chat_http_refuses_foreign_origin_and_keeps_snapshot_on_provider_failure():
    def offline(*_):
        raise CadChatError(503, 'planner_unavailable', '本地 Ollama 未连通。')

    class LocalHandler(Handler):
        def _send(self, status, body, content_type=None):
            self.response = (status, body)

    handler = LocalHandler.__new__(LocalHandler)
    handler.client_address = ('127.0.0.1', 48990)
    handler.server = SimpleNamespace(server_address=('127.0.0.1', 8084))
    handler.cad_chat_service = CadChatService(offline)
    result = graph_result()
    handler._send_inference_result(result)
    snapshot = handler.response[1]['cad_chat_snapshot_id']
    body = json.dumps({'snapshot_id': snapshot, 'question': '请总结装配设计特点'}).encode()
    handler.rfile = io.BytesIO(body)
    handler.path = '/api/cad-chat'
    handler.headers = {'Content-Type': 'application/json', 'Content-Length': str(len(body)),
                       'Host': '127.0.0.1:8084', 'Origin': 'https://example.invalid'}
    handler.do_POST()
    assert handler.response[0] == 403
    handler.headers['Origin'] = 'http://127.0.0.1:8084'
    handler.do_POST()
    assert handler.response == (503, {'error': '本地 Ollama 未连通。', 'code': 'planner_unavailable'})
    assert snapshot in handler.cad_chat_service.snapshots
    assert handler.cad_chat_service.register_result({**result, 'annotation_preview': True}) is None
