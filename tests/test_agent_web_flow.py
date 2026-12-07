"""Exercise the full Agent HTTP flow without loading a recognition checkpoint."""

import hashlib
import io
import json
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
import web_25class as web
from scripts.import_annotations import convert_annotation_to_labels
from test_agent_actions import _graph as split_graph
from test_semantic_graph import sample_graph
from test_web_contract import multipart


def test_agent_upload_run_reports_and_locked_intake(tmp_path, monkeypatch):
    calls = []

    def infer(_engine, _lock, filename, step, **_kwargs):
        calls.append(filename)
        digest = hashlib.sha256(step).hexdigest()
        graph = dict(split_graph() if filename == 'draft.step' else sample_graph(), part_sha256=digest)
        return {'part_sha256': digest, 'part': filename, 'num_faces': graph['face_count'], 'semantic_graph': graph}

    class Handler(web.Handler):
        engine = SimpleNamespace(model_variant='unified', assembly_scope='solid', direct_local_graph=True,
                                 fast_face_preprocessing=True, thresholds={}, device='cpu')
        annotation_manifest = tmp_path / 'manifest.json'

        def _send(self, status, body, content_type=None):
            self.response = (status, body)

    def request(method, path, body=None, *, content_type='application/json', origin=None):
        handler = Handler.__new__(Handler)
        handler.path = path
        handler.server = SimpleNamespace(server_address=('127.0.0.1', 8086))
        handler.client_address = ('127.0.0.1', 52000)
        payload = body if isinstance(body, bytes) else json.dumps(body).encode()
        handler.headers = {'Host': '127.0.0.1:8086', 'Content-Length': str(len(payload)), 'Content-Type': content_type}
        if origin is not None:
            handler.headers['Origin'] = origin
        handler.rfile = io.BytesIO(payload)
        getattr(handler, f'do_{method}')()
        return handler.response

    prefix = '/api/agent'

    def wait_for_run(path):
        deadline = monotonic() + 5
        while monotonic() < deadline:
            run = request('GET', path)[1]['run']
            if run['state'] not in ('queued', 'running'):
                break
            sleep(0.01)
        assert run['state'] == 'succeeded', run
        return run

    checkpoint = tmp_path / 'frozen.pt'
    checkpoint.write_bytes(b'frozen weight')
    monkeypatch.setattr(web, 'run_upload', infer)
    assert request('GET', f'{prefix}/projects')[0] == 404
    original = b'ISO-10303-21;\nDATA;\n'
    comparison = b'ISO-10303-21;\nDATA;\n/* second part */\n'
    Handler.agent_workspace = web.create_agent_workspace(Handler, tmp_path / 'storage', checkpoint)
    try:
        assert request('GET', '/workspace')[0] == 200
        assert request('GET', f'{prefix}/projects', origin='https://other.invalid')[0] == 403
        status, created = request('POST', f'{prefix}/projects', {'name': '合成件验收'})
        assert status == 201
        project = created['project']['id']
        other = request('POST', f'{prefix}/projects', {'name': '另一项目'})[1]['project']['id']
        task = request('POST', f'{prefix}/projects/{project}/tasks', {'title': '比较孔径'})[1]['task']['id']
        revision = f'{prefix}/projects/{project}/revisions'
        body, media = multipart(original)
        current = request('POST', revision, body, content_type=media)[1]['part']['id']
        body, media = multipart(comparison, filename='reference.step')
        reference = request('POST', revision, body, content_type=media)[1]['part']['id']
        run_path = f'{prefix}/tasks/{task}/runs'
        run_request = {'project_id': project, 'request_id': 'comparison-attempt-1', 'inputs': {
            'question': '比较当前件 geometry:0 和对照件 geometry:0 的孔径', 'current_part_id': current,
            'reference_part_id': reference, 'selected_face_ids': [0]}}
        assert request('POST', run_path, {**run_request, 'project_id': other})[0] == 404
        status, started = request('POST', run_path, run_request)
        assert status == 202
        run_id = started['run']['id']
        assert request('POST', run_path, run_request)[1]['run']['id'] == run_id
        event_path = f'{prefix}/runs/{run_id}/events?project_id={project}'
        run = wait_for_run(event_path)
        assert calls == ['sample.step', 'reference.step']
        result = run['result']
        response = result['response']
        assert response['status'] == 'ok' and response['plan_provenance']['source'] == 'deterministic'
        assert {cite['artifact_id'] for cite in response['citations']} == {
            result['current_artifact_id'], result['reference_artifact_id']}
        assert all(cite['project_id'] == project and cite['face_ids'] == [0] for cite in response['citations'])
        assert request('GET', f"{prefix}/artifacts/{result['current_artifact_id']}?project_id={other}")[0] == 404
        report_path = f"{prefix}/artifacts/{result['report_json_id']}?project_id={project}"
        report = request('GET', report_path)[1]['artifact']['payload']
        assert report['summary']['answer'] == response['answer']
        assert report['snapshots']['current']['id'] == result['current_artifact_id']
        assert report['snapshots']['current']['fingerprint']['checkpoint_sha256'] == hashlib.sha256(b'frozen weight').hexdigest()
        assert not request('GET', event_path + f"&after={run['events'][-1]['id']}")[1]['run']['events']

        followup_inputs = {**run_request['inputs'], 'question': '定位刚才那组', 'selected_face_ids': [],
                           'current_artifact_id': result['current_artifact_id'],
                           'reference_artifact_id': result['reference_artifact_id']}
        followup = request('POST', run_path, dict(project_id=project, inputs=followup_inputs))[1]['run']['id']
        recent = wait_for_run(f'{prefix}/runs/{followup}/events?project_id={project}')['result']['response']
        assert recent['status'] == 'ok' and recent['focus_face_ids'] == [0]
        assert all(cite['artifact_id'] == result['current_artifact_id'] for cite in recent['citations'])
        assert calls == ['sample.step', 'reference.step']

        annotation_path = tmp_path / 'annotations' / 'draft.json'
        annotation_path.parent.mkdir()
        step_path = tmp_path / 'draft.step'
        step_path.write_bytes(b'ISO-10303-21;\nDATA;\n/* independent holes */\n')
        part_hash = hashlib.sha256(step_path.read_bytes()).hexdigest()
        manual = {'part_sha256': part_hash, 'semantic_labels': [None] * 12, 'review_confirmed': False}
        annotation_path.write_text(json.dumps(manual), encoding='utf-8')
        manual_bytes = annotation_path.read_bytes()
        Handler.annotation_manifest.write_text(json.dumps({'sources': [str(tmp_path)], 'selected': [
            {'path': str(step_path), 'annotation_path': str(annotation_path), 'part_sha256': part_hash}]}),
            encoding='utf-8')
        draft_body, draft_media = multipart(step_path.read_bytes(), filename='draft.step')
        draft_part = request('POST', revision, draft_body, content_type=draft_media)[1]['part']['id']
        draft_task = request('POST', f'{prefix}/projects/{project}/tasks', {'title': '复核拆分'})[1]['task']['id']
        draft_run_id = request('POST', f'{prefix}/tasks/{draft_task}/runs', {
            'project_id': project, 'inputs': {'action': 'split_review', 'current_part_id': draft_part,
                                              'selected_face_ids': [0]}})[1]['run']['id']
        draft_events = f'{prefix}/runs/{draft_run_id}/events?project_id={project}'
        id_proposal = wait_for_run(draft_events)['result']['proposal_id']
        proposal_path = f'{prefix}/proposals/{id_proposal}'
        proposal = request('GET', f'{proposal_path}?project_id={project}')[1]['proposal']
        decision = {'project_id': project, 'decision': 'approve', 'base_draft_id': None,
                    'proposal_sha256': proposal['proposal_sha256']}
        assert request('POST', f'{proposal_path}/decision', {**decision, 'project_id': other})[0] == 404
        approved = request('POST', f'{proposal_path}/decision', decision)[1]['proposal']
        repeated = request('POST', f'{proposal_path}/decision', decision)[1]['proposal']
        assert approved['draft_id'] == repeated['draft_id'] and approved['status'] == 'approved'
        assert sum(event['kind'] == 'proposal_approved' for event in wait_for_run(draft_events)['events']) == 1
        assert annotation_path.read_bytes() == manual_bytes
        saved = request('GET', f"{prefix}/drafts/{approved['draft_id']}?project_id={project}")[1]['draft']['payload']
        assert saved['review_confirmed'] is False
        with pytest.raises(ValueError, match='explicit human review'):
            convert_annotation_to_labels({**saved, 'annotation_complete': True}, step_path, 12)

        digest = hashlib.sha256(comparison).hexdigest()
        Handler.annotation_manifest.write_text(json.dumps({'sources': [], 'selected': [
            {'blind_review': True, 'part_sha256': digest}]}), encoding='utf-8')
        assert request('POST', revision, body, content_type=media)[0] == 403
        assert request('GET', event_path)[0] == 403
        assert request('GET', report_path)[0] == 403
    finally:
        Handler.agent_workspace.close()
