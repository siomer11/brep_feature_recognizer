"""Local HTTP contract for the persistent STEP Agent workspace."""

from __future__ import annotations

import ipaddress
import json
import logging
from urllib.parse import parse_qs, urlsplit

from .agent_workspace import WorkspaceError


MAX_ACTION_BYTES = 64 * 1024
MAX_QUESTION_LENGTH = 1000
MAX_UPLOAD_BYTES = 64 * 1024 * 1024


def is_local_request(handler):
    host = handler.headers.get('Host', '')
    origin = handler.headers.get('Origin')
    return (host.partition(':')[0] in ('127.0.0.1', 'localhost') and
            ipaddress.ip_address(handler.client_address[0]).is_loopback and
            ipaddress.ip_address(handler.server.server_address[0]).is_loopback and
            (origin is None or origin == 'http://' + host))


def local_access(handler):
    if not is_local_request(handler):
        handler._send(403, {'error': 'Agent 工作区只接受回环地址上的同源请求。', 'code': 'local_only'})
        return False
    return True


def _read_body(handler, maximum):
    size = int(handler.headers.get('Content-Length', '0'))
    if not 0 < size <= maximum:
        raise WorkspaceError(413, 'request_size', '请求为空或超过允许大小。')
    body = handler.rfile.read(size)
    if len(body) != size:
        raise ValueError('请求内容不完整。')
    return body


def _json_request(handler):
    media_type = handler.headers.get('Content-Type', '').partition(';')[0].strip().lower()
    if media_type != 'application/json':
        raise WorkspaceError(415, 'content_type', '请使用 UTF-8 JSON。')
    data = json.loads(_read_body(handler, MAX_ACTION_BYTES).decode('utf-8'))
    if not isinstance(data, dict):
        raise ValueError('请求须为 JSON 对象。')
    return data


def _text(data, key, *, optional=False, limit=120):
    value = data.get(key)
    if optional and value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > limit or '\x00' in value:
        raise ValueError(f'{key} 为空、过长或格式不正确。')
    return value.strip()


def _inputs(data, kind):
    from .agent_actions import AGENT_ACTIONS

    allowed = {'current_part_id', 'reference_part_id', 'current_artifact_id', 'reference_artifact_id',
               'selected_face_ids', 'question', 'action'}
    if not isinstance(data, dict) or set(data) - allowed:
        raise ValueError('分析输入须使用已定义字段。')
    result = {key: _text(data, key, optional=(key != 'current_part_id')) for key in (
        'current_part_id', 'reference_part_id', 'current_artifact_id', 'reference_artifact_id')}
    if result['reference_artifact_id'] and not result['reference_part_id']:
        raise ValueError('对照识别快照须关联对照零件。')
    if kind == 'recognize':
        return result
    faces = data.get('selected_face_ids', [])
    if (not isinstance(faces, list) or len(faces) > 256 or
            any(type(face) is not int or face < 0 for face in faces)):
        raise ValueError('选面须为最多 256 个规范面编号。')
    action = _text(data, 'action', optional=True, limit=48)
    if action is not None and action not in AGENT_ACTIONS:
        raise ValueError('该分析动作不可用。')
    result.update(selected_face_ids=list(dict.fromkeys(faces)), action=action,
                  question=_text(data, 'question', optional=bool(action), limit=MAX_QUESTION_LENGTH))
    return result


def _get(workspace, path, query):
    if path == ['projects']:
        return {'projects': workspace.list_projects()}
    if len(path) == 2 and path[0] == 'projects':
        return {'project': workspace.get_project(path[1])}
    if len(path) == 3 and path[0] == 'projects' and path[2] == 'drafts':
        part = _text(query, 'part_id')
        return {'drafts': workspace.list_drafts(part, project_id=path[1])}
    project_id = _text(query, 'project_id')
    if len(path) in (2, 3) and path[0] == 'runs' and (len(path) == 2 or path[2] == 'events'):
        after = int(query.get('after', '0'))
        if not 0 <= after <= 2**63 - 1:
            raise ValueError('无效的事件游标。')
        return {'run': workspace.get_run(path[1], after_event=after, project_id=project_id)}
    reads = {'tasks': (workspace.get_task, 'task'), 'proposals': (workspace.get_proposal, 'proposal'),
             'drafts': (workspace.get_draft, 'draft')}
    if len(path) == 2 and path[0] in reads:
        read, noun = reads[path[0]]
        return {noun: read(path[1], project_id=project_id)}
    if len(path) == 2 and path[0] == 'artifacts':
        return {'artifact': workspace.get_artifact(path[1], project_id=project_id)}
    raise WorkspaceError(404, 'not_found', '未找到 Agent 工作区接口。')


def _post(handler, workspace, path, parse_upload):
    if len(path) == 3 and path[0] == 'projects' and path[2] == 'revisions':
        filename, payload, truth = parse_upload(_read_body(handler, MAX_UPLOAD_BYTES),
                                                handler.headers.get('Content-Type', ''))
        if truth is not None:
            raise ValueError('请通过现有独立复核流程提交人工标注。')
        return 201, {'part': workspace.import_step(path[1], filename, payload)}
    request = _json_request(handler)
    if path == ['projects']:
        return 201, {'project': workspace.create_project(_text(request, 'name'))}
    if len(path) == 3 and path[0] == 'projects' and path[2] == 'tasks':
        return 201, {'task': workspace.create_task(path[1], _text(request, 'title'))}
    project_id = _text(request, 'project_id')
    if len(path) == 3 and path[0] == 'tasks' and path[2] == 'runs':
        kind = request.get('kind', 'analysis')
        if kind not in ('recognize', 'analysis'):
            raise ValueError('无效的运行类型。')
        return 202, {'run': workspace.submit_run(path[1], kind, _inputs(request.get('inputs'), kind),
            request_id=_text(request, 'request_id', optional=True), project_id=project_id)}
    if len(path) == 3 and path[0] == 'runs' and path[2] in ('cancel', 'retry'):
        if path[2] == 'cancel':
            return 200, {'run': workspace.cancel_run(path[1], project_id=project_id)}
        return 202, {'run': workspace.retry_run(path[1], request_id=_text(request, 'request_id', optional=True),
                                              project_id=project_id)}
    if len(path) == 3 and path[0] == 'proposals' and path[2] == 'decision':
        check = _text(request, 'proposal_sha256')
        if 'base_draft_id' not in request:
            raise ValueError('确认需绑定当前草稿版本。')
        base = _text(request, 'base_draft_id', optional=True)
        choices = {'approve': workspace.approve_proposal, 'reject': workspace.reject_proposal}
        decision = _text(request, 'decision')
        if decision not in choices:
            raise ValueError('请选择批准或拒绝。')
        # Share the legacy annotation-save lock so approvals see a stable manual revision.
        with handler.inference_lock:
            return 200, {'proposal': choices[decision](path[1], check, base, project_id=project_id)}
    if len(path) == 3 and path[0] == 'drafts' and path[2] == 'restore':
        base = _text(request, 'base_draft_id')
        return 200, {'draft': workspace.restore_draft(path[1], base, project_id=project_id)}
    raise WorkspaceError(404, 'not_found', '未找到 Agent 工作区接口。')


def handle_agent_api(handler, parse_upload, method):
    """Keep the HTTP transport separate from job execution and CAD operations."""
    workspace = handler.agent_workspace
    if workspace is None:
        handler._send(404, {'error': '当前工作台未启用 Agent 工作区。', 'code': 'not_enabled'})
        return
    if not local_access(handler):
        return
    request = urlsplit(handler.path)
    segments = request.path[len('/api/agent/'):].strip('/').split('/')
    try:
        if method == 'GET':
            query = {key: values[-1] for key, values in parse_qs(request.query).items()}
            status, body = 200, _get(workspace, segments, query)
        else:
            status, body = _post(handler, workspace, segments, parse_upload)
    except WorkspaceError as error:
        status, body = error.status, {'error': str(error), 'code': error.code}
    except (ValueError, UnicodeError) as error:
        status, body = 400, {'error': str(error), 'code': 'invalid_request'}
    except Exception:
        logging.getLogger(__name__).exception('Agent workspace request failed')
        status, body = 500, {'error': 'Agent 工作区暂时无法访问本地存储。', 'code': 'workspace_failure'}
    handler._send(status, body)
