"""Persistence, cancellation and scoped approval without a CAD model dependency."""

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep

import pytest

from src.agent_workspace import AgentWorkspace, WorkspaceError


MODEL = {'checkpoint_sha256': 'checkpoint-a'}
END_STATES = {'succeeded', 'failed', 'cancelled', 'interrupted'}


def wait_run(workspace, identifier):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        run = workspace.get_run(identifier)
        if run['state'] in END_STATES:
            return run
        sleep(0.01)
    pytest.fail(f'Run still active: {workspace.get_run(identifier)}')


def recognize(context, part_id):
    part, data = context.read_step(part_id)
    result = {'part_sha256': part['part_sha256'], 'mesh': [{'face_id': 0}], 'step': data.decode()}
    return context.save_artifact('recognition', result, part_id)


def artifact_execution(context, kind, inputs):
    context.emit('reading_step')
    return {'artifact_id': recognize(context, inputs['current_part_id'])['id']}


def setup_project(workspace, data=b'ISO-10303-21;\r\nDATA;'):
    project = workspace.create_project('孔复核')
    task = workspace.create_task(project['id'], '对照孔尺寸')
    part = workspace.import_step(project['id'], 'fixture.step', data)
    return project, task, part


@pytest.fixture
def make_workspace(tmp_path):
    opened = []

    def create(execute=artifact_execution, **kwargs):
        opened.append(AgentWorkspace(tmp_path / 'workspace', execute,
                                     model_fingerprint=kwargs.pop('model_fingerprint', MODEL), **kwargs))
        return opened[-1]

    yield create
    for workspace in reversed(opened):
        workspace.close()


def test_immutable_import_events_and_old_recognition_survive_reopen(make_workspace):
    workspace = make_workspace()
    project, task, part = setup_project(workspace)
    payload = workspace.read_step(part['id'])[1]
    assert workspace.import_step(project['id'], 'fixture.step', payload) == part
    differently_named = workspace.import_step(project['id'], 'other.step', payload)
    assert differently_named['id'] != part['id']
    assert differently_named['part_sha256'] == part['part_sha256']
    other, other_task, other_part = setup_project(workspace, b'other contents')
    with pytest.raises(WorkspaceError, match='不存在'):
        workspace.submit_run(other_task['id'], 'recognize', {'current_part_id': part['id']})
    assert workspace.get_task(other_task['id'])['runs'] == []
    assert other_part['part_sha256'] != part['part_sha256']

    inputs = {'current_part_id': part['id']}
    queued = workspace.submit_run(task['id'], 'recognize', inputs, 'same-request')
    assert workspace.submit_run(task['id'], 'recognize', inputs, 'same-request')['id'] == queued['id']
    with pytest.raises(WorkspaceError) as conflict:
        workspace.submit_run(task['id'], 'analysis', inputs, 'same-request')
    assert conflict.value.code == 'request_conflict'
    finished = wait_run(workspace, queued['id'])
    artifact_id = finished['result']['artifact_id']
    assert [(event['kind'], event['stage']) for event in finished['events']] == [
        ('queued', None), ('running', None), ('stage', 'reading_step'), ('succeeded', None)]
    assert len(workspace.get_run(queued['id'], finished['events'][1]['id'])['events']) == 2
    with pytest.raises(WorkspaceError, match='不存在'):
        workspace.get_artifact(artifact_id, project_id=other['id'])
    with pytest.raises(WorkspaceError, match='不存在'):
        workspace.get_task(task['id'], project_id=other['id'])
    workspace.close()

    reopened = make_workspace(model_fingerprint={'checkpoint_sha256': 'checkpoint-b'})
    assert reopened.list_projects()[1] == project
    assert reopened.get_project(project['id'])['parts'][0]['recognition_artifact_id'] == artifact_id
    assert reopened.get_task(task['id'])['runs'][0]['state'] == 'succeeded'
    assert reopened.read_step(part['id']) == (part, payload)
    result = reopened.get_artifact(artifact_id)
    assert result['fingerprint'] == MODEL
    assert result['payload']['step'] == payload.decode()


def test_running_and_queued_cancellation_and_retry_keep_artifacts_private(make_workspace):
    entered, finish = threading.Event(), threading.Event()
    invocations = []

    def execute(context, kind, inputs):
        artifact = recognize(context, inputs['current_part_id'])
        invocations.append(artifact['id'])
        entered.set()
        assert finish.wait(5)
        return {'artifact_id': artifact['id']}

    workspace = make_workspace(execute)
    _, task, part = setup_project(workspace)
    inputs = {'current_part_id': part['id']}
    first = workspace.submit_run(task['id'], 'recognize', inputs)
    try:
        assert entered.wait(5)
        second = workspace.submit_run(task['id'], 'recognize', inputs)
        assert workspace.cancel_run(second['id'])['state'] == 'cancelled'
        assert workspace.cancel_run(first['id'])['state'] == 'cancel_requested'
        with pytest.raises(WorkspaceError, match='不存在'):
            workspace.get_artifact(invocations[0])
    finally:
        finish.set()
    assert wait_run(workspace, first['id'])['state'] == 'cancelled'
    assert len(invocations) == 1
    assert not (workspace.root / 'objects' / 'json').exists()

    retry = workspace.retry_run(first['id'], 'retry-one')
    assert retry['parent_run_id'] == first['id'] and retry['inputs'] == inputs
    assert workspace.retry_run(first['id'], 'retry-one')['id'] == retry['id']
    assert wait_run(workspace, retry['id'])['state'] == 'succeeded'
    assert len(invocations) == 2


def test_startup_recovers_interrupted_run_and_old_unpinned_model_is_blocked(make_workspace):
    started, release = threading.Event(), threading.Event()

    def execute(context, kind, inputs):
        started.set()
        assert release.wait(5)
        return {}

    workspace = make_workspace(execute)
    _, task, part = setup_project(workspace)
    first = workspace.submit_run(task['id'], 'recognize', {'current_part_id': part['id']})
    assert started.wait(5)
    pending = workspace.submit_run(task['id'], 'analysis', {'current_part_id': part['id']})
    with pytest.raises(WorkspaceError) as locked:
        make_workspace(execute)
    assert locked.value.code == 'workspace_busy'
    with ThreadPoolExecutor(max_workers=1) as pool:
        stopped = pool.submit(workspace.close)
        assert workspace._stopping.wait(2)
        release.set()
        stopped.result(5)
    assert workspace.get_run(first['id'])['state'] == 'interrupted'
    with sqlite3.connect(workspace.root / 'workspace.sqlite3') as db:
        db.execute("UPDATE runs SET state='running' WHERE id=?", (pending['id'],))
    reopened = make_workspace(model_fingerprint={'checkpoint_sha256': 'checkpoint-b'})
    assert reopened.get_run(pending['id'])['events'][-1]['kind'] == 'interrupted'
    with pytest.raises(WorkspaceError) as stale:
        reopened.retry_run(pending['id'])
    assert stale.value.code == 'model_changed'


def _validate(part, patch, result, head):
    assert result['part_sha256'] == part['part_sha256']
    assert patch['base_revision'] == (head['id'] if head else None)
    if head and set(patch['after'][0]['face_ids']) & set(head['protected_face_ids']):
        raise ValueError('face already protected')
    return patch


def _proposal_execution(context, kind, inputs):
    part_id = inputs['current_part_id']
    artifact = recognize(context, part_id)
    result = context.artifact(artifact['id'])['payload']
    head = context.current_draft(part_id)
    patch = {'part_sha256': result['part_sha256'], 'base_revision': head['id'] if head else None,
             'after': [{'face_ids': [inputs['face']], 'class_id': 2}]}
    proposal = context.save_proposal(part_id, artifact['id'], patch, [{'face_ids': [inputs['face']]}])
    return {'proposal_id': proposal['id'], 'artifact_id': artifact['id']}


def test_draft_approval_is_idempotent_stale_protected_and_reversible(make_workspace):
    workspace = make_workspace(_proposal_execution, validate_draft=_validate)
    project, task, part = setup_project(workspace)
    other = workspace.create_project('不同项目')

    def propose(face):
        run = workspace.submit_run(task['id'], 'analysis', {'current_part_id': part['id'], 'face': face})
        finished = wait_run(workspace, run['id'])
        assert finished['state'] == 'succeeded', finished.get('error')
        return workspace.get_proposal(finished['result']['proposal_id'])

    def approve(proposal):
        return workspace.approve_proposal(proposal['id'], proposal['proposal_sha256'], proposal['base_draft_id'],
                                          project_id=project['id'])

    first, stale = propose(3), propose(4)
    assert first['status'] == 'pending' and workspace.current_draft(part['id']) is None
    with pytest.raises(WorkspaceError) as tampered:
        workspace.approve_proposal(first['id'], '0' * 64)
    assert tampered.value.code == 'proposal_changed'
    with pytest.raises(WorkspaceError, match='不存在'):
        workspace.get_proposal(first['id'], project_id=other['id'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        first_result, same = pool.map(approve, [first, first])
    assert first_result == same and first_result['draft_id']
    first_draft = workspace.get_draft(first_result['draft_id'])
    assert first_draft['payload']['review_confirmed'] is False
    assert first_draft['protected_face_ids'] == [3]
    approval_events = [event for event in workspace.get_run(first['run_id'])['events']
                       if event['kind'] == 'proposal_approved']
    assert [event['data'] for event in approval_events] == [
        {'proposal_id': first['id'], 'draft_id': first_draft['id'], 'base_draft_id': None}]
    with pytest.raises(WorkspaceError) as changed:
        approve(stale)
    assert changed.value.code == 'draft_changed'
    assert workspace.reject_proposal(stale['id'], stale['proposal_sha256'])['status'] == 'rejected'
    assert workspace.reject_proposal(stale['id'], stale['proposal_sha256'])['status'] == 'rejected'
    rejection_events = [event for event in workspace.get_run(stale['run_id'])['events']
                        if event['kind'] == 'proposal_rejected']
    assert [event['data'] for event in rejection_events] == [
        {'proposal_id': stale['id'], 'base_draft_id': None}]
    with pytest.raises(WorkspaceError) as rejected:
        approve(stale)
    assert rejected.value.code == 'proposal_decided'

    second = approve(propose(4))
    assert workspace.get_draft(second['draft_id'])['protected_face_ids'] == [3, 4]
    restored = workspace.restore_draft(first_draft['id'], second['draft_id'])
    assert restored['restored_from_id'] == first_draft['id']
    assert restored['protected_face_ids'] == [3]
    assert workspace.restore_draft(first_draft['id'], second['draft_id']) == restored
    assert workspace.current_draft(part['id']) == restored
    assert len(workspace.list_drafts(part['id'])) == 3
    restore_events = [event for event in workspace.get_run(first['run_id'])['events']
                      if event['kind'] == 'draft_restored']
    assert [event['data'] for event in restore_events] == [
        {'proposal_id': first['id'], 'draft_id': restored['id'], 'restored_from_id': first_draft['id'],
         'base_draft_id': second['draft_id']}]


def test_live_part_block_applies_to_historical_run_artifact_and_draft_reads(make_workspace):
    blocked = set()
    workspace = make_workspace(_proposal_execution, validate_draft=_validate,
                               access_part=lambda part: part['part_sha256'] not in blocked)
    project, task, part = setup_project(workspace, b'STEP')
    run = workspace.submit_run(task['id'], 'analysis', {'current_part_id': part['id'], 'face': 0})
    result = wait_run(workspace, run['id'])['result']
    proposal = workspace.get_proposal(result['proposal_id'])
    draft = workspace.approve_proposal(proposal['id'], proposal['proposal_sha256'])
    blocked.add(part['part_sha256'])
    for read in (
        lambda: workspace.import_step(project['id'], 'duplicate.step', b'STEP'),
        lambda: workspace.read_step(part['id']),
        lambda: workspace.get_task(task['id']),
        lambda: workspace.get_run(run['id']),
        lambda: workspace.get_artifact(result['artifact_id']),
        lambda: workspace.get_proposal(proposal['id']),
        lambda: workspace.get_draft(draft['draft_id']),
        lambda: workspace.approve_proposal(proposal['id'], proposal['proposal_sha256']),
    ):
        with pytest.raises(WorkspaceError) as denied:
            read()
        assert denied.value.code == 'part_blocked'


def test_approval_revalidates_current_external_evidence(make_workspace):
    protected = set()

    def validate(part, patch, result, head):
        if set(patch['after'][0]['face_ids']) & protected:
            raise ValueError('reviewer changed a proposed face')
        return _validate(part, patch, result, head)

    workspace = make_workspace(_proposal_execution, validate_draft=validate)
    _, task, part = setup_project(workspace)
    run = workspace.submit_run(task['id'], 'analysis', {'current_part_id': part['id'], 'face': 0})
    proposal = workspace.get_proposal(wait_run(workspace, run['id'])['result']['proposal_id'])
    protected.add(0)
    with pytest.raises(WorkspaceError, match='reviewer changed'):
        workspace.approve_proposal(proposal['id'], proposal['proposal_sha256'])
    assert workspace.current_draft(part['id']) is None
    assert workspace.get_proposal(proposal['id'])['status'] == 'pending'
    assert 'proposal_approved' not in [event['kind'] for event in workspace.get_run(run['id'])['events']]


def test_draft_reads_and_restore_inherit_recognition_run_reference_access(make_workspace):
    blocked = set()
    workspace = make_workspace(_proposal_execution, validate_draft=_validate,
                               access_part=lambda part: part['part_sha256'] not in blocked)
    project, task, part = setup_project(workspace)
    reference = workspace.import_step(project['id'], 'reference.step', b'reference')
    run = workspace.submit_run(task['id'], 'analysis', {
        'current_part_id': part['id'], 'reference_part_id': reference['id'], 'face': 0})
    proposal = workspace.get_proposal(wait_run(workspace, run['id'])['result']['proposal_id'])
    draft = workspace.approve_proposal(proposal['id'], proposal['proposal_sha256'])
    blocked.add(reference['part_sha256'])
    for read in (
        lambda: workspace.get_draft(draft['draft_id']),
        lambda: workspace.current_draft(part['id']),
        lambda: workspace.restore_draft(draft['draft_id'], draft['draft_id']),
    ):
        with pytest.raises(WorkspaceError) as denied:
            read()
        assert denied.value.code == 'part_blocked'


def test_approval_and_audit_event_roll_back_together(make_workspace, monkeypatch):
    workspace = make_workspace(_proposal_execution, validate_draft=_validate)
    _, task, part = setup_project(workspace)
    run = workspace.submit_run(task['id'], 'analysis', {'current_part_id': part['id'], 'face': 0})
    proposal = workspace.get_proposal(wait_run(workspace, run['id'])['result']['proposal_id'])
    record = workspace._event

    def fail_audit(db, run_id, kind, stage=None, data=None):
        if kind == 'proposal_approved':
            raise sqlite3.OperationalError('simulated unavailable audit storage')
        return record(db, run_id, kind, stage, data)

    monkeypatch.setattr(workspace, '_event', fail_audit)
    with pytest.raises(sqlite3.OperationalError, match='audit storage'):
        workspace.approve_proposal(proposal['id'], proposal['proposal_sha256'])
    assert workspace.current_draft(part['id']) is None
    assert workspace.get_proposal(proposal['id'])['status'] == 'pending'


def test_failed_publication_marks_run_failed_without_references(make_workspace, monkeypatch):
    workspace = make_workspace()
    _, task, part = setup_project(workspace)

    def fail_write(bucket, data):
        raise OSError('simulated unavailable disk')

    monkeypatch.setattr(workspace, '_write_object', fail_write)
    run = workspace.submit_run(task['id'], 'recognize', {'current_part_id': part['id']})
    finished = wait_run(workspace, run['id'])
    assert finished['state'] == 'failed' and finished['result'] is None
    assert finished['error']['code'] == 'publication_failed'
