"""Durable, single-worker project workspace for the local CAD workbench."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4


_LOG = logging.getLogger(__name__)
_PART_INPUTS = ('part_id', 'reference_part_id', 'current_part_id')
_ARTIFACT_INPUTS = ('artifact_id', 'recognition_artifact_id', 'current_artifact_id', 'reference_artifact_id')
_SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS parts (
    id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects,
    filename TEXT NOT NULL, part_sha256 TEXT NOT NULL, revision_id TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL, UNIQUE (project_id, filename, part_sha256)
);
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects,
    title TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, task_id TEXT NOT NULL REFERENCES tasks,
    project_id TEXT NOT NULL REFERENCES projects, kind TEXT NOT NULL, inputs TEXT NOT NULL,
    state TEXT NOT NULL, result TEXT, error TEXT, fingerprint TEXT NOT NULL,
    parent_run_id TEXT REFERENCES runs, request_id TEXT, created_at TEXT NOT NULL,
    started_at TEXT, finished_at TEXT, UNIQUE (task_id, request_id)
);
CREATE TABLE IF NOT EXISTS run_parts (
    run_id TEXT NOT NULL REFERENCES runs, part_id TEXT NOT NULL REFERENCES parts,
    PRIMARY KEY (run_id, part_id)
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs,
    kind TEXT NOT NULL, stage TEXT, data TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_by_run ON events (run_id, id);
CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects,
    task_id TEXT NOT NULL REFERENCES tasks, run_id TEXT NOT NULL REFERENCES runs,
    part_id TEXT REFERENCES parts, kind TEXT NOT NULL, sha256 TEXT NOT NULL,
    fingerprint TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS proposals (
    id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects,
    task_id TEXT NOT NULL REFERENCES tasks, run_id TEXT NOT NULL REFERENCES runs,
    part_id TEXT NOT NULL REFERENCES parts, recognition_artifact_id TEXT NOT NULL REFERENCES artifacts,
    base_draft_id TEXT REFERENCES drafts, proposal_sha256 TEXT NOT NULL, draft TEXT NOT NULL,
    evidence TEXT NOT NULL, status TEXT NOT NULL, draft_id TEXT REFERENCES drafts,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS drafts (
    id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects,
    part_id TEXT NOT NULL REFERENCES parts, proposal_id TEXT NOT NULL REFERENCES proposals,
    base_draft_id TEXT REFERENCES drafts, restored_from_id TEXT REFERENCES drafts,
    payload TEXT NOT NULL, protected_face_ids TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS drafts_by_part ON drafts (part_id);
"""


class WorkspaceError(Exception):
    """Error that can be presented by the local HTTP API."""

    def __init__(self, status, code, message):
        super().__init__(message)
        self.status = status
        self.code = code


class _RunStopped(Exception):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def _json(value):
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as error:
        raise WorkspaceError(400, 'invalid_json', '工作区数据必须是有效的 JSON。') from error


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _decode(record, *fields):
    data = dict(record)
    for field in fields:
        if data[field] is not None:
            data[field] = json.loads(data[field])
    return data


def _text(value, label, maximum=200):
    if not isinstance(value, str) or not 0 < len(value.strip()) <= maximum:
        raise WorkspaceError(400, 'invalid_input', f'{label}应为 1–{maximum} 个字符。')
    return value.strip()


def _workspace_lease(path):
    lease = path.open('a+b')
    try:
        if os.name == 'nt':
            import msvcrt

            if path.stat().st_size == 0:
                lease.write(b'\0')
                lease.flush()
            lease.seek(0)
            msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        lease.close()
        raise WorkspaceError(409, 'workspace_busy', '另一个工作台进程正在使用此工作区。') from error
    return lease


class AgentWorkspace:
    """Persist records and publish worker output only after normal completion."""

    def __init__(self, root, execute, *, model_fingerprint, validate_draft=None, access_part=None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        self._execute = execute
        if not isinstance(model_fingerprint, dict):
            raise TypeError('model_fingerprint must be a JSON object')
        self._fingerprint = _json(model_fingerprint)
        self._validate_draft = validate_draft
        self._access_part = access_part
        self._database = self.root / 'workspace.sqlite3'
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._lease = _workspace_lease(self.root / 'worker.lock')
        try:
            with self._connection() as db:
                db.executescript(_SCHEMA)
            with self._connection(write=True) as db:
                for run in db.execute("SELECT id, state FROM runs WHERE state IN ('running','cancel_requested')"):
                    state = 'cancelled' if run['state'] == 'cancel_requested' else 'interrupted'
                    self._finish(db, run['id'], state)
            self._worker = threading.Thread(target=self._work, name='cad-workspace', daemon=True)
            self._worker.start()
        except BaseException:
            self._lease.close()
            raise

    @contextmanager
    def _connection(self, *, write=False):
        db = sqlite3.connect(self._database, timeout=10)
        try:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys=ON')
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def close(self):
        self._stopping.set()
        self._wake.set()
        self._worker.join()
        self._lease.close()

    @staticmethod
    def _record(db, table, identifier, project_id=None):
        # Table names come from the runtime, never from an HTTP parameter.
        if not isinstance(identifier, str) or len(identifier) != 32:
            raise WorkspaceError(404, 'not_found', '工作区记录不存在。')
        record = db.execute(f'SELECT * FROM {table} WHERE id=?', (identifier,)).fetchone()
        if record is None or (project_id is not None and record['project_id'] != project_id):
            raise WorkspaceError(404, 'not_found', '工作区记录不存在。')
        return dict(record)

    def _object_path(self, bucket, sha):
        path = self.root / 'objects' / bucket / sha[:2] / sha[2:]
        if os.name == 'nt' and len(str(path)) >= 248:
            # Atomic replacement needs Windows' extended syntax for deep workspace paths.
            prefix = "\\\\?\\"
            absolute = str(path)
            if absolute.startswith("\\\\"):
                return Path(prefix + "UNC\\" + absolute[2:])
            return Path(prefix + absolute)
        return path

    def _write_object(self, bucket, data):
        sha = _digest(data)
        target = self._object_path(bucket, sha)
        if target.is_file():
            return sha
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                temp = Path(handle.name)
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            temp.replace(target)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
        return sha

    def _read_object(self, bucket, sha):
        try:
            data = self._object_path(bucket, sha).read_bytes()
        except OSError as error:
            raise WorkspaceError(409, 'missing_artifact', '工作区文件缺失或无法打开。') from error
        if _digest(data) != sha:
            raise WorkspaceError(409, 'artifact_digest_mismatch', '工作区文件的内容校验失败。')
        return data

    def _check_access(self, part):
        if self._access_part is not None and self._access_part(dict(part)) is False:
            raise WorkspaceError(403, 'part_blocked', '当前零件不可在 Agent 工作区使用。')

    def _part(self, db, part_id, project_id=None):
        part = self._record(db, 'parts', part_id, project_id)
        self._check_access(part)
        return part

    def create_project(self, name):
        with self._connection(write=True) as db:
            return self._create_project(db, name)

    @staticmethod
    def _create_project(db, name):
        row = dict(id=uuid4().hex, name=_text(name, '项目名称'), created_at=_now())
        db.execute('INSERT INTO projects VALUES (:id,:name,:created_at)', row)
        return row

    def list_projects(self):
        with self._connection() as db:
            return [dict(row) for row in db.execute('SELECT * FROM projects ORDER BY rowid DESC')]

    def get_project(self, project_id):
        with self._connection() as db:
            project = self._record(db, 'projects', project_id)
            parts = []
            for record in db.execute('SELECT * FROM parts WHERE project_id=? ORDER BY rowid', (project_id,)):
                part = dict(record)
                self._check_access(part)
                current = self._draft_head(db, part['id'])
                part['draft_id'] = current['id'] if current else None
                recognition = db.execute(
                    "SELECT id FROM artifacts WHERE part_id=? AND kind='recognition' ORDER BY rowid DESC LIMIT 1",
                    (part['id'],)).fetchone()
                part['recognition_artifact_id'] = recognition['id'] if recognition else None
                parts.append(part)
            tasks = [dict(row) for row in db.execute(
                'SELECT * FROM tasks WHERE project_id=? ORDER BY rowid', (project_id,))]
            return {**project, 'parts': parts, 'tasks': tasks}

    def import_step(self, project_id, filename, payload):
        with self._connection(write=True) as db:
            return self._import_step(db, project_id, filename, payload)

    def _import_step(self, db, project_id, filename, payload):
        filename = _text(filename, 'STEP 文件名', 255)
        if '/' in filename or '\\' in filename or not filename.lower().endswith(('.step', '.stp')):
            raise WorkspaceError(400, 'invalid_step', '请使用一个有效的 STEP 文件名。')
        if not isinstance(payload, bytes) or not payload:
            raise WorkspaceError(400, 'invalid_step', 'STEP 文件为空或内容类型无效。')
        part = dict(id=uuid4().hex, project_id=project_id, filename=filename, part_sha256=_digest(payload),
                    revision_id=uuid4().hex, created_at=_now())
        self._check_access(part)
        self._record(db, 'projects', project_id)
        self._write_object('step', payload)
        db.execute('''INSERT INTO parts VALUES (:id,:project_id,:filename,:part_sha256,:revision_id,:created_at)
                      ON CONFLICT(project_id, filename, part_sha256) DO NOTHING''', part)
        return dict(db.execute('''SELECT * FROM parts WHERE project_id=:project_id AND filename=:filename
                                  AND part_sha256=:part_sha256''', part).fetchone())

    def get_part(self, part_id, *, project_id=None):
        with self._connection() as db:
            return self._part(db, part_id, project_id)

    def read_step(self, part_id, *, project_id=None):
        part = self.get_part(part_id, project_id=project_id)
        return part, self._read_object('step', part['part_sha256'])

    def create_task(self, project_id, title):
        with self._connection(write=True) as db:
            return self._create_task(db, project_id, title)

    def _create_task(self, db, project_id, title):
        row = dict(id=uuid4().hex, project_id=project_id, title=_text(title, '任务名称'), created_at=_now())
        self._record(db, 'projects', project_id)
        db.execute('INSERT INTO tasks VALUES (:id,:project_id,:title,:created_at)', row)
        return row

    def get_task(self, task_id, *, project_id=None):
        with self._connection() as db:
            task = self._record(db, 'tasks', task_id, project_id)
            runs = [self._run_access(db, row) for row in db.execute(
                'SELECT * FROM runs WHERE task_id=? ORDER BY rowid', (task_id,))]
            return {**task, 'runs': runs}

    def _run_access(self, db, row):
        for part in db.execute('SELECT p.* FROM parts p JOIN run_parts r ON r.part_id=p.id WHERE r.run_id=?',
                               (row['id'],)):
            self._check_access(part)
        return _decode(row, 'inputs', 'fingerprint', 'result', 'error')

    def _bind_inputs(self, db, run, inputs):
        for key in _PART_INPUTS:
            if inputs.get(key) is not None:
                part = self._part(db, inputs[key], run['project_id'])
                db.execute('INSERT OR IGNORE INTO run_parts VALUES (?,?)', (run['id'], part['id']))
        for key in _ARTIFACT_INPUTS:
            if inputs.get(key) is not None:
                artifact = self._artifact_info(db, inputs[key], run['project_id'])
                db.execute('''INSERT OR IGNORE INTO run_parts
                              SELECT ?,part_id FROM run_parts WHERE run_id=?''', (run['id'], artifact['run_id']))
                if artifact['part_id'] is not None:
                    db.execute('INSERT OR IGNORE INTO run_parts VALUES (?,?)', (run['id'], artifact['part_id']))

    @staticmethod
    def _uses_current_engine(kind, inputs):
        if kind == 'recognize':
            return True
        if inputs.get('reference_part_id') and not inputs.get('reference_artifact_id'):
            return True
        return any(inputs.get(key) for key in _PART_INPUTS) and not any(
            inputs.get(key) for key in _ARTIFACT_INPUTS if key != 'reference_artifact_id')

    def _enqueue(self, db, task, kind, inputs, request_id, parent_run_id=None, fingerprint=None):
        if kind not in ('recognize', 'analysis'):
            raise WorkspaceError(400, 'invalid_kind', '未知的工作区任务类型。')
        if not isinstance(inputs, dict):
            raise WorkspaceError(400, 'invalid_input', '任务参数必须是 JSON 对象。')
        packed = _json(inputs)
        if request_id is not None:
            request_id = _text(request_id, '请求标识')
            existing = db.execute('SELECT * FROM runs WHERE task_id=? AND request_id=?',
                                  (task['id'], request_id)).fetchone()
            if existing is not None:
                if ((existing['kind'], existing['inputs'], existing['parent_run_id'])
                        != (kind, packed, parent_run_id)):
                    raise WorkspaceError(409, 'request_conflict', '此请求标识已用于不同任务。')
                return self._run_access(db, existing)
        run = dict(id=uuid4().hex, task_id=task['id'], project_id=task['project_id'], kind=kind, inputs=packed,
                   state='queued', result=None, error=None, fingerprint=fingerprint or self._fingerprint,
                   parent_run_id=parent_run_id, request_id=request_id, created_at=_now(), started_at=None,
                   finished_at=None)
        db.execute('''INSERT INTO runs VALUES (:id,:task_id,:project_id,:kind,:inputs,:state,:result,:error,
                                               :fingerprint,:parent_run_id,:request_id,:created_at,:started_at,
                                               :finished_at)''', run)
        self._bind_inputs(db, run, inputs)
        self._event(db, run['id'], 'queued')
        return _decode(run, 'inputs', 'fingerprint', 'result', 'error')

    def submit_run(self, task_id, kind, inputs, request_id=None, *, project_id=None):
        with self._connection(write=True) as db:
            task = self._record(db, 'tasks', task_id, project_id)
            run = self._enqueue(db, task, kind, inputs, request_id)
        self._wake.set()
        return run

    def get_run(self, run_id, after_event=0, *, project_id=None):
        if type(after_event) is not int or after_event < 0:
            raise WorkspaceError(400, 'invalid_event_cursor', '任务事件游标无效。')
        with self._connection() as db:
            row = self._record(db, 'runs', run_id, project_id)
            run = self._run_access(db, row)
            run['events'] = [_decode(event, 'data') for event in db.execute(
                'SELECT * FROM events WHERE run_id=? AND id>? ORDER BY id', (run_id, after_event))]
            return run

    def cancel_run(self, run_id, *, project_id=None):
        with self._connection(write=True) as db:
            row = self._record(db, 'runs', run_id, project_id)
            self._run_access(db, row)
            if row['state'] == 'queued':
                self._finish(db, run_id, 'cancelled')
            elif row['state'] == 'running':
                db.execute("UPDATE runs SET state='cancel_requested' WHERE id=?", (run_id,))
                self._event(db, run_id, 'cancel_requested')
        return self.get_run(run_id, project_id=project_id)

    def retry_run(self, run_id, request_id=None, *, project_id=None):
        with self._connection(write=True) as db:
            row = self._record(db, 'runs', run_id, project_id)
            run = self._run_access(db, row)
            if run['state'] not in {'failed', 'cancelled', 'interrupted'}:
                raise WorkspaceError(409, 'run_not_retryable', '只有失败、取消或中断的任务可以重试。')
            if self._uses_current_engine(run['kind'], run['inputs']) and row['fingerprint'] != self._fingerprint:
                raise WorkspaceError(409, 'model_changed', '原识别配置不可用，请选择当前权重另建任务。')
            task = self._record(db, 'tasks', run['task_id'], project_id)
            retry = self._enqueue(db, task, run['kind'], run['inputs'], request_id, run_id, row['fingerprint'])
        self._wake.set()
        return retry

    def _artifact_info(self, db, artifact_id, project_id=None):
        artifact = self._record(db, 'artifacts', artifact_id, project_id)
        if artifact['part_id'] is not None:
            self._part(db, artifact['part_id'], artifact['project_id'])
        self._run_access(db, self._record(db, 'runs', artifact['run_id'], artifact['project_id']))
        return _decode(artifact, 'fingerprint')

    def get_artifact(self, artifact_id, *, project_id=None):
        with self._connection() as db:
            artifact = self._artifact_info(db, artifact_id, project_id)
        return {**artifact, 'payload': json.loads(self._read_object('json', artifact['sha256']))}

    def _proposal(self, db, proposal_id, project_id=None):
        proposal = self._record(db, 'proposals', proposal_id, project_id)
        self._part(db, proposal['part_id'], proposal['project_id'])
        self._run_access(db, self._record(db, 'runs', proposal['run_id'], proposal['project_id']))
        self._artifact_info(db, proposal['recognition_artifact_id'], proposal['project_id'])
        return proposal

    def get_proposal(self, proposal_id, *, project_id=None):
        with self._connection() as db:
            return _decode(self._proposal(db, proposal_id, project_id), 'draft', 'evidence')

    @staticmethod
    def _draft_head(db, part_id):
        return db.execute('SELECT * FROM drafts WHERE part_id=? ORDER BY rowid DESC LIMIT 1', (part_id,)).fetchone()

    def _draft_access(self, db, draft):
        self._proposal(db, draft['proposal_id'], draft['project_id'])
        return _decode(draft, 'payload', 'protected_face_ids')

    def current_draft(self, part_id, *, project_id=None):
        with self._connection() as db:
            self._part(db, part_id, project_id)
            draft = self._draft_head(db, part_id)
            return self._draft_access(db, draft) if draft else None

    def list_drafts(self, part_id, *, project_id=None):
        with self._connection() as db:
            self._part(db, part_id, project_id)
            return [self._draft_access(db, row) for row in db.execute(
                'SELECT * FROM drafts WHERE part_id=? ORDER BY rowid', (part_id,))]

    def get_draft(self, draft_id, *, project_id=None):
        with self._connection() as db:
            return self._draft_access(db, self._record(db, 'drafts', draft_id, project_id))

    def _check_proposal(self, proposal, sha, base):
        body = {key: value for key, value in proposal.items()
                if key not in ('proposal_sha256', 'status', 'draft_id')}
        if isinstance(body['draft'], str):
            body = _decode(body, 'draft', 'evidence')
        if (proposal['proposal_sha256'] != sha or _digest(_json(body).encode('utf-8')) != sha
                or proposal['base_draft_id'] != base):
            raise WorkspaceError(409, 'proposal_changed', '建议摘要或草稿基线不匹配，请重新打开建议。')

    def _check_head(self, db, part_id, base):
        head = self._draft_head(db, part_id)
        if (head['id'] if head else None) != base:
            raise WorkspaceError(409, 'draft_changed', '草稿已经更新，请基于当前版本重新生成建议。')
        return self._draft_access(db, head) if head else None

    def approve_proposal(self, proposal_id, proposal_sha256, base_draft_id=None, *, project_id=None):
        proposal = self.get_proposal(proposal_id, project_id=project_id)
        self._check_proposal(proposal, proposal_sha256, base_draft_id)
        if proposal['status'] == 'approved':
            return proposal
        if proposal['status'] != 'pending':
            raise WorkspaceError(409, 'proposal_decided', '这条建议已经处理。')
        artifact = self.get_artifact(proposal['recognition_artifact_id'], project_id=proposal['project_id'])
        part = self.get_part(proposal['part_id'], project_id=proposal['project_id'])
        with self._connection() as db:
            row = self._proposal(db, proposal_id, proposal['project_id'])
            if row['status'] == 'approved':
                return _decode(row, 'draft', 'evidence')
            if row['status'] != 'pending':
                raise WorkspaceError(409, 'proposal_decided', '这条建议已经处理。')
            head = self._check_head(db, part['id'], base_draft_id)
        patch = self._validated_draft(part, proposal['draft'], artifact['payload'], head)
        if patch != proposal['draft']:
            raise WorkspaceError(409, 'proposal_changed', '建议的校验结果已改变，请重新生成建议。')
        with self._connection(write=True) as db:
            row = self._proposal(db, proposal_id, proposal['project_id'])
            self._check_proposal(row, proposal_sha256, base_draft_id)
            if row['status'] == 'rejected':
                raise WorkspaceError(409, 'proposal_decided', '这条建议已经处理。')
            if row['status'] == 'pending':
                latest = self._check_head(db, part['id'], base_draft_id)
                revision = uuid4().hex
                payload = {**patch, 'review_confirmed': False,
                           'annotation_status': 'agent_draft_requires_review', 'source': 'agent_proposal'}
                protected = set(latest['protected_face_ids'] if latest else ())
                protected.update(face for group in patch['after'] for face in group['face_ids'])
                db.execute('INSERT INTO drafts VALUES (?,?,?,?,?,?,?,?,?)',
                           (revision, row['project_id'], row['part_id'], proposal_id, base_draft_id,
                            None, _json(payload), _json(sorted(protected)), _now()))
                db.execute("UPDATE proposals SET status='approved', draft_id=? WHERE id=?", (revision, proposal_id))
                self._event(db, row['run_id'], 'proposal_approved',
                            data={'proposal_id': proposal_id, 'draft_id': revision, 'base_draft_id': base_draft_id})
        return self.get_proposal(proposal_id, project_id=project_id)

    def reject_proposal(self, proposal_id, proposal_sha256, base_draft_id=None, *, project_id=None):
        proposal = self.get_proposal(proposal_id, project_id=project_id)
        self._check_proposal(proposal, proposal_sha256, base_draft_id)
        with self._connection(write=True) as db:
            row = self._proposal(db, proposal_id, proposal['project_id'])
            self._check_proposal(row, proposal_sha256, base_draft_id)
            if row['status'] == 'approved':
                raise WorkspaceError(409, 'proposal_decided', '这条建议已经处理。')
            if row['status'] == 'pending':
                db.execute("UPDATE proposals SET status='rejected' WHERE id=?", (proposal_id,))
                self._event(db, row['run_id'], 'proposal_rejected',
                            data={'proposal_id': proposal_id, 'base_draft_id': base_draft_id})
        return self.get_proposal(proposal_id, project_id=project_id)

    def restore_draft(self, draft_id, base_draft_id, *, project_id=None):
        with self._connection(write=True) as db:
            previous = self._record(db, 'drafts', draft_id, project_id)
            part_id = previous['part_id']
            proposal = self._proposal(db, previous['proposal_id'], previous['project_id'])
            existing = db.execute(
                'SELECT * FROM drafts WHERE restored_from_id=? AND base_draft_id IS ?', (draft_id, base_draft_id)
            ).fetchone()
            if existing is not None:
                return _decode(existing, 'payload', 'protected_face_ids')
            self._check_head(db, part_id, base_draft_id)
            if draft_id == base_draft_id:
                return _decode(previous, 'payload', 'protected_face_ids')
            revision = {**previous, 'id': uuid4().hex, 'base_draft_id': base_draft_id,
                        'restored_from_id': draft_id, 'created_at': _now()}
            db.execute('''INSERT INTO drafts VALUES (:id,:project_id,:part_id,:proposal_id,:base_draft_id,
                                                     :restored_from_id,:payload,:protected_face_ids,:created_at)''',
                       revision)
            self._event(db, proposal['run_id'], 'draft_restored',
                        data={'proposal_id': proposal['id'], 'draft_id': revision['id'],
                              'restored_from_id': draft_id, 'base_draft_id': base_draft_id})
            return _decode(revision, 'payload', 'protected_face_ids')

    def _validated_draft(self, part, draft, result, head):
        if not isinstance(draft, dict) or draft.get('part_sha256') != part['part_sha256']:
            raise WorkspaceError(409, 'invalid_draft', '建议没有绑定当前 STEP 的证据。')
        if self._validate_draft is None:
            raise WorkspaceError(409, 'draft_disabled', '当前工作区未配置草稿校验。')
        try:
            patch = self._validate_draft(part, draft, result, head)
        except ValueError as error:
            raise WorkspaceError(400, 'invalid_draft', str(error)) from error
        if (not isinstance(patch, dict) or patch.get('part_sha256') != part['part_sha256']
                or patch.get('base_revision') != draft.get('base_revision')):
            raise WorkspaceError(409, 'invalid_draft', '建议校验未保留原始零件及草稿基线。')
        try:
            affected = [face for row in patch['after'] for face in row['face_ids']]
        except (KeyError, TypeError) as error:
            raise WorkspaceError(409, 'invalid_draft', '建议没有有效的目标面。') from error
        if not affected or any(type(face) is not int or face < 0 for face in affected):
            raise WorkspaceError(409, 'invalid_draft', '建议没有有效的目标面。')
        return json.loads(_json(patch))

    @staticmethod
    def _event(db, run_id, kind, stage=None, data=None):
        db.execute('INSERT INTO events (run_id,kind,stage,data,created_at) VALUES (?,?,?,?,?)',
                   (run_id, kind, stage, _json({} if data is None else data), _now()))

    def _finish(self, db, run_id, state, *, result=None, error=None):
        db.execute('UPDATE runs SET state=?, result=?, error=?, finished_at=? WHERE id=?',
                   (state, _json(result) if result is not None else None,
                    _json(error) if error is not None else None, _now(), run_id))
        self._event(db, run_id, state, data=error)

    def _claim(self):
        with self._connection(write=True) as db:
            row = db.execute("SELECT * FROM runs WHERE state='queued' ORDER BY rowid LIMIT 1").fetchone()
            if row is not None:
                db.execute("UPDATE runs SET state='running', started_at=? WHERE id=?", (_now(), row['id']))
                self._event(db, row['id'], 'running')
                return _decode(row, 'inputs', 'fingerprint')
        return None

    def _work(self):
        while not self._stopping.is_set():
            self._wake.clear()
            try:
                run = self._claim()
                if run is not None:
                    self._perform(run)
                    continue
            except Exception:
                _LOG.exception('Agent workspace worker failed')
            self._wake.wait(0.5)

    def _perform(self, run):
        context = _RunContext(self, run)
        result = error = None
        try:
            context.check_cancelled()
            if (self._uses_current_engine(run['kind'], run['inputs'])
                    and _json(run['fingerprint']) != self._fingerprint):
                raise WorkspaceError(409, 'model_changed', '原识别配置不可用，请选择当前权重另建任务。')
            with self._connection() as db:
                self._run_access(db, self._record(db, 'runs', run['id']))
            result = self._execute(context, run['kind'], run['inputs'])
            if not isinstance(result, dict):
                raise TypeError('Workspace executor must return a JSON object')
            result = json.loads(_json(result))
        except _RunStopped:
            pass
        except WorkspaceError as failure:
            error = {'code': failure.code, 'message': str(failure)}
        except Exception:
            _LOG.exception('Agent workspace run %s failed', run['id'])
            error = {'code': 'execution_failed', 'message': '任务运行失败。'}
        try:
            self._complete_run(run['id'], context, result, error)
        except WorkspaceError as failure:
            self._complete_run(run['id'], context, None, {'code': failure.code, 'message': str(failure)})
        except (OSError, sqlite3.Error):
            _LOG.exception('Agent workspace run %s could not save output', run['id'])
            self._complete_run(run['id'], context, None,
                               {'code': 'publication_failed', 'message': '工作区无法保存任务结果。'})

    def _complete_run(self, run_id, context, result, error):
        with self._connection(write=True) as db:
            run = self._record(db, 'runs', run_id)
            if run['state'] == 'cancel_requested':
                self._finish(db, run_id, 'cancelled')
            elif self._stopping.is_set():
                self._finish(db, run_id, 'interrupted')
            elif error is not None or result is None:
                self._finish(db, run_id, 'failed', error=error or {
                    'code': 'execution_interrupted', 'message': '任务未完成。'})
            else:
                self._run_access(db, run)
                context._publish(db)
                self._finish(db, run_id, 'succeeded', result=result)


class _RunContext:
    """Task-scoped reads and staged changes available to one executor call."""

    def __init__(self, workspace, run):
        self._workspace = workspace
        self.project_id = run['project_id']
        self.task_id = run['task_id']
        self.run_id = run['id']
        self.model_fingerprint = self.fingerprint = run['fingerprint']
        self._artifacts = []
        self._proposals = []

    def _check_state(self, db):
        row = self._workspace._record(db, 'runs', self.run_id, self.project_id)
        if self._workspace._stopping.is_set() or row['state'] != 'running':
            raise _RunStopped()

    def check_cancelled(self):
        with self._workspace._connection() as db:
            self._check_state(db)

    def emit(self, stage, data=None):
        with self._workspace._connection(write=True) as db:
            self._check_state(db)
            self._workspace._event(db, self.run_id, 'stage', _text(stage, '执行阶段'), data)

    def _bind_part(self, part_id):
        with self._workspace._connection(write=True) as db:
            self._check_state(db)
            part = self._workspace._part(db, part_id, self.project_id)
            db.execute('INSERT OR IGNORE INTO run_parts VALUES (?,?)', (self.run_id, part_id))
            return part

    def read_step(self, part_id):
        part = self._bind_part(part_id)
        return part, self._workspace._read_object('step', part['part_sha256'])

    def artifact(self, artifact_id):
        self.check_cancelled()
        for staged, data in self._artifacts:
            if staged['id'] == artifact_id:
                return {**staged, 'payload': json.loads(data)}
        with self._workspace._connection(write=True) as db:
            self._check_state(db)
            artifact = self._workspace._artifact_info(db, artifact_id, self.project_id)
            db.execute('''INSERT OR IGNORE INTO run_parts
                          SELECT ?,part_id FROM run_parts WHERE run_id=?''', (self.run_id, artifact['run_id']))
            if artifact['part_id'] is not None:
                db.execute('INSERT OR IGNORE INTO run_parts VALUES (?,?)', (self.run_id, artifact['part_id']))
        return {**artifact, 'payload': json.loads(self._workspace._read_object('json', artifact['sha256']))}

    def current_draft(self, part_id):
        self._bind_part(part_id)
        return self._workspace.current_draft(part_id, project_id=self.project_id)

    def task(self):
        self._bind_task_parts()
        return self._workspace.get_task(self.task_id, project_id=self.project_id)

    def events(self):
        self._bind_task_parts()
        with self._workspace._connection() as db:
            return [_decode(event, 'data') for event in db.execute('''SELECT e.* FROM events e
                            JOIN runs r ON r.id=e.run_id WHERE r.task_id=? ORDER BY e.id''', (self.task_id,))]

    def _bind_task_parts(self):
        with self._workspace._connection(write=True) as db:
            self._check_state(db)
            for part in db.execute('''SELECT DISTINCT p.* FROM parts p
                        JOIN run_parts rp ON rp.part_id=p.id JOIN runs r ON r.id=rp.run_id
                        WHERE r.task_id=?''', (self.task_id,)):
                self._workspace._check_access(part)
                db.execute('INSERT OR IGNORE INTO run_parts VALUES (?,?)', (self.run_id, part['id']))

    def save_artifact(self, kind, payload, part_id=None):
        self.check_cancelled()
        kind = _text(kind, '产物类型')
        if part_id is not None:
            part = self._bind_part(part_id)
        if kind == 'recognition' and (part_id is None or not isinstance(payload, dict)
                                      or payload.get('part_sha256') != part['part_sha256']):
            raise WorkspaceError(409, 'artifact_part_mismatch', '识别结果必须绑定当前 STEP 的摘要。')
        data = _json(payload).encode('utf-8')
        artifact = dict(id=uuid4().hex, project_id=self.project_id, task_id=self.task_id, run_id=self.run_id,
                        part_id=part_id, kind=kind, sha256=_digest(data), fingerprint=dict(self.fingerprint),
                        created_at=_now())
        self._artifacts.append((artifact, data))
        return dict(artifact)

    def _proposal_head(self, part_id, base):
        with self._workspace._connection() as db:
            return self._workspace._check_head(db, part_id, base)

    def save_proposal(self, part_id, recognition_artifact_id, draft, evidence):
        part = self._bind_part(part_id)
        result = self.artifact(recognition_artifact_id)
        if result['part_id'] != part_id or result['kind'] != 'recognition':
            raise WorkspaceError(409, 'artifact_part_mismatch', '草稿建议必须基于当前零件的识别结果。')
        if not isinstance(draft, dict):
            raise WorkspaceError(400, 'invalid_draft', '草稿建议必须是 JSON 对象。')
        base = draft.get('base_revision')
        head = self._proposal_head(part_id, base)
        patch = self._workspace._validated_draft(part, draft, result['payload'], head)
        proposal = dict(id=uuid4().hex, project_id=self.project_id, task_id=self.task_id, run_id=self.run_id,
                        part_id=part_id, recognition_artifact_id=recognition_artifact_id, base_draft_id=base,
                        draft=patch, evidence=evidence, created_at=_now())
        proposal['proposal_sha256'] = _digest(_json(proposal).encode('utf-8'))
        proposal.update(status='pending', draft_id=None)
        self._proposals.append(json.loads(_json(proposal)))
        return json.loads(_json(proposal))

    def _publish(self, db):
        for artifact, data in self._artifacts:
            self._workspace._write_object('json', data)
            db.execute('''INSERT INTO artifacts VALUES (:id,:project_id,:task_id,:run_id,:part_id,:kind,
                                                        :sha256,:fingerprint,:created_at)''',
                       {**artifact, 'fingerprint': _json(artifact['fingerprint'])})
        for proposal in self._proposals:
            db.execute('''INSERT INTO proposals VALUES (:id,:project_id,:task_id,:run_id,:part_id,
                         :recognition_artifact_id,:base_draft_id,:proposal_sha256,:draft,:evidence,:status,
                         :draft_id,:created_at)''', {**proposal, 'draft': _json(proposal['draft']),
                                                   'evidence': _json(proposal['evidence'])})
