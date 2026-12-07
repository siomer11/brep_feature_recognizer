"""Web contract checks without importing OCC or loading a GPU model."""
import hashlib
import json
import io
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest
import web_25class as web


def multipart(payload, truth=None, filename='sample.step'):
    chunks = [b'--boundary\r\nContent-Disposition: form-data; name="file"; filename="' + filename.encode() + b'"\r\nContent-Type: application/octet-stream\r\n\r\n' + payload + b'\r\n']
    if truth is not None:
        chunks.append(b'--boundary\r\nContent-Disposition: form-data; name="ground_truth"; filename="labels.json"\r\nContent-Type: application/json\r\n\r\n' + json.dumps(truth).encode() + b'\r\n')
    return b''.join(chunks) + b'--boundary--\r\n', 'multipart/form-data; boundary=boundary'


def test_upload_preserves_exact_step_bytes_and_validates_hash():
    payload = b'ISO-10303-21;\r\nDATA;\r\n\r\n'
    body, content_type = multipart(payload, {'part_sha256': hashlib.sha256(payload).hexdigest()})
    name, result, truth = web.parse_upload(body, content_type)
    assert name == 'sample.step' and result == payload and truth
    body, content_type = multipart(payload, {'part_sha256': 'wrong'})
    with pytest.raises(ValueError, match='SHA256'):
        web.parse_upload(body, content_type)


def test_upload_requires_step_and_structured_truth():
    body, content_type = multipart(b'bytes', filename='wrong.exe')
    with pytest.raises(ValueError):
        web.parse_upload(body, content_type)
    body, content_type = multipart(b'bytes', truth=[1, 2])
    with pytest.raises(ValueError, match='对象'):
        web.parse_upload(body, content_type)


def test_static_paths_reject_traversal():
    assert web.static_path('/static/app.js').name == 'app.js'
    with pytest.raises(FileNotFoundError):
        web.static_path('/static/%2e%2e/web_25class.py')
    with pytest.raises(FileNotFoundError):
        web.static_path('/static/missing.js')


class FakeEngine:
    ckpt_name = 'test.pt'
    val_f1 = None
    device = 'cpu'
    model_variant = 'query'

    def infer_part(self, path, **kwargs):
        self.path = Path(path)
        self.kwargs = kwargs
        self.payload = self.path.read_bytes()
        return {'part': 'upload.step', 'num_faces': 1, 'per_face': [], 'instances': [], 'provenance': {}}


@pytest.fixture
def web_startup(tmp_path, monkeypatch):
    startup = SimpleNamespace(engines=[], models=[], workspaces=[], engine_error=None)

    def create_engine(checkpoint, device, model_variant, **options):
        startup.engines.append((checkpoint, device, model_variant, options))
        if startup.engine_error is not None:
            raise startup.engine_error
        return SimpleNamespace(ckpt_name=checkpoint.name if checkpoint else 'geometry', device=device or 'cpu',
                               val_f1=None, model_variant='semantic' if model_variant == 'auto' else model_variant,
                               assembly_scope=options['assembly_scope'] or 'solid', hole_subtypes=[],
                               hole_crosswalk=[], unified_capabilities={}, taxonomy=[], methods=[])

    def create_workspace(_handler, root, checkpoint):
        workspace = SimpleNamespace(root=root, closed=False)
        workspace.close = lambda: setattr(workspace, 'closed', True)
        startup.workspaces.append((checkpoint, workspace))
        return workspace

    class StartupHandler(web.Handler):
        def _send(self, status, body, content_type=None):
            assert status == 200
            startup.models.append(body)

    class TestServer:
        def __init__(self, address, handler):
            self.server_address = address
            self.handler = handler

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

        def serve_forever(self):
            handler = self.handler.__new__(self.handler)
            handler.path = '/api/model'
            handler.headers = {'Host': '127.0.0.1'}
            handler.client_address = ('127.0.0.1', 1234)
            handler.server = self
            handler.do_GET()

    def run(*args):
        monkeypatch.setattr(sys, 'argv', ['web_25class.py', *args])
        web.main()

    def write_checkpoint(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'test checkpoint')
        return path

    startup.run = run
    startup.write_checkpoint = write_checkpoint
    startup.root = tmp_path
    monkeypatch.setattr(web, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(web, 'Handler', StartupHandler)
    monkeypatch.setattr(web, 'ThreadingHTTPServer', TestServer)
    monkeypatch.setattr(web, 'create_agent_workspace', create_workspace)
    monkeypatch.setitem(sys.modules, 'src.inference', SimpleNamespace(create_inference_engine=create_engine))
    monkeypatch.setattr(web, 'DEFAULT_UNIFIED_CHECKPOINT_SHA256', hashlib.sha256(b'test checkpoint').hexdigest())
    return startup


def test_default_web_uses_frozen_unified_candidate_with_checkpoint_scope(web_startup):
    checkpoint = web_startup.write_checkpoint(web_startup.root / web.DEFAULT_UNIFIED_CHECKPOINT)
    web_startup.run('--port', '8083', '--direct-local-graph', '--fast-face-preprocessing')
    web_startup.run('--port', '8085', '--annotation-preview')
    assert web_startup.engines[0] == (checkpoint, None, 'unified', {
        'assembly_scope': None, 'direct_local_graph': True, 'fast_face_preprocessing': True,
    })
    assert web_startup.models[0]['checkpoint_profile'] == 'frozen_18000_candidate'
    assert web_startup.models[0]['assembly_scope'] == 'solid'
    assert web_startup.models[1]['annotation_preview_default'] is True
    assert all(not model['agent_workspace'] for model in web_startup.models)
    assert not web_startup.workspaces


@pytest.mark.parametrize('bad_digest', [False, True])
def test_default_web_checkpoint_error_offers_explicit_alternatives(web_startup, capsys, bad_digest):
    if bad_digest:
        checkpoint = web_startup.write_checkpoint(web_startup.root / web.DEFAULT_UNIFIED_CHECKPOINT)
        checkpoint.write_bytes(b'unexpected checkpoint')
    with pytest.raises(SystemExit) as exc:
        web_startup.run()
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert ('SHA256 不匹配' if bad_digest else '未找到 18k') in error
    assert '--ckpt' in error and '--model-variant hole' in error
    assert not web_startup.engines


@pytest.mark.parametrize('variant', ['auto', 'semantic', 'boundary', 'query', 'hole'])
def test_explicit_web_variants_keep_their_checkpoint_contract(web_startup, variant):
    args = ['--model-variant', variant]
    if variant in ('auto', 'semantic'):
        checkpoint = web_startup.write_checkpoint(web_startup.root / web.DEFAULT_SEMANTIC_CHECKPOINT)
    elif variant == 'hole':
        checkpoint = None
    else:
        checkpoint = web_startup.write_checkpoint(web_startup.root / 'explicit.pt')
        args += ['--ckpt', str(checkpoint)]
    web_startup.run(*args)
    assert web_startup.engines[0][:3] == (checkpoint, None, variant)
    assert 'checkpoint_profile' not in web_startup.models[0]


def test_chat_and_agent_are_independent_web_options(web_startup):
    checkpoint = web_startup.write_checkpoint(web_startup.root / 'custom.pt')
    storage = web_startup.root / 'workspace'
    web_startup.run('--ckpt', str(checkpoint), '--cad-chat')
    web_startup.run('--ckpt', str(checkpoint), '--agent-workspace-dir', str(storage))
    assert web_startup.models[0]['cad_chat']['enabled'] is True
    assert web_startup.models[0]['agent_workspace'] is False
    assert web_startup.models[1]['agent_workspace'] is True
    assert 'cad_chat' not in web_startup.models[1]
    [(workspace_checkpoint, workspace)] = web_startup.workspaces
    assert workspace_checkpoint == checkpoint and workspace.root == storage and workspace.closed


def test_web_converts_engine_scope_validation_to_cli_error(web_startup, capsys):
    checkpoint = web_startup.write_checkpoint(web_startup.root / 'custom.pt')
    web_startup.engine_error = ValueError('direct graph requires solid scope')
    with pytest.raises(SystemExit) as exc:
        web_startup.run('--ckpt', str(checkpoint), '--assembly-scope', 'whole', '--direct-local-graph')
    assert exc.value.code == 2
    assert 'direct graph requires solid scope' in capsys.readouterr().err
    assert not web_startup.models


def test_upload_uses_shared_engine_and_removes_temporary_files():
    engine = FakeEngine()
    result = web.run_upload(engine, threading.Lock(), 'part.step', b'original bytes', {'instances': []})
    assert engine.payload == b'original bytes'
    assert engine.kwargs == {'diagnostics': True, 'include_mesh': True, 'ground_truth': {'instances': []}}
    assert not engine.path.exists()
    assert result['part'] == 'part.step'
    assert result['provenance']['part_sha256'] == hashlib.sha256(b'original bytes').hexdigest()


def test_http_routes_and_inference_response():
    class Handler(web.Handler):
        engine = FakeEngine()

        def _send(self, status, body, content_type=None):
            self.response = (status, body, content_type)

    handler = Handler.__new__(Handler)
    handler.path = '/api/model'
    handler.do_GET()
    status, info, _ = handler.response
    assert status == 200 and info['model_variant'] == 'query'
    assert len(info['taxonomy']) == 25
    handler.path = '/static/app.js'
    handler.do_GET()
    status, body, mime = handler.response
    assert status == 200 and 'javascript' in mime and b'acceptResult' in body
    body, content_type = multipart(b'ISO-10303-21;')
    handler.path = '/api/infer'
    handler.headers = {'Content-Type': content_type, 'Content-Length': str(len(body))}
    handler.rfile = io.BytesIO(body)
    handler.do_POST()
    assert handler.response[0] == 200 and handler.response[1]['part'] == 'sample.step'


def test_hole_mode_exposes_hierarchical_taxonomy_and_defers_annotations():
    class HoleEngine(FakeEngine):
        model_variant = 'hole'
        ckpt_name = 'geometry'
        taxonomy = [{'class_id': 0, 'en': 'through_hole', 'cn': '直通孔',
                     'method_id': 'drilling', 'method_cn': '钻削'}]
        methods = [{'method_id': 'drilling', 'method_cn': '钻削', 'subtypes': ['through_hole']}]

    class Handler(web.Handler):
        engine = HoleEngine()

        def _send(self, status, body, content_type=None):
            self.response = (status, body, content_type)

    handler = Handler.__new__(Handler)
    handler.path = '/api/model'
    handler.do_GET()
    status, info, _ = handler.response
    assert status == 200 and info['model_variant'] == 'hole'
    assert info['taxonomy'] == HoleEngine.taxonomy
    assert info['methods'] == HoleEngine.methods
    handler.path = '/api/annotation-queue'
    handler.do_GET()
    assert handler.response[0] == 404
    handler.path = '/api/annotation-queue/save'
    handler.do_POST()
    assert handler.response[0] == 404


@pytest.fixture
def queue_manifest(tmp_path, monkeypatch):
    source = tmp_path / 'parts'
    source.mkdir()
    step = source / 'part.step'
    step.write_bytes(b'fixed selected STEP bytes')
    annotations = tmp_path / 'annotations'
    identifier = hashlib.sha256(step.read_bytes()).hexdigest()
    manifest = tmp_path / 'manifest.json'
    document = {'sources': [str(source)], 'selected': [{
        'path': str(step), 'part_sha256': identifier, 'annotation_path': str(annotations / 'part.json'),
        'source': 'Hole', 'filename': 'part.step', 'num_faces': 1, 'annotation_split': 'dev',
    }]}
    manifest.write_text(json.dumps(document), encoding='utf-8')
    monkeypatch.setattr(web, 'INDUSTRIAL_MANIFEST', manifest)
    monkeypatch.setattr(web, 'ANNOTATION_ROOT', annotations)
    return identifier, step, manifest, document


def test_queue_rejects_unselected_paths_changed_step_and_annotation_escape(queue_manifest):
    identifier, step, manifest, document = queue_manifest
    assert web.annotation_candidate(identifier)['payload'] == step.read_bytes()
    with pytest.raises(ValueError, match='队列'):
        web.annotation_candidate(str(step))
    step.write_bytes(b'reexported STEP changes face IDs')
    with pytest.raises(ValueError, match='改变'):
        web.annotation_candidate(identifier)
    document['selected'][0]['annotation_path'] = str(manifest)
    manifest.write_text(json.dumps(document), encoding='utf-8')
    with pytest.raises(ValueError, match='目录'):
        web.annotation_candidates()


def test_queue_is_loopback_only_and_does_not_expose_local_paths(queue_manifest):
    class Handler(web.Handler):
        engine = FakeEngine()

        def _send(self, status, body, content_type=None):
            self.response = (status, body, content_type)

    handler = Handler.__new__(Handler)
    handler.path = '/api/annotation-queue'
    handler.headers = {'Host': '127.0.0.1:8081'}
    handler.client_address = ('127.0.0.1', 42424)
    handler.server = SimpleNamespace(server_address=('0.0.0.0', 8081))
    handler.do_GET()
    assert handler.response[0] == 403
    handler.server.server_address = ('127.0.0.1', 8081)
    handler.headers['Origin'] = 'https://unrelated.example'
    handler.do_GET()
    assert handler.response[0] == 403
    handler.headers['Origin'] = 'http://127.0.0.1:8081'
    handler.do_GET()
    assert handler.response[0] == 200
    assert 'path' not in handler.response[1]['candidates'][0]
    body = json.dumps({'id': queue_manifest[0]}).encode()
    handler.path = '/api/annotation-queue/infer'
    handler.headers['Content-Length'] = str(len(body))
    handler.rfile = io.BytesIO(body)
    handler.do_POST()
    assert handler.response[0] == 200
    assert handler.response[1]['annotation_queue']['id'] == queue_manifest[0]
    assert handler.engine.kwargs['ground_truth'] is None


def test_locked_intake_only_allows_preview_for_the_same_step(queue_manifest, monkeypatch):
    identifier, step, manifest, document = queue_manifest
    entry = document['selected'][0]
    entry.update(annotation_split='test', blind_review=True)
    manifest.write_text(json.dumps(document), encoding='utf-8')
    calls = []

    class Handler(web.Handler):
        engine = FakeEngine()
        annotation_manifest = manifest

        def _send(self, status, body, content_type=None):
            self.response = (status, body)

        def _send_inference_result(self, result):
            self.response = (200, result)

    def run(*_args, preview_only=False, **_kwargs):
        calls.append(preview_only)
        return {}

    monkeypatch.setattr(web, 'run_upload', run)
    handler = Handler.__new__(Handler)
    handler.client_address = ('127.0.0.1', 42424)
    handler.server = SimpleNamespace(server_address=('127.0.0.1', 8083))

    def post(path, payload):
        handler.path = path
        handler.headers = {'Host': '127.0.0.1:8083', 'Content-Length': str(len(payload))}
        handler.rfile = io.BytesIO(payload)
        handler.do_POST()
        return handler.response

    status, preview = post('/api/annotation-queue/infer', json.dumps({'id': identifier}).encode())
    assert status == 200 and preview['annotation_queue']['blind_review'] is True
    assert post('/api/annotation-queue/infer', json.dumps({'id': identifier, 'preview_only': False}).encode())[0] == 403
    monkeypatch.setattr(web, 'parse_upload', lambda *_args: ('renamed.step', step.read_bytes(), None))
    assert post('/api/infer', b'upload')[0] == 403
    assert calls == [True]


def test_annotation_review_schema_and_queue_save_round_trip(queue_manifest, monkeypatch):
    from src.instances import annotation_review

    identifier, _, manifest, document = queue_manifest

    class Handler(web.Handler):
        engine = FakeEngine()
        annotation_manifest = manifest

        def _send(self, status, body, content_type=None):
            self.response = (status, body, content_type)

    monkeypatch.setattr(annotation_review, 'step_face_owners', lambda _path, _count: [0])
    handler = Handler.__new__(Handler)
    handler.client_address = ('127.0.0.1', 42424)
    handler.server = SimpleNamespace(server_address=('127.0.0.1', 8083))
    handler.headers = {'Host': '127.0.0.1:8083'}
    handler.path = '/api/annotation-schema'
    handler.do_GET()
    assert handler.response[0] == 200 and len(handler.response[1]['hole_subtypes']) == 13

    truth = dict(part_sha256=identifier, semantic_labels=[1], instances=[dict(class_id=1, face_ids=[0])],
                 thread_truth=[dict(scope='instance', status='coaxial_fastener_clearance', face_ids=[0])],
                 review_confirmed=True)
    handler.path = '/api/annotation-queue/save'
    body = json.dumps({'id': identifier, 'ground_truth': truth, 'revision': None}).encode()
    handler.headers['Content-Length'] = str(len(body))
    handler.rfile = io.BytesIO(body)
    handler.do_POST()
    assert handler.response[0] == 200 and handler.response[1]['review_confirmed']
    revision = handler.response[1]['revision']
    storage = Path(document['selected'][0]['annotation_path'])
    stored = json.loads(storage.read_text(encoding='utf-8'))
    assert stored['annotation_status'] == 'human_review_confirmed'
    assert stored['thread_truth'][0] == dict(scope='instance', status='coaxial_fastener_clearance', face_ids=[0],
                                             solid_id=0, source='human_draft')
    handler.rfile = io.BytesIO(body)
    handler.do_POST()
    assert handler.response[0] == 409
    assert hashlib.sha256(storage.read_bytes()).hexdigest() == revision

    handler.path = '/api/annotation-queue/infer'
    body = json.dumps({'id': identifier}).encode()
    handler.headers['Content-Length'] = str(len(body))
    handler.rfile = io.BytesIO(body)
    handler.do_POST()
    assert handler.response[0] == 200
    assert handler.engine.kwargs['ground_truth'] == stored
    assert handler.response[1]['annotation_queue']['revision'] == revision


def test_annotation_preview_reuses_mesh_without_reusing_label_state():
    step = web.PROJECT_ROOT / 'data' / 'synthetic_steps' / 'part_033.step'
    payload = step.read_bytes()
    cache = {}
    lock = threading.Lock()
    preview = web.run_upload(None, lock, step.name, payload, preview_only=True, preview_cache=cache)
    assert preview['annotation_preview'] and not preview['instances']
    assert not preview['server_preprocessing_cache_hit']
    assert [face['face_id'] for face in preview['mesh']] == list(range(preview['num_faces']))
    assert preview['diagnostics']['lazy_face_geometry'] and not preview['diagnostics']['faces']
    from src.annotation_preview import preview_face_geometry
    geometry = cache[hashlib.sha256(payload).hexdigest()]
    assert preview_face_geometry(geometry.parsed, 0)['boundary_wires']
    truth = dict(semantic_labels=[24] * preview['num_faces'], instances=[], review_confirmed=False)
    reviewed = web.run_upload(None, lock, step.name, payload, truth, preview_only=True, preview_cache=cache)
    assert reviewed['server_preprocessing_cache_hit'] and reviewed['mesh'] == preview['mesh']
    assert reviewed['ground_truth']['semantic_labels'] == truth['semantic_labels']
    assert 'ground_truth' not in preview and 'errors' not in reviewed


def test_preview_disk_cache_survives_restart_and_recovers_from_corruption(tmp_path):
    from src.annotation_preview import AnnotationPreviewCache

    step = web.PROJECT_ROOT/'data'/'synthetic_steps'/'part_033.step'
    data = step.read_bytes()
    sha = hashlib.sha256(data).hexdigest()

    def open_preview(draft=None):
        return web.run_upload(None, threading.Lock(), step.name, data, draft, preview_only=True,
                              preview_cache={}, preview_disk_cache=AnnotationPreviewCache(tmp_path))

    first = open_preview()
    assert first['preview_cache_source'] == 'raw'
    draft = dict(semantic_labels=[24] * first['num_faces'], instances=[], review_confirmed=False)
    disk = open_preview(draft)
    assert disk['preview_cache_source'] == 'disk'
    for key in ('mesh', 'per_face', 'solids', 'diagnostics'):
        assert disk[key] == first[key]
    assert disk['ground_truth']['semantic_labels'] == draft['semantic_labels']
    assert 'ground_truth' not in open_preview()

    path = next(tmp_path.glob(f'*/{sha[:24]}.json.gz'))
    path.write_bytes(b'broken cache')
    assert open_preview()['preview_cache_source'] == 'raw'
    assert open_preview()['preview_cache_source'] == 'disk'
    collision = sha[:-1] + ('0' if sha[-1] != '0' else '1')
    assert AnnotationPreviewCache(tmp_path).load(collision) is None


def test_annotation_face_geometry_is_lazy_and_checks_canonical_ids(queue_manifest, tmp_path):
    from src.annotation_preview import AnnotationPreviewCache, prepare_annotation_geometry, preview_face_geometry

    _, step, manifest, document = queue_manifest
    step.write_bytes((web.PROJECT_ROOT/'data'/'synthetic_steps'/'part_033.step').read_bytes())
    sha = hashlib.sha256(step.read_bytes()).hexdigest()
    geometry = prepare_annotation_geometry(step, sha)
    disk = AnnotationPreviewCache(tmp_path/'previews')
    disk.store(geometry)
    document['selected'][0].update(part_sha256=sha, num_faces=len(geometry.owners))
    manifest.write_text(json.dumps(document), encoding='utf-8')

    class Handler(web.Handler):
        engine = FakeEngine()
        annotation_manifest = manifest
        annotation_preview_cache = {sha: disk.load(sha)}

        def _send(self, status, body, content_type=None):
            self.response = (status, body)

    handler = Handler.__new__(Handler)
    handler.client_address = ('127.0.0.1', 42424)
    handler.server = SimpleNamespace(server_address=('127.0.0.1', 8084))
    handler.path = '/api/annotation-queue/face-geometry'
    assert handler.annotation_preview_cache[sha].parsed is None
    for face_id, status in ((0, 200), (True, 400), (len(geometry.owners), 400)):
        body = json.dumps({'id': sha, 'face_id': face_id}).encode()
        handler.headers = {'Host': '127.0.0.1:8084', 'Content-Length': str(len(body))}
        handler.rfile = io.BytesIO(body)
        handler.do_POST()
        assert handler.response[0] == status
        if status == 200:
            assert handler.response[1]['face'] == preview_face_geometry(geometry.parsed, face_id)
            assert handler.annotation_preview_cache[sha].parsed is not None


def test_web_rule_cache_is_scoped_by_step_hash():
    class RuleEngine(FakeEngine):
        def __init__(self):
            self.measures = 0

        def prepare_part(self, path, diagnostics):
            return path.read_bytes()

        def measure_assembly_rules(self, prepared):
            self.measures += 1
            return prepared.upper()

        def infer_part(self, path, **kwargs):
            assert kwargs['measured_rules'] == path.read_bytes().upper()
            return {'timings': {'rule_measurement_ms': 0}, 'elapsed_ms': 0}

    engine = RuleEngine()
    cache = {}; rule_cache = {}; lock = threading.Lock()
    for step_bytes, hit in ((b'one', False), (b'one', True), (b'two', False)):
        result = web.run_upload(engine, lock, 'fixture.step', step_bytes, preprocessing_cache=cache,
                                rule_cache=rule_cache)
        assert result['server_rule_cache_hit'] == hit
        assert result['server_preprocessing_cache_hit'] == hit
    assert engine.measures == 2 and len(cache) == len(rule_cache) == 1
