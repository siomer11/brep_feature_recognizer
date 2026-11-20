"""Web contract checks without importing OCC or loading a GPU model."""
import hashlib
import json
import io
from pathlib import Path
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
