"""Local STEP diagnosis and annotation UI, using the shared inference engine."""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import mimetypes
import sys
import tempfile
import threading
from dataclasses import replace
from time import perf_counter
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

PROJECT_ROOT = Path(__file__).resolve().parent
WEB_ROOT = PROJECT_ROOT / "web"
MAX_UPLOAD_BYTES = 64 * 1024 * 1024
INDUSTRIAL_MANIFEST = PROJECT_ROOT / "outputs" / "industrial" / "manifest.json"
ANNOTATION_ROOT = PROJECT_ROOT / "outputs" / "industrial" / "annotations"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_upload(body: bytes, content_type: str) -> tuple[str, bytes, dict | None]:
    """Parse MIME without trimming bytes from the uploaded STEP."""
    if not content_type.lower().startswith("multipart/form-data"):
        raise ValueError("请使用 multipart/form-data 上传 STEP 文件")
    if "\r" in content_type or "\n" in content_type:
        raise ValueError("无效的 Content-Type")
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + body
    )
    if not message.is_multipart() or message.defects:
        raise ValueError("上传内容缺少有效的 multipart boundary")
    uploaded = None
    ground_truth = None
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        payload = part.get_payload(decode=True) or b""
        if name == "file":
            filename = Path((part.get_filename() or "").replace("\\", "/")).name
            if uploaded is not None or not filename.lower().endswith((".step", ".stp")):
                raise ValueError("请上传且仅上传一个 .step/.stp 文件")
            if not payload:
                raise ValueError("STEP 文件为空")
            uploaded = (filename, payload)
        elif name == "ground_truth" and payload:
            if ground_truth is not None:
                raise ValueError("只能提供一份真值标注")
            try:
                ground_truth = json.loads(payload.decode("utf-8-sig"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("真值文件必须是 UTF-8 JSON") from exc
            if not isinstance(ground_truth, dict):
                raise ValueError("真值 JSON 必须是对象")
    if uploaded is None:
        raise ValueError("未收到名为 file 的 STEP 文件")
    filename, payload = uploaded
    if ground_truth and ground_truth.get("part_sha256") not in (None, hashlib.sha256(payload).hexdigest()):
        raise ValueError("标注的 STEP SHA256 不匹配，请检查是否重导出或选择了其他零件")
    return filename, payload, ground_truth


def static_path(request_path: str) -> Path:
    """Reject encoded traversal and symlinks that escape the static root."""
    path = unquote(urlsplit(request_path).path)
    if not path.startswith("/static/"):
        raise ValueError("invalid static route")
    candidate = (WEB_ROOT / path[len("/static/"):]).resolve()
    if not candidate.is_relative_to(WEB_ROOT.resolve()) or not candidate.is_file():
        raise FileNotFoundError(path)
    return candidate


def run_upload(engine: Any, lock: threading.Lock, filename: str, payload: bytes,
               ground_truth: dict | None = None, *, preprocessing_cache=None,
               preview_only=False, preview_cache=None, preview_disk_cache=None, rule_cache=None) -> dict:
    """Serialize OCC/GPU inference and clean temporary upload files."""
    start = perf_counter()
    upload_root = PROJECT_ROOT / "outputs" / "web_uploads"
    upload_root.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(payload).hexdigest()
    with tempfile.TemporaryDirectory(prefix="part-", dir=upload_root) as temp_dir:
        step_path = Path(temp_dir) / "upload.step"
        step_path.write_bytes(payload)
        with lock:
            if preview_only:
                from src.annotation_preview import annotation_preview, prepare_annotation_geometry

                geometry = preview_cache.get(sha) if preview_cache is not None else None
                cache_source = 'memory' if geometry is not None else 'raw'
                if geometry is None and preview_disk_cache is not None:
                    geometry = preview_disk_cache.load(sha)
                    if geometry is not None:
                        cache_source = 'disk'
                if geometry is None:
                    geometry = prepare_annotation_geometry(step_path, sha)
                    if preview_disk_cache is not None:
                        preview_disk_cache.store(geometry)
                if preview_cache is not None and cache_source != 'memory':
                    preview_cache.clear()
                    preview_cache[sha] = geometry
                result = annotation_preview(geometry, ground_truth, cache_source=cache_source)
            else:
                extra = {}
                cache_hit = False
                rule_cache_hit = False
                measure_ms = 0.
                if preprocessing_cache is not None:
                    cache_hit = sha in preprocessing_cache
                    if not cache_hit:
                        prepared = engine.prepare_part(step_path, diagnostics=True)
                        preprocessing_cache.clear()
                        preprocessing_cache[sha] = prepared
                    extra["prepared"] = preprocessing_cache[sha]
                    if rule_cache is not None:
                        rule_cache_hit = sha in rule_cache
                        if not rule_cache_hit:
                            measure_start = perf_counter()
                            observed = engine.measure_assembly_rules(extra['prepared'])
                            measure_ms = (perf_counter()-measure_start)*1000
                            rule_cache.clear()
                            rule_cache[sha] = observed
                        extra['measured_rules'] = rule_cache[sha]
                result = engine.infer_part(step_path, diagnostics=True, include_mesh=True,
                                           ground_truth=ground_truth, **extra)
                if preprocessing_cache is not None:
                    result["server_preprocessing_cache_hit"] = cache_hit
                if rule_cache is not None and preprocessing_cache is not None:
                    result['server_rule_cache_hit'] = rule_cache_hit
                    result['timings']['rule_measurement_ms'] += measure_ms
                    result['elapsed_ms'] += measure_ms
                    result['inference_time_ms'] = round(result['elapsed_ms'], 2)
    result["part"] = filename
    result["server_processing_ms"] = (perf_counter() - start) * 1000
    result.setdefault("provenance", {})["part_sha256"] = sha
    return result


def annotation_intake(manifest_path):
    path = Path(manifest_path).resolve() if manifest_path else INDUSTRIAL_MANIFEST
    annotation_root = path.parent / 'annotations' if manifest_path else ANNOTATION_ROOT.resolve()
    if not path.is_file():
        return [], [], annotation_root
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    return manifest.get("selected", []), [Path(p).resolve() for p in manifest["sources"]], annotation_root


def resolve_annotation_entry(entry, source_roots, annotation_root):
    source_path = Path(entry["path"]).resolve()
    annotation_path = Path(entry["annotation_path"]).resolve()
    if (source_path.suffix.lower() not in (".step", ".stp")
            or not any(source_path.is_relative_to(root) for root in source_roots)
            or not annotation_path.is_relative_to(annotation_root)):
        raise ValueError("标注清单含有不在允许目录内的路径")
    return {**entry, "id": entry["part_sha256"], "path": source_path, "annotation_path": annotation_path}


def annotation_snapshot(path):
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return None, None
    draft = json.loads(content.decode('utf-8-sig'))
    if not isinstance(draft, dict):
        raise ValueError('队列草稿须为 JSON 对象')
    return draft, hashlib.sha256(content).hexdigest()


def annotation_candidates(manifest_path=None) -> list[dict]:
    """Only the fixed intake manifest can expose local STEP files."""
    entries, source_roots, annotation_root = annotation_intake(manifest_path)
    candidates = []
    for entry in entries:
        item = resolve_annotation_entry(entry, source_roots, annotation_root)
        draft = annotation_snapshot(item["annotation_path"])[0] or {}
        annotated_faces = sum(label is not None and label >= 0 for label in draft.get("semantic_labels", []))
        sources = draft.get("provisional_face_sources", {})
        if not isinstance(sources, dict) or any(not isinstance(ids, list) for ids in sources.values()):
            raise ValueError('队列草稿中的试标来源无效')
        candidates.append({**item, "annotated_faces": annotated_faces,
                           "saved": bool(annotated_faces or draft.get("ignored_face_ids")),
                           "review_confirmed": draft.get("review_confirmed") is True,
                           "provisional_faces": sum(len(ids) for ids in sources.values()),
                           "background_placeholders": len(sources.get("background_placeholder", []))
                           + len(sources.get("invalid_topology_placeholder", []))})
    return candidates


def annotation_candidate(identifier: str, manifest_path=None) -> dict:
    entries, source_roots, annotation_root = annotation_intake(manifest_path)
    entry = next((item for item in entries if item["part_sha256"] == identifier), None)
    if entry is None:
        raise ValueError("零件不在固定的人工标注队列中")
    candidate = resolve_annotation_entry(entry, source_roots, annotation_root)
    payload = candidate["path"].read_bytes()
    if hashlib.sha256(payload).hexdigest() != candidate["part_sha256"]:
        raise ValueError("STEP 文件已改变，请重新清点；旧标注不能用于重导出文件")
    return {**candidate, "payload": payload}


class Handler(BaseHTTPRequestHandler):
    engine: Any = None
    inference_lock = threading.Lock()
    preprocessing_cache = None
    rule_cache = None
    annotation_manifest = None
    annotation_preview_default = False
    annotation_preview_cache = None
    annotation_preview_disk_cache = None

    def log_message(self, *_args):
        pass

    def _local_queue_access(self):
        """Local path-backed endpoints are disabled for non-loopback deployments."""
        if self.engine.model_variant == "hole":
            self._send(404, {"error": "孔特征专用模式不启用人工标注队列"})
            return False
        if not (ipaddress.ip_address(self.client_address[0]).is_loopback
                and ipaddress.ip_address(self.server.server_address[0]).is_loopback):
            self._send(403, {"error": "本地标注队列仅在回环地址启动的服务中可用"})
            return False
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            self._send(403, {"error": "标注队列只接受同源页面请求"})
            return False
        return True

    def _send(self, status: int, body: bytes | str | dict, content_type: str | None = None):
        start = None
        if isinstance(body, dict):
            start = perf_counter()
            body = json.dumps(body, ensure_ascii=False, allow_nan=False)
            content_type = "application/json; charset=utf-8"
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-cache")
        if start is not None:
            serialize_ms = (perf_counter() - start) * 1000
            self.send_header("Server-Timing", f"serialize;dur={serialize_ms:.2f}")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, (WEB_ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/model":
            hole_mode = self.engine.model_variant == "hole"
            metadata = {
                "ckpt": self.engine.ckpt_name,
                "val_f1": self.engine.val_f1,
                "device": str(self.engine.device),
                "model_variant": self.engine.model_variant,
                "annotation_preview_default": self.annotation_preview_default,
                "taxonomy": self.engine.taxonomy if hole_mode else json.loads(
                    (WEB_ROOT / "taxonomy.json").read_text(encoding="utf-8-sig")),
                "methods": self.engine.methods if hole_mode else [],
            }
            if self.engine.model_variant == "unified":
                metadata.update(hole_subtypes=self.engine.hole_subtypes,
                                hole_crosswalk=self.engine.hole_crosswalk,
                                capabilities=self.engine.unified_capabilities,
                                assembly_scope=getattr(self.engine, "assembly_scope", "whole"),
                                direct_local_graph=getattr(self.engine, "direct_local_graph", False),
                                fast_face_preprocessing=getattr(self.engine, "fast_face_preprocessing", False))
            self._send(200, metadata)
        elif path == "/api/annotation-schema":
            if self._local_queue_access():
                from src.instances.annotation_review import review_schema
                self._send(200, review_schema())
        elif path == "/api/annotation-queue":
            if not self._local_queue_access():
                return
            try:
                self._send(200, {"candidates": [{
                    "id": item["id"], "source": item["source"], "filename": item["filename"],
                    "num_faces": item["num_faces"], "split": item["annotation_split"],
                    "saved": item["saved"], "annotated_faces": item["annotated_faces"],
                    "review_confirmed": item["review_confirmed"],
                    "provisional_faces": item["provisional_faces"],
                    "background_placeholders": item["background_placeholders"],
                    "selection_reason": item.get("selection_reason"),
                } for item in annotation_candidates(self.annotation_manifest)]})
            except (ValueError, OSError) as exc:
                self._send(400, {"error": str(exc)})
        elif path.startswith("/static/"):
            try:
                asset = static_path(self.path)
                mime = mimetypes.guess_type(asset.name)[0] or "application/octet-stream"
                if asset.suffix in (".js", ".css", ".json"):
                    mime += "; charset=utf-8"
                self._send(200, asset.read_bytes(), mime)
            except (ValueError, FileNotFoundError):
                self._send(404, {"error": "静态资源不存在"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        path = urlsplit(self.path).path
        queue_route = path in ("/api/annotation-queue/infer", "/api/annotation-queue/save",
                               "/api/annotation-queue/face-geometry")
        if path != "/api/infer" and not queue_route:
            self._send(404, {"error": "not found"})
            return
        if queue_route and not self._local_queue_access():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_UPLOAD_BYTES:
                self._send(413, {"error": "上传内容须为 1 字节到 64 MiB"})
                return
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("上传内容不完整")
            if queue_route:
                request = json.loads(body.decode("utf-8"))
                if not isinstance(request, dict):
                    raise ValueError("请求必须为 JSON 对象")
                item = annotation_candidate(request.get("id"), self.annotation_manifest)
                if path.endswith('/face-geometry'):
                    from src.annotation_preview import preview_face_geometry

                    face_id = request.get('face_id')
                    if type(face_id) is not int or not 0 <= face_id < item['num_faces']:
                        raise ValueError('面 ID 不属于当前 STEP')
                    with self.inference_lock:
                        cache = self.annotation_preview_cache
                        prepared = cache.get(item['id']) if cache is not None else None
                        if prepared is None or prepared.parsed is None:
                            from src.parsing.step_parser import STEPParser

                            with tempfile.TemporaryDirectory(prefix='brep-face-') as directory:
                                step = Path(directory)/'part.step'
                                step.write_bytes(item['payload'])
                                parsed = STEPParser(heal_topology=False).parse(step)
                            if prepared is not None:
                                cache[item['id']] = replace(prepared, parsed=parsed)
                        else:
                            parsed = prepared.parsed
                        face = preview_face_geometry(parsed, face_id)
                    self._send(200, {'face': face})
                    return
                truth = request.get("ground_truth")
                if truth is not None and not isinstance(truth, dict):
                    raise ValueError("标注必须为 JSON 对象")
                if path.endswith("/save"):
                    if truth is None:
                        raise ValueError("缺少标注内容")
                    from src.inference import normalize_ground_truth
                    from src.instances.annotation_review import preserve_provisional_sources, step_face_owners
                    if truth.get("part_sha256") != item["part_sha256"]:
                        raise ValueError("标注须绑定该 STEP 的 SHA256")
                    destination = item["annotation_path"]
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with self.inference_lock:
                        previous, revision = annotation_snapshot(destination)
                        if "revision" in request and request["revision"] != revision:
                            self._send(409, {"error": "此草稿已被另一个窗口或批处理更新，请保留当前编辑并重新载入。"})
                            return
                        truth = preserve_provisional_sources(previous or {}, truth,
                                                             request.get('reviewed_provisional_face_ids', []))
                        owners = None
                        if truth.get("review_confirmed") is True or any(truth.get(field) for field in (
                            "hole_subtypes", "thread_truth", "confirmed_exterior_fastener_face_ids"
                        )):
                            cache = self.annotation_preview_cache
                            cached = cache.get(item["id"]) if cache is not None else None
                            owners = cached.owners if cached is not None else step_face_owners(item["path"], item["num_faces"])
                        checked = normalize_ground_truth(truth, item["num_faces"], item["part_sha256"], owners)
                        confirmed = checked["review_confirmed"]
                        truth.update(checked, part=item["filename"], num_faces=item["num_faces"],
                                     annotation_complete=checked["complete"],
                                     annotation_status="human_review_confirmed" if confirmed else "human_draft_requires_review",
                                     family_id=item.get("family_id"),
                                     family_review_required=item.get("family_review_required", True))
                        if previous and "assistant_visual_review" in previous:
                            truth["assistant_visual_review"] = previous["assistant_visual_review"]
                        temporary = destination.with_suffix(".json.tmp")
                        data = json.dumps(truth, ensure_ascii=False, indent=2).encode('utf-8')
                        if annotation_snapshot(destination)[1] != revision:
                            self._send(409, {"error": "草稿在保存期间被更新，请重新载入后合并更改。"})
                            return
                        try:
                            temporary.write_bytes(data)
                            temporary.replace(destination)
                        finally:
                            temporary.unlink(missing_ok=True)
                        revision = hashlib.sha256(data).hexdigest()
                    self._send(200, {"saved": True, "filename": destination.name,
                                     "complete": checked["complete"], "review_confirmed": confirmed,
                                     "revision": revision,
                                     "provisional_face_sources": checked.get('provisional_face_sources', {})})
                else:
                    saved, revision = annotation_snapshot(item["annotation_path"])
                    if truth is None:
                        truth = saved
                    preview = request.get("preview_only", self.annotation_preview_default)
                    if type(preview) is not bool:
                        raise ValueError("preview_only 必须为布尔值")
                    result = run_upload(self.engine, self.inference_lock, item["filename"], item["payload"], truth,
                                        preprocessing_cache=self.preprocessing_cache, preview_only=preview,
                                        preview_cache=self.annotation_preview_cache,
                                        preview_disk_cache=self.annotation_preview_disk_cache, rule_cache=self.rule_cache)
                    result["annotation_queue"] = {"id": item["id"], "source": item["source"],
                                                  "split": item["annotation_split"], "revision": revision}
                    self._send(200, result)
                return
            filename, payload, truth = parse_upload(body, self.headers.get("Content-Type", ""))
            self._send(200, run_upload(self.engine, self.inference_lock, filename, payload, truth,
                                       preprocessing_cache=self.preprocessing_cache, rule_cache=self.rule_cache))
        except (ValueError, UnicodeError) as exc:
            self._send(400, {"error": str(exc)})
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self._send(500, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser(description="B-Rep 实例识别、阶段诊断与人工标注")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--ckpt")
    parser.add_argument("--model-variant", choices=("auto", "semantic", "boundary", "query", "hole", "unified"), default="auto")
    parser.add_argument("--assembly-scope", choices=("whole", "solid"), default="whole")
    parser.add_argument("--direct-local-graph", action="store_true",
                        help="Build only the AAGs needed by solid scope")
    parser.add_argument("--fast-face-preprocessing", action="store_true",
                        help="Use conservative FoV ray bounds in solid scope")
    parser.add_argument("--cache-preprocessing", action="store_true",
                        help="Keep the last unified STEP preparation in this service process")
    parser.add_argument("--device", default=None)
    parser.add_argument("--annotation-manifest", type=Path, help="Local reviewed-source annotation intake manifest")
    parser.add_argument("--annotation-preview", action="store_true", help="Open queue drafts without running model inference")
    parser.add_argument("--annotation-geometry-cache", type=Path, help="Persist queue preview meshes by STEP digest")
    args = parser.parse_args()
    if args.model_variant == "unified" and not args.ckpt:
        parser.error("unified requires --ckpt with a unified checkpoint or a query checkpoint")
    if (args.direct_local_graph or args.fast_face_preprocessing) and args.assembly_scope != "solid":
        parser.error("--direct-local-graph and --fast-face-preprocessing require --assembly-scope solid")
    from src.inference import create_inference_engine
    checkpoint = Path(args.ckpt or "checkpoints/mfcadpp_full3000_best.pt")
    Handler.engine = create_inference_engine(PROJECT_ROOT / checkpoint, args.device, args.model_variant,
                                             assembly_scope=args.assembly_scope,
                                             direct_local_graph=args.direct_local_graph,
                                             fast_face_preprocessing=args.fast_face_preprocessing)
    if args.cache_preprocessing and Handler.engine.model_variant != "unified":
        parser.error("--cache-preprocessing requires unified recognition")
    Handler.preprocessing_cache = {} if args.cache_preprocessing else None
    Handler.rule_cache = {} if args.cache_preprocessing else None
    Handler.annotation_manifest = args.annotation_manifest
    Handler.annotation_preview_default = args.annotation_preview
    Handler.annotation_preview_cache = {}
    if args.annotation_geometry_cache is not None:
        from src.annotation_preview import AnnotationPreviewCache

        Handler.annotation_preview_disk_cache = AnnotationPreviewCache(args.annotation_geometry_cache)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[LIVE] http://{args.host}:{args.port} · {Handler.engine.model_variant} · {Handler.engine.ckpt_name}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
