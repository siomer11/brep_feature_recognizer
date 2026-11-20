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
               ground_truth: dict | None = None) -> dict:
    """Serialize OCC/GPU inference and clean temporary upload files."""
    upload_root = PROJECT_ROOT / "outputs" / "web_uploads"
    upload_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="part-", dir=upload_root) as temp_dir:
        step_path = Path(temp_dir) / "upload.step"
        step_path.write_bytes(payload)
        with lock:
            result = engine.infer_part(step_path, diagnostics=True, include_mesh=True,
                                       ground_truth=ground_truth)
    result["part"] = filename
    result.setdefault("provenance", {})["part_sha256"] = hashlib.sha256(payload).hexdigest()
    return result


def annotation_candidates() -> list[dict]:
    """Only the fixed, reviewed intake manifest can expose local STEP files."""
    if not INDUSTRIAL_MANIFEST.is_file():
        return []
    manifest = json.loads(INDUSTRIAL_MANIFEST.read_text(encoding="utf-8-sig"))
    source_roots = [Path(p).resolve() for p in manifest["sources"]]
    candidates = []
    for entry in manifest.get("selected", []):
        source_path = Path(entry["path"]).resolve()
        annotation_path = Path(entry["annotation_path"]).resolve()
        if (source_path.suffix.lower() not in (".step", ".stp")
                or not any(source_path.is_relative_to(root) for root in source_roots)
                or not annotation_path.is_relative_to(ANNOTATION_ROOT.resolve())):
            raise ValueError("标注清单含有不在允许目录内的路径")
        draft = json.loads(annotation_path.read_text(encoding="utf-8-sig")) if annotation_path.is_file() else {}
        annotated_faces = sum(label is not None and label >= 0 for label in draft.get("semantic_labels", []))
        candidates.append({**entry, "id": entry["part_sha256"], "annotated_faces": annotated_faces,
                           "saved": bool(annotated_faces or draft.get("ignored_face_ids")),
                           "path": source_path, "annotation_path": annotation_path})
    return candidates


def annotation_candidate(identifier: str) -> dict:
    candidate = next((entry for entry in annotation_candidates() if entry["id"] == identifier), None)
    if candidate is None:
        raise ValueError("零件不在固定的人工标注队列中")
    payload = candidate["path"].read_bytes()
    if hashlib.sha256(payload).hexdigest() != candidate["part_sha256"]:
        raise ValueError("STEP 文件已改变，请重新清点；旧标注不能用于重导出文件")
    return {**candidate, "payload": payload}


class Handler(BaseHTTPRequestHandler):
    engine: Any = None
    inference_lock = threading.Lock()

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
        if isinstance(body, dict):
            body = json.dumps(body, ensure_ascii=False, allow_nan=False)
            content_type = "application/json; charset=utf-8"
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-cache")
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
                "taxonomy": self.engine.taxonomy if hole_mode else json.loads(
                    (WEB_ROOT / "taxonomy.json").read_text(encoding="utf-8-sig")),
                "methods": self.engine.methods if hole_mode else [],
            }
            if self.engine.model_variant == "unified":
                metadata.update(hole_subtypes=self.engine.hole_subtypes,
                                hole_crosswalk=self.engine.hole_crosswalk,
                                capabilities=self.engine.unified_capabilities)
            self._send(200, metadata)
        elif path == "/api/annotation-queue":
            if not self._local_queue_access():
                return
            try:
                self._send(200, {"candidates": [{
                    "id": item["id"], "source": item["source"], "filename": item["filename"],
                    "num_faces": item["num_faces"], "split": item["annotation_split"],
                    "saved": item["saved"], "annotated_faces": item["annotated_faces"],
                } for item in annotation_candidates()]})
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
        queue_route = path in ("/api/annotation-queue/infer", "/api/annotation-queue/save")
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
                item = annotation_candidate(request.get("id"))
                truth = request.get("ground_truth")
                if truth is not None and not isinstance(truth, dict):
                    raise ValueError("标注必须为 JSON 对象")
                if path.endswith("/save"):
                    if truth is None:
                        raise ValueError("缺少标注内容")
                    from src.inference import normalize_ground_truth
                    checked = normalize_ground_truth(truth, item["num_faces"], item["part_sha256"])
                    truth.update(part_sha256=item["part_sha256"], part=item["filename"],
                                 num_faces=item["num_faces"], annotation_complete=checked["complete"],
                                 annotation_status="human_draft_requires_review",
                                 family_id=item.get("family_id"),
                                 family_review_required=item.get("family_review_required", True))
                    destination = item["annotation_path"]
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with self.inference_lock:
                        temporary = destination.with_suffix(".json.tmp")
                        temporary.write_text(json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8")
                        temporary.replace(destination)
                    self._send(200, {"saved": True, "filename": destination.name,
                                     "complete": checked["complete"]})
                else:
                    if truth is None and item["annotation_path"].is_file():
                        truth = json.loads(item["annotation_path"].read_text(encoding="utf-8-sig"))
                    result = run_upload(self.engine, self.inference_lock, item["filename"], item["payload"], truth)
                    result["annotation_queue"] = {"id": item["id"], "source": item["source"],
                                                  "split": item["annotation_split"]}
                    self._send(200, result)
                return
            filename, payload, truth = parse_upload(body, self.headers.get("Content-Type", ""))
            self._send(200, run_upload(self.engine, self.inference_lock, filename, payload, truth))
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
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if args.model_variant == "unified" and not args.ckpt:
        parser.error("unified requires --ckpt with a unified checkpoint or a query checkpoint")
    from src.inference import create_inference_engine
    checkpoint = Path(args.ckpt or "checkpoints/mfcadpp_full3000_best.pt")
    Handler.engine = create_inference_engine(PROJECT_ROOT / checkpoint, args.device, args.model_variant)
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
