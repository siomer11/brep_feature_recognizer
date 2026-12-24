"""Ephemeral CAD turns and atomic promotion to the existing local workspace."""
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from src.agent_integration import (_bind_evidence, analyze_snapshots, make_agent_executor,
                                   make_draft_validator, publish_answer)
from src.agent_workspace import AgentWorkspace, _RunContext, _json, _now
from src.cad_chat import OllamaPlanner


def new_id():
    return uuid4().hex


@dataclass(eq=False)
class Snapshot:
    name: str
    raw: bytes
    result: dict
    token: str = field(default_factory=new_id)
    saved: dict | None = None

    def __post_init__(self):
        digest = sha256(self.raw).hexdigest()
        if (not self.raw or digest != self.result["part_sha256"]
                or digest != self.result["semantic_graph"]["part_sha256"]):
            raise ValueError("STEP 已更改或与识别快照不匹配，请重新识别。")
        if Path(self.name).name != self.name or ":" in self.name or not self.name.lower().endswith((".stp", ".step")):
            raise ValueError("零件文件名无效。")

    @property
    def fingerprint(self):
        profile = self.result["desktop_profile"]
        return dict(desktop="v1", mode=profile["mode"], checkpoint=profile.get("checkpoint_sha256"),
                    device=self.result["device"])

    @property
    def key(self):
        return self.saved["id"] if self.saved else self.token

    def artifact(self):
        info = self.saved or dict(id=self.token, part_id=self.token, fingerprint=self.fingerprint)
        return dict(info, payload=self.result)

    @classmethod
    def read(cls, store, pid, key):
        artifact = store.get_artifact(key, project_id=pid)
        if artifact["kind"] != "recognition":
            raise ValueError("未找到识别快照。")
        part, raw = store.read_step(artifact["part_id"], project_id=pid)
        return cls(part["filename"], raw, artifact.pop("payload"), saved=artifact)


@dataclass
class Turn:
    current: Snapshot
    reference: Snapshot | None
    inputs: dict
    response: dict
    token: str = field(default_factory=new_id)


class Cancelled(Exception):
    pass


class Inquiry:
    """No database writes, even for reports and proposed changes."""
    def __init__(self, current, reference, inputs, previous, head=None):
        self.current, self.reference = current, reference
        self.inputs, self.head = inputs, head
        self.run_id, self.project_id = new_id(), None
        self.stage = "planning"
        self.cancelled = False
        self.task = {"runs": [*previous, dict(id=self.run_id, parent_run_id=None)]}

    def current_draft(self, part_id):
        return self.head

    def emit(self, stage, data):
        self.stage = stage

    def check_cancelled(self):
        if self.cancelled:
            raise Cancelled()

    def run(self):
        current = self.current.artifact()
        ref = self.reference.artifact() if self.reference else None
        inputs = dict(self.inputs, current_part_id=current["part_id"])
        planner = None
        if inputs.get("model"):
            planner = OllamaPlanner(inputs["model"], inputs["port"], timeout_seconds=20)
        response = analyze_snapshots(self, self.task, inputs, current, ref,
                                     lambda part: self.current.result.get("ground_truth"), planner)
        return Turn(self.current, self.reference, self.inputs, response, self.run_id)


def transient_row(turn):
    return dict(id=turn.token, inputs=turn.inputs, state="succeeded", kind="analysis", turn=turn,
                result=dict(response=turn.response, current_artifact_id=turn.current.key,
                            reference_artifact_id=turn.reference.key if turn.reference else None))


class _ArchiveRun(_RunContext):
    """Reuse workspace validation and publication within one transaction for the whole batch."""
    def __init__(self, store, run, db, snapshot=None):
        super().__init__(store, run)
        self.db, self.snapshot = db, snapshot

    def check_cancelled(self):
        # A manual archive is one non-interruptible transaction, never queued for inference.
        if self._workspace._stopping.is_set():
            raise RuntimeError("工作区正在关闭。")

    def _bind_part(self, part_id):
        part = self._workspace._part(self.db, part_id, self.project_id)
        self.db.execute("INSERT OR IGNORE INTO run_parts VALUES (?,?)", (self.run_id, part_id))
        return part

    def emit(self, stage, data):
        self._workspace._event(self.db, self.run_id, "stage", stage, data)

    def events(self):
        return [dict(kind="stage", stage="archived", data={}, run_id=self.run_id, created_at=_now())]

    def artifact(self, artifact_id):
        if self.snapshot["id"] != artifact_id:
            raise ValueError("建议与识别版本不一致。")
        return self.snapshot

    def _proposal_head(self, part_id, base):
        return self._workspace._check_head(self.db, part_id, base)

    def finish(self, result):
        self._publish(self.db)
        self._workspace._finish(self.db, self.run_id, "succeeded", result=result)


class DesktopStore(AgentWorkspace):
    def __init__(self, root):
        def missing(*args):
            raise ValueError("请在主窗口重新识别零件。")

        def validate(part, draft, result, head):
            return make_draft_validator(lambda p: result.get("ground_truth"))(part, draft, result, head)

        # Only previously queued, pinned legacy jobs can reach the background worker.
        super().__init__(root, make_agent_executor(missing, lambda part: None),
                         model_fingerprint={"desktop": "v1"}, validate_draft=validate)

    def _archive_run(self, db, task, kind, inputs, key, fingerprint):
        run = self._enqueue(db, task, kind, inputs, key, fingerprint=_json(fingerprint))
        if run["state"] == "queued":
            db.execute("UPDATE runs SET started_at=? WHERE id=?", (_now(), run["id"]))
        elif run["state"] != "succeeded":
            raise ValueError("同一条记录正在处理，请稍后重试。")
        return run

    def _archive_snapshot(self, db, task, snap):
        pid = task["project_id"]
        if snap.saved and snap.saved["project_id"] == pid:
            info = self._artifact_info(db, snap.key, pid)
            if info["kind"] != "recognition" or info["sha256"] != snap.saved["sha256"]:
                raise ValueError("已保存快照发生变化。")
            self._read_object("json", info["sha256"])
            self._read_object("step", snap.result["part_sha256"])
            return dict(info, payload=snap.result)
        part = self._import_step(db, pid, snap.name, snap.raw)
        run = self._archive_run(db, task, "recognize", {"current_part_id": part["id"]},
                                "snapshot-" + snap.token, snap.fingerprint)
        if run["state"] == "succeeded":
            info = self._artifact_info(db, run["result"]["current_artifact_id"], pid)
        else:
            ctx = _ArchiveRun(self, run, db)
            info = ctx.save_artifact("recognition", snap.result, part["id"])
            ctx.finish(dict(current_artifact_id=info["id"], reference_artifact_id=None))
        return dict(info, payload=snap.result)

    def archive(self, pid, tid, turns, current, title="新会话"):
        """Write all immutable inputs and original replies once. Never rerun a model on save."""
        snapshots = {}
        with self._connection(write=True) as db:
            if not pid:
                pid = self._create_project(db, "本地项目")["id"]
            task = self._record(db, "tasks", tid, pid) if tid else self._create_task(db, pid, title)
            for turn in turns:
                for snap in (turn.current, turn.reference):
                    if snap and snap not in snapshots:
                        snapshots[snap] = self._archive_snapshot(db, task, snap)
                primary = snapshots[turn.current]
                ref = snapshots.get(turn.reference)
                inputs = dict(turn.inputs, current_part_id=primary["part_id"], current_artifact_id=primary["id"])
                if ref:
                    inputs.update(reference_part_id=ref["part_id"], reference_artifact_id=ref["id"])
                run = self._archive_run(db, task, "analysis", inputs, "turn-" + turn.token, primary["fingerprint"])
                if run["state"] == "succeeded":
                    continue
                ctx = _ArchiveRun(self, run, db, primary)
                response = deepcopy(turn.response)
                for cite in response.get("citations", []):
                    bound = turn.current if cite.get("scope") == "current" else turn.reference
                    if bound is None or cite.get("artifact_id") not in (bound.key, bound.token):
                        raise ValueError("证据的识别版本错误。")
                _bind_evidence(response, primary, ref, pid)
                patch = response.get("proposal")
                if patch:
                    head = self._draft_head(db, primary["part_id"])
                    if (head["id"] if head else None) != patch.get("base_revision"):
                        response["expired_proposal"] = response.pop("proposal")
                ctx.emit("archived", {"question": inputs["question"]})
                result = publish_answer(ctx, task, inputs, primary, ref, response)
                ctx.finish(result)
            if current and current not in snapshots:
                artifact = snapshots[current] = self._archive_snapshot(db, task, current)
                if artifact["task_id"] != task["id"] and not turns:
                    # Explicitly saving a known part to a new task links the immutable snapshot.
                    inputs = dict(current_part_id=artifact["part_id"], current_artifact_id=artifact["id"])
                    run = self._archive_run(db, task, "recognize", inputs, "link-" + artifact["id"],
                                            artifact["fingerprint"])
                    if run["state"] == "queued":
                        self._finish(db, run["id"], "succeeded",
                                     result=dict(current_artifact_id=artifact["id"], reference_artifact_id=None))
        for snap, artifact in snapshots.items():
            snap.saved = {k:v for k,v in artifact.items() if k != "payload"}
        return pid, task["id"]
