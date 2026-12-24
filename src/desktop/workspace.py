"""Single-window Agent panel, independent temporary conversation and local history."""
from functools import wraps
import json
from pathlib import Path
from queue import Queue
from threading import Thread

from PySide6 import QtCore as C, QtWidgets as W
from PySide6.QtCore import Qt

from src.cad_chat import DEFAULT_MODEL, DEFAULT_PORT, MAX_QUESTION_LENGTH, OllamaPlanner
from .session import Cancelled, DesktopStore, Inquiry, Snapshot, transient_row
from .window import button, label, panel, save_atomic, rule, scroll


def guarded(fn):
    @wraps(fn)
    def call(self, *args, **kwargs):
        try:
            return fn(self, *args, **kwargs)
        except Exception as exc:
            self.studio.warn("操作未完成  ·  " + str(exc))
    return call


def combo():
    widget = W.QComboBox()
    widget.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
    widget.setMinimumContentsLength(6)
    return widget


def fill(combo_box, choices, selected):
    with C.QSignalBlocker(combo_box):
        combo_box.clear()
        for text, key in choices:
            combo_box.addItem(text, key)
        combo_box.setCurrentIndex(max(0, combo_box.findData(selected)))


def origin(plan):
    if plan.get("source") == "local_model":
        return "Ollama  ·  " + plan["model"] + "  /  语义图复核"
    return {"provider_unavailable": "本地模型不可用，已使用规则",
            "provider_invalid": "模型返回无效，已使用规则",
            "provider_clarified": "模型未能确定意图，已使用规则",
            "literal_override": "按明确指令使用规则"}.get(plan.get("reason"), "规则分析")


STATES = dict(queued="排队中", running="分析中", cancel_requested="正在取消", cancelled="已取消",
              interrupted="已中断", failed="失败", succeeded="完成")


def row(col, *widgets):
    group = W.QHBoxLayout()
    group.setSpacing(5)
    for widget in widgets:
        group.addWidget(widget)
    col.addLayout(group)
    return group


class AgentPanel(W.QWidget):
    def __init__(self, owner, root):
        super().__init__()
        self.studio, self.root = owner, root
        self.store = self.active = self.reference = None
        self.pending, self.runs, self.parts = [], [], {}
        self.output, self.record = {}, None
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.pages = W.QStackedLayout(self)
        self.setup_chat()
        self.setup_library()
        self.setup_settings()
        self.setup_approval()
        self.refresh_history()

    def setup_chat(self):
        chat, outer = panel(margins=(0, 0, 0, 0), spacing=0)
        self.pages.addWidget(chat)
        body, col = panel(margins=(10, 8, 10, 4), spacing=6)
        self.body = scroll(body)
        outer.addWidget(self.body, 1)
        self.library_btn = button("项目与历史", self.toggle_library)
        self.library_btn.setCheckable(True)
        self.save_btn = button("保存到项目", self.save, name="primary")
        row(col, self.library_btn, self.save_btn, button("设置", self.settings_page))
        self.object = label("请先打开 STEP", "sub")
        self.object.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        col.addWidget(self.object)
        self.thread = combo()
        self.thread.currentIndexChanged.connect(self.show_run)
        col.addWidget(self.thread)
        self.source = label("本机规则", "accent", True)
        col.addWidget(self.source)
        self.answer = W.QPlainTextEdit()
        self.answer.setReadOnly(True)
        self.answer.setMinimumHeight(108)
        self.answer.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.answer.setStyleSheet("QPlainTextEdit {background:#f2f6fe; border:0; border-radius:7px;"
                                 "padding:8px; font-size:14px; selection-background-color:#255de3}")
        col.addWidget(self.answer, 3)
        self.evidence_label = label("点击证据定位三维面", "sub")
        col.addWidget(self.evidence_label)
        self.evidence = W.QListWidget()
        self.evidence.setMinimumHeight(58)
        self.evidence.setStyleSheet("QListWidget::item {padding:5px; margin:1px}")
        self.evidence.setWordWrap(True)
        self.evidence.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.evidence.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.evidence.itemClicked.connect(self.locate)
        self.evidence.itemActivated.connect(self.locate)
        col.addWidget(self.evidence, 1)
        self.actions, box = panel(True, (0, 0, 0, 0), 5)
        self.proposal = button("审阅建议", self.review)
        self.md = button("导出 MD", lambda: self.export("markdown"))
        self.json = button("导出 JSON", lambda: self.export("json"))
        for btn in (self.proposal, self.md, self.json):
            box.addWidget(btn)
        col.addWidget(self.actions)
        self.selection = W.QCheckBox("引用选面")
        self.selection.setChecked(True)
        self.selection.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.pin = button("设为对照", self.toggle_ref)
        row(col, self.selection, self.pin).setStretch(0, 1)
        self.ref_label = label("", "muted")
        self.ref_label.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        col.addWidget(self.ref_label)
        entry, col = panel(margins=(10, 5, 10, 7), spacing=5)
        outer.addWidget(entry)
        self.examples = combo()
        self.examples.addItems(["选择常用问题…", "选中孔的直径是多少？", "有多少个孔？", "哪些是通孔？",
                                "哪些是盲孔？", "零件概览", "查看选中特征的依据", "选中孔与哪些孔道连通？",
                                "查找与选中孔相似的孔", "当前面属于什么特征？", "检查孔是否误拆",
                                "比较当前件 geometry:0 和对照件 geometry:0", "在对照件找与选中孔最相似的孔"])
        self.examples.activated.connect(lambda idx: self.example(self.examples.itemText(idx)) if idx else None)
        col.addWidget(self.examples)
        self.question = W.QLineEdit()
        self.question.setPlaceholderText("询问当前零件…")
        self.question.setMaxLength(MAX_QUESTION_LENGTH)
        self.question.returnPressed.connect(self.ask)
        self.send = button("发送", self.ask, name="primary")
        row(col, self.question, self.send).setStretch(0, 1)
        self.status = label("临时会话  ·  仅主动保存后写入项目", "muted", True)
        self.status.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.status.setWordWrap(False)
        col.addWidget(self.status)

    def setup_library(self):
        self.library, col = panel(margins=(10, 10, 10, 10))
        row(col, label("项目与历史", "title"), button("返回特征", self.toggle_library))
        self.project, self.task, self.part = combo(), combo(), combo()
        row(col, self.project, button("新项目", lambda: self.new(True))).setStretch(0, 1)
        row(col, self.task, button("新任务", lambda: self.new(False))).setStretch(0, 1)
        self.create_box, group = panel(True, (0, 0, 0, 0), 5)
        self.new_name = W.QLineEdit()
        self.new_name.setMaxLength(200)
        self.new_name.returnPressed.connect(self.create)
        group.addWidget(self.new_name, 1)
        group.addWidget(button("创建", self.create))
        group.addWidget(button("取消", self.create_box.hide))
        col.addWidget(self.create_box)
        self.create_box.hide()
        rule(col)
        col.addWidget(label("已存零件", "sub"))
        col.addWidget(self.part)
        self.open_btn = button("打开快照", self.open_saved)
        self.ref_btn = button("用作对照", self.saved_reference)
        row(col, self.open_btn, self.ref_btn)
        self.drafts = button("查看草稿版本", self.versions)
        col.addWidget(self.drafts)
        col.addWidget(label("会话记录  ·  最新在前", "sub"))
        self.history = W.QListWidget()
        self.history.setMinimumHeight(104)
        self.history.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.history.setTextElideMode(Qt.ElideRight)
        col.addWidget(self.history, 1)
        self.resume = button("载入此记录的零件并继续", self.resume_record)
        col.addWidget(self.resume)
        self.history.currentRowChanged.connect(self.thread.setCurrentIndex)
        self.project.addItem("本地项目", None)
        self.task.addItem("新会话", None)
        self.project.currentIndexChanged.connect(lambda: self.load_project())
        self.task.currentIndexChanged.connect(lambda: self.load_task())
        self.part.currentIndexChanged.connect(self.part_changed)

    def setup_settings(self):
        page, col = panel()
        self.pages.addWidget(scroll(page))
        col.addWidget(button("返回对话", self.chat))
        col.addWidget(label("本机问答设置", "title"))
        self.ollama = W.QCheckBox("使用本机 Ollama")
        self.model = W.QLineEdit(DEFAULT_MODEL)
        self.port = W.QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(DEFAULT_PORT)
        col.addWidget(self.ollama)
        col.addWidget(label("模型名称", "sub"))
        col.addWidget(self.model)
        col.addWidget(label("端口  ·  127.0.0.1", "sub"))
        col.addWidget(self.port)
        for field in (self.model, self.port):
            field.setEnabled(False)
            self.ollama.toggled.connect(field.setEnabled)
        col.addWidget(label("默认用本机规则。启用后，问题与相关特征会发送给本机模型理解意图。"
                            "测量值来自识别结果。服务不可用时使用规则。", "note", True))
        col.addStretch()
        self.configured = False

    def setup_approval(self):
        page, col = panel()
        self.pages.addWidget(scroll(page))
        col.addWidget(button("返回对话", self.chat))
        self.decision_title = label("", "title", True)
        col.addWidget(self.decision_title)
        self.version = combo()
        self.version.currentIndexChanged.connect(self.version_changed)
        col.addWidget(self.version)
        self.diff = W.QPlainTextEdit()
        self.diff.setReadOnly(True)
        col.addWidget(self.diff, 1)
        col.addWidget(label("采纳或恢复只会新增待复核草稿。原始识别结果和正式标注保持不变。", "note", True))
        self.approve = button("采纳为草稿", lambda: self.decide(True), name="primary")
        self.decline = button("拒绝建议", lambda: self.decide(False))
        self.restore = button("恢复此版本为新草稿", self.restore_version)
        row(col, self.decline, self.approve, self.restore)

    def settings_page(self):
        if not self.configured:
            settings = self.studio.settings
            self.model.setText(settings.value("agent/model", DEFAULT_MODEL))
            self.port.setValue(settings.value("agent/port", DEFAULT_PORT, type=int))
            self.configured = True
        self.pages.setCurrentIndex(1)

    def chat(self):
        self.pages.setCurrentIndex(0)

    @property
    def pid(self):
        return self.project.currentData()

    @property
    def tid(self):
        return self.task.currentData()

    def current(self):
        return self.parts.get(self.part.currentData())

    def storage(self, resume=False):
        if self.store is None:
            root = self.root or Path(C.QStandardPaths.writableLocation(C.QStandardPaths.AppLocalDataLocation)) / "agent-v1"
            self.store = DesktopStore(root)
            self.library_btn.setToolTip(str(self.store.root))
            self.projects(self.studio.settings.value("agent/project", ""), resume and not self.pending)
        return self.store

    @guarded
    def toggle_library(self):
        opening = self.studio.left.currentWidget() is not self.studio.library_page
        self.library_btn.setChecked(opening)
        if opening:
            self.storage(resume=True)
        self.studio.left.setCurrentWidget(self.studio.library_page if opening else self.studio.features_page)

    def projects(self, selected=None, resume=False, task=None):
        projects = [(p["name"], p["id"]) for p in self.store.list_projects()]
        fill(self.project, projects or [("本地项目", None)], selected)
        last = self.studio.settings.value("agent/task/" + self.pid, "") if resume and self.pid else None
        self.load_project(task or last)

    def new(self, project):
        self.creating_project = project
        self.new_name.clear()
        self.new_name.setPlaceholderText("项目名称" if project else "任务名称")
        self.create_box.show()
        self.new_name.setFocus()

    def ensure_project(self):
        if not self.pid:
            self.projects(self.store.create_project("本地项目")["id"])

    @guarded
    def create(self):
        name = self.new_name.text().strip()
        if not name:
            raise ValueError("请输入名称。")
        if self.creating_project:
            self.projects(self.store.create_project(name)["id"])
        else:
            self.ensure_project()
            self.load_project(self.store.create_task(self.pid, name)["id"])
        self.create_box.hide()

    @guarded
    def load_project(self, task=None):
        project = self.store.get_project(self.pid) if self.pid else {"parts":[], "tasks":[]}
        if self.pid:
            self.studio.settings.setValue("agent/project", self.pid)
        choices = [("新会话", None)] + [(t["title"], t["id"]) for t in reversed(project["tasks"])]
        fill(self.task, choices, task)
        self.parts = {p["id"]:p for p in reversed(project["parts"]) if p["recognition_artifact_id"]}
        fill(self.part, [(p["filename"] + "  ·  " + p["part_sha256"][:7], p["id"])
                         for p in self.parts.values()] or [("尚未保存零件", None)], self.part.currentData())
        self.part_changed()
        self.load_task()

    def part_changed(self):
        part = self.current()
        if self.pages.currentIndex() == 2:
            self.chat()
        self.drafts.setEnabled(bool(part and part["draft_id"]))
        for btn in (self.open_btn, self.ref_btn):
            btn.setEnabled(bool(part))

    @guarded
    def load_task(self):
        if self.active:
            return
        if self.tid:
            self.studio.settings.setValue("agent/task/" + self.pid, self.tid)
        self.runs = self.store.get_task(self.tid, project_id=self.pid)["runs"] if self.tid else []
        self.chat()
        self.refresh_history()
        self.sync()

    def refresh_history(self, *, background=False):
        self.records = [transient_row(t) for t in reversed(self.pending)] + list(reversed(self.runs))
        with C.QSignalBlocker(self.history), C.QSignalBlocker(self.thread):
            self.history.clear()
            self.thread.clear()
            for i, run in enumerate(self.records):
                inputs = run["inputs"]
                part = self.parts.get(inputs["current_part_id"], {}) if "current_part_id" in inputs else {}
                name = run["turn"].current.name if "turn" in run else part.get("filename", "零件")
                question = inputs.get("question") or "保存快照"
                status = "未保存" if "turn" in run else STATES.get(run["state"], "已存")
                title = f"{name}  ·  {status}"
                self.thread.addItem(f"{len(self.records)-i}   {question[:55]}", run["id"])
                item = W.QListWidgetItem(question[:40] + "\n" + title)
                item.setToolTip(question + "\n" + title)
                self.history.addItem(item)
            if not self.records:
                self.thread.addItem("当前会话  ·  尚无提问")
            self.thread.setEnabled(bool(self.records))
            latest = next((i for i, r in enumerate(self.records) if r["inputs"].get("question")), 0)
            if background:
                previous = self.thread.findData((self.record or {}).get("id"))
                if previous < 0:
                    self.thread.addItem("当前零件  ·  在列表中查看上一件的答案")
                    previous = self.thread.count() - 1
                latest = previous
            self.thread.setCurrentIndex(latest)
        self.show_run(latest)

    @guarded
    def show_run(self, index):
        if index < 0:
            return
        self.chat()
        self.body.verticalScrollBar().setValue(0)
        with C.QSignalBlocker(self.history):
            self.history.setCurrentRow(index if index < len(self.records) else -1)
        run = self.record = self.records[index] if index < len(self.records) else {}
        self.resume.setEnabled(bool(run.get("result")))
        output = self.output = run.get("result") or {}
        response = output.get("response") or {}
        self.actions.setVisible(bool(output.get("report_json_id") or response.get("proposal")))
        self.proposal.setVisible(bool(output.get("proposal_id") or response.get("proposal")))
        self.md.setVisible(bool(output.get("report_markdown_id")))
        self.json.setVisible(bool(output.get("report_json_id")))
        self.evidence.clear()
        self.evidence_label.setVisible(bool(output))
        self.evidence.setVisible(bool(output))
        if not run:
            self.source.setText("询问当前零件")
            self.answer.setPlainText("直接输入问题，或从下方选择常用问题。\n\n"
                                     "在三维视图中点选面，或在左侧选择整个特征，再问「选中孔的直径是多少？」"
                                     "\n\n点击回答下方的证据，即可核对相应的三维面。")
            return
        inputs = run["inputs"]
        name = (run["turn"].current.name if "turn" in run else
                self.parts.get(inputs["current_part_id"], {}).get("filename", "零件"))
        if not response:
            self.source.setText(STATES.get(run["state"], "历史快照"))
            text = (run.get("error") or {}).get("message") or "点击下方快照预览零件。"
        else:
            self.source.setText(origin(response.get("plan_provenance", {})))
            paragraphs = [p["text"] for p in (response.get("explanation") or {}).get("paragraphs", [])]
            text = "\n\n".join([response["answer"], *paragraphs])
            if response.get("expired_proposal"):
                text += "\n\n底稿版本已变更，建议已过期。请重新复核。"
        self.answer.setPlainText(name + "    /    " + inputs.get("question", "识别快照") + "\n\n" + text)
        cites = response.get("citations") or []
        if not cites and output.get("current_artifact_id"):
            cites = [dict(artifact_id=output["current_artifact_id"], scope="current", label=name, face_ids=[])]
        self.evidence.setMinimumHeight(110 if len(cites) > 1 else 58)
        self.evidence_label.setText(f"点击证据定位三维面    /    {len(cites)} 条")
        for cite in cites:
            scope = "对比件" if cite["scope"] == "reference" else "当前件"
            faces = ", ".join(str(i) for i in cite["face_ids"])
            title = f"{scope}    /    {cite.get('label', '')}    {cite.get('feature_id', '')}"
            if faces:
                title += "\n面 " + faces
            item = W.QListWidgetItem(title)
            item.setToolTip(title)
            item.setData(Qt.UserRole, cite)
            self.evidence.addItem(item)

    def example(self, text):
        if text == "当前面属于什么特征？" and self.studio.face is not None:
            text = f"面 #{self.studio.face} 是什么？"
        if text == "查看选中特征的依据" and self.studio.feature:
            text = "查看 " + self.studio.feature["id"] + " 的依据"
        self.question.setText(text)
        self.selection.setChecked(True)
        self.examples.setCurrentIndex(0)
        self.question.setFocus()

    def sync(self):
        main = self.studio
        snap = main.snapshot
        enabled = bool(snap and not main.job and not main.preview)
        self.object.setText(f"{snap.name}  ·  {snap.result['desktop_profile']['mode']}  /  {snap.key[:7]}"
                            if snap else "请先打开 STEP")
        self.object.setToolTip(self.object.text())
        self.send.setEnabled(enabled and not self.active)
        self.question.setEnabled(enabled)
        self.examples.setEnabled(enabled)
        self.question.setPlaceholderText("返回原件后可继续提问" if main.preview else "询问当前零件…")
        self.save_btn.setEnabled(bool(snap or self.pending) and not self.active and not main.preview and not main.job)
        self.pin.setEnabled(enabled)
        self.pin.setText("清除对照" if self.reference else "设为对照")
        self.ref_label.setVisible(bool(self.reference))
        if self.reference:
            self.ref_label.setText("对照  ·  " + self.reference.name)
        faces = main.selected_faces()
        self.selection.setEnabled(enabled and bool(faces))
        summary = ", ".join(map(str, faces))
        caption = summary if len(summary) <= 18 else f"{faces[0]} 等 {len(faces)} 张面"
        self.selection.setText("引用面 " + caption if faces else "未选择面")
        if main.preview:
            self.selection.setText("原件选面已保留")
        self.selection.setToolTip(summary)
        self.library.setEnabled(not self.active and not main.preview and not main.job)
        self.library_btn.setEnabled(not self.active and not main.preview and not main.job)
        self.actions.setEnabled(not main.preview and not self.active)
        self.approve.setEnabled(not main.preview and not self.active)
        self.decline.setEnabled(not main.preview and not self.active)
        if not self.active:
            suffix = f"{len(self.pending)} 条未保存" if self.pending else "会话已保存" if self.runs else "临时会话"
            dest = self.task.currentText() if self.tid else "新会话"
            message = f"{suffix}    ·    {self.project.currentText()} / {dest}"
            self.status.setText(self.status.fontMetrics().elidedText(message, Qt.ElideMiddle, max(232, self.width()-26)))
            self.status.setToolTip(message)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.status.toolTip() and not self.active:
            self.status.setText(self.status.fontMetrics().elidedText(
                self.status.toolTip(), Qt.ElideMiddle, max(220, self.width()-26)))

    def toggle_ref(self):
        self.reference = None if self.reference else self.studio.snapshot
        self.sync()

    @guarded
    def saved_reference(self):
        self.reference = self.fetch(self.current()["recognition_artifact_id"])
        self.sync()

    def fetch(self, key):
        current = self.studio.snapshot
        if current and key == current.key:
            return current
        return Snapshot.read(self.store, self.pid, key)

    def record_snapshot(self, reference=False):
        if "turn" in self.record:
            turn = self.record["turn"]
            return turn.reference if reference else turn.current
        key = self.output["reference_artifact_id" if reference else "current_artifact_id"]
        return self.fetch(key) if key else None

    @guarded
    def open_saved(self):
        self.studio.open_snapshot(self.fetch(self.current()["recognition_artifact_id"]))

    @guarded
    def resume_record(self):
        current, other = self.record_snapshot(), self.record_snapshot(True)
        self.studio.open_snapshot(current, other)

    @guarded
    def locate(self, item):
        cite = item.data(Qt.UserRole)
        snap = self.record_snapshot(cite["scope"] == "reference")
        if (not snap or snap.key != cite["artifact_id"] or
                cite.get("part_sha256", snap.result["part_sha256"]) != snap.result["part_sha256"]):
            raise ValueError("证据与识别快照不匹配。")
        self.studio.locate(snap, cite)

    def draft_head(self, snap):
        if not self.store or not self.pid:
            return None
        part = next((p for p in self.parts.values() if p["filename"] == snap.name and
                     p["part_sha256"] == snap.result["part_sha256"]), None)
        return self.store.current_draft(part["id"], project_id=self.pid) if part else None

    @guarded
    def ask(self):
        if self.active or not self.send.isEnabled():
            return
        self.studio.notice.hide()
        text = self.question.text().strip()
        if not text:
            raise ValueError("请输入问题，或选择常用问题。")
        snap = self.studio.snapshot
        inputs = dict(question=text, selected_face_ids=self.studio.selected_faces() if self.selection.isChecked() else [])
        other = self.reference if self.reference and self.reference.key != snap.key else None
        if self.ollama.isChecked():
            planner = OllamaPlanner(self.model.text().strip(), self.port.value())
            inputs.update(model=planner.model, port=planner.port)
            self.studio.settings.setValue("agent/model", planner.model)
            self.studio.settings.setValue("agent/port", planner.port)
        self.active = Inquiry(snap, other, inputs, self.records[::-1], self.draft_head(snap))
        self.question.clear()
        self.sync()
        self.studio.task_status("正在分析 " + snap.name)
        self.results = Queue()
        self.timer.start(120)
        Thread(target=self.analyze, args=(self.active, self.results), daemon=True).start()

    @staticmethod
    def analyze(inquiry, results):
        try:
            results.put(inquiry.run())
        except Exception as exc:
            results.put(exc)

    @guarded
    def poll(self):
        if not self.active:
            return
        if self.results.empty():
            title = "正在取消…" if self.active.cancelled else {
                "planning":"解析问题…", "organizing":"核对说明…", "measuring":"测量中…"}.get(self.active.stage, "分析中…")
            self.studio.task_status(title)
            return
        answer = self.results.get_nowait()
        request, self.active = self.active, None
        self.timer.stop()
        self.studio.task_status("")
        if request.cancelled or isinstance(answer, Exception):
            if not self.question.text():
                self.question.setText(request.inputs["question"])
            self.sync()
            if request.cancelled or isinstance(answer, Cancelled):
                self.studio.info.setText("已取消分析")
            else:
                self.studio.warn(str(answer))
            return
        self.pending.append(answer)
        background = request.current is not self.studio.snapshot
        self.refresh_history(background=background)
        if background:
            self.studio.info.setText(request.current.name + " 的回答已加入会话记录")
        self.sync()

    def cancel_job(self):
        if self.active:
            # Detach the private queue. A late local-model response now has no UI consumer.
            self.active.cancelled = True
            self.results.put(Cancelled())
            self.poll()

    def discard(self):
        self.pending.clear()
        self.refresh_history()
        self.sync()

    @guarded
    def save(self):
        if self.active or self.studio.job:
            raise ValueError("请等待分析完成或取消任务后再保存。")
        current = self.studio.snapshot
        if current and current.saved is None and current.result is self.studio.result:
            path = self.studio.step
            if path.is_file() and path.read_bytes() != current.raw:
                raise ValueError("原始 STEP 已更改，请恢复文件或重新识别。")
        self.storage()
        name = (current or self.pending[0].current).name
        title = name[:140] + " · " + C.QDateTime.currentDateTime().toString("MM-dd HH:mm:ss")
        pid, tid = self.store.archive(self.pid, self.tid, self.pending, current, title)
        self.pending.clear()
        self.projects(pid, task=tid)
        self.studio.notice.hide()
        self.sync()
        self.studio.info.setText("已保存到项目  ·  " + self.project.currentText() + " / " + self.task.currentText())
        return True

    @guarded
    def export(self, kind):
        key = self.output[f"report_{kind}_id"]
        payload = self.store.get_artifact(key, project_id=self.pid)["payload"]
        suffix = ".md" if kind == "markdown" else ".json"
        name, _ = W.QFileDialog.getSaveFileName(self, "导出分析报告", "分析报告_" + key[:8] + suffix,
                                               f"分析报告 (*{suffix})")
        if not name:
            return
        path = Path(name)
        if not path.suffix:
            path = path.with_suffix(suffix)
        if (path.suffix.lower() != suffix or path.name.lower().endswith(".draft.json")
                or path.resolve().is_relative_to(self.store.root)
                or self.studio.annotation and path.resolve() == self.studio.annotation.resolve()):
            raise ValueError("请选择工作区外的独立报告文件。")
        text = payload if kind == "markdown" else json.dumps(payload, ensure_ascii=False, indent=2)
        save_atomic(path, text.encode("utf-8"))
        self.status.setText("已导出  ·  " + path.name)

    @guarded
    def review(self):
        if self.active:
            return
        if not self.output.get("proposal_id"):
            self.studio.warn("建议尚未入库，保存完整会话后可审阅。",
                             [("保存到项目", self.save)])
            return
        data = self.suggestion = self.store.get_proposal(self.output["proposal_id"], project_id=self.pid)
        state = {"pending":"待审阅", "approved":"已采纳", "rejected":"已拒绝"}[data["status"]]
        self.decision_title.setText("建议复核  /  " + state)
        self.version.hide()
        self.restore.hide()
        self.approve.setVisible(data["status"] == "pending")
        self.decline.setVisible(data["status"] == "pending")
        self.diff.setPlainText(patch_text(data["draft"]))
        self.pages.setCurrentIndex(2)

    @guarded
    def decide(self, accept):
        data = self.suggestion
        save = self.store.approve_proposal if accept else self.store.reject_proposal
        save(data["id"], data["proposal_sha256"], data["base_draft_id"], project_id=self.pid)
        self.load_project(self.tid)
        self.studio.info.setText("已新增待复核草稿" if accept else "已拒绝建议")

    @guarded
    def versions(self):
        rows = self.revisions = self.store.list_drafts(self.part.currentData(), project_id=self.pid)[::-1]
        self.decision_title.setText("草稿版本  /  " + self.current()["filename"])
        self.version.show()
        self.restore.show()
        self.approve.hide()
        self.decline.hide()
        fill(self.version, [(f"版本 {len(rows)-i}   ·   {r['created_at']}" + ("   当前" if not i else ""), r["id"])
                            for i, r in enumerate(rows)], rows[0]["id"])
        self.version_changed(0)
        self.pages.setCurrentIndex(2)

    def version_changed(self, i):
        if i >= 0:
            self.diff.setPlainText(patch_text(self.revisions[i]["payload"]))
            self.restore.setEnabled(i > 0)

    @guarded
    def restore_version(self):
        self.store.restore_draft(self.version.currentData(), self.revisions[0]["id"], project_id=self.pid)
        self.load_project(self.tid)
        self.studio.info.setText("已追加恢复版本，原记录保留。")

    def shutdown(self):
        self.timer.stop()
        self.cancel_job()
        if self.store:
            self.store.close()
            self.store = None


def patch_text(patch):
    return "\n\n".join(title + "\n" + json.dumps(patch[field], ensure_ascii=False, indent=2)
                       for field, title in (("before", "变更前"), ("after", "建议面集")))
