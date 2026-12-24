"""Native, STEP-bound annotation drafts."""
import json
from pathlib import Path

from PySide6 import QtCore as C, QtWidgets as W
from PySide6.QtCore import Qt

from .view import PALETTE
from .window import button, label, panel, save_atomic, surface


class Draft:
    """One exclusive assignment per face. No predictions are used as labels."""
    def __init__(self, result):
        self.sha = result["part_sha256"]
        self.owners = [row["solid_id"] for row in result["per_face"]]
        self.state = [(-1, -1)] * len(self.owners)
        self.undo, self.redo = [], []
        self.saved = self.state.copy()

    def assign(self, faces, category, group=None):
        faces = sorted(set(faces))
        if not faces or any(type(i) is not int or not 0 <= i < len(self.state) for i in faces):
            raise ValueError("请先选择当前零件的面。")
        if type(category) is not int or not -2 <= category <= 24:
            raise ValueError("类别编号无效。")
        if 0 <= category < 24:
            if group is None:
                group = max(g for g, _ in self.state) + 1
            if type(group) is not int or group < 0:
                raise ValueError("无效的实例编号。")
            members = [i for i, (g, _) in enumerate(self.state) if g == group]
            if any(self.state[i][1] != category for i in members):
                raise ValueError("并入已有实例时必须沿用其类别。")
            owners = {self.owners[i] for i in members + faces}
            if None in owners or len(owners) != 1:
                raise ValueError("一个实例只能包含同一实体的面。")
        else:
            group = -1
        changed = self.state.copy()
        for i in faces:
            changed[i] = group, category
        if changed != self.state:
            self.undo = self.undo[-79:] + [self.state]
            self.redo.clear()
            self.state = changed

    def travel(self, forward):
        source, dest = (self.redo, self.undo) if forward else (self.undo, self.redo)
        if source:
            dest.append(self.state)
            self.state = source.pop()

    def document(self, state=None):
        if state is None:
            state = self.state
        groups = {}
        for i, (group, category) in enumerate(state):
            if group >= 0:
                groups.setdefault(group, dict(instance_id=group, class_id=category, solid_id=self.owners[i],
                                               face_ids=[]))["face_ids"].append(i)
        return dict(part_sha256=self.sha, semantic_labels=[max(-1, c) for _, c in state],
                    instances=list(groups.values()), ignored_face_ids=[i for i, (_, c) in enumerate(state) if c == -2],
                    review_confirmed=False, annotation_status="human_draft_requires_review",
                    source="desktop_manual_v1")

    def restore(self, doc):
        if not isinstance(doc, dict) or doc.get("part_sha256") != self.sha:
            raise ValueError("这份草稿与当前 STEP 内容不匹配。")
        if doc.get("source") != "desktop_manual_v1" or doc.get("review_confirmed") is not False:
            raise ValueError("这里只能继续编辑桌面版人工草稿。正式标注请使用主窗口的参考标注功能。")
        labels = doc["semantic_labels"]
        if (not isinstance(labels, list) or len(labels) != len(self.state)
                or any(type(c) is not int or not -1 <= c <= 24 for c in labels)):
            raise ValueError("逐面标签数量或类别不正确。")
        state = [(-1, 24 if c == 24 else -1) for c in labels]
        for face in doc["ignored_face_ids"]:
            if type(face) is not int or not 0 <= face < len(state) or labels[face] != -1:
                raise ValueError("忽略面编号或类别不正确。")
            state[face] = (-1, -2)
        seen = set()
        for item in doc["instances"]:
            group, cat, solid = item["instance_id"], item["class_id"], item["solid_id"]
            if (type(group) is not int or group < 0 or group in seen or type(solid) is not int
                    or type(cat) is not int or not 0 <= cat < 24):
                raise ValueError("草稿实例编号、类别或实体编号不正确。")
            seen.add(group)
            for face in item["face_ids"]:
                if (type(face) is not int or not 0 <= face < len(state) or self.owners[face] != solid
                        or labels[face] != cat or state[face] != (-1, -1)):
                    raise ValueError("实例面重复或与当前实体不匹配。")
                state[face] = (group, cat)
        if self.document(state) != doc:
            raise ValueError("面集、类别、实体或草稿字段不一致，无法安全载入。")
        self.state = state
        self.undo.clear()
        self.redo.clear()
        self.saved = self.state.copy()


class ReviewPanel(W.QWidget):
    """The main viewport routes clicks here only while the editor is visible."""
    def __init__(self, owner):
        super().__init__()
        self.setObjectName("paper")
        self.studio = owner
        self.view = owner.view
        self.draft = Draft(owner.result)
        self.names = owner.result["desktop_profile"]["classes"]
        self.selected = set()
        self.side, col = panel()
        col.addWidget(label("面列表  /  勾选或点三维面", "strong"))
        self.filter = W.QLineEdit()
        self.filter.setPlaceholderText("查找面号或类别")
        self.filter.setClearButtonEnabled(True)
        col.addWidget(self.filter)
        self.faces = W.QListWidget()
        self.faces.setSelectionMode(W.QAbstractItemView.NoSelection)
        for face in owner.result["per_face"]:
            item = W.QListWidgetItem()
            item.setCheckState(Qt.Unchecked)
            self.faces.addItem(item)
        self.faces.itemChanged.connect(self.check)
        self.filter.textChanged.connect(self.filter_faces)
        col.addWidget(self.faces)
        col.addWidget(button("选择全部未标面", self.remaining))
        col = W.QVBoxLayout(self)
        col.setContentsMargins(12, 10, 12, 12)
        self.status = label("", "sub")
        col.addWidget(self.status)
        top = W.QHBoxLayout()
        top.addWidget(button("读取草稿", self.read))
        top.addWidget(button("保存草稿", self.save, "save", "primary"))
        col.addLayout(top)
        actions = W.QHBoxLayout()
        self.back = button("撤销", lambda: self.history(False))
        self.forward = button("重做", lambda: self.history(True))
        actions.addWidget(self.back)
        actions.addWidget(self.forward)
        col.addLayout(actions)
        self.counter = label("", "title")
        col.addWidget(self.counter)
        self.selection = label("", "muted", True)
        col.addWidget(self.selection)
        row = W.QHBoxLayout()
        row.addWidget(button("清空", lambda: self.select(set())))
        row.addWidget(button("隔离选面", owner.isolate.click))
        col.addLayout(row)
        self.category = W.QComboBox()
        for i, name in enumerate(self.names[:24]):
            self.category.addItem(f"{i:02d}    {name}")
        col.addWidget(self.category)
        col.addWidget(button("新建实例 / 重新分类", lambda: self.apply(self.category.currentIndex()), name="primary"))
        col.addWidget(label("已有实例  ·  单击选中整组", "sub"))
        self.groups = W.QListWidget()
        self.groups.setMinimumHeight(92)
        self.groups.itemClicked.connect(lambda item: self.select(set(item.data(Qt.UserRole)["face_ids"])))
        col.addWidget(self.groups, 1)
        self.merge = button("并入当前列表实例", self.join)
        col.addWidget(self.merge)
        col.addWidget(button("标为毛坯基面", lambda: self.apply(24)))
        bottom = W.QHBoxLayout()
        bottom.addWidget(button("忽略", lambda: self.apply(-2)))
        bottom.addWidget(button("取消归属", lambda: self.apply(-1)))
        col.addLayout(bottom)
        col.addWidget(label("新实例会接收选中面，原实例保留其余面。草稿单独保存，未经复核不参与评分。", "note", True))
        self.refresh()

    @property
    def dirty(self):
        return self.draft.state != self.draft.saved

    def check(self, item):
        i = self.faces.row(item)
        if item.checkState() == Qt.Checked:
            self.selected.add(i)
        else:
            self.selected.discard(i)
        self.display()

    def toggle(self, i):
        if i >= 0:
            self.faces.item(i).setCheckState(Qt.Unchecked if i in self.selected else Qt.Checked)
            self.faces.scrollToItem(self.faces.item(i))

    def select(self, ids):
        with C.QSignalBlocker(self.faces):
            for i in self.selected ^ ids:
                self.faces.item(i).setCheckState(Qt.Checked if i in ids else Qt.Unchecked)
        self.selected = ids
        self.display()

    def remaining(self):
        self.filter.clear()
        self.select({i for i, (_, c) in enumerate(self.draft.state) if c == -1})

    def display(self):
        self.counter.setText(f"已选 {len(self.selected)} 张面")
        self.selection.setText(", ".join(map(str, sorted(self.selected)[:14])) + (" …" if len(self.selected)>14 else "") or "单击三维面或勾选左侧列表")
        if not self.studio.editing:
            return
        self.view.colors = {i: (PALETTE[0] if i in self.selected else PALETTE[1+g%(len(PALETTE)-1)]
                           if g >= 0 else {-1:0xE0E9F5, 24:0x8F9DB2, -2:0xE3A3B8}[c])
                           for i, (g, c) in enumerate(self.draft.state)}
        self.view.selected = set()
        self.view.face = None
        self.view.xray = self.studio.xray.isChecked()
        isolated = self.studio.isolate.isChecked() and bool(self.selected)
        if isolated:
            self.view.colors = {i: PALETTE[0] for i in self.selected}
        reset = isolated or self.view.isolate
        self.view.isolate = isolated
        if reset:
            self.view.set_view()
        self.view.refresh()

    def filter_faces(self):
        query = self.filter.text().strip()
        for i in range(self.faces.count()):
            entry = self.faces.item(i)
            entry.setHidden(str(i) != query if query.isdecimal() else query not in entry.text())

    def refresh(self):
        self.groups.clear()
        for group in self.draft.document()["instances"]:
            item = W.QListWidgetItem(f"#{group['instance_id']}  {self.names[group['class_id']]}   ·  {len(group['face_ids'])} 面")
            item.setData(Qt.UserRole, group)
            self.groups.addItem(item)
        self.merge.setEnabled(self.groups.count() > 0)
        self.back.setEnabled(bool(self.draft.undo))
        self.forward.setEnabled(bool(self.draft.redo))
        left = self.draft.state.count((-1,-1))
        self.status.setText(f"未标 {left} / {len(self.draft.state)}    ·    {self.groups.count()} 个实例")
        with C.QSignalBlocker(self.faces):
            for i, (group, cat) in enumerate(self.draft.state):
                role = {-1:"未标", -2:"忽略"}.get(cat, self.names[cat])
                suffix = f" #{group}" if group >= 0 else ""
                self.faces.item(i).setText(f"面 {i}   {surface(self.studio.result['per_face'][i])}\n{role}{suffix}")
        self.filter_faces()
        self.select(set())

    def join(self):
        entry = self.groups.currentItem()
        if entry:
            group = entry.data(Qt.UserRole)
            self.apply(group["class_id"], group["instance_id"])
        else:
            self.studio.warn("请先点选目标实例，再勾选要加入的面。")

    def apply(self, category, group=None):
        try:
            self.draft.assign(self.selected, category, group)
        except ValueError as err:
            self.studio.warn(str(err))
            return
        self.refresh()

    def history(self, forward):
        self.draft.travel(forward)
        self.refresh()

    def discard(self):
        self.draft.state = self.draft.saved.copy()
        self.draft.undo.clear()
        self.draft.redo.clear()
        self.refresh()

    def save(self):
        filename, _ = W.QFileDialog.getSaveFileName(self, "另存人工草稿", self.studio.step.stem + ".draft.json",
                                                    "人工草稿 (*.draft.json)")
        if not filename:
            return
        target = Path(filename)
        if not target.suffix:
            target = target.with_suffix(".draft.json")
        try:
            if not target.name.lower().endswith(".draft.json") or (self.studio.annotation and
                    target.resolve() == self.studio.annotation.resolve()):
                raise ValueError("请使用独立的 .draft.json 文件。")
            if target.exists():
                prior = Draft(self.studio.result)
                prior.restore(json.loads(target.read_text(encoding="utf-8-sig")))
            save_atomic(target, json.dumps(self.draft.document(), ensure_ascii=False, indent=2).encode("utf-8"))
            self.draft.saved = self.draft.state.copy()
            self.studio.info.setText("已保存人工草稿  ·  " + str(target))
            return True
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.studio.warn("草稿保存失败  ·  " + str(exc))

    def read(self):
        filename, _ = W.QFileDialog.getOpenFileName(self, "打开人工草稿", "", "人工草稿 (*.draft.json)")
        if not filename:
            return
        try:
            draft = Draft(self.studio.result)
            draft.restore(json.loads(Path(filename).read_text(encoding="utf-8-sig")))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.studio.warn("读取失败  ·  " + str(exc))
            return

        def load():
            self.draft = draft
            self.refresh()

        self.studio.protect_draft(load)
