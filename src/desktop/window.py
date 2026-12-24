"""Native machining feature workbench."""
from pathlib import Path
import json
import sys
import time

from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from PySide6.QtCore import Qt
from PySide6.QtSvg import QSvgRenderer

from .session import Snapshot
from .engine import SAMPLES, MODES, ROOT, command
from .view import Mesh, PALETTE, VIEWS, Viewport

SOURCES = {"query": "识别实例", "geometry": "孔候选", "external": "外牙形", "truth": "参考标注", "faces": "全部面"}
FAMILY_FILTERS = {"": "全部候选", "hole": "孔", "slot": "槽", "pocket": "型腔", "step": "台阶",
                  "chamfer": "倒角", "round": "圆角"}
FAMILY_COLORS = {"hole": 0x2563EB, "slot": 0x009F89, "pocket": 0xE9831B,
                 "step": 0x8B51E6, "chamfer": 0xDC3F72, "round": 0x55A12B}
PROFILE_FLAGS = {"weak_membership": "面归属支持偏低", "low_support": "类别支持偏低",
                 "disagreement": "网络判断有分歧", "close_votes": "前两类接近",
                 "no_query_capacity": "实例位置不足", "conflict": "面集冲突，保留原分组"}
SURFACES = ["平面", "圆柱面", "圆锥面", "球面", "环面", "B 样条面", "贝塞尔面", "旋转面", "拉伸面", "偏置面"]
DIMENSIONS = {"diameter_mm":"直径", "depth_mm":"深度", "counterbore_diameter_mm":"扩孔直径",
              "counterbore_depth_mm":"扩孔深度", "slot_length_mm":"槽长", "major_diameter_mm":"大径",
              "minor_diameter_mm":"小径", "pitch_mm":"螺距", "axis_offset_mm":"轴线偏移"}
RELATIONS = {"face_overlap":"面集重叠", "intersects":"相交", "opens_into":"开口相通",
             "connected_blind_branch":"盲支路", "coaxial_fastener_clearance":"同轴间隙",
             "possible_mating_thread":"疑似配合"}
ICONS = {
    "open": "M2 19V5h8l2 3h9v3M2 19l3-8h17l-3 8z",
    "save": "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
    "shot": "M3 7h5l2-3h4l2 3h5v13H3z M16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
    "go": "M5 6a9 9 0 1 1-1 10M5 2v5h5",
    "fit": "M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6 M8 8h8v8H8z",
    "eye": "M2 12Q12-3 22 12Q12 27 2 12Z M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
    "cube": "M12 2l9 5v10l-9 5-9-5V7z M3 7l9 5 9-5M12 12v10",
    "cut": "M3 5h18v14H3zM15 2 9 22M4 8l3-3m-3 9 8-9M9 15l-4 4",
    "help": "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M9 9c0-4 6-4 6 0 0 3-3 2-3 5m0 3v.2",
    "tag": "M3 3h8l10 10-8 8L3 11z M8 8h.1",
}
STYLE = """
QWidget {color:#192f4e; font: 13px "Microsoft YaHei UI"; outline:none}
QMainWindow, #root {background:#e5eaf2}
#bar {background:#172a49} #bar QLabel {color:white}
#brand {font: bold 18px "Segoe UI"} #bar #subtitle {color:#c1d0e7; font-size:14px}
#panel, QScrollArea, #paper, QStatusBar {background:white; border:none}
#title {font-size:16px;font-weight:600} #sub {font-weight:600;color:#617592}
#muted {color:#697e9d; font-size:12px} #strong {font-weight:600}
#accent {color:#1854d7;font-weight:600}
#note {background:#eff5ff;color:#335585;padding:10px;border-radius:6px}
#warning {background:#fff3dc;color:#945119;padding:10px;border-radius:6px}
#rule {background:#e6ecf4}
QPushButton, QComboBox, QLineEdit {border:1px solid #d6dfec; border-radius:6px;
  padding:6px 10px; background:white; min-height:18px}
QPushButton:hover, QComboBox:hover, QLineEdit:focus {border-color:#6394f2;background:#f7faff}
QPushButton:checked, #pill {background:#e7efff;border:1px solid #afc8ff;color:#154cbf;font-weight:600}
#primary {background:#255de3;border-color:#255de3;color:white;font-weight:600;padding:7px 15px}
#primary:hover {background:#1747c7}
#primary:disabled, QPushButton:disabled, QComboBox:disabled {color:#94a3ba;background:#f0f3f8;border-color:#e4e9f1}
#bar QComboBox {background:#283e60; color:white; border-color:#4b6080}
#bar QComboBox:disabled {color:#aac0df}
QComboBox QAbstractItemView, QMenu {background:white;color:#1b365e;selection-background-color:#eaf2ff;
 selection-color:#144fcd;border:1px solid #ced8e7;padding:5px}
QMenu::item {padding:8px 18px} QMenu::item:selected {background:#eaf2ff}
QTabBar::tab {padding:9px 5px;color:#627695;border-bottom:2px solid #e8eef5}
QTabBar::tab:selected {font-weight:600;color:#225de1;border-bottom:2px solid #225de1}
QListWidget {background:white;border:none;outline:0}
QListWidget::item {border-radius:6px;padding:8px;margin:2px}
QListWidget::item:hover {background:#f2f6fd}
QListWidget::item:selected {background:#e5eeff;color:#164cb8}
QSplitter::handle {background:#dce4ef}
QScrollBar:vertical {width:9px;background:transparent}
QScrollBar::handle:vertical {background:#c9d5e6;border-radius:4px;min-height:20px}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {height:0}
QProgressBar {background:#cedefc;border:none} QProgressBar::chunk {background:#235ee9}
QToolTip {background:#142c4e;color:white;border:0;padding:5px}
"""


def icon(name, color="#395677"):
    data = (f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">'
            f'<path d="{ICONS[name]}" stroke="{color}" stroke-width="1.85" fill="none" '
            'stroke-linecap="round" stroke-linejoin="round"/></svg>')
    svg = QSvgRenderer(data.encode())
    pix = G.QPixmap(40, 40)
    pix.fill(Qt.transparent)
    with G.QPainter(pix) as painter:
        svg.render(painter)
    return G.QIcon(pix)


def label(text="", name="", wrap=False):
    item = W.QLabel(str(text))
    item.setTextFormat(Qt.PlainText)
    item.setObjectName(name)
    item.setWordWrap(wrap)
    item.setMinimumWidth(0)
    return item


def button(text, fn, glyph=None, name="", tip=None):
    item = W.QPushButton(text)
    item.setCursor(Qt.PointingHandCursor)
    item.setObjectName(name)
    if glyph:
        item.setIcon(icon(glyph, "white" if name == "primary" else "#395677"))
        item.setIconSize(C.QSize(17, 17))
    if tip:
        item.setToolTip(tip)
    if fn:
        item.clicked.connect(lambda: fn())
    return item


def panel(horizontal=False, margins=(14, 12, 14, 12), spacing=8, name="panel"):
    widget = W.QWidget()
    widget.setObjectName(name)
    layout = (W.QHBoxLayout if horizontal else W.QVBoxLayout)(widget)
    layout.setContentsMargins(*margins)
    layout.setSpacing(spacing)
    return widget, layout


def rule(layout):
    line = label("", "rule")
    line.setFixedHeight(1)
    layout.addWidget(line)


def surface(face):
    i = face.get("surface_type", -1)
    return SURFACES[i] if 0 <= i < len(SURFACES) else "其他曲面"


def score_text(score):
    return ">99.99%" if .99995 <= score < 1 else f"{score:.2%}"


class Filename(W.QLabel):
    """Keep both ends of a long STEP name visible in a narrow pane."""
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.toolTip():
            self.show_name(Path(self.toolTip()))

    def show_name(self, path):
        self.setToolTip(str(path))
        self.setText(self.fontMetrics().elidedText(path.name, Qt.ElideMiddle, self.width()-4))


def save_atomic(path, data):
    output = C.QSaveFile(str(path))
    if not output.open(C.QIODevice.WriteOnly) or output.write(data) != len(data) or not output.commit():
        raise OSError(output.errorString())


def scroll(widget):
    area = W.QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(widget)
    area.setFrameShape(W.QFrame.NoFrame)
    return area


class Studio(W.QMainWindow):
    def __init__(self, workspace_root=None):
        super().__init__()
        self.setWindowTitle("B-Rep Studio  ·  加工特征识别")
        self.setStyleSheet(STYLE)
        self.setAcceptDrops(True)
        self.step = self.result = self.annotation = self.job = None
        self.rows, self.sources = {}, []
        self.feature = self.face = None
        self.candidate_group = None
        self.contact_group = None
        self.snapshot = self.preview = self.editor = None
        self.editing = False
        self.editor_pose = None
        self.workspace_root = workspace_root
        self.tab = "inspector"
        self.last_width = 364
        self.closing = False
        self.verify = False
        self.settings = C.QSettings()
        root, stack = panel(False, (0,0,0,0), 1, "root")
        self.setCentralWidget(root)
        self.header(stack)
        self.split = W.QSplitter()
        self.split.setChildrenCollapsible(False)
        self.split.setHandleWidth(1)
        self.notice = W.QWidget()
        self.notice.setObjectName("warning")
        self.notice_row = W.QHBoxLayout(self.notice)
        self.notice_row.setContentsMargins(12, 5, 12, 5)
        self.notice.hide()
        stack.addWidget(self.notice)
        self.left = W.QStackedWidget()
        self.left.setMinimumWidth(208)
        self.left.setMaximumWidth(420)
        self.left.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.features_page = self.sidebar()
        self.left.addWidget(self.features_page)
        self.split.addWidget(self.left)
        self.split.addWidget(self.scene())
        self.build_panels()
        self.split.addWidget(self.right)
        self.split.setSizes([240, 705, 340])
        self.split.setStretchFactor(1, 1)
        stack.addWidget(self.split, 1)
        self.busy = W.QProgressBar()
        self.busy.setFixedHeight(3)
        self.busy.setRange(0, 0)
        self.busy.setTextVisible(False)
        self.busy.hide()
        stack.addWidget(self.busy)
        foot, line = panel(True, (16,6,16,6))
        self.info = label("就绪", "muted")
        self.info.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        line.addWidget(self.info, 1)
        self.run_info = label("本地计算", "muted")
        self.agent_progress = label("", "accent")
        self.agent_progress.setMaximumWidth(285)
        self.agent_cancel = button("取消分析", self.agent.cancel_job)
        line.addWidget(self.agent_progress)
        line.addWidget(self.agent_cancel)
        self.task_status("")
        line.addWidget(self.run_info)
        stack.addWidget(foot)
        self.timer = C.QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.tick)
        for key, fn in [("Ctrl+O", self.choose), ("Ctrl+S", self.save_shortcut), ("F5", self.rerun),
                        ("Esc", self.escape), ("F1", self.help)]:
            G.QShortcut(G.QKeySequence(key), self, activated=fn)
        self.controls()
        screen = self.screen().availableGeometry()
        self.resize(min(1450, screen.width()-40), min(920, screen.height()-65))

    def keyPressEvent(self, event):
        focus = W.QApplication.focusWidget()
        if not isinstance(focus, (W.QLineEdit, W.QPlainTextEdit, W.QAbstractSpinBox)):
            if event.key() == Qt.Key_F and not event.modifiers():
                self.fit()
                return
            if self.editing and event.modifiers() == Qt.ControlModifier and event.key() in (Qt.Key_Z, Qt.Key_Y):
                self.editor.history(event.key() == Qt.Key_Y)
                return
        super().keyPressEvent(event)

    def build_panels(self):
        from .workspace import AgentPanel
        self.right, col = panel(False, (0, 0, 0, 0), 0)
        self.right.setMinimumWidth(280)
        self.right.setMaximumWidth(650)
        self.right.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        head, row = panel(True, (8, 4, 8, 4), 3)
        self.panel_buttons = {}
        for name, title in [("inspector", "属性"), ("agent", "Agent"), ("evidence", "证据"), ("review", "标注")]:
            btn = button(title, lambda n=name: self.open_panel(n))
            btn.setCheckable(True)
            self.panel_buttons[name] = btn
            row.addWidget(btn, 1)
        row.addWidget(button("›", self.collapse, tip="收起右侧面板"))
        col.addWidget(head)
        rule(col)
        self.deck = W.QStackedWidget()
        self.deck.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        col.addWidget(self.deck, 1)
        self.agent = AgentPanel(self, self.workspace_root)
        self.library_page = scroll(self.agent.library)
        self.left.addWidget(self.library_page)
        self.raw = W.QPlainTextEdit()
        self.raw.setReadOnly(True)
        self.manual = W.QPlainTextEdit()
        self.manual.setReadOnly(True)
        self.panes = dict(inspector=self.inspector(), agent=self.agent,
                          evidence=self.raw, help=self.manual)
        for widget in self.panes.values():
            self.deck.addWidget(widget)
        self.panel_buttons["inspector"].setChecked(True)

    def open_panel(self, name):
        if self.preview and name != "agent":
            self.return_from_preview()
        if name == "review" and not self.edit_btn.isEnabled():
            return
        if name == "review" and self.editor is None:
            from .review import ReviewPanel
            self.editor = ReviewPanel(self)
            self.left.addWidget(self.editor.side)
            self.panes["review"] = scroll(self.editor)
            self.deck.addWidget(self.panes["review"])
        was_editing = self.editing
        if was_editing and name != "review":
            self.editor_pose = self.view.capture()
        self.editing = name == "review"
        self.tab = name
        if self.editing:
            self.left.setCurrentWidget(self.editor.side)
            self.editor.display()
            if not was_editing and self.editor_pose and self.editor_pose["isolate"] == self.view.isolate:
                self.view.restore_pose(self.editor_pose)
                self.view.refresh()
        elif name != "agent" or self.left.currentWidget() != self.library_page:
            self.left.setCurrentWidget(self.features_page)
        if was_editing and not self.editing:
            self.view.colors = self.browse_colors
            self.display()
        if self.editing and not was_editing:
            self.browse_colors = self.browser_colors()
        self.agent.library_btn.setChecked(self.left.currentWidget() == self.library_page)
        if name == "agent":
            self.agent.sync()
        elif name == "evidence":
            self.fill_evidence()
        for k, btn in self.panel_buttons.items():
            btn.setChecked(name == k)
        self.workspace_btn.setChecked(name == "agent")
        self.edit_btn.setChecked(self.editing)
        self.deck.setCurrentWidget(self.panes[name])
        sizes = self.split.sizes()
        width = self.last_width if self.right.isHidden() else sizes[2]
        self.right.show()
        self.expand.hide()
        if name in ("agent", "review"):
            width = max(355, width)
        width = min(width, max(280, self.split.width()-sizes[0]-354))
        self.split.setSizes([sizes[0], max(280, sum(sizes)-sizes[0]-width), width])

    def browser_colors(self):
        if self.is_candidate_layer():
            return self.candidate_colors.copy()
        return {} if self.source == "faces" else {f: PALETTE[i % len(PALETTE)]
                                                 for i, r in enumerate(self.data) for f in r["face_ids"]}

    def collapse(self):
        self.last_width = self.split.sizes()[2]
        if self.editing:
            self.open_panel("inspector")
        self.right.hide()
        self.expand.show()
        self.workspace_btn.setChecked(False)

    def task_status(self, text):
        self.agent_progress.setText(text)
        self.agent_cancel.setVisible(bool(text))
        self.agent_progress.setVisible(bool(text))

    def selected_faces(self):
        if self.contact_group is not None:
            return sorted(self.contact_group["faces"])
        if self.candidate_group is not None:
            return sorted(self.candidate_group)
        if self.face is not None:
            return [self.face]
        return sorted(self.feature["face_ids"]) if self.feature else []

    def save_shortcut(self):
        if self.editing:
            self.editor.save()
        elif not self.preview:
            self.export()

    def warn(self, message, actions=(), cancel_text="知道了"):
        while self.notice_row.count():
            widget = self.notice_row.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        note = label(message, "", True)
        note.setToolTip(message)
        self.notice_row.addWidget(note, 1)

        def choose(fn):
            self.notice.hide()
            fn()

        for title, fn in actions:
            self.notice_row.addWidget(button(title, lambda f=fn: choose(f)))
        self.notice_row.addWidget(button(cancel_text, self.notice.hide))
        self.notice.show()

    def protect_draft(self, action):
        if not self.editor or not self.editor.dirty:
            action()
            return
        editor = self.editor
        self.warn("人工标注尚未保存。", [
            ("保存草稿并继续", lambda: editor.save() and action()),
            ("放弃修改", lambda: (editor.discard(), action()))], "取消")

    def protect(self, action, closing=False):
        if closing and self.agent.active:
            self.warn("Agent 仍在运行，请等待完成或取消后再继续。", [("取消分析", self.agent.cancel_job)])
            return

        def next_step():
            if not self.agent.pending:
                action()
                return
            options = [("保存到项目", lambda: self.agent.save() and action()),
                       ("放弃会话", lambda: (self.agent.discard(), action()))]
            if not closing:
                options.insert(0, ("保留会话", action))
            self.warn(f"有 {len(self.agent.pending)} 条问答未保存。", options, "取消")

        self.notice.hide()
        self.protect_draft(next_step)

    def header(self, parent):
        bar, line = panel(True, (18, 11, 18, 11), 12, "bar")
        mark = label()
        mark.setPixmap(W.QApplication.windowIcon().pixmap(34, 34))
        line.addWidget(mark)
        line.addWidget(label("B-Rep Studio", "brand"))
        self.subtitle = label("  /   加工特征识别", "subtitle")
        line.addWidget(self.subtitle)
        line.addStretch()
        self.workspace_btn = button("Agent 工作区", self.workspace)
        self.edit_btn = button("人工标注", self.edit_labels)
        self.workspace_btn.setCheckable(True)
        self.edit_btn.setCheckable(True)
        line.addWidget(self.workspace_btn)
        line.addWidget(self.edit_btn)
        line.addSpacing(8)
        line.addWidget(label("识别方案"))
        self.mode = W.QComboBox()
        for key, (title, file, _) in MODES.items():
            self.mode.addItem(title, key)
            if file and (not (ROOT / file).exists() or
                         key=="profiles" and not (ROOT / MODES["plate"][1]).is_file()):
                self.mode.model().item(self.mode.count()-1).setEnabled(False)
        if not self.mode.model().item(0).isEnabled():
            self.mode.setCurrentIndex(self.mode.findData("hole"))
        self.mode.setToolTip("切换后点击重新识别。轮廓复判逐实体判断面归属。单实体轴向板件的实例数超过查询容量时自动切换到板件网络。")
        line.addWidget(self.mode)
        self.device = W.QComboBox()
        self.device.addItem("CPU", "cpu")
        self.device.addItem("CUDA", "cuda")
        line.addWidget(self.device)
        parent.addWidget(bar)
        tools, row = panel(True, (16, 10, 16, 10))
        self.open_btn = button("打开 STEP", self.choose, "open", "primary", "Ctrl + O")
        self.samples = button("示例", None)
        menu = W.QMenu(self.samples)
        for name, title in [("part_033.step","阶梯孔"), ("part_000.step","多特征零件"), ("part_005.step","孔特征")]:
            menu.addAction(f"{title}   ·   {name}", lambda checked=False, n=name: self.run(SAMPLES / n))
        plate_sample = ROOT / "data/VP-01/VP-01.step"
        if plate_sample.is_file() and (ROOT / MODES["plate"][1]).is_file():
            def open_plate_sample():
                self.mode.setCurrentIndex(self.mode.findData("plate"))
                self.run(plate_sample)
            menu.addSeparator()
            menu.addAction("轴向板件 · 六工位 VP-01", open_plate_sample)
            if (ROOT / MODES["profiles"][1]).is_file():
                def open_auto_sample():
                    self.mode.setCurrentIndex(self.mode.findData("profiles"))
                    self.run(plate_sample)
                menu.addAction("轮廓复判 · 自动识别 VP-01", open_auto_sample)
        self.samples.setMenu(menu)
        self.recent = button("最近打开", None)
        recent_menu = W.QMenu(self.recent)
        recent_menu.aboutToShow.connect(self.recent_menu)
        self.recent.setMenu(recent_menu)
        self.run_btn = button("重新识别", self.rerun, "go", tip="F5")
        self.cancel = button("取消", self.stop)
        self.gt_btn = button("参考标注", self.ground_truth, "tag", tip="载入人工标注 JSON 并重新识别")
        self.diagnostics = W.QCheckBox("面诊断")
        self.diagnostics.setToolTip("下次识别时附加面图、局部采样和网络门控。大零件可能需要较多内存。")
        self.diagnostics.toggled.connect(self.controls)
        self.save_btn = button("导出 JSON", self.export, "save", tip="保存当前结果与语义图   Ctrl + S")
        self.shot_btn = button("截图", self.screenshot, "shot", tip="保存三维视区为 PNG")
        self.mode.currentIndexChanged.connect(self.controls)
        self.device.currentIndexChanged.connect(self.controls)
        for item in [self.open_btn, self.samples, self.recent, self.run_btn, self.cancel, self.gt_btn]:
            row.addWidget(item)
        row.addWidget(self.diagnostics)
        row.addStretch()
        row.addWidget(self.shot_btn)
        row.addWidget(self.save_btn)
        self.help_btn = button("帮助", self.help, "help", tip="F1")
        row.addWidget(self.help_btn)
        parent.addWidget(tools)

    def sidebar(self):
        side, col = panel()
        side.setMinimumWidth(216)
        side.setMaximumWidth(420)
        self.filename = Filename("未打开零件")
        self.filename.setObjectName("title")
        self.filename.setTextFormat(Qt.PlainText)
        self.filename.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        col.addWidget(self.filename)
        self.tally = label("STEP  /  STP", "muted")
        col.addWidget(self.tally)
        self.tabs = W.QTabBar()
        self.tabs.setDrawBase(False)
        self.tabs.setExpanding(True)
        self.tabs.currentChanged.connect(self.switch)
        self.tabs.tabBarClicked.connect(self.rehighlight_tab)
        col.addWidget(self.tabs)
        self.search = W.QLineEdit()
        self.search.setPlaceholderText("筛选名称或面号")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.filter)
        col.addWidget(self.search)
        self.family_filter = W.QComboBox()
        for value, name in FAMILY_FILTERS.items():
            self.family_filter.addItem(name, value)
        self.family_filter.currentIndexChanged.connect(self.choose_family)
        self.family_filter.activated.connect(self.repeat_family)
        self.family_filter.hide()
        self.group_btn = button("高亮本组", self.highlight_candidates, tip="重新高亮列表中的全部加工候选")
        self.group_btn.hide()
        self.family_bar, family_row = panel(True, (0,0,0,0), 6)
        family_row.addWidget(self.family_filter, 1)
        family_row.addWidget(self.group_btn)
        self.family_bar.hide()
        col.addWidget(self.family_bar)
        self.items = W.QListWidget()
        self.items.setIconSize(C.QSize(18,18))
        self.items.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.items.setSpacing(1)
        self.items.currentRowChanged.connect(self.select_row)
        col.addWidget(self.items, 1)
        self.count = label("暂无结果", "muted")
        col.addWidget(self.count)
        return side

    def scene(self):
        center, col = panel(False, (0,0,0,0), 0)
        tools, row = panel(True, (10,9,10,9), 5)
        self.view = Viewport()
        self.view.picked.connect(self.click_face)
        self.view.hovered.connect(self.hover)
        self.angle = W.QComboBox()
        self.angle.addItems(list(VIEWS))
        self.angle.activated.connect(lambda i: self.view.set_view(self.angle.itemText(i)))
        row.addWidget(self.angle)
        row.addWidget(button("适配", self.fit, "fit"))
        row.addStretch()
        self.xray = button("透视", self.display, "eye", tip="淡化基体，优先显示特征")
        self.isolate = button("隔离", self.display, "cube", tip="只显示选中实例或当前来源的全部特征")
        self.cut = button("剖切", self.slice, "cut")
        for item in [self.xray, self.isolate, self.cut]:
            item.setCheckable(True)
            row.addWidget(item)
        self.expand = button("‹", lambda: self.open_panel(self.tab), tip="展开右侧面板")
        self.expand.hide()
        row.addWidget(self.expand)
        col.addWidget(tools)
        self.preview_bar, row = panel(True, (8, 3, 8, 3))
        self.preview_name = label("", "accent")
        self.preview_name.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        row.addWidget(self.preview_name, 1)
        self.return_btn = button("返回原件", self.return_from_preview, name="primary")
        row.addWidget(self.return_btn)
        col.addWidget(self.preview_bar)
        self.preview_bar.hide()
        self.slice_bar, row = panel(True, (12,2,12,8))
        self.axis = W.QComboBox()
        self.axis.addItems(["X 轴", "Y 轴", "Z 轴"])
        self.axis.currentIndexChanged.connect(self.slice)
        self.slider = W.QSlider(Qt.Horizontal)
        self.slider.setRange(0,1000)
        self.slider.setValue(500)
        self.slider.valueChanged.connect(self.slice)
        row.addWidget(self.axis)
        row.addWidget(self.slider)
        self.slice_bar.hide()
        col.addWidget(self.slice_bar)
        col.addWidget(self.view, 1)
        foot, row = panel(True, (12,9,12,9))
        self.hint = label("左键旋转  ·  右键平移  ·  滚轮缩放  ·  单击选面", "muted")
        self.hint.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.zoom = label("100%", "muted")
        self.view.zoomChanged.connect(lambda value: self.zoom.setText(f"{value}%"))
        row.addWidget(self.hint, 1)
        row.addWidget(self.zoom)
        col.addWidget(foot)
        return center

    def inspector(self):
        box, col = panel(False, (0, 0, 0, 0), 0)
        box.setMinimumWidth(250)
        head, row = panel(True, (15,14,15,12))
        row.addWidget(label("检查器", "title"))
        row.addStretch()
        row.addWidget(button("清除选择", lambda: self.pick(-1)))
        col.addWidget(head)
        rule(col)
        self.detail = W.QScrollArea()
        self.detail.setWidgetResizable(True)
        self.detail.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        col.addWidget(self.detail, 1)
        rule(col)
        actions, row = panel(True)
        self.inspect_btn = button("查看证据", self.evidence)
        self.query_btn = button("语义查询", self.queries)
        row.addWidget(self.inspect_btn)
        row.addWidget(self.query_btn)
        col.addWidget(actions)
        return box

    def start(self, args):
        self.verify = args == ["--verify"]
        profiles = self.mode.findData("profiles")
        if args[:1] == ["--baseline"]:
            args = args[1:]
        elif profiles >= 0 and self.mode.model().item(profiles).isEnabled():
            self.mode.setCurrentIndex(profiles)
        if self.verify:
            self.test_folder = C.QTemporaryDir()
            self.settings = C.QSettings(self.test_folder.path() + "/ui.ini", C.QSettings.IniFormat)
            self.agent.root = Path(self.test_folder.path()) / "project"
            C.QTimer.singleShot(120000, lambda: W.QApplication.exit(9))
        path = Path(args[0]).resolve() if args and not self.verify else SAMPLES / "part_033.step"
        C.QTimer.singleShot(0, lambda: self.run(path))

    def controls(self):
        idle = self.job is None
        cpu_only = self.mode.currentData() in ("hole","plate")
        for widget in [self.open_btn, self.recent, self.samples, self.mode, self.diagnostics]:
            widget.setEnabled(idle)
        self.device.setEnabled(idle and not cpu_only)
        self.cancel.setVisible(not idle)
        self.busy.setVisible(not idle)
        self.run_btn.setVisible(idle)
        self.run_btn.setEnabled(idle and bool(self.result))
        auto_plate = (self.mode.currentData()=="profiles" and self.result and
                      self.result["model_variant"]=="plate")
        self.gt_btn.setEnabled(idle and bool(self.result) and not cpu_only and not auto_plate)
        self.workspace_btn.setEnabled(True)
        self.edit_btn.setEnabled(idle and bool(self.result) and self.result["model_variant"] == "unified")
        for widget in [self.save_btn, self.shot_btn, self.query_btn, self.inspect_btn]:
            widget.setEnabled(idle and bool(self.result))
        for widget in [self.search, self.xray, self.isolate, self.cut]:
            widget.setEnabled(bool(self.result))
        self.panel_buttons["evidence"].setEnabled(bool(self.result))
        self.left.setEnabled(not self.preview)
        self.panel_buttons["review"].setEnabled(self.edit_btn.isEnabled() and not self.preview)
        if self.preview:
            for btn in (self.edit_btn, self.run_btn, self.save_btn, self.gt_btn, self.shot_btn, self.mode,
                        self.device, self.diagnostics, self.open_btn, self.recent, self.samples):
                btn.setEnabled(False)
        self.agent.sync()
        if self.result and idle:
            current = self.result["desktop_profile"]["mode"]
            changed = current != self.mode.currentData() or (not cpu_only and self.result["device"] != self.device.currentData())
            changed |= self.diagnostics.isChecked() != ("diagnostics" in self.result)
            self.info.setText("方案已切换，点击「重新识别」更新当前结果" if changed else str(self.step))

    def choose(self):
        if self.job or self.preview:
            return
        path, _ = W.QFileDialog.getOpenFileName(self, "打开 STEP 零件", self.settings.value("dir", ""),
                                                 "STEP 文件 (*.step *.stp *.STEP *.STP)")
        if path:
            self.run(Path(path))

    def recent_menu(self):
        menu = self.recent.menu()
        menu.clear()
        for path in self.settings.value("recent", [], type=list):
            menu.addAction(path, lambda checked=False, p=path: self.run(Path(p)))
        if menu.isEmpty():
            menu.addAction("暂无历史文件").setEnabled(False)

    def ground_truth(self):
        if self.annotation:
            self.run(self.step)
            return
        path, _ = W.QFileDialog.getOpenFileName(self, "载入当前 STEP 的参考标注", str(self.step.parent), "JSON (*.json)")
        if path:
            self.run(self.step, Path(path))

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if not self.job and len(urls) == 1 and urls[0].isLocalFile() and Path(urls[0].toLocalFile()).suffix.lower() in (".stp", ".step"):
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.run(Path(event.mimeData().urls()[0].toLocalFile()))
        event.acceptProposedAction()

    def rerun(self):
        if self.step:
            self.run(self.step, None if self.mode.currentData() in ("hole","plate") else self.annotation)

    def run(self, path, annotation=None):
        if self.job or self.preview:
            return
        self.protect(lambda: self.start_job(path, annotation))

    def start_job(self, path, annotation):
        if self.job or self.preview:
            return
        self.notice.hide()
        self.temp = C.QTemporaryDir()
        if not self.temp.isValid():
            self.problem("无法创建临时目录", self.temp.errorString())
            return
        self.pending = (path, annotation)
        if self.editing:
            self.open_panel("inspector")
        self.cancelled = False
        mode = self.mode.currentData()
        self.start_time = time.monotonic()
        self.job = C.QProcess(self)
        self.job.setProcessChannelMode(C.QProcess.MergedChannels)
        self.job.finished.connect(self.finished)
        self.job.errorOccurred.connect(self.process_error)
        self.controls()
        self.tick()
        self.timer.start()
        self.job.start(sys.executable, command(self.temp.path(), path, mode, self.device.currentData(),
                                                annotation, self.diagnostics.isChecked()))

    def tick(self):
        name = self.pending[0].name
        self.info.setText(f"正在识别   {name}     {time.monotonic()-self.start_time:.1f} s")
        if not self.result:
            self.view.caption = f"正在加载识别引擎与零件   ·   {name}"
            self.view.update()

    def process_error(self, error):
        if error == C.QProcess.FailedToStart:
            self.finished(-1, None)

    def stop(self):
        if self.job:
            self.cancelled = True
            self.job.kill()

    def escape(self):
        if self.notice.isVisible():
            self.notice.hide()
        elif self.preview:
            self.return_from_preview()
        elif self.job:
            self.stop()
        elif self.editing:
            self.editor.select(set())
        elif self.tab == "agent":
            self.agent.chat()
        else:
            self.pick(-1)

    def closeEvent(self, event):
        if self.job:
            self.stop()
            if self.job:
                self.job.waitForFinished(3000)
            if self.job:
                event.ignore()
                return
        if not self.closing and (self.agent.active or self.agent.pending or self.editor and self.editor.dirty):
            event.ignore()
            self.protect(self.finish_close, closing=True)
            return
        self.agent.shutdown()
        event.accept()

    def finish_close(self):
        self.closing = True
        self.close()

    def problem(self, message, detail=""):
        if self.verify:
            W.QApplication.exit(3)
            return
        def details():
            self.manual.setPlainText(message + "\n\n" + detail)
            self.open_panel("help")
        self.warn(message[:200], [("错误详情", details)] if detail else ())

    def finished(self, code, status):
        self.timer.stop()
        job, self.job = self.job, None
        folder = Path(self.temp.path())
        job.deleteLater()
        self.view.caption = "打开 STEP 零件，或将文件拖入窗口"
        self.view.update()
        issue = None
        try:
            if self.cancelled:
                return
            if code != 0 or status != C.QProcess.NormalExit:
                if (folder / "error.json").exists():
                    issue = json.loads((folder / "error.json").read_text(encoding="utf-8"))
                else:
                    log = bytes(job.readAll()).decode("utf-8", "replace")
                    issue = (f"识别进程退出（{code}）。请检查 STEP、模型和运行库。", log or job.errorString())
                return
            result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            mesh = Mesh(result["mesh"])
            self.present(result, mesh)
        except Exception as exc:
            import traceback
            issue = (f"无法载入识别结果。{exc}", traceback.format_exc())
        finally:
            self.temp.remove()
            self.controls()
            if self.cancelled:
                self.info.setText("已取消，保留原结果" if self.result else "已取消")
            if issue:
                self.info.setText("识别失败，保留原结果" if self.result else "识别失败")
                self.problem(*issue)
        if self.verify:
            C.QTimer.singleShot(100, self.verify_run)

    def verify_run(self):
        try:
            from .check import verify
            self.verify = False
            verify(self)
        except Exception:
            if sys.stderr:
                import traceback
                traceback.print_exc()
            W.QApplication.exit(4)
        else:
            W.QApplication.exit(0)
        finally:
            self.agent.shutdown()

    def present(self, result, mesh, snapshot=None):
        snapshot = snapshot or Snapshot(self.pending[0].name, self.pending[0].read_bytes(), result)
        if self.editor:
            if self.editing:
                self.open_panel("inspector")
            side, page = self.editor.side, self.panes.pop("review")
            self.left.removeWidget(side)
            self.deck.removeWidget(page)
            side.deleteLater()
            page.deleteLater()
            self.editor = self.editor_pose = None
        self.snapshot = snapshot
        previous = self.result and self.result["part_sha256"] == result["part_sha256"]
        old_source = self.source if previous else None
        self.step, self.annotation = self.pending
        self.result = result
        self.graph = result["semantic_graph"]
        self.features = {f["id"]: f for f in self.graph["features"]}
        self.setWindowTitle(f"{self.step.name}    —    B-Rep Studio")
        self.filename.show_name(self.step)
        self.tally.setText(f"{len(result['solids'])} 个实体    /    {result['num_faces']} 张面")
        self.gt_btn.setText("移除标注" if self.annotation else "参考标注")
        profile = MODES[result['desktop_profile']['mode']][0]
        route = result.get("profile_route", {})
        tip = ""
        if route.get("branch")=="plate":
            profile = "自动 · 板件 26 类"
            tip = (f"单实体轴向板件识别到 {route['instance_count']} 个实例，超出通用模型的 "
                   f"{route['query_capacity']} 个位置。已使用板件网络和独立词表。")
        elif route.get("branch")=="general":
            skipped = [r for r in route["scopes"] if r["status"]!="reviewed"]
            profile = "轮廓复判 · 25 类" if not skipped else "大实体沿用综合候选"
            tip = f"每个实体最多复核 {route['max_review_faces']} 张面，{len(skipped)} 个实体沿用综合候选。"
        self.run_info.setText(f"{profile}     ·     {result['device'].upper()}     ·     识别 {result['elapsed_ms']/1000:.2f} s")
        self.run_info.setToolTip(tip)
        cached = getattr(self, "snapshot_temp", None)
        if self.step.parent != SAMPLES and not (cached and self.step.parent == Path(cached.path())):
            paths = [s for s in self.settings.value("recent", [], type=list) if s != str(self.step)]
            self.settings.setValue("recent", [str(self.step), *paths[:7]])
            self.settings.setValue("dir", str(self.step.parent))
        self.rows = {key: [f for f in self.features.values() if f["source"] == key]
                     for key in ("query", "geometry", "external")}
        self.rows["geometry"].extend(f for f in self.features.values() if f["source"] == "candidate")
        if result["model_variant"] == "hole":
            self.rows.pop("query")
        if not self.rows["external"]:
            self.rows.pop("external")
        if "ground_truth" in result:
            names = result["desktop_profile"]["classes"]
            self.rows["truth"] = [
                dict(r, label=names[r["class_id"]], id=f"truth:{r['instance_id']}")
                for r in result["ground_truth"]["instances"]]
        self.rows["faces"] = result["per_face"]
        self.sources = list(self.rows)
        default = old_source if old_source in self.rows else self.graph["active_source"]
        if not self.rows.get(default):
            default = next(key for key in self.sources if self.rows[key])
        if previous:
            self.view.mesh = mesh
        else:
            self.view.load(mesh)
            self.angle.setCurrentIndex(0)
        self.xray.setChecked(default == "geometry")
        self.isolate.setChecked(False)
        self.cut.setChecked(False)
        self.slider.setValue(500)
        self.slice()
        with C.QSignalBlocker(self.tabs):
            while self.tabs.count():
                self.tabs.removeTab(0)
            for key in self.sources:
                self.tabs.addTab("加工候选" if key == "geometry" and "feature_candidates" in result else SOURCES[key])
            self.tabs.setCurrentIndex(self.sources.index(default))
        self.switch(self.tabs.currentIndex())

    def switch(self, idx):
        if idx < 0:
            return
        self.contact_group = None
        self.candidate_group = None
        self.source = self.sources[idx]
        self.data = self.rows[self.source]
        candidates = self.is_candidate_layer()
        with C.QSignalBlocker(self.family_filter):
            self.family_filter.setCurrentIndex(0)
            for name in ("step", "chamfer"):
                self.family_filter.view().setRowHidden(self.family_filter.findData(name),
                                                      self.result["model_variant"]=="plate")
            self.family_filter.view().setRowHidden(self.family_filter.findData("round"),
                                                    not any(r.get("kind")=="round" for r in self.data))
        self.family_bar.setVisible(candidates)
        self.family_filter.setVisible(candidates)
        self.group_btn.setVisible(candidates)
        faces = self.source == "faces"
        self.xray.setChecked(self.source == "geometry")
        self.isolate.setChecked(False)
        with C.QSignalBlocker(self.search):
            self.search.clear()
        self.view.colors = {}
        self.lookup = {}
        self.names = []
        icons = {}
        with C.QSignalBlocker(self.items):
            self.items.clear()
            for i, row in enumerate(self.data):
                color = FAMILY_COLORS.get(row.get("kind"), PALETTE[0]) if candidates else PALETTE[i % len(PALETTE)]
                if faces:
                    title = f"面 {row['face_id']}    {surface(row)}"
                    caption = row["class_cn"]
                    ids = [row["face_id"]]
                else:
                    ids = row["face_ids"]
                    self.view.colors.update(dict.fromkeys(ids, color))
                    title = row["label"]
                    caption = f"#{row['id'].split(':')[-1]}  ·  {len(ids)} 张面"
                    if row.get("source") == "candidate":
                        caption = row["evidence"]["decision"] + "  ·  " + caption
                    if row.get("evidence",{}).get("profile_review",{}).get("needs_review"):
                        caption = "待复核  ·  " + caption
                    if row.get("class_score") is not None:
                        caption += "  ·  " + score_text(row["class_score"])
                for face_id in ids:
                    self.lookup.setdefault(face_id, i)
                self.names.append((title+" "+caption).lower())
                if color not in icons:
                    icons[color] = icon("cube", f"#{color:06x}")
                item = W.QListWidgetItem(title + "\n" + caption)
                if not faces:
                    item.setIcon(icons[color])
                item.setToolTip(title + "   ·   面 " + ", ".join(map(str, ids[:60])))
                self.items.addItem(item)
        self.filter()
        if candidates:
            return
        if len(self.data) == 1 and not faces:
            self.items.setCurrentRow(0)
        else:
            self.pick(-1)

    def is_candidate_layer(self):
        return bool(self.result and self.source=="geometry" and "feature_candidates" in self.result)

    def rehighlight_tab(self, index):
        if index==self.tabs.currentIndex() and self.is_candidate_layer():
            self.highlight_candidates()

    def repeat_family(self):
        if self.is_candidate_layer() and self.candidate_group is None:
            self.highlight_candidates()

    def choose_family(self):
        # A previous face-number search must not narrow a newly chosen family.
        with C.QSignalBlocker(self.search):
            self.search.clear()
        self.filter()

    def highlight_candidates(self):
        if not self.is_candidate_layer():
            return
        with C.QSignalBlocker(self.items):
            self.items.setCurrentRow(-1)
        self.face = self.feature = None
        self.candidate_group = frozenset(self.candidate_colors)
        self.display()

    def show_contacts(self, group_id):
        group = next(g for g in self.result["plate_inspection"]["groups"] if g["group_id"] == group_id)
        self.tabs.setCurrentIndex(self.sources.index("query"))
        self.search.clear()
        self.pick(-1)
        members = [self.features[f"query:{n}"] for n in group["instance_ids"]]
        self.contact_group = dict(id=group_id, rows=members, faces={f for row in members for f in row["face_ids"]})
        self.xray.setChecked(True)
        self.display()

    def filter(self):
        if self.contact_group is not None:
            self.pick(-1)
        term = self.search.text().lower().strip()
        face = term.removeprefix("面").strip().lstrip("#")
        numeric = face.isdecimal() and len(face) <= 10
        family = self.family_filter.currentData()
        candidates = self.is_candidate_layer()
        self.candidate_colors = {}
        self.candidate_indices = []
        count = 0
        for i, row in enumerate(self.data):
            match = (int(face) in row.get("face_ids", [row.get("face_id")])) if numeric else term in self.names[i]
            if candidates and family:
                match = match and row.get("kind") == family
            self.items.item(i).setHidden(not match)
            count += int(match)
            if candidates and match:
                self.candidate_indices.append(i)
                for f in row["face_ids"]:
                    self.candidate_colors.setdefault(f, FAMILY_COLORS.get(row.get("kind"), PALETTE[0]))
        self.count.setText(f"{count} / {len(self.data)} 项" if count else "没有匹配项" if self.data else "当前来源无结果")
        if candidates:
            self.view.colors = self.candidate_colors.copy()
            self.highlight_candidates()
            return
        if self.items.currentItem() and self.items.currentItem().isHidden():
            self.pick(-1)

    def select_row(self, i):
        if i >= 0:
            self.contact_group = None
            self.candidate_group = None
            self.face = self.data[i]["face_id"] if self.source == "faces" else None
            self.feature = self.data[i] if self.source != "faces" else None
            self.display()

    def pick(self, face):
        if not self.result:
            return
        self.contact_group = None
        i = self.lookup.get(face, -1)
        if self.source == "geometry" and face >= 0:
            i = next((idx for idx, row in enumerate(self.data)
                      if face in row["face_ids"] and not self.items.item(idx).isHidden()), -1)
        if i >= 0 and self.items.item(i).isHidden():
            self.family_filter.setCurrentIndex(0)
            self.search.clear()
        with C.QSignalBlocker(self.items):
            self.items.setCurrentRow(i)
            if i >= 0:
                self.items.scrollToItem(self.items.item(i))
        self.candidate_group = None
        self.face = face if face >= 0 else None
        self.feature = self.data[i] if i >= 0 and self.source != "faces" else None
        self.display()

    def go(self, key):
        node = self.features[key]
        self.tabs.setCurrentIndex(self.sources.index("geometry" if node["source"]=="candidate" else node["source"]))
        self.family_filter.setCurrentIndex(0)
        self.search.clear()
        self.items.setCurrentRow(self.data.index(node))
        self.select_row(self.data.index(node))

    def hover(self, i):
        if i == -1 or not self.result:
            self.hint.setText("左键旋转  ·  右键平移  ·  滚轮缩放  ·  单击选面")
        else:
            face = (self.preview.result["per_face"] if self.preview else self.rows["faces"])[i]
            self.hint.setText(f"面 {i}    /    {surface(face)}    /    {face['class_cn']}")

    def fit(self):
        self.view.set_view()

    def slice(self):
        self.slice_bar.setVisible(self.cut.isChecked())
        self.view.axis = self.axis.currentIndex() if self.cut.isChecked() else None
        self.view.cut = self.slider.value()/1000
        self.view.refresh()

    def display(self):
        if self.preview:
            self.view.xray = self.xray.isChecked()
            if self.view.isolate != self.isolate.isChecked():
                self.view.isolate = self.isolate.isChecked()
                self.fit()
            self.view.refresh()
            return
        if self.editing:
            self.editor.display()
            return
        old_selection = self.view.selected
        previous_isolation = self.view.isolate
        self.view.selected = (set(self.contact_group["faces"]) if self.contact_group is not None else
                              set(self.candidate_group) if self.candidate_group is not None else
                              set(self.feature["face_ids"] if self.feature else []))
        if self.is_candidate_layer():
            n = len(self.candidate_indices)
            self.group_btn.setEnabled(bool(n) and self.candidate_group is None)
            hint = f"已高亮 {len(self.candidate_group)} 张面" if self.candidate_group is not None else "单项查看"
            self.count.setText(f"{n} / {len(self.data)} 项    ·    {hint}" if n else "当前筛选没有候选")
        if self.face is not None:
            self.view.selected.add(self.face)
        self.view.face = self.face
        self.view.isolate = self.isolate.isChecked()
        self.view.xray = self.xray.isChecked()
        if previous_isolation != self.view.isolate or self.view.isolate and self.view.selected != old_selection:
            self.fit()
        self.view.refresh()
        self.details()
        self.agent.sync()
        if self.tab == "evidence":
            self.fill_evidence()

    def details(self):
        sheet, col = panel(False, (16,15,16,15), 10, "paper")
        self.detail.setWidget(sheet)

        def text(value, kind=""):
            col.addWidget(label(value, kind, True))

        def pair(title, value):
            box, row = panel(True, (0,1,0,1))
            row.addWidget(label(title, "muted"))
            value = label(value, "strong", True)
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            row.addWidget(value, 1)
            col.addWidget(box)

        node = self.feature
        if self.annotation:
            errors = self.result.get("errors")
            if errors:
                text(f"参考标注    PQ {errors['pq']:.1%}    错拆 {len(errors['split_gt_indices'])}    错并 {len(errors['merge_pred_indices'])}", "note")
            else:
                text("参考标注未评分，请核对文件绑定、完整性与复核状态。", "warning")
        if node:
            text(node["label"], "title")
            source_title = "加工候选" if node.get("source")=="candidate" else SOURCES[self.source]
            text(f"{source_title}   /   {node['id']}", "accent")
            ev = node.get("evidence", {})
            plate = ev.get("plate_review")
            if plate:
                pair("几何片段", "、".join(str(i) for i in plate["patches"]))
                pair("冻结轮廓初判", plate["prior"])
                pair("轴向跨度", f"{plate['measures']['axial_span_mm']:g} mm")
                pair("底面面积", f"{plate['measures']['floor_area_mm2']:g} mm²")
                for dim in plate.get("dimension_labels", []):
                    pair(dim["name"], dim["value"])
                for end in plate.get("limiting_floors", []):
                    names = "、".join(self.features[f"query:{i}"]["label"] + f" #{i}" for i in end["instance_ids"])
                    pair("端面偏距", f"{names}  ·  {end['offset_mm']:g} mm")
                if plate.get("dimensions", {}).get("cutaway_mm"):
                    text("切深按板厚推算，跨度为剩余壁高。", "muted")
                for note in plate.get("measurement_notes", []):
                    text(note, "warning")
                connected = plate.get("connected_instance_ids", [])
                if len(connected) > 1:
                    col.addWidget(button(f"高亮连通组  ·  {len(connected)} 个实例",
                                         lambda group=plate["group_id"]: self.show_contacts(group)))
                for link in plate["links"]:
                    pair(f"续接 {link['a']} 和 {link['b']}", score_text(link["score"]))
                text("备选细类  " + "，".join(a["name"]+" "+score_text(a["score"])
                                             for a in plate["alternatives"][1:]),"muted")
                text("网络分数未经概率校准。", "muted")
                if plate["needs_review"]:
                    text("建议复核  " + "，".join(plate["review_reasons"]), "warning")
                if node["source"] == "candidate":
                    pair("最终实例", "、".join("#"+str(x["instance_id"]) for x in ev["final"]))
                    pair("片段跨度", f"{node['parameters']['axial_span_mm']:g} mm")
                text((ev.get("candidate_revision") or {}).get("description") or ev.get("decision",""), "accent")
            revision = ev.get("candidate_revision")
            profile = ev.get("profile_review")
            if profile:
                names = self.result["desktop_profile"]["classes"]
                methods = {"fused":"网络融合", "conditional":"轮廓条件复判", "retained":"保留候选初判"}
                text("轮廓与面关联  ·  " + methods[profile["classification_source"]], "accent")
                if profile["needs_review"]:
                    text("待复核  " + "，".join(PROFILE_FLAGS.get(k,k) for k in profile["review_reasons"]), "warning")
                if "previous_class" in profile:
                    pair("原候选类别", names[profile["previous_class"]])
                pair("轮廓网络首选", names[profile["contour_class"]])
                pair("面关联网络首选", names[profile["semantic_class"]])
                text("融合排序  " + "，".join(names[a["class_id"]]+" "+score_text(a["score"])
                                           for a in profile["alternatives"]), "muted")
                for key, title in (("join","合并面对"), ("cut","分开面对"), ("add","补入加工面"), ("release","退回毛坯面")):
                    support = profile.get("membership", {}).get(key)
                    if support and support["count"]:
                        pair(f"{title} × {support['count']}", "平均支持 " + score_text(support["mean"]))
                text("网络分数未经概率校准。", "muted")
            if not plate and (revision or node.get("source") == "candidate"):
                previous = (revision or ev).get("initial", [])
                for title, entries in (("初判", previous), ("复判", ev.get("final", [node]))):
                    text(title + "  ·  " + ("，".join(
                        f"{entry['label']}  面 " + "、".join(map(str,entry["face_ids"]))
                        for entry in entries) or "无对应实例"))
                text(revision["description"] if revision else ev["decision"], "accent")
                evidence = revision or ev
                if "independent" in evidence:
                    origin = "独立几何候选" if evidence["independent"] else "网络面集复核"
                    if profile and profile["proposed"]:
                        origin = "几何与面关联网络" if evidence["independent"] else "面关联网络"
                    pair("面集来源", origin)
                if evidence.get("semantic_support") is not None:
                    pair("逐面语义支持", score_text(evidence["semantic_support"]))
                if ev.get("reject_score") is not None and not ev.get("conditional"):
                    pair("面集拒绝分数", score_text(ev["reject_score"]))
                if ev.get("support_faces"):
                    text("邻接支撑面  " + "、".join(map(str,ev["support_faces"])), "muted")
                for key, title in (("wall_spacing_mm","相对壁间距"),("wall_radius_mm","壁面半径"),
                                   ("support_offset_mm","支撑面偏距"),("support_angle_deg","支撑夹角")):
                    if key in node.get("parameters", {}):
                        pair(title, str(node["parameters"][key]) + ("°" if key.endswith("deg") else " mm"))
            if node.get("solid_id") is not None:
                pair("所属实体", f"#{node['solid_id'] + 1}")
            if node.get("query_id") is not None:
                pair("查询编号", node["query_id"])
            if node.get("class_score") is not None:
                pair("类别分数", score_text(node['class_score']))
            if not plate and node.get("mask_score") is not None:
                pair("掩码分数", score_text(node['mask_score']))
            subtype = node.get("predicted_subtype") or {}
            if subtype.get("label"):
                pair("网络孔子类", subtype["label"])
            if set(node.get("conflicts",[]))-{"profile_needs_review"} and node.get("source") != "candidate":
                text("查询与几何结果存在差异，请对照来源和覆盖面。" +
                     (" 本查询不引用整孔尺寸。" if not node["parameters"] else ""), "warning")
            rule(col)
            text(f"实例面集    ·    {len(node['face_ids'])} 张面", "sub")
            cells = W.QGridLayout()
            for j, i in enumerate(node["face_ids"][:40]):
                cells.addWidget(button(f"#{i}", lambda f=i: self.pick(f),
                                       name="pill" if i == self.face else ""), j//4, j%4)
            col.addLayout(cells)
            if len(node["face_ids"]) > 40:
                text("其余面号可在「查看证据」中查阅。", "muted")
            params = node.get("parameters", {})
            if params and not plate and node.get("source") != "candidate":
                rule(col)
                text("几何测量    /    mm", "sub")
                for key, title in DIMENSIONS.items():
                    if isinstance(params.get(key), (int, float)):
                        pair(title, f"{params[key]:.3f}")
                if type(params.get("is_through")) is bool:
                    pair("通盲", "通孔" if params["is_through"] else "盲孔")
                if params.get("axis_vector"):
                    pair("轴向", "  ".join(f"{n:.3g}" for n in params["axis_vector"]))
            operation = node.get("operation") or {}
            if operation.get("method_cn"):
                pair("建议工艺", operation["method_cn"])
            for rel in self.graph["relations"]:
                if node["id"] not in (rel["source"], rel["target"]):
                    continue
                key = rel["target"] if node["id"] == rel["source"] else rel["source"]
                if key not in self.features:
                    continue
                iou = rel.get("evidence", {}).get("iou")
                title = RELATIONS.get(rel["type"], "关联")
                if iou is not None:
                    title += f"  {iou:.0%}"
                link = button(f"{title}   →   {key}", lambda k=key: self.go(k), tip=self.features[key]["label"])
                col.addWidget(link)
        if self.face is not None:
            f = self.rows["faces"][self.face]
            if "feature_candidates" in self.result:
                for other in self.rows["geometry"]:
                    if self.face in other["face_ids"] and other is not node:
                        col.addWidget(button("关联候选  ·  " + other["label"] + "  ↗",
                                             lambda key=other["id"]: self.go(key), tip=other["id"]))
            if node:
                rule(col)
            text(f"面 #{self.face}   ·   {surface(f)}", "title")
            pair("面分类", f["class_cn"])
            if f.get("solid_id") is not None:
                pair("所属实体", f"#{f['solid_id']+1}")
            if f.get("centroid"):
                text("质心坐标  /  mm", "sub")
                text("     ".join(f"{v:.3f}" for v in f["centroid"]))
            if "diagnostics" in self.result:
                diag = self.result["diagnostics"]
                neighbours = [a+b-self.face for a,b in diag.get("physical_edges", []) if self.face in (a,b)]
                text("物理邻面    " + (", ".join(map(str, neighbours)) or "无"), "muted")
                gates = diag["faces"][self.face].get("gate_weights", [])
                if gates:
                    text("五路门控权重", "sub")
                    for title, score in zip(("几何", "边界与坐标", "UV 网格", "视野射线", "截面探针"), gates):
                        pair(title, f"{score:.1%}")
            for item in self.features.values():
                if self.face in item["face_ids"] and item is not node:
                    col.addWidget(button(f"{SOURCES[item['source']]}  ·  {item['label']}",
                                         lambda key=item["id"]: self.go(key)))
        elif self.contact_group is not None:
            group = self.contact_group
            text(f"连通组 #{group['id']}", "title")
            pair("关联实例", len(group["rows"]))
            pair("高亮面数", len(group["faces"]))
            text("按加工面之间的共享边追踪连通关系。各实例仍保留独立面集。", "note")
            for item in group["rows"]:
                title = item["id"].split(":")[-1] + "  ·  " + item["label"]
                col.addWidget(button("#" + title, lambda key=item["id"]: self.go(key)))
        elif self.candidate_group is not None:
            rows = [self.data[i] for i in self.candidate_indices]
            family = self.family_filter.currentData()
            text(FAMILY_FILTERS[family] + ("候选" if family else ""), "title")
            pair("匹配候选", len(rows))
            pair("高亮面数", len(self.candidate_group))
            if rows and self.result["model_variant"] == "plate":
                targets = {v["instance_id"] for row in rows for v in row["evidence"]["final"]}
                pair("对应最终实例", len(targets))
            if not rows:
                text("没有符合当前筛选条件的加工候选。", "muted")
            else:
                text("重叠面只计一次。点选列表中的一项查看面集和证据，点击「高亮本组」返回。", "note")
                rule(col)
                text("候选分布", "sub")
                for key, title in FAMILY_FILTERS.items():
                    hits = [r for r in rows if r.get("kind")==key]
                    if hits:
                        unique = {f for r in hits for f in r["face_ids"]}
                        pair(title, f"{len(hits)} 项  ·  {len(unique)} 面")
        elif not node:
            text("零件概览", "title")
            for key, rows in self.rows.items():
                pair("加工候选" if key=="geometry" and "feature_candidates" in self.result else SOURCES[key], len(rows))
            text("点选列表或模型中的面，查看来源、归属和尺寸。不同来源可能描述同一处结构，数量应分开统计。", "note")
            rule(col)
            text("当前来源分布", "sub")
            from collections import Counter
            counts = Counter(r.get("label", r.get("class_cn")) for r in self.data)
            for name, count in counts.most_common():
                pair(name, count)
        col.addStretch()
        # This scroll area was installed before the dynamic rows existed.
        # Reserve their natural height so multi-line evidence and face buttons
        # scroll instead of being compressed on a tall feature.
        sheet.ensurePolished()
        width = max(220, self.detail.viewport().width()-16)
        sheet.setMinimumHeight(max(col.minimumSize().height(), col.totalHeightForWidth(width)))

    def click_face(self, face):
        if self.preview:
            self.view.face = face if face >= 0 else None
            self.view.refresh()
        elif self.editing:
            self.editor.toggle(face)
        else:
            self.pick(face)

    def evidence(self):
        self.open_panel("evidence")

    def fill_evidence(self):
        if not self.result:
            return
        data = {"part":self.result["part"], "part_sha256":self.result["part_sha256"],
                "profile":self.result["desktop_profile"]}
        if self.face is not None:
            data["face"] = self.rows["faces"][self.face]
            if "diagnostics" in self.result:
                data["diagnostics"] = self.result["diagnostics"]["faces"][self.face]
        if self.feature:
            key = self.feature["id"]
            data["feature"] = self.feature
            if self.source == "query":
                data["instance"] = next(i for i in self.result["instances"] if key == f"query:{i['instance_id']}")
            data["relations"] = [r for r in self.graph["relations"] if key in (r["source"],r["target"])]
        elif self.face is None:
            data["semantic_graph"] = self.graph
        if "errors" in self.result:
            data["evaluation"] = self.result["errors"]
        self.raw.setPlainText(json.dumps(data, ensure_ascii=False, indent=2))

    def edit_labels(self):
        self.open_panel("inspector" if self.editing else "review")

    def workspace(self):
        if self.tab == "agent" and not self.right.isHidden():
            self.collapse()
        else:
            self.queries()

    def queries(self):
        self.open_panel("agent")
        self.agent.chat()
        self.agent.question.setFocus()

    def locate(self, snapshot, cite):
        """Use the artifact identity, not just the STEP digest, to distinguish inference versions."""
        if self.job:
            raise ValueError("请等待识别完成后查看证据。")
        result = snapshot.result
        faces = cite.get("face_ids", [])
        if any(type(i) is not int or not 0 <= i < result["num_faces"] for i in faces):
            raise ValueError("证据面号超出模型范围。")
        key = cite.get("feature_id")
        if key and key not in {f["id"] for f in result["semantic_graph"]["features"]}:
            raise ValueError("目标快照中没有此特征。")
        if self.snapshot and self.snapshot.key == snapshot.key:
            self.return_from_preview()
            settings = self.view.capture()
            if key:
                self.go(key)
            elif faces:
                self.tabs.setCurrentIndex(self.sources.index("faces"))
                self.pick(faces[0])
            if not key and len(faces) > 1:
                self.view.selected = set(faces)
            self.view.restore_pose(settings)
            self.xray.setChecked(settings["xray"])
            self.isolate.setChecked(settings["isolate"])
            self.view.xray, self.view.isolate = settings["xray"], settings["isolate"]
            self.view.refresh()
            return
        mesh = Mesh(result["mesh"])
        if not self.preview:
            self.original_view = self.view.capture()
            self.original_angle = self.angle.currentIndex()
            self.original_axis = self.axis.currentIndex()
            self.original_cut = self.slider.value()
        self.notice.hide()
        self.preview = snapshot
        self.view.isolate = False
        self.view.load(mesh)
        self.view.selected = set(faces)
        self.view.colors = dict.fromkeys(faces, PALETTE[0])
        self.angle.setCurrentIndex(0)
        self.preview_name.setText("只读预览   /   " + snapshot.name)
        self.preview_name.setToolTip(snapshot.name + "  ·  " + snapshot.key)
        self.preview_bar.show()
        self.xray.setChecked(True)
        self.isolate.setChecked(False)
        self.cut.setChecked(False)
        self.slice()
        self.display()
        self.controls()
        self.info.setText("正在预览  ·  " + snapshot.name + "    /    返回后继续编辑原件")

    def return_from_preview(self):
        if not self.preview:
            return
        state, self.original_view = self.original_view, None
        self.preview = None
        self.preview_bar.hide()
        self.angle.setCurrentIndex(self.original_angle)
        self.axis.setCurrentIndex(self.original_axis)
        self.slider.setValue(self.original_cut)
        self.cut.setChecked(state["axis"] is not None)
        self.xray.setChecked(state["xray"])
        self.isolate.setChecked(state["isolate"])
        self.slice_bar.setVisible(self.cut.isChecked())
        self.view.restore(state)
        self.controls()
        self.hover(-1)

    def open_snapshot(self, snap, reference=None):
        if self.job:
            return
        def load():
            folder = C.QTemporaryDir()
            if not folder.isValid():
                raise OSError(folder.errorString())
            path = Path(folder.path()) / snap.name
            path.write_bytes(snap.raw)
            result = snap.result
            annotation = None
            if "ground_truth" in result:
                annotation = path.with_suffix(".json")
                truth = dict(result["ground_truth"])
                if "errors" in result and truth.get("review_confirmed") is False:
                    truth.pop("review_confirmed")
                annotation.write_text(json.dumps(truth, ensure_ascii=False), encoding="utf-8")
            mesh = Mesh(result["mesh"])
            self.return_from_preview()
            self.snapshot_temp = folder
            self.pending = path, annotation
            self.mode.setCurrentIndex(self.mode.findData(result["desktop_profile"]["mode"]))
            self.device.setCurrentIndex(self.device.findData(result["device"]))
            self.diagnostics.setChecked("diagnostics" in result)
            self.agent.reference = reference
            self.present(result, mesh, snap)
            self.controls()
            self.queries()
            self.left.setCurrentWidget(self.features_page)
            self.agent.library_btn.setChecked(False)
        self.protect(load)

    def save(self, suffix, title, payload):
        if not self.result or self.job or self.preview:
            return
        base = self.settings.value("export_dir", str(Path.home() / "Documents"))
        name = Path(base) / f"{self.step.stem}.result.{suffix}"
        path, _ = W.QFileDialog.getSaveFileName(self, title, str(name), f"{suffix.upper()} (*.{suffix})")
        if path:
            target = Path(path)
            if (target.suffix.lower() != "."+suffix or target.name.lower().endswith(".draft.json")
                    or self.annotation and target.resolve() == self.annotation.resolve()):
                self.problem("请选择新的输出文件名，并保留正确的扩展名。")
                return
            try:
                save_atomic(target, payload())
                self.settings.setValue("export_dir", str(target.parent))
                self.info.setText(f"已保存   {target}")
            except (OSError, ValueError) as err:
                self.problem(str(err))

    def export(self):
        self.save("json", "导出识别结果", lambda: json.dumps(self.result, ensure_ascii=False, allow_nan=False).encode("utf-8"))

    def screenshot(self):
        def png():
            buf = C.QBuffer()
            buf.open(C.QIODevice.WriteOnly)
            if not self.view.grab().save(buf, "PNG"):
                raise OSError("无法生成截图")
            return bytes(buf.data())
        self.save("png", "保存三维视图", png)

    def help(self):
        self.manual.setPlainText("B-Rep Studio    /    快速入门\n\n"
            "打开 STEP 或 STP，也可以拖入文件。切换方案后按 F5 重新识别。\n\n"
            "统一识别使用 18k 冻结模型。阶梯增强使用实验权重，侧重阶梯分离、倒角归属与缺面恢复。仅孔几何不需要权重。\n\n"
            "左键拖动旋转，右键平移，滚轮缩放。双击或 F 适配视图，Esc 取消任务或清除选择。透视突出特征，隔离隐藏其他面，剖切仅影响显示。\n\n"
            "轮廓复判自动区分通用零件和超出查询容量的轴向板件。切到「加工候选」即高亮全部候选面，按大类筛选或点「高亮本组」恢复。\n\n"
            "面号从 0 开始。橙色表示点选面。板件用「高亮连通组」查看相通的孔、槽和型腔。名义切深为推算值，工艺建议需要复核。\n\n"
            "右侧 Agent 可直接提问。保存到项目会保留整段问答与证据。在项目与历史中选择已存任务，点引用可预览，点返回原件继续工作。默认使用本机规则，设置中可启用本机 Ollama。\n\n"
            "人工标注从空白开始，选择同一实体的面新建实例。Ctrl+S 另存待复核草稿，可在参考标注中对照。\n\n"
            "Ctrl+O 打开零件，Ctrl+S 导出含面集、网格与语义图的 JSON。F1 查看帮助。")
        self.open_panel("help")
