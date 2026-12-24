"""Offline desktop integration. Build the Windows renderer before running UI cases."""
import hashlib
import json
from pathlib import Path
import sys
import time

import pytest

from src.desktop import engine


def test_pinned_weights_and_worker_arguments(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "ROOT", tmp_path)
    assert engine.checkpoint("hole") is None
    with pytest.raises(FileNotFoundError):
        engine.checkpoint("unified")
    file = tmp_path / engine.MODES["unified"][1]
    file.parent.mkdir(parents=True)
    file.write_bytes(b"bad")
    with pytest.raises(ValueError, match="校验失败"):
        engine.checkpoint("unified")
    step = tmp_path / "测试 零件.stp"
    assert engine.command(tmp_path, step, "hole", "cpu", diagnostics=True)[-5:] == [
        str(step), "hole", "cpu", "", "1"]


@pytest.fixture
def studio(tmp_path, monkeypatch):
    if sys.platform != "win32" or not (engine.ROOT / "outputs/desktop/brep_raster.dll").exists():
        pytest.skip("Run python scripts/build_desktop.py --renderer-only on Windows")
    # Windows Qt and the CUDA wheel supply competing OpenMP DLLs in a shared pytest process.
    # Load torch first here. Production inference runs in its own process.
    import torch  # noqa: F401
    pytest.importorskip("PySide6")
    from PySide6 import QtCore as C, QtWidgets as W
    from src.desktop.window import Studio

    app = W.QApplication.instance() or W.QApplication(["test", "-platform", "offscreen"])
    from PySide6.QtGui import QFontDatabase
    # The offscreen platform does not enumerate Windows fonts automatically.
    for font in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf", "segoeuib.ttf"):
        QFontDatabase.addApplicationFont("C:/Windows/Fonts/" + font)
    app.setStyle("Fusion")
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda cls, exc, tb: errors.append(repr(exc)))
    class WindowGuard(C.QObject):
        def eventFilter(self, obj, event):
            if event.type() == C.QEvent.Show and isinstance(obj, W.QWidget) and obj.isWindow():
                if obj.windowType() not in (C.Qt.Popup, C.Qt.ToolTip) and not isinstance(obj, (Studio, W.QFileDialog)):
                    errors.append(("unexpected window", type(obj).__name__))
            return False

    guard = WindowGuard()
    app.installEventFilter(guard)
    w = Studio(tmp_path / "workspace")
    w.settings = C.QSettings(str(tmp_path / "test.ini"), C.QSettings.IniFormat)
    w.problem = lambda message, detail="": errors.append((message, detail))
    w.show()
    w.resize(1220, 800)
    app.processEvents()
    assert not w.notice.isVisible(), w.notice_row.itemAt(0).widget().text()
    yield w, app, errors
    w.closing = True
    w.close()
    app.removeEventFilter(guard)
    app.processEvents()
    assert not errors


def wait(w, app):
    end = time.monotonic() + 85
    while w.job and time.monotonic() < end:
        app.processEvents()
        time.sleep(.015)
    assert w.job is None
    app.processEvents()


def test_native_candidate_links_and_filter(studio):
    w, app, errors = studio
    path = engine.ROOT / "data/MFInstSeg_frozen/steps/20221121_154647_87.step"
    if not path.exists() or not (engine.ROOT / engine.MODES["candidates"][1]).is_file():
        pytest.skip("Requires the public STEP and frozen candidate weights")
    assert w.mode.findData("candidates") >= 0
    w.mode.setCurrentIndex(w.mode.findData("candidates"))
    w.run(path)
    wait(w, app)
    assert not errors
    assert w.result["desktop_profile"]["mode"] == "candidates"
    node = next(x for x in w.rows["geometry"] if x.get("source")=="candidate" and x["evidence"]["final"])
    w.go(node["id"])
    assert w.feature["id"] == node["id"] and w.family_filter.isVisible()
    assert w.view.selected == set(node["face_ids"])
    w.family_filter.setCurrentIndex(w.family_filter.findData(node["kind"]))
    assert all(w.items.item(i).isHidden() == (row["kind"] != node["kind"]) for i,row in enumerate(w.data))
    w.pick(node["face_ids"][0])
    assert w.feature["kind"] == node["kind"]
    w.go("query:" + str(node["evidence"]["final"][0]["instance_id"]))
    assert w.source == "query" and not w.family_filter.isVisible()


def test_plate_patch_review_in_desktop(studio, tmp_path):
    w, app, errors = studio
    step = engine.ROOT / "data/VP-01/VP-01.step"
    if not step.exists() or not (engine.ROOT / engine.MODES["plate"][1]).is_file():
        pytest.skip("Requires the opt-in plate snapshot and VP-01")
    w.mode.setCurrentIndex(w.mode.findData("plate"))
    assert not w.device.isEnabled()
    w.resize(1460,930)
    w.run(step)
    wait(w,app)
    assert not errors
    assert w.result["desktop_profile"]["classes"][-1]=="板坯"
    assert len(w.rows["query"])==146 and len(w.rows["geometry"])==214
    assert not w.gt_btn.isEnabled() and not w.edit_btn.isEnabled()
    w.go(next(row["id"] for row in w.rows["query"] if row["label"]=="阶梯长圆通孔"))
    assert w.source=="query" and len(w.view.selected)==9
    plate=w.feature["evidence"]["plate_review"]
    assert len(plate["links"])==1 and len(plate["patches"])==2
    qid=w.feature["id"]
    w.go(f"candidate:plate:{plate['patches'][0]}")
    assert w.feature["source"]=="candidate" and w.family_filter.isVisible()
    w.family_filter.setCurrentIndex(w.family_filter.findData("hole"))
    assert all(w.items.item(i).isHidden()==(row["kind"]!="hole") for i,row in enumerate(w.data))
    w.go(qid)
    app.processEvents()
    assert w.grab().save(str(tmp_path/"plate_desktop.png"))


def test_automatic_profiles_highlight_visible_candidate_union(studio, tmp_path):
    import os
    from PySide6 import QtWidgets as W
    from src.desktop.window import FAMILY_COLORS
    w,app,errors=studio
    out=Path(os.environ.get("BREP_PROFILE_CAPTURE",tmp_path))
    out.mkdir(exist_ok=True,parents=True)
    root=engine.ROOT/engine.MODES["profiles"][1].parent.parent
    plate=engine.ROOT/"data/VP-01/VP-01.step"
    general=root/"dev/steps/20221123_142528_12537.step"
    if not all(p.is_file() for p in (plate,general,engine.ROOT/engine.MODES["profiles"][1])):
        pytest.skip("Optional profile release and examples unavailable")
    w.resize(1460,930)
    w.mode.setCurrentIndex(w.mode.findData("profiles"))
    def shot(name):
        app.processEvents()
        assert not errors
        assert w.grab().save(str(out/("desktop_"+name+".png")))
    for step,branch,families in ((plate,"plate",["hole","slot","pocket"]),
                                  (general,"general",["hole","slot","pocket","step","chamfer"])):
        w.run(step)
        wait(w,app)
        assert not errors
        assert w.result["profile_route"]["branch"]==branch
        assert w.gt_btn.isEnabled()==w.edit_btn.isEnabled()==(branch=="general")
        assert len(w.result["desktop_profile"]["classes"])==(27 if branch=="plate" else 25)
        w.tabs.setCurrentIndex(w.sources.index("geometry"))
        assert w.family_filter.isVisible()
        assert w.family_filter.view().isRowHidden(w.family_filter.findData("step"))==(branch=="plate")
        raw=[x for x in w.result["semantic_graph"]["features"] if x["source"] in ("geometry","candidate")]
        for key in ["",*families,""]:
            w.family_filter.setCurrentIndex(w.family_filter.findData(key))
            matching=[r for r in raw if not key or r["kind"]==key]
            expected={f for r in matching for f in r["face_ids"]}
            assert expected and w.view.selected==expected==set(w.view.colors)==set(w.selected_faces())
            assert w.face is w.feature is None and w.items.currentRow()==-1
            assert w.view.xray and not w.group_btn.isEnabled()
            colors,ghost=w.view.style_faces()
            assert {i for i,g in enumerate(ghost) if not g}==expected
            if key:
                assert {int(colors[i]) for i in expected}=={FAMILY_COLORS[key]}
            if branch=="plate" and not key:
                assert len(matching)==214 and len(expected)==961
            if branch=="plate":
                labels=[t.text() for t in w.detail.findChildren(W.QLabel)]
                assert "对应最终实例" in labels
                assert str({"":146,"hole":59,"slot":72,"pocket":15}[key]) in labels
            shot(branch+"_"+(key or "all"))
            idx=next(i for i,row in enumerate(w.data) if row["id"]==matching[0]["id"])
            w.items.setCurrentRow(idx)
            assert w.view.selected==set(matching[0]["face_ids"]) and w.group_btn.isEnabled()
            w.group_btn.click()
            assert w.view.selected==expected
            w.isolate.click()
            colors,_=w.view.style_faces()
            assert {i for i,c in enumerate(colors) if c}==expected
            w.isolate.click()
        w.search.setText("unmatched-candidate")
        assert not w.view.selected and not w.view.colors and not w.group_btn.isEnabled()
        w.family_filter.setCurrentIndex(w.family_filter.findData("hole"))
        assert not w.search.text() and w.view.selected=={i for x in raw if x["kind"]=="hole" for i in x["face_ids"]}
        w.tabs.setCurrentIndex(w.sources.index("query"))
        assert not w.view.selected and not w.family_filter.isVisible() and w.candidate_group is None
        if branch=="plate":
            port=next(r for r in w.rows["query"] if r["parameters"].get("cutaway_mm")==3.6)
            w.go(port["id"])
            labels=[t.text() for t in w.detail.findChildren(W.QLabel)]
            assert {"5.925 mm","9.525 mm","相交处缩短"}<=set(labels)
            shot("plate_port")
            buttons=w.detail.findChildren(W.QAbstractButton)
            next(b for b in buttons if b.text().startswith("高亮连通组")).click()
            ids=port["evidence"]["plate_review"]["connected_instance_ids"]
            expected={f for n in ids for f in w.features[f"query:{n}"]["face_ids"]}
            assert len(ids)==15 and w.view.selected==expected==set(w.selected_faces())
            shot("plate_contacts")
            w.go(port["id"])
            assert not w.contact_group and w.view.selected==set(port["face_ids"])
            w.tabs.setCurrentIndex(w.sources.index("geometry"))
            assert len(w.view.selected)==961
        if branch=="general":
            item=next(x for x in w.rows["query"] if x["evidence"]["profile_review"]["decision"]=="split")
            w.go(item["id"])
            labels=[t.text() for t in w.detail.findChildren(W.QLabel)]
            assert any("轮廓与面关联" in s for s in labels)
            assert any("分开面对" in s for s in labels)
            shot("general_detail")


def test_native_geometry_controls_and_exports(studio, tmp_path, monkeypatch):
    from PySide6 import QtWidgets as W, QtCore as C
    from PySide6.QtTest import QTest

    w, app, errors = studio
    file = tmp_path / "阶梯 孔.STP"
    file.write_bytes((engine.SAMPLES / "part_033.step").read_bytes())
    w.mode.setCurrentIndex(w.mode.findData("hole"))
    w.run(file)
    wait(w, app)
    assert not errors
    assert w.source == "geometry" and "query" not in w.rows
    assert w.view.selected == {6, 7, 8}
    assert w.feature["parameters"]["diameter_mm"] == pytest.approx(7.187, abs=.001)
    QTest.mouseClick(w.view, C.Qt.LeftButton, pos=w.view.rect().center())
    assert w.face in {6, 7, 8}
    w.isolate.click()
    w.view.grab()
    assert w.view.zoom > 1
    assert set(w.view.ids.ravel()) <= {-1, 6, 7, 8}
    w.cut.click()
    w.slider.setValue(350)
    assert w.view.axis == 0 and w.view.cut == .35
    w.pick(-1)
    w.tabs.setCurrentIndex(w.sources.index("faces"))
    assert w.view.zoom == 1
    w.search.setText("面 7")
    assert [i for i in range(9) if not w.items.item(i).isHidden()] == [7]
    w.items.setCurrentRow(7)
    assert w.face == 7
    for extension, func in (("png", w.screenshot), ("json", w.export)):
        out = tmp_path / ("export." + extension)
        monkeypatch.setattr(W.QFileDialog, "getSaveFileName", lambda *args: (str(out), ""))
        func()
        assert out.stat().st_size > 100
    assert (tmp_path / "export.png").read_bytes().startswith(b"\x89PNG")
    assert json.loads(out.read_bytes())["part_sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
    previous = w.result
    w.run(file)
    w.stop()
    wait(w, app)
    assert w.result is previous
    w.run(tmp_path / "absent.step")
    wait(w, app)
    assert w.result is previous and len(errors) == 1
    assert "请选择" in errors.pop()[0]


def test_native_model_sources_diagnostics_and_annotation(studio, tmp_path):
    w, app, errors = studio
    if not (engine.ROOT / engine.MODES["unified"][1]).is_file():
        pytest.skip("Requires the pinned 18k checkpoint")
    path = engine.SAMPLES / "part_033.step"
    w.diagnostics.setChecked(True)
    annotation = tmp_path / "test.json"
    annotation.write_text(json.dumps({
        "part_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "semantic_labels": [24]*6 + [1]*3, "instances": [{"class_id":1, "face_ids":[6,7,8]}],
    }), encoding="utf-8")
    w.run(path, annotation)
    wait(w, app)
    assert not errors
    assert w.rows["truth"][0]["face_ids"] == [6, 7, 8]
    assert "errors" in w.result
    w.go("query:0")
    assert w.view.selected == {7} and w.feature["parameters"] == {}
    w.go("geometry:0")
    w.pick(8)
    assert w.feature["id"] == "geometry:0" and w.face == 8
    assert len(w.result["diagnostics"]["faces"][8]["gate_weights"]) == 5
    w.queries()
    a = w.agent
    assert w.tab == "agent" and not app.activeModalWidget()
    a.example("选中孔的直径是多少")
    a.question.returnPressed.emit()
    wait_agent(a, app)
    assert "7.187" in a.answer.toPlainText()
    assert a.pending[-1].inputs["selected_face_ids"] == [8]
    assert a.store is None and not a.root.exists()
    a.locate(a.evidence.item(0))
    assert w.selected_faces() == [6, 7, 8]
    a.discard()
    w.open_panel("inspector")
    w.tabs.setCurrentIndex(w.sources.index("truth"))
    assert w.view.selected == {6, 7, 8}
    if (engine.ROOT / engine.MODES["step"][1]).is_file():
        w.mode.setCurrentIndex(w.mode.findData("step"))
        w.run(engine.SAMPLES / "part_000.step")
        wait(w, app)
        assert not errors
        assert w.result["desktop_profile"]["mode"] == "step"
        assert "truth" not in w.rows and w.annotation is None



def test_manual_face_ownership_and_restore(tmp_path):
    pytest.importorskip("PySide6")
    from src.desktop.review import Draft

    result = dict(part_sha256="1" * 64, per_face=[dict(solid_id=i//4) for i in range(6)])
    draft = Draft(result)
    draft.assign([0, 1, 2], 1)
    draft.assign([2], 0)
    draft.assign([3], 24)
    draft.assign([4], -2)
    doc = draft.document()
    assert doc["semantic_labels"] == [1, 1, 0, 24, -1, -1]
    assert doc["ignored_face_ids"] == [4] and doc["review_confirmed"] is False
    assert [g["face_ids"] for g in doc["instances"]] == [[0, 1], [2]]
    with pytest.raises(ValueError, match="实体"):
        draft.assign([5], 1, 0)
    with pytest.raises(ValueError, match="类别"):
        draft.assign([2], 0, 0)
    draft.assign([2], 1, 0)
    assert draft.document()["instances"][0]["face_ids"] == [0, 1, 2]
    draft.travel(False)
    assert draft.document() == doc
    draft.travel(True)
    assert len(draft.document()["instances"]) == 1
    draft.restore(doc)
    assert draft.document() == doc and not draft.undo and not draft.redo
    for invalid in (dict(part_sha256="0"*64), dict(review_confirmed=True), dict(instances=doc["instances"]*2),
                    dict(semantic_labels=[0]*6), dict(ignored_face_ids=[0])):
        with pytest.raises(ValueError):
            draft.restore({**doc, **invalid})
        assert draft.document() == doc


def wait_agent(dialog, app):
    until = time.monotonic() + 15
    assert dialog.active, dialog.status.text()
    while dialog.active and time.monotonic() < until:
        app.processEvents()
        time.sleep(.015)
    assert dialog.active is None, dialog.status.text()
    assert dialog.records[0]["state"] == "succeeded"


def test_manual_draft_and_agent_round_trip(studio, tmp_path, monkeypatch):
    from PySide6 import QtWidgets as W
    from src import cad_chat

    if not (engine.ROOT / engine.MODES["unified"][1]).is_file():
        pytest.skip("Requires the pinned 18k checkpoint")
    w, app, errors = studio
    original = tmp_path / "样件.step"
    raw = (engine.SAMPLES / "part_033.step").read_bytes()
    original.write_bytes(raw)
    w.run(original)
    wait(w, app)
    assert not errors and w.edit_btn.isEnabled()
    w.edit_btn.click()
    editor = w.editor
    assert w.editing and editor.view is w.view
    app.processEvents()
    editor.toggle(6)
    editor.toggle(7)
    editor.apply(1)
    editor.groups.setCurrentRow(0)
    editor.toggle(8)
    editor.join()
    editor.remaining()
    editor.apply(24)
    file = tmp_path / "面集.draft.json"
    monkeypatch.setattr(W.QFileDialog, "getSaveFileName", lambda *args: (str(file), ""))
    editor.save()
    assert json.loads(file.read_bytes())["semantic_labels"] == [24]*6 + [1]*3
    editor.select({7})
    editor.apply(2)
    editor.discard()
    monkeypatch.setattr(W.QFileDialog, "getOpenFileName", lambda *args: (str(file), ""))
    editor.read()
    assert editor.groups.count() == 1 and editor.draft.document()["instances"][0]["face_ids"] == [6, 7, 8]
    w.open_panel("inspector")
    w.run(original, file)
    wait(w, app)
    assert not errors and w.result["evaluation_status"] == "draft_annotation_not_scored"
    assert "errors" not in w.result
    w.go("geometry:0")

    calls = []

    class LocalModel:
        status = 200
        plan = {"action": "overview"}

        def __init__(self, host, port, timeout):
            calls.append((host, port))

        def request(self, method, path, body, headers):
            assert method == "POST" and path == "/api/chat"
            assert json.loads(body)["model"] == "fixture:1"

        def getresponse(self):
            return self

        def read(self, limit):
            return json.dumps({"done": True, "message": {"content": json.dumps(self.plan)}}).encode()

        def close(self):
            pass

    monkeypatch.setattr(cad_chat, "HTTPConnection", LocalModel)
    root = tmp_path / "workspace"
    w.workspace_btn.click()
    a = w.agent
    a.example("选中孔的直径是多少？")
    a.ask()
    wait_agent(a, app)
    assert not calls and "7.187" in a.answer.toPlainText()
    assert a.evidence.count() == 1 and a.source.text() == "规则分析"
    a.question.setText("未发出的问题")
    w.workspace_btn.click()
    assert w.right.isHidden()
    w.queries()
    assert "7.187" in a.answer.toPlainText() and a.question.text() == "未发出的问题"
    a.settings_page()
    a.ollama.setChecked(True)
    a.model.setText("fixture:1")
    a.port.setValue(11500)
    a.chat()
    a.example("零件概览")
    a.ask()
    wait_agent(a, app)
    assert calls and set(calls) == {("127.0.0.1", 11500)}
    assert a.output["response"]["plan_provenance"]["reason"] == "literal_override"
    LocalModel.plan = {"action": "find", "category": "直通孔", "source": "geometry"}
    a.example("找直通孔")
    a.ask()
    wait_agent(a, app)
    assert "Ollama" in a.source.text(), a.source.text()
    LocalModel.status = 404
    a.example("选中孔的直径是多少？")
    a.ask()
    wait_agent(a, app)
    assert "不可用" in a.source.text() and "7.187" in a.answer.toPlainText()
    before = calls[:]
    assert len(a.pending) == 4 and not root.exists()
    original.write_bytes(raw + b"\n")
    assert not a.save() and "已更改" in w.notice_row.itemAt(0).widget().text()
    assert len(a.pending) == 4 and not root.exists()
    original.write_bytes(raw)
    assert a.save() and a.save()
    assert len(a.runs) == 5 and not a.pending
    assert calls == before
    assert a.current()["part_sha256"] == hashlib.sha256(raw).hexdigest()
    for kind, suffix in (("markdown", "md"), ("json", "json")):
        path = tmp_path / f"report.{suffix}"
        monkeypatch.setattr(W.QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
        a.export(kind)
        assert "7.187" in path.read_text(encoding="utf-8")
    a.shutdown()
    original.rename(tmp_path / "改名.step")
    from src.desktop.window import Studio
    restored = Studio(root)
    restored.settings = w.settings
    restored.show()
    try:
        previous = w.settings.value("recent", [], type=list)
        restored.queries()
        panel = restored.agent
        panel.library_btn.click()
        assert not panel.ollama.isChecked()
        assert panel.history.count() == 5
        panel.history.setCurrentRow(3)
        assert "7.187" in panel.answer.toPlainText()
        panel.resume.click()
        panel.locate(panel.evidence.item(0))
        assert restored.step.read_bytes() == raw and restored.annotation.is_file()
        assert restored.view.selected == {6, 7, 8}
        assert w.settings.value("recent", [], type=list) == previous
        panel.example("零件概览")
        panel.ask()
        wait_agent(panel, app)
        assert panel.save() and len(panel.runs) == 6
    finally:
        restored.closing = True
        restored.close()


def test_agent_proposal_waits_for_user_decision(studio, tmp_path):
    from test_agent_actions import _graph

    w, app, errors = studio
    w.step = tmp_path / "fixture.step"
    w.step.write_bytes(b"fixture")
    digest = hashlib.sha256(w.step.read_bytes()).hexdigest()
    graph = dict(_graph(), part_sha256=digest)
    w.result = dict(part_sha256=digest, semantic_graph=graph)
    from src.desktop.session import Snapshot
    w.result.update(desktop_profile={"mode": "unified"}, device="cpu")
    w.snapshot = Snapshot(w.step.name, w.step.read_bytes(), w.result)
    w.queries()
    agent = w.agent
    agent.example("请在当前件生成 query:0 拆分草稿")
    agent.ask()
    wait_agent(agent, app)
    assert agent.output["response"].get("proposal")
    agent.review()
    assert w.notice.isVisible() and not agent.store
    w.notice_row.itemAt(1).widget().click()
    assert not agent.pending, w.notice_row.itemAt(0).widget().text()
    key = agent.output["proposal_id"]
    assert key and agent.store.get_proposal(key)["status"] == "pending"
    part = agent.part.currentData()
    assert not agent.store.list_drafts(part)
    agent.review()
    assert agent.pages.currentIndex() == 2 and "变更前" in agent.diff.toPlainText()
    agent.approve.click()
    assert agent.store.get_proposal(key)["status"] == "approved"
    draft, = agent.store.list_drafts(part)
    assert draft["payload"]["review_confirmed"] is False
    assert draft["payload"]["annotation_status"] == "agent_draft_requires_review"
    agent.versions()
    assert not agent.restore.isEnabled()
    w.result = None


def notice_click(w, text):
    for i in range(1, w.notice_row.count()):
        widget = w.notice_row.itemAt(i).widget()
        if widget.text() == text:
            widget.click()
            return
    pytest.fail(f"Missing action {text}: " + w.notice_row.itemAt(0).widget().text())


def test_single_window_preview_restores_edit_and_camera(studio, monkeypatch, tmp_path):
    from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
    from PySide6.QtTest import QTest
    import numpy as np

    w, app, errors = studio
    if not (engine.ROOT / engine.MODES["unified"][1]).is_file():
        pytest.skip("Requires the pinned 18k checkpoint")
    w.run(engine.SAMPLES / "part_033.step")
    wait(w, app)
    w.go("geometry:0")
    w.workspace_btn.click()
    a = w.agent
    a.example("选中孔的直径是多少？")
    a.send.click()
    wait_agent(a, app)
    assert a.pending[0].inputs["selected_face_ids"] == [6, 7, 8]
    a.pin.click()
    original = w.snapshot
    w.run(engine.SAMPLES / "part_005.step")
    notice_click(w, "取消")
    assert w.snapshot is original and not w.job
    w.run(engine.SAMPLES / "part_005.step")
    notice_click(w, "保留会话")
    wait(w, app)
    assert len(w.rows["geometry"]) == 2
    w.go("geometry:0")
    a.example("比较当前件 geometry:0 和对照件 geometry:0")
    a.send.click()
    wait_agent(a, app)
    assert a.evidence.count() == 2
    assert not a.store and len(a.pending) == 2
    w.edit_btn.click()
    editor = w.editor
    w.view.picked.emit(6)
    assert editor.selected == {6}
    editor.apply(1)
    editor.select({7})
    editor.apply(2)
    editor.faces.setFocus()
    QTest.keyClick(editor.faces, C.Qt.Key_Z, C.Qt.ControlModifier)
    assert editor.dirty and len(editor.draft.redo) == 1
    editor.select({6})
    state = editor.draft.document()
    w.isolate.click()
    w.view.az += .53
    edit_az = w.view.az
    w.queries()
    assert w.tab == "agent"
    w.cut.click()
    w.axis.setCurrentIndex(1)
    w.slider.setValue(380)
    view = w.view
    center = view.rect().center()
    for button in (C.Qt.LeftButton, C.Qt.RightButton):
        QTest.mousePress(view, button, pos=center)
        QTest.mouseMove(view, center + C.QPoint(27, 16))
        QTest.mouseRelease(view, button, pos=center + C.QPoint(27, 16))
    assert np.any(view.pan)
    wheel = G.QWheelEvent(center, center, C.QPoint(), C.QPoint(0, 120), C.Qt.NoButton,
                          C.Qt.NoModifier, C.Qt.NoScrollPhase, False)
    zoom = view.zoom
    app.sendEvent(view, wheel)
    assert view.zoom > zoom
    a.question.setFocus()
    QTest.keyClicks(a.question, "feature")
    assert a.question.text() == "feature" and view.zoom > zoom
    saved = view.capture()
    a.locate(a.evidence.item(1))
    assert w.preview is original and w.view is view and view.selected == {6, 7, 8}
    assert not w.left.isEnabled() and not w.edit_btn.isEnabled() and not a.save_btn.isEnabled()
    assert not a.send.isEnabled() and not w.open_btn.isEnabled()
    view.picked.emit(7)
    w.fit()
    w.cut.click()
    w.axis.setCurrentIndex(2)
    w.slider.setValue(741)
    w.return_btn.click()
    assert not w.preview and w.snapshot is not original
    assert (w.axis.currentIndex(), w.slider.value(), w.cut.isChecked()) == (1, 380, True)
    assert a.question.text() == "feature"
    for key, value in saved.items():
        if key in ("pan", "pivot"):
            np.testing.assert_equal(getattr(view, key), value)
        else:
            assert getattr(view, key) == value, key
    w.edit_btn.click()
    assert w.editor is editor and editor.selected == {6} and editor.draft.document() == state
    assert view.az == edit_az and editor.draft.redo
    w.close()
    assert w.isVisible() and w.notice.isVisible()
    monkeypatch.setattr(W.QFileDialog, "getSaveFileName", lambda *args: ("", ""))
    notice_click(w, "保存草稿并继续")
    assert editor.dirty and w.isVisible()
    w.close()
    notice_click(w, "取消")
    assert editor.dirty and a.pending
    w.queries()
    assert a.save()
    assert len(a.runs) == 4 and len(a.parts) == 2
    a.locate(a.evidence.item(1))
    assert w.preview.key == original.key
    w.escape()
    assert w.preview is None
    for width, height in ((1366, 768), (1093, 614), (910, 512), (1920, 1080), (1536, 864), (1280, 720)):
        w.resize(width, height)
        app.processEvents()
        assert w.width() == width and w.height() == height
        assert view.width() >= 300 and view.isVisible()
        assert w.rect().contains(a.send.mapTo(w, a.send.rect().bottomRight()))
        assert a.body.horizontalScrollBar().maximum() == 0
        assert w.rect().contains(a.question.mapTo(w, a.question.rect().bottomRight()))
    w.help_btn.click()
    assert w.manual.isVisible() and "Ctrl+S" in w.manual.toPlainText()
    w.evidence()
    assert w.raw.isVisible()
    assert not errors


def test_save_rollback_stale_snapshot_and_corrupt_evidence(studio, monkeypatch):
    from PySide6.QtCore import Qt
    from src.desktop.session import Snapshot
    w, app, errors = studio
    w.mode.setCurrentIndex(w.mode.findData("hole"))
    w.run(engine.SAMPLES / "part_033.step")
    wait(w, app)
    w.queries()
    a = w.agent
    a.example("选中孔的直径是多少？")
    a.ask()
    wait_agent(a, app)
    first = w.snapshot
    store = a.storage()
    publish = store._write_object

    def fail(bucket, data):
        if bucket == "json":
            raise OSError("disk full")
        return publish(bucket, data)

    monkeypatch.setattr(store, "_write_object", fail)
    assert not a.save() and "disk full" in w.notice_row.itemAt(0).widget().text()
    assert first.saved is None and len(a.pending) == 1 and not store.list_projects()
    monkeypatch.setattr(store, "_write_object", publish)
    assert a.save() and a.save()
    assert len(a.runs) == 2 and not a.pending
    # Even the same STEP bytes with another inference ID must enter a preview.
    w.snapshot = Snapshot(first.name, first.raw, first.result)
    current = w.snapshot
    item = a.evidence.item(0)
    valid = item.data(Qt.UserRole)
    for bad in (dict(valid, artifact_id="unknown"), dict(valid, face_ids=[9999])):
        item.setData(Qt.UserRole, bad)
        a.locate(item)
        assert not w.preview and w.snapshot is current and w.notice.isVisible()
        w.escape()
    item.setData(Qt.UserRole, valid)
    a.locate(item)
    assert w.preview.key == first.key and w.snapshot is current
    w.return_btn.click()
    path = store._object_path("json", first.saved["sha256"])
    path.write_bytes(b"corrupted test fixture")
    a.locate(item)
    assert w.notice.isVisible() and not w.preview
    assert w.snapshot is current and w.view.selected == {6, 7, 8}


def test_delayed_response_and_cancellation(studio, monkeypatch):
    from threading import Event
    from src.desktop.session import Inquiry, Snapshot
    w, app, errors = studio
    w.mode.setCurrentIndex(w.mode.findData("hole"))
    w.run(engine.SAMPLES / "part_033.step")
    wait(w, app)
    w.queries()
    a = w.agent
    original = w.snapshot
    release, ready, done = Event(), Event(), Event()
    analyze = Inquiry.run

    def delayed(self):
        turn = analyze(self)
        ready.set()
        release.wait(10)
        done.set()
        return turn

    monkeypatch.setattr(Inquiry, "run", delayed)
    a.example("选中孔的直径是多少？")
    a.ask()
    assert ready.wait(4) and w.agent_cancel.isVisible()
    w.collapse()
    w.agent_cancel.click()
    release.set()
    assert done.wait(4)
    app.processEvents()
    assert not a.active and not a.pending and not w.agent_cancel.isVisible()
    assert a.question.text() == "选中孔的直径是多少？"
    ready.clear()
    release.clear()
    w.queries()
    a.ask()
    assert ready.wait(4)
    w.snapshot = Snapshot(original.name, original.raw, original.result)
    w.pick(7)
    release.set()
    wait_agent(a, app)
    assert a.pending[0].current is original
    assert not a.record and "7.187" not in a.answer.toPlainText() and w.face == 7
    a.thread.setCurrentIndex(0)
    assert "7.187" in a.answer.toPlainText()
    w.close()
    assert w.isVisible()
    notice_click(w, "放弃会话")
    assert not w.isVisible() and not a.root.exists()
