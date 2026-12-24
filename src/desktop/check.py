"""End-to-end check for both the source tree and frozen Windows application."""
import time

from PySide6.QtWidgets import QApplication

from .engine import SAMPLES


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def wait_for(done):
    deadline = time.monotonic() + 55
    while not done() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(.015)
    QApplication.processEvents()
    require(done(), "desktop verification timed out")


def verify(w):
    a = w.agent
    require(w.result["num_faces"] == 9, "unexpected sample topology")
    # Query order can change when a resegmented mask is emitted first.
    bottom = next(row for row in w.rows["query"] if row["face_ids"] == [7])
    w.go(bottom["id"])
    require(w.view.selected == {7}, "network selection")
    if w.mode.currentData() == "profiles":
        w.tabs.setCurrentIndex(w.sources.index("geometry"))
        require(w.view.selected == {6, 7, 8}, "all candidates")
        w.family_filter.setCurrentIndex(w.family_filter.findData("hole"))
        require(w.view.selected == {6, 7, 8}, "all hole candidates")
    w.go("geometry:0")
    w.view.grab()
    require(w.view.selected == {6, 7, 8} and 7 in w.view.ids, "native renderer")
    w.workspace_btn.click()
    a.example("选中孔的直径是多少？")
    a.send.click()
    wait_for(lambda: not a.active)
    require("7.187" in a.answer.toPlainText() and not a.root.exists(), "temporary question")
    w.workspace_btn.click()
    require(w.right.isHidden(), "collapse")
    w.queries()
    a.pin.click()
    w.run(SAMPLES / "part_005.step")
    require(w.notice.isVisible(), "guard unsaved chat")
    w.notice_row.itemAt(1).widget().click()
    wait_for(lambda: not w.job)
    require(w.step.name == "part_005.step", "load comparison part")
    w.go("geometry:0")
    a.example("比较当前件 geometry:0 和对照件 geometry:0")
    a.send.click()
    wait_for(lambda: not a.active)
    require(len(a.pending) == 2 and a.evidence.count() == 2, "comparison")
    require(a.save() and a.save() and len(a.runs) == 4, "archive replay")
    w.cut.click()
    w.slider.setValue(351)
    original = w.view.mesh
    a.locate(a.evidence.item(1))
    require(w.preview and w.view.selected == {6, 7, 8} and not a.send.isEnabled(), "preview")
    w.return_btn.click()
    require(w.view.mesh is original and w.view.cut == .351 and w.view.axis == 0, "return")
    a.shutdown()
    a.storage(resume=True)
    require(len(a.runs) == 4 and a.evidence.count() == 2, "reopen history")
    a.resume_record()
    require(w.step.read_bytes() == (SAMPLES / "part_005.step").read_bytes(), "restore STEP")
    w.edit_btn.click()
    w.editor.select({6})
    w.editor.apply(1)
    require(w.editor.dirty, "manual review")
    w.editor.history(False)
    require(not w.editor.dirty and w.editor.forward.isEnabled(), "undo")
    w.help()
    require(w.tab == "help" and not QApplication.activeModalWidget(), "single window")
