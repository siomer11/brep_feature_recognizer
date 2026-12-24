from collections import Counter
import json
from types import SimpleNamespace

import pytest

from scripts.blind_v1 import agreement, roster
from scripts.evaluate_v1 import claim, public_checks, score, verified
from scripts.freeze_candidate_holdout import historical
from src.desktop.engine import recognize, SAMPLES
from src.desktop.session import Snapshot
from src.instances.data import file_sha256


def test_blind_roster():
    rows = roster()
    assert len({name for _, name, _ in rows}) == len(rows) == 40
    assert Counter(group for _, _, group in rows) == dict(
        hole=15, slot_pocket=10, step_chamfer=8, complex=5, stress=2)
    assert sum(not later for later, _, _ in rows) == 15
    assert sum(name.startswith("TW-") for _, name, _ in rows) == 2


def test_blind_snapshot():
    pytest.importorskip("OCC")
    path = SAMPLES / "part_033.step"
    result = recognize(path, "blind", "cpu")
    Snapshot(path.name, path.read_bytes(), result)
    assert result["semantic_graph"]["face_count"] == len(result["per_face"])
    assert result["semantic_graph"]["schema_version"]
    assert not result["instances"] and not result["semantic_graph"]["features"]
    assert all(face["class_id"] is None for face in result["per_face"])
    with pytest.raises(ValueError):
        recognize(path, "blind", "cpu", path)


def test_agreement_keeps_instance_conflicts(tmp_path):
    rows = [dict(code="B01", num_faces=3, sha256="abc")]
    left, right = tmp_path / "A", tmp_path / "B"
    for folder, groups in [(left, [[0], [1]]), (right, [[0, 1]])]:
        folder.mkdir()
        (folder / "time.csv").write_text("code,seconds\nB01,32\n")
        doc = dict(source="desktop_manual_v1", part_sha256="abc", review_confirmed=False,
                   semantic_labels=[1, 1, 24], ignored_face_ids=[],
                   instances=[dict(class_id=1, face_ids=ids) for ids in groups])
        (folder / "B01.draft.json").write_text(json.dumps(doc))
    result = agreement(rows, left, right)
    assert result["kappa"] == 1 and "B01" in result["conflicts"] and not result["kappa_gate"]
    doc["semantic_labels"][2] = -1
    (right / "B01.draft.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        agreement(rows, left, right)


def test_history_siblings_and_single_use(tmp_path):
    old = tmp_path / "tmp_old.csv"
    old.write_text("20221124_154714_4420," + "a" * 64)
    (tmp_path / "review.html").write_text("<script>part='20221124_154714_4422'</script>")
    path = tmp_path / "third" / "manifest.json"
    path.parent.mkdir()
    path.write_text("20221124_154714_4421")
    ids, hashes, _ = historical(tmp_path, path.parent, exhaustive=True)
    assert ids == {"20221124_154714_4420", "20221124_154714_4422"} and hashes == {"a" * 64}
    with pytest.raises(ValueError):
        verified(path, file_sha256(old))
    claim(path, {})
    with pytest.raises(FileExistsError):
        claim(path, {})


def test_candidate_metrics_use_unfiltered_proposals(tmp_path, monkeypatch):
    label = tmp_path / "label.json"
    label.write_text(json.dumps(dict(seg=[5, 1], inst=[[1, 0], [0, 1]])))
    rows = [dict(part_id="x", step_path="x.step", step_sha256="abc",
                 label_path=label.name, label_sha256=file_sha256(label))]

    class Engine:
        def prepare_part(self, path):
            return SimpleNamespace(prep=SimpleNamespace(parsed=None))

        def infer_part(self, path, *, prepared, independent_masks):
            independent_masks.append({0})
            return dict(part_sha256="abc", num_faces=2,
                        instances=[dict(class_id=5, face_ids=[0]), dict(class_id=1, face_ids=[1])])

    monkeypatch.setattr("scripts.evaluate_v1.validate_face_order", lambda parsed: None)
    report = score(Engine(), "candidates", "public", tmp_path, rows, tmp_path)
    assert report["exact_coverage"] == 1 and all(public_checks(report, report).values())
    report["confused"] = 40
    assert not public_checks(report, report)["confusion"]
