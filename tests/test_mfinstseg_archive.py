import struct
import zipfile

import pytest

from scripts.import_mfinstseg_archive import import_archive


def partitions(tmp_path, ids="a\nb\n"):
    root = tmp_path / "partition"
    root.mkdir()
    for split in ("train", "val", "test"):
        (root / (split + ".txt")).write_text(ids if split == "train" else "", encoding="utf-8")
    return root


def test_selective_import_and_verified_rerun(tmp_path):
    archive = tmp_path / "data.zip"
    split = partitions(tmp_path)
    with zipfile.ZipFile(archive, "w") as out:
        for name in ("a", "b", "unused"):
            out.writestr(f"wrapper/data2/steps/{name}.step", "STEP-" + name)
            out.writestr(f"wrapper/data2/labels/{name}.json", '{"seg": {}}')
        out.writestr("wrapper/data2/aag/graphs.json", "DO NOT EXTRACT")
    output = tmp_path / "data"
    first = import_archive(archive, output, split)
    assert first["ready"] and first["extracted_count"] == 4
    assert not (output / "aag").exists()
    assert not (output / "steps/unused.step").exists()
    second = import_archive(archive, output, split)
    assert second["ready"] and second["verified_existing_count"] == 4
    (output / "steps/a.step").write_text("human existing file")
    third = import_archive(archive, output, split)
    assert not third["ready"] and len(third["errors"]) == 1
    assert (output / "steps/a.step").read_text() == "human existing file"


def test_archive_reports_missing_and_rejects_traversal(tmp_path):
    archive = tmp_path / "data.zip"
    split = partitions(tmp_path)
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr("steps/a.step", "part")
    result = import_archive(archive, tmp_path / "data", split)
    assert len(result["missing"]) == 3 and not result["ready"]
    with zipfile.ZipFile(archive, "a") as out:
        out.writestr("../../escape.txt", "no")
    with pytest.raises(ValueError, match="Unsafe ZIP"):
        import_archive(archive, tmp_path / "unsafe", split)
    assert not (tmp_path / "unsafe/steps").exists()


def test_corrupt_crc_is_reported_without_committing_partial(tmp_path):
    archive = tmp_path / "data.zip"
    split = partitions(tmp_path, "a\n")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as out:
        out.writestr("steps/a.step", b"part-contents")
        out.writestr("labels/a.json", b"{}")
    data = bytearray(archive.read_bytes())
    name_length, extra_length = struct.unpack_from("<HH", data, 26)
    data[30 + name_length + extra_length] ^= 1
    archive.write_bytes(data)
    result = import_archive(archive, tmp_path / "data", split)
    assert not result["ready"] and any("CRC" in item["error"] for item in result["errors"])
    assert not (tmp_path / "data/steps/a.step").exists()
    assert not list((tmp_path / "data").rglob("*.partial"))


def test_ambiguous_layout_requires_explicit_prefix(tmp_path):
    archive = tmp_path / "data.zip"
    split = partitions(tmp_path, "a\n")
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr("original/steps/a.step", "part")
        out.writestr("backup/steps/a.step", "other")
        out.writestr("original/labels/a.json", "{}")
    result = import_archive(archive, tmp_path / "data", split)
    assert len(result["ambiguous"]) == 1 and not result["files"]
    result = import_archive(archive, tmp_path / "data", split, step_prefix="original/steps")
    assert result["ready"]


def test_geometry_audit_only_parses_selected_and_replacement(monkeypatch):
    from scripts import audit_mfinstseg as audit
    records = [{"part_id": str(i), "class_ids": [1], "face_order_verified": False} for i in range(100)]
    first_choice = audit.class_covering_subset(records, 3, 42)[0]["part_id"]
    visited = []

    def verify(record):
        visited.append(record["part_id"])
        if record["part_id"] == first_choice:
            raise ValueError("bad geometry fixture")

    monkeypatch.setattr(audit, "verify_step_geometry", verify)
    chosen, pool, excluded, attempts = audit.select_verified_candidates(records, 3, 42, "train")
    assert len(chosen) == 3 and all(row["face_order_verified"] for row in chosen)
    assert attempts == len(visited) < len(records)
    assert len(set(visited)) == len(visited)
    assert len(pool) == 99 and excluded[0]["part_id"] == first_choice
