import hashlib
import json
import struct
import zipfile

import pytest

from scripts.import_mfinstseg_archive import import_archive
from scripts.materialize_mfinstseg_frozen import materialize_frozen_subset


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


def frozen_fixture(tmp_path):
    archive = tmp_path / 'mf.zip'
    splits = {}
    with zipfile.ZipFile(archive, 'w') as output:
        for split, part_id in [('train', 'a'), ('val', 'b'), ('test', 'c')]:
            step, label = f'STEP-{part_id}'.encode(), f'label-{part_id}'.encode()
            output.writestr(f'wrapped/steps/{part_id}.step', step)
            output.writestr(f'wrapped/labels/{part_id}.json', label)
            splits[split] = [dict(part_id=part_id, step_sha256=hashlib.sha256(step).hexdigest(),
                                  label_sha256=hashlib.sha256(label).hexdigest(),
                                  step_path=f'/previous/steps/{part_id}.step',
                                  label_path=f'/previous/labels/{part_id}.json')]
        output.writestr('wrapped/steps/additional.step', 'unselected STEP')
    source = tmp_path / 'frozen.json'
    source.write_text(json.dumps(dict(source='official_MFInstSeg', data_version='fixture',
                                      dataset_root='/previous', splits=splits,
                                      selected_counts=dict(train=1, val=1, test=1))))
    return source, archive


def test_frozen_materialization_preserves_digest_and_reuses_verified_bytes(tmp_path):
    from src.instances.training import manifest_digest

    source, archive = frozen_fixture(tmp_path)
    output, audit = tmp_path / 'bundle', tmp_path / 'audit.json'
    original = source.read_bytes()
    first = materialize_frozen_subset(source, archive, output, audit)
    assert first['ready'] and first['extracted_files'] == 6
    assert not (output / 'steps/additional.step').exists()
    assert source.read_bytes() == original
    assert manifest_digest(output / 'manifest.json') == manifest_digest(source)

    relocated = output.rename(tmp_path / 'relocated')
    manifest = json.loads((relocated / 'manifest.json').read_text(encoding='utf-8'))
    for record in (record for rows in manifest['splits'].values() for record in rows):
        for kind in ('step', 'label'):
            local = relocated / manifest['path_base'] / record[f'{kind}_path']
            assert hashlib.sha256(local.read_bytes()).hexdigest() == record[f'{kind}_sha256']
    second = materialize_frozen_subset(source, archive, relocated, audit)
    assert second['ready'] and second['verified_existing_files'] == 6 and second['extracted_files'] == 0
    assert first['verified_bytes'] == second['verified_bytes']


@pytest.mark.parametrize('existing', [False, True])
def test_frozen_sha_mismatch_does_not_publish_a_manifest_or_bad_member(tmp_path, existing):
    source, archive = frozen_fixture(tmp_path)
    manifest = json.loads(source.read_text())
    manifest['splits']['train'][0]['step_sha256'] = '0' * 64
    source.write_text(json.dumps(manifest))
    output = tmp_path / 'bundle'
    target = output / 'steps/a.step'
    if existing:
        target.parent.mkdir(parents=True)
        target.write_bytes(b'STEP-a')

    audit = materialize_frozen_subset(source, archive, output)
    assert not audit['ready'] and audit['errors'][0]['kind'] == 'step'
    assert 'frozen SHA-256' in audit['errors'][0]['reason']
    assert not (output / 'manifest.json').exists()
    assert target.exists() is existing and (not existing or target.read_bytes() == b'STEP-a')
    assert not list(output.rglob('*.partial'))


def test_expanded_training_keeps_frozen_eval_and_excludes_unselected_heldout_duplicate(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from scripts import expand_mfinstseg_training as expand
    from scripts.audit_mfinstseg import collect_official_records
    from scripts.materialize_mfinstseg_frozen import portable_manifest

    partition_dir = partitions(tmp_path, 'a\nextra\ncopy\n')
    (partition_dir / 'val.txt').write_text('b\n')
    (partition_dir / 'test.txt').write_text('c\nunselected\n')
    dataset = tmp_path / 'dataset'
    (dataset / 'steps').mkdir(parents=True)
    (dataset / 'labels').mkdir()
    for part_id in ('a', 'extra', 'copy', 'b', 'c', 'unselected'):
        content = 'unselected' if part_id == 'copy' else part_id
        (dataset / 'steps' / f'{part_id}.step').write_text(content)
        (dataset / 'labels' / f'{part_id}.json').write_text(json.dumps({'seg': [1], 'inst': [[1]]}))
    candidates, _ = collect_official_records(dataset, partition_dir)
    rows = {split: [{**entries[0], 'face_order_verified': True}] for split, entries in candidates.items()}
    frozen = portable_manifest({'source': 'official_MFInstSeg', 'data_version': 'fixture', 'splits': rows})
    manifest = tmp_path / 'frozen.json'
    manifest.write_text(json.dumps(frozen))
    checked = []
    monkeypatch.setattr(expand, 'ProcessPoolExecutor', ThreadPoolExecutor)
    monkeypatch.setattr(expand, 'verify_step_geometry', lambda row: checked.append(row['part_id']))

    result = expand.expand_training_split(dataset, partition_dir, manifest, 2, 42, 1)

    assert checked == ['extra']
    assert result['splits']['val'] == frozen['splits']['val']
    assert result['splits']['test'] == frozen['splits']['test']
    assert [row['part_id'] for row in result['splits']['train']] == ['a', 'extra']
    assert any(row['part_id'] == 'copy' and row['kept_part_id'] == 'unselected' for row in result['excluded'])
    assert result['selected_counts'] == {'train': 2, 'val': 1, 'test': 1}


def test_mixed_training_loads_only_audited_external_training_files(tmp_path):
    from scripts.audit_mftrcad import SOURCE as mftrcad_source
    from scripts.prepare_mixed_instance_training import MIXED_SOURCE, prepare_mixed_training
    from src.instances.data import DATA_VERSION, file_sha256

    def create_manifest(name, source):
        directory = tmp_path / name
        directory.mkdir()
        splits = {split: [] for split in ('train', 'val', 'test')}
        for split in splits:
            part_id = f'{name}-{split}'
            filename = directory / f'{part_id}.step'
            label = directory / f'{part_id}.json'
            filename.write_text(part_id)
            label.write_text('{}')
            splits[split] = [dict(part_id=part_id, step_path=filename.name, label_path=label.name,
                                 face_order_verified=True, step_sha256=file_sha256(filename),
                                 label_sha256=file_sha256(label))]
        path = directory / 'manifest.json'
        path.write_text(json.dumps(dict(source=source, data_version=DATA_VERSION, materialized=True, splits=splits)))
        return path, splits

    base, _ = create_manifest('base', 'official_MFInstSeg')
    extra, splits = create_manifest('extra', mftrcad_source)
    (extra.parent / splits['val'][0]['step_path']).unlink()
    report = prepare_mixed_training(base, extra)
    assert report['source'] == MIXED_SOURCE
    assert {split: [row['part_id'] for row in rows] for split, rows in report['splits'].items()} == {
        'train': ['base-train', 'extra-train'], 'val': ['base-val'], 'test': ['base-test'],
    }
    (extra.parent / splits['train'][0]['label_path']).write_text('changed')
    with pytest.raises(ValueError, match='changed after audit'):
        prepare_mixed_training(base, extra)
