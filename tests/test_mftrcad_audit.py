"""MFTRCAD author indexing, taxonomy, and safe subset ingestion regressions."""
import json
import zipfile

import pytest

from scripts.audit_mftrcad import audit_archive, convert_labels
from src.instances.data import read_label_record, validate_labels


def test_convert_preserves_empty_author_groups_and_remaps_face_ids():
    label = {'cls': {'0': 25, '1': 1, '2': 12, '3': 24}, 'seg': [[], [1], [2]], 'bottom': [0, 0, 1, 0]}
    relations = {'relation': [['intersecting', [1, 2]]]}
    converted, instances = convert_labels(label, relations, [1, 3, 0, 2], [0, 1, 0, 1])
    assert converted['seg'] == [12, 24, 24, 1]
    assert converted['mftrcad_source']['instance_face_ids'] == [[], [3], [0]]
    assert converted['mftrcad_source']['relations'] == [['intersecting', [1, 2]]]
    assert 'bottom' not in converted
    assert [item['face_ids'] for item in instances] == [[0], [3]]
    with pytest.raises(ValueError, match='incomplete instance IDs'):
        convert_labels(label, {'relation': [['intersecting', [0, 1]]]}, [1, 3, 0, 2], [0, 1, 0, 1])
    with pytest.raises(ValueError, match='repeat or overlap'):
        convert_labels({**label, 'seg': [[1], [1], [2]]}, relations, [1, 3, 0, 2], [0, 1, 0, 1])
    with pytest.raises(ValueError, match='disagrees'):
        convert_labels(label, relations, [1, 3, 0, 2], [0, 2, 0, 1])


def test_import_only_eligible_result_triples_and_keeps_publisher_partitions(tmp_path):
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Writer

    step = tmp_path / 'fixture.step'
    writer = STEPControl_Writer()
    writer.Transfer(BRepPrimAPI_MakeBox(10, 15, 20).Shape(), STEPControl_AsIs)
    writer.Write(str(step))
    archive_path = tmp_path / 'mftrcad.zip'
    label = {'cls': [1, 24, 24, 24, 24, 24], 'seg': [[0]], 'bottom': [0] * 6}
    with zipfile.ZipFile(archive_path, 'w') as archive:
        for part_id in ('eligible', 'invalid'):
            archive.write(step, f'corpus/steps/{part_id}_result.step')
            archive.writestr(f'corpus/labels/{part_id}_result.json', json.dumps(label if part_id == 'eligible' else {}))
            archive.writestr(f'corpus/labels/{part_id}_result_rel.json', '{"relation": []}')
        archive.writestr('corpus/partition/train.txt', 'eligible_result\ninvalid_result\n')
        archive.writestr('corpus/partition/val.txt', '')
        archive.writestr('corpus/partition/test.txt', '')
        archive.writestr('corpus/steps/eligible_box.step', 'exclude intermediate')
        archive.writestr('corpus/graphs/eligible_result.json', 'exclude precomputed graph')
    output = tmp_path / 'audited'
    report = audit_archive(archive_path, output, 2, 42, 1, True)
    assert report['official_split_available']
    assert report['selected_counts'] == {'train': 1, 'val': 0, 'test': 0}
    assert report['rejected'][0]['part_id'] == 'invalid'
    row, = report['splits']['train']
    assert row['face_order_verified'] and row['family_id'] == 'mftrcad-v1:eligible'
    assert (output / row['step_path']).read_bytes() == step.read_bytes()
    records = validate_labels(read_label_record(output / row['label_path']))
    assert records['instances'][0]['face_ids'] == [0]
    assert sorted(item.name for item in (output / 'steps').iterdir()) == ['eligible.step']
    assert audit_archive(archive_path, output, 2, 42, 1, True)['splits'] == report['splits']
