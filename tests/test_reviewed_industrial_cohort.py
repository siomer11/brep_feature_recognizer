"""Protect family isolation, frozen balance and reviewed pair evidence."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import pytest

from scripts.import_annotations import convert_annotation_to_labels, import_annotations
from scripts.prepare_reviewed_industrial_cohort import _families, prepare


def _write(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')
    return path


def _record(root, name, family, count=50, *, reserved=None):
    step = root / f'{name}.step'
    step.write_bytes(name.encode())
    return dict(filename=step.name, path=str(step), source='fixture', shape_valid=True, num_faces=count,
                family_id=family, part_sha256=hashlib.sha256(step.read_bytes()).hexdigest(),
                family_reserved_split=reserved)


def test_missing_family_review_yields_only_nonformal_preflight(tmp_path):
    row = _record(tmp_path, 'never-seen', 'raw-family')
    source = _write(tmp_path / 'inventory.json', {'records': [row]})
    output = tmp_path / 'preflight'
    report = prepare(source, output)
    assert report['status'] == 'review_intake_blocked'
    assert report['audited_unseen_parts'] == 0
    assert not (output / 'manifest.json').exists()
    template = json.loads((output / 'family_review_template.json').read_text())
    assert template['reviewer'] == '' and template['entries'][0]['exposure'] == 'unknown'
    assert template['entries'][0]['family_id'] is None
    queue = json.loads((output / 'family_review_queue.json').read_text())
    assert queue['formal_evaluation_eligible'] is False and not queue['priority_queue_available']
    assert queue['families'][0]['members'][0]['step_sha256'] == row['part_sha256']
    visual = _write(tmp_path / 'visual.json', {'records': [row], 'formal_evaluation_eligible': False})
    with pytest.raises(ValueError, match='visual draft'):
        prepare(visual, tmp_path / 'rejected')


def test_development_exposure_propagates_across_both_family_sources(tmp_path):
    source = [_record(tmp_path, name, family) for name, family in (
        ('23', 'old-shared'), ('candidate-relative', 'old-shared'), ('reviewed-relative', 'another'),
        ('fresh', 'independent'), ('unknown', 'independent'))]
    lookup = {row['part_sha256']: row for row in source}
    reviewed = {row['part_sha256']: {'family_id': family, 'exposure': 'never_used'}
                for row, family in zip(source[:-1], ('dev', 'manual-merged', 'manual-merged', 'unseen'))}
    rows, blocked = _families(lookup, reviewed, set(), set())
    assert rows == []
    assert blocked == {'development_family_parts': 3, 'awaiting_family_or_exposure_review_parts': 2}


def test_exact_compact_family_reservation_and_preserved_empty_drafts(tmp_path):
    rows = [_record(tmp_path, f'development-size-{family}-{member}', f'fit-{family}', 90)
            for family in range(12) for member in range(3)]
    rows.extend(_record(tmp_path, f'locked-{family}-{member}', f'heldout-{family}',
                        (30, 120, 250)[family % 3], reserved='test')
                for family in range(6) for member in range(4))
    inventory = _write(tmp_path / 'inventory.json', {'records': rows})
    review = _write(tmp_path / 'review.json', {'schema_version': 1, 'reviewer': 'Reviewer',
        'entries': [dict(step_sha256=row['part_sha256'], family_id=row['family_id'], exposure='never_used')
                    for row in reversed(rows)]})
    target = tmp_path / 'reserved'
    summary = prepare(inventory, target, family_review=review)
    assert summary['status'] == 'awaiting_instance_review'
    intake = json.loads((target / 'manifest.json').read_text())
    selected = intake['selected']
    assert Counter(row['annotation_split'] for row in selected) == {'train': 24, 'val': 12, 'test': 24}
    assert Counter(row['face_count_bin'] for row in selected if row['annotation_split'] == 'test') == {
        '1-59': 8, '60-199': 8, '200+': 8}
    assert all(row['annotation_split'] == 'test' for row in selected if row['test_only_reservation'])
    family_splits = {}
    for row in selected:
        split = row['annotation_split']
        assert family_splits.setdefault(row['family_id'], split) == split
        document = json.loads(Path(row['annotation_path']).read_text())
        assert not document['review_confirmed'] and not document['annotation_complete']
        assert all(value is None for value in document['semantic_labels'])
    assert Counter(family_splits.values()) == {'train': 8, 'val': 4, 'test': 6}
    export = import_annotations(target / 'manifest.json', target / 'annotations', tmp_path / 'confirmed', True)
    assert not export['ready'] and not export['family_splits_confirmed']
    assert len(export['excluded']) == 60 and export['intake_manifest_sha256']
    with pytest.raises(ValueError, match='fresh output'):
        prepare(inventory, target, family_review=review)


def test_reviewed_pair_and_role_export_uses_exact_same_solid_masks(tmp_path):
    step = tmp_path / 'part.step'
    step.write_bytes(b'canonical step fixture')
    digest = hashlib.sha256(step.read_bytes()).hexdigest()
    pair = dict(first_face_ids=[1, 0], second_face_ids=[2], evidence_face_ids=[3],
                solid_id=0, relation='separated', source='human_reviewed')
    annotation = dict(annotation_complete=True, review_confirmed=True, part_sha256=digest,
                      semantic_labels=[1, 1, 12, 24, 24],
                      instances=[dict(class_id=1, face_ids=[0, 1]), dict(class_id=12, face_ids=[2])],
                      hole_pairs=[pair], hole_roles=[dict(face_ids=[2], solid_id=0, role='branch_bore',
                                                        source='human_reviewed')])
    owners = [0, 0, 0, 0, 1]
    labels = convert_annotation_to_labels(annotation, step, 5, owners=owners)
    assert labels['hole_pairs'] == [dict(pair, first_face_ids=[0, 1])]
    assert labels['hole_roles'] == annotation['hole_roles']
    reversed_pair = dict(pair, first_face_ids=[2], second_face_ids=[0, 1])
    with pytest.raises(ValueError, match='Duplicate reviewed'):
        convert_annotation_to_labels(dict(annotation, hole_pairs=[pair, reversed_pair]), step, 5, owners=owners)
    for invalid, error in (({'first_face_ids': [0]}, 'complete reviewed hole masks'),
                           ({'source': 'human_draft'}, 'explicit human review'),
                           ({'evidence_face_ids': [4]}, 'solid owner'),
                           ({'evidence_face_ids': []}, 'nonempty')):
        with pytest.raises(ValueError, match=error):
            convert_annotation_to_labels(dict(annotation, hole_pairs=[dict(pair, **invalid)]), step, 5, owners=owners)
    unknown = convert_annotation_to_labels(dict(annotation, hole_pairs=[dict(pair, relation='unknown',
        evidence_face_ids=[])]), step, 5, owners=owners)
    assert unknown['hole_pairs'][0]['evidence_face_ids'] == []
