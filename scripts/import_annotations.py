"""Validate completed human face-set annotations and export evaluation labels.

Unknown/ignored faces and unconfirmed family splits never become scored ground
truth. Original STEP files and annotations are not modified.
"""
from pathlib import Path
import argparse
from collections import Counter
import json
import sys
from itertools import combinations
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.instances.data import file_sha256, validate_labels
from src.instances.annotation_review import (
    normalize_annotation_provenance,
    normalize_review,
    step_face_owners,
    validate_instance_owners,
)


def convert_annotation_to_labels(annotation, step_path, expected_faces, *, owners=None):
    if annotation.get('annotation_complete') is not True:
        raise ValueError('Human annotation is not marked complete')
    if annotation.get('part_sha256') != file_sha256(step_path):
        raise ValueError('STEP SHA256 does not match annotation')
    if annotation.get('ignored_face_ids') or annotation.get('unlabeled_face_ids'):
        raise ValueError('Ignored or unlabelled faces cannot enter scored evaluation')
    if ('review_confirmed' in annotation and annotation['review_confirmed'] is not True
            or annotation.get('annotation_status') == 'human_draft_requires_review'):
        raise ValueError('Annotation draft needs explicit human review confirmation')
    labels = annotation.get('semantic_labels')
    if labels is None or len(labels) != expected_faces or any(v is None for v in labels):
        raise ValueError('One confirmed semantic label is required per face')
    if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 24 for v in labels):
        raise ValueError('Semantic labels must be integers in 0..24')
    normalize_annotation_provenance(annotation, labels, (), trusted=True)
    if annotation.get('review_confirmed') is True and owners is None:
        owners = step_face_owners(step_path, expected_faces)
    if owners is not None and len(owners) != expected_faces:
        raise ValueError('Canonical STEP solid owners do not cover the face list')
    matrix = np.zeros((expected_faces, expected_faces), dtype=int)
    seen = set()
    instances = annotation.get('instances', [])
    for instance in instances:
        faces, cls = instance.get('face_ids'), instance.get('class_id')
        if not isinstance(faces, list) or not faces or type(cls) is not int or not 0 <= cls < 24:
            raise ValueError('Invalid instance class or empty mask')
        if any(not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < expected_faces for i in faces):
            raise ValueError('Invalid instance face ID')
        if len(set(faces)) != len(faces) or seen.intersection(faces):
            raise ValueError('Duplicate or overlapping instance membership')
        if any(labels[i] != cls for i in faces):
            raise ValueError('Instance class differs from face semantics')
        seen.update(faces)
        matrix[np.ix_(faces, faces)] = 1
    if seen != {i for i, cls in enumerate(labels) if cls != 24}:
        raise ValueError('Every feature face must have exactly one instance')
    if owners is not None:
        validate_instance_owners(instances, owners)
    record = dict(seg={str(i): cls for i, cls in enumerate(labels)}, inst=matrix.tolist(),
                  label_source='human_confirmed_instances')
    review = normalize_review(annotation, instances, expected_faces, owners=owners, trusted=True)
    if review['review_confirmed']:
        record['part_sha256'] = annotation['part_sha256']
    else:
        review.pop('review_confirmed')
    record.update(review)
    validate_labels(record, expected_faces)
    return record


def import_annotations(intake_path, annotation_dir, output, confirm_family_splits=False):
    intake = json.loads(Path(intake_path).read_text(encoding='utf-8-sig'))
    if confirm_family_splits and intake.get('formal_evaluation_eligible') is False:
        raise ValueError('Intake is for draft review only and cannot be exported for scored evaluation')
    output = Path(output)
    split_records = {'train': [], 'val': [], 'test': []}
    split_names = {'train': 'train', 'dev': 'val', 'val': 'val', 'test': 'test'}
    cohort = None
    if intake.get('source') == 'human_reviewed_industrial_intake':
        from scripts.prepare_reviewed_industrial_cohort import FAMILIES, PARTS, PROTOCOL, TEST_BINS, _size

        selected = intake['selected']
        families = {split: {row['family_id'] for row in selected if row['annotation_split'] == split}
                    for split in PARTS}
        if (intake.get('cohort_protocol') != PROTOCOL or intake.get('formal_evaluation_eligible') is not True
                or not intake.get('family_review_sha256') or not intake.get('source_inventory_sha256')
                or Counter(row['annotation_split'] for row in selected) != PARTS
                or Counter(_size(row) for row in selected if row['annotation_split'] == 'test') != TEST_BINS
                or any(len(families[split]) < FAMILIES[split] for split in PARTS)
                or any(row.get('exposure_confirmed') != 'never_used' or row.get('family_review_required') is not False
                       for row in selected)):
            raise ValueError('Reviewed cohort differs from its fixed intake protocol')
        cohort = dict(cohort_protocol=PROTOCOL, intake_manifest_sha256=file_sha256(intake_path),
                      family_review_sha256=intake['family_review_sha256'])
    for field in ('family_id', 'part_sha256'):
        reservations = {split: set() for split in split_records}
        for entry in intake['selected']:
            reservations[split_names[entry['annotation_split']]].add(entry[field])
        if any(left.intersection(right) for left, right in combinations(reservations.values(), 2)):
            raise ValueError(f'{field} leakage between annotation splits')
    (output / 'labels').mkdir(parents=True, exist_ok=True)
    excluded = []
    support = {split: Counter() for split in split_records}
    for entry in intake['selected']:
        name = entry['source'] + '_' + Path(entry['filename']).stem
        path = Path(annotation_dir) / (name + '.json')
        # Web exports preserve the part filename; support explicit canonical name first.
        if not path.exists():
            alternate = Path(annotation_dir) / (Path(entry['filename']).stem + '.annotation.json')
            if alternate.exists():
                path = alternate
        try:
            annotation = json.loads(path.read_text(encoding='utf-8-sig'))
            if annotation.get('part_sha256') != entry['part_sha256']:
                raise ValueError('Annotation belongs to a different STEP than the intake manifest')
            if annotation.get('family_id', entry['family_id']) != entry['family_id']:
                raise ValueError('Annotation family differs from the intake manifest')
            if confirm_family_splits and annotation.get('review_confirmed') is not True:
                raise ValueError('Scored evaluation requires explicit human review confirmation for each part')
            labels = convert_annotation_to_labels(annotation, entry['path'], entry['num_faces'])
            if not confirm_family_splits:
                raise ValueError('Family split review must be confirmed before evaluation export')
            label_path = output / 'labels' / (name + '.json')
            label_path.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding='utf-8')
            split = split_names[entry['annotation_split']]
            if cohort:
                roles = labels.get('hole_roles', ())
                support[split].update(role['role'] for role in roles)
                branches = Counter(role['solid_id'] for role in roles if role['role'] == 'branch_bore')
                support[split]['parts_with_multiple_branches'] += int(any(n >= 3 for n in branches.values()))
                support[split]['separated_pairs'] += sum(row['relation'] == 'separated' for row in labels.get('hole_pairs', ()))
                support[split]['exterior_reviewed_parts'] += int('confirmed_exterior_fastener_face_ids' in labels)
                support[split]['reviewed_exterior_faces'] += len(labels.get('confirmed_exterior_fastener_face_ids', ()))
            split_records[split].append(dict(part_id=name, step_path=entry['path'],
                label_path=str(label_path.resolve()), family_id=entry['family_id'],
                step_sha256=entry['part_sha256'], label_sha256=file_sha256(label_path),
                label_source='human_confirmed_instances', num_faces=entry['num_faces']))
        except Exception as exc:
            excluded.append(dict(part_id=name, annotation_path=str(path), reason=str(exc)))
    result = dict(schema_version=1, source='human_annotated_industrial', external_evaluation=True,
                  family_splits_confirmed=confirm_family_splits and (cohort is None or not excluded),
                  splits=split_records, excluded=excluded,
                  ready=bool(split_records['test']) and not excluded,
                  selected_counts={s: len(rows) for s, rows in split_records.items()})
    if cohort:
        coverage = []
        if not excluded:
            coverage = [key for key in ('main_bore', 'parts_with_multiple_branches', 'separated_pairs', 'reviewed_exterior_faces')
                        if support['test'][key] == 0]
            if support['test']['exterior_reviewed_parts'] != len(split_records['test']):
                coverage.append('explicit_exterior_review_for_each_test_part')
            if not support['val']['main_bore']:
                coverage.append('main_bore_in_validation')
        result.update(cohort, reviewed_support={split: dict(counts) for split, counts in support.items()},
                      missing_study_coverage=coverage)
        result['ready'] = result['ready'] and not coverage
    (output / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(selected_counts=result['selected_counts'], excluded=len(excluded), ready=result['ready'],
                          missing_study_coverage=result.get('missing_study_coverage', []))))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--intake-manifest', default=str(ROOT / 'outputs/industrial/manifest.json'))
    p.add_argument('--annotations', required=True)
    p.add_argument('--output', default=str(ROOT / 'outputs/industrial_confirmed'))
    p.add_argument('--confirm-family-splits', action='store_true')
    a = p.parse_args()
    import_annotations(a.intake_manifest, a.annotations, a.output, a.confirm_family_splits)
