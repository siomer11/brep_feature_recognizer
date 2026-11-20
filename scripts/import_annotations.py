"""Validate completed human face-set annotations and export evaluation labels.

Unknown/ignored faces and unconfirmed family splits never become scored ground
truth. Original STEP files and annotations are not modified.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.instances.data import file_sha256, validate_labels


def convert_annotation_to_labels(annotation, step_path, expected_faces):
    if not annotation.get('annotation_complete'):
        raise ValueError('Human annotation is not marked complete')
    if annotation.get('part_sha256') != file_sha256(step_path):
        raise ValueError('STEP SHA256 does not match annotation')
    if annotation.get('ignored_face_ids') or annotation.get('unlabeled_face_ids'):
        raise ValueError('Ignored or unlabelled faces cannot enter scored evaluation')
    labels = annotation.get('semantic_labels')
    if labels is None or len(labels) != expected_faces or any(v is None for v in labels):
        raise ValueError('One confirmed semantic label is required per face')
    if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 24 for v in labels):
        raise ValueError('Semantic labels must be integers in 0..24')
    matrix = np.zeros((expected_faces, expected_faces), dtype=int)
    seen = set()
    for instance in annotation.get('instances', []):
        faces, cls = instance.get('face_ids'), instance.get('class_id')
        if not faces or not isinstance(cls, int) or not 0 <= cls < 24:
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
    record = dict(seg={str(i): cls for i, cls in enumerate(labels)}, inst=matrix.tolist())
    validate_labels(record, expected_faces)
    return record


def import_annotations(intake_path, annotation_dir, output, confirm_family_splits=False):
    intake = json.loads(Path(intake_path).read_text(encoding='utf-8'))
    output = Path(output)
    (output / 'labels').mkdir(parents=True, exist_ok=True)
    split_records = {'train': [], 'val': [], 'test': []}
    excluded = []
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
            labels = convert_annotation_to_labels(annotation, entry['path'], entry['num_faces'])
            if not confirm_family_splits:
                raise ValueError('Family split review must be confirmed before evaluation export')
            label_path = output / 'labels' / (name + '.json')
            label_path.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding='utf-8')
            split = 'val' if entry['annotation_split'] == 'dev' else 'test'
            split_records[split].append(dict(part_id=name, step_path=entry['path'],
                label_path=str(label_path.resolve()), family_id=entry['family_id'],
                step_sha256=entry['part_sha256'], label_sha256=file_sha256(label_path),
                label_source='human_confirmed_instances', num_faces=entry['num_faces']))
        except Exception as exc:
            excluded.append(dict(part_id=name, annotation_path=str(path), reason=str(exc)))
    families = [{r['family_id'] for r in split_records[split]} for split in ('val', 'test')]
    if families[0].intersection(families[1]):
        raise ValueError('Family leakage between development and test annotations')
    result = dict(schema_version=1, source='human_annotated_industrial', external_evaluation=True,
                  family_splits_confirmed=confirm_family_splits, splits=split_records, excluded=excluded,
                  ready=bool(split_records['test']) and not excluded,
                  selected_counts={s: len(rows) for s, rows in split_records.items()})
    (output / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(selected_counts=result['selected_counts'], excluded=len(excluded), ready=result['ready'])))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--intake-manifest', default=str(ROOT / 'outputs/industrial/manifest.json'))
    p.add_argument('--annotations', required=True)
    p.add_argument('--output', default=str(ROOT / 'outputs/industrial_confirmed'))
    p.add_argument('--confirm-family-splits', action='store_true')
    a = p.parse_args()
    import_annotations(a.intake_manifest, a.annotations, a.output, a.confirm_family_splits)
