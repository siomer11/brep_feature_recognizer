"""Inspect frozen training and validation supervision before feature extraction."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.instances.data import STOCK_ID, file_sha256, read_label_record, validate_labels
from src.instances.model import required_num_queries
from src.instances.unified_data import attach_hole_subtype_labels


PREFLIGHT_SPLITS = ('train', 'val')


def supervised_rows(manifest):
    splits = manifest.get('splits')
    if not isinstance(splits, dict):
        raise ValueError('Expected a manifest with training and validation splits')
    ids, fingerprints, families = set(), set(), {}
    for split in PREFLIGHT_SPLITS:
        rows = splits.get(split)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f'Expected a nonempty {split} split')
        for row in rows:
            part_id = row.get('part_id') if isinstance(row, dict) else None
            if not isinstance(part_id, str) or not part_id:
                raise ValueError(f'Invalid part ID in {split}')
            fingerprint = row.get('step_sha256')
            if part_id in ids or (isinstance(fingerprint, str) and fingerprint in fingerprints):
                raise ValueError(f'Repeated train/validation part ID or STEP hash: {part_id}')
            ids.add(part_id)
            if isinstance(fingerprint, str):
                fingerprints.add(fingerprint)
            family = row.get('family_id')
            if family is not None and (not isinstance(family, str) or not family.strip()
                                      or families.setdefault(family, split) != split):
                raise ValueError(f'Invalid family ID or family crosses train/validation: {part_id}')
            yield split, row


def load_raw_supervision(row, base):
    paths, sizes = {}, {}
    for kind in ('step', 'label'):
        path = base / row[f'{kind}_path']
        expected = row.get(f'{kind}_sha256')
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(f'Missing {kind} SHA-256')
        if file_sha256(path) != expected:
            raise ValueError(f'{kind} SHA-256 differs from the frozen manifest')
        paths[kind], sizes[kind] = path, path.stat().st_size
    raw = read_label_record(paths['label'], row['part_id'])
    validated = validate_labels(raw, row.get('num_faces'))
    actual_instances = len(validated['instances'])
    if row.get('num_instances', actual_instances) != actual_instances:
        raise ValueError('Instance count differs from the frozen manifest')
    if 'hole_subtypes' in raw:
        subtypes = raw['hole_subtypes']
        if not isinstance(subtypes, list) or any(not isinstance(entry, dict) for entry in subtypes):
            raise ValueError('Expected object records for hole subtype annotations')
        attach_hole_subtype_labels(validated['instances'], subtypes)
    return raw, validated, sizes


def preflight(manifest_path, minimum_queries=64):
    required_num_queries([], minimum_queries)
    manifest_path = Path(manifest_path).resolve()
    contents = manifest_path.read_bytes()
    manifest = json.loads(contents.decode('utf-8-sig'))
    if not isinstance(manifest, dict):
        raise ValueError('Expected a manifest object')
    rows = list(supervised_rows(manifest))
    base = manifest_path.parent / manifest.get('path_base', '.')
    summaries = {split: Counter(records=sum(name == split for name, _ in rows), verified_parts=0, step_bytes=0,
                                label_bytes=0, faces=0, instances=0, max_faces_per_part=0, max_instances_per_part=0)
                 for split in PREFLIGHT_SPLITS}
    class_counts = {split: {kind: Counter() for kind in ('faces', 'instances', 'parts')} for split in PREFLIGHT_SPLITS}
    sources, subtypes, solid_metadata = Counter(), Counter(), Counter()
    details = Counter()
    maximum_parts, errors = [], []
    max_instances = -1
    for split, row in rows:
        try:
            raw, validated, sizes = load_raw_supervision(row, base)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append({'split': split, 'part_id': row['part_id'], 'reason': str(exc)})
            continue
        labels, instances = validated['semantic'], validated['instances']
        stats = summaries[split]
        stats.update(verified_parts=1, step_bytes=sizes['step'], label_bytes=sizes['label'],
                     faces=len(labels), instances=len(instances))
        stats['max_faces_per_part'] = max(stats['max_faces_per_part'], len(labels))
        stats['max_instances_per_part'] = max(stats['max_instances_per_part'], len(instances))
        if len(instances) > max_instances:
            max_instances = len(instances)
            maximum_parts.clear()
        if len(instances) == max_instances:
            maximum_parts.append({'split': split, 'part_id': row['part_id']})
        support = Counter(map(int, labels))
        class_counts[split]['faces'].update(support)
        class_counts[split]['parts'].update(support.keys())
        class_counts[split]['instances'].update(item['class_id'] for item in instances)
        sources[str(raw.get('label_source') or row.get('label_source') or manifest.get('source') or 'unspecified')] += 1
        subtypes.update(item.get('hole_subtype_source', 'unspecified') for item in instances if 'hole_subtype_id' in item)
        details.update(face_order_declared=int(row.get('face_order_verified') is True),
                       human_review_confirmed_parts=int(raw.get('review_confirmed') is True),
                       provisional_parts=int(bool(raw.get('provisional_face_sources'))),
                       bottom_label_parts=int(validated['bottom'] is not None),
                       pseudo_subtype_instances=sum('pseudo_hole_subtype_id' in item for item in instances))
        solid_count = row.get('num_solids')
        count_available = type(solid_count) is int and solid_count > 0
        solid_metadata[str(solid_count) if count_available else 'unspecified'] += 1
    taxonomy = json.loads((ROOT / 'web/taxonomy.json').read_text(encoding='utf-8'))
    names = {item['class_id']: item['en'] for item in taxonomy}
    classes = [{'class_id': class_id, 'name': names[class_id],
                **{split: {kind: int(counts[class_id]) for kind, counts in class_counts[split].items()}
                   for split in PREFLIGHT_SPLITS}} for class_id in range(STOCK_ID + 1)]
    return {
        'ready': not errors, 'manifest': str(manifest_path),
        'manifest_file_sha256': hashlib.sha256(contents).hexdigest(), 'inspected_splits': list(PREFLIGHT_SPLITS),
        'splits': {split: dict(counts) for split, counts in summaries.items()}, 'class_support': classes,
        'total_verified_source_bytes': sum(stats['step_bytes'] + stats['label_bytes'] for stats in summaries.values()),
        'query_capacity': {
            'configured_minimum': minimum_queries,
            'observed_max_instances_per_part': None if max_instances < 0 else max_instances,
            'parts_at_observed_maximum': maximum_parts,
            'whole_part_required_queries': required_num_queries([max_instances], minimum_queries) if not errors else None,
            'per_solid_verified_max': None,
            'per_solid_upper_bound_if_instances_have_unique_owners': max_instances if not errors else None,
            'declared_solid_counts_by_part': dict(solid_metadata),
            'solid_ownership_scope': 'Requires canonical STEP ownership checks before solid-scoped training',
        },
        'provenance': {'manifest_source': manifest.get('source'), 'data_version': manifest.get('data_version'),
                       'declared_formal_evaluation_eligible': manifest.get('formal_evaluation_eligible'),
                       'label_sources_by_part': dict(sources), 'trusted_subtypes_by_source': dict(subtypes),
                       **dict(details), 'test_files_accessed': False, 'step_geometry_extracted': False,
                       'formal_release_assessed': False},
        'errors': errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='Write full JSON class and integrity report')
    parser.add_argument('--num-queries', type=int, default=64, help='Minimum capacity under consideration')
    args = parser.parse_args()
    if args.output and args.output.resolve() == args.manifest.resolve():
        parser.error('Output must be separate from the source manifest')
    result = preflight(args.manifest, args.num_queries)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    summary = {key: result[key] for key in ('ready', 'splits', 'query_capacity', 'provenance')}
    if result['errors']:
        summary.update(error_count=len(result['errors']), first_error=result['errors'][0])
    print(json.dumps(result if not args.output else summary, ensure_ascii=False, indent=2))
    if not result['ready']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
