"""Reserve a family-isolated industrial cohort before human instance review."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.instances.data import file_sha256


PARTS = {'train': 24, 'val': 12, 'test': 24}
FAMILIES = {'train': 8, 'val': 4, 'test': 6}
TEST_BINS = {'1-59': 8, '60-199': 8, '200+': 8}
DEVELOPMENT_CASES = {'23', '009', '54', '71', '364',
                     '00000558_41a24c0b74a34217832f5af0_step_009'}
PROTOCOL = dict(parts=PARTS, minimum_families=FAMILIES, test_face_bins=TEST_BINS)


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def _size(row):
    count = row['num_faces']
    return '1-59' if count < 60 else '60-199' if count < 200 else '200+'


def _token(value):
    return isinstance(value, str) and bool(value) and value == value.strip()


def _slug(row):
    return f"{row['source']}_{Path(row['filename']).stem}"


def _inventory(path):
    document = _read(path)
    if not isinstance(document, dict) or document.get('formal_evaluation_eligible') is False:
        raise ValueError('Use the original STEP inventory instead of a visual draft intake')
    entries = document.get('records')
    if not isinstance(entries, list):
        raise ValueError('Original STEP inventory requires a records list')
    records = {}
    for row in entries:
        if not isinstance(row, dict):
            raise ValueError('Original STEP inventory contains an invalid record')
        if not row.get('shape_valid') or row.get('duplicate_of'):
            continue
        digest = row.get('part_sha256')
        if (not isinstance(digest, str) or re.fullmatch('[0-9a-f]{64}', digest) is None
                or any(not _token(row.get(field)) for field in ('filename', 'source', 'path', 'family_id'))
                or type(row.get('num_faces')) is not int or row['num_faces'] < 1):
            raise ValueError('Inventory contains an unaudited canonical STEP record')
        if digest in records:
            raise ValueError('Inventory contains repeated STEP content without a duplicate marker')
        records[digest] = row
    return records


def _human_review(path, records):
    if path is None:
        return {}, None
    document = _read(path)
    if (not isinstance(document, dict) or document.get('schema_version') != 1
            or not _token(document.get('reviewer')) or not isinstance(document.get('entries'), list)):
        raise ValueError('Family review needs schema_version 1, a reviewer name and entries')
    result = {}
    for row in document['entries']:
        if not isinstance(row, dict):
            raise ValueError('Invalid human family review row')
        digest, exposure, family = row.get('step_sha256'), row.get('exposure'), row.get('family_id')
        if (not isinstance(digest, str) or digest not in records or digest in result
                or exposure not in ('never_used', 'development', 'unknown')):
            raise ValueError('Human review identity is unknown, repeated or has an invalid exposure')
        if (family is not None and not _token(family)) or (exposure == 'never_used' and family is None):
            raise ValueError('An unseen STEP requires a reviewed family ID')
        result[digest] = row
    return result, document['reviewer']


def _exposures(paths):
    hashes, families = set(), set()
    for path in paths:
        data = _read(path)
        if not isinstance(data, dict) or not isinstance(data.get('selected'), list):
            raise ValueError('Exposure manifest requires an explicit selected list')
        for row in data['selected']:
            if not isinstance(row, dict):
                raise ValueError('Exposure manifest contains an invalid record')
            if row.get('part_sha256'):
                hashes.add(row['part_sha256'])
            if row.get('family_id'):
                families.add(row['family_id'])
    return hashes, families


def _families(records, reviews, exposed_hashes, exposed_families, *, pending_groups=None):
    """Unify human family decisions with raw inventory near-duplicate groups."""
    parent = {key: key for key in records}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    keys = {}
    for digest, row in records.items():
        review = reviews.get(digest, {})
        for identity in (('candidate', row['family_id']), ('geometry', row.get('geometric_family_candidate')),
                         ('reviewed', review.get('family_id'))):
            if identity[1]:
                first = keys.setdefault(identity, digest)
                parent[find(digest)] = find(first)
    groups = defaultdict(list)
    for digest, row in records.items():
        groups[find(digest)].append(row)
    eligible, excluded = [], Counter()
    for group in groups.values():
        annotations = [reviews.get(row['part_sha256'], {}) for row in group]
        reviewed_ids = {review['family_id'] for review in annotations if review.get('family_id')}
        old_ids = {row['family_id'] for row in group}
        reserved = any(row.get('family_reserved_split') == 'test' for row in group)
        known = any(Path(row['filename']).stem.casefold() in DEVELOPMENT_CASES
                    or row.get('family_reserved_split') == 'dev'
                    or row['part_sha256'] in exposed_hashes for row in group)
        exposed = known or bool((old_ids | reviewed_ids) & exposed_families) or any(
            review.get('exposure') == 'development' for review in annotations)
        if exposed:
            excluded['development_family_parts'] += len(group)
        elif any(review.get('exposure') != 'never_used' for review in annotations):
            excluded['awaiting_family_or_exposure_review_parts'] += len(group)
            if pending_groups is not None:
                pending_groups.append(group)
        else:
            # A raw near-duplicate group can connect several human-assigned labels.
            # Keep that conservative group as a single split and counting unit.
            if len(reviewed_ids) == 1:
                family = next(iter(reviewed_ids))
            else:
                key = sha256(json.dumps(sorted(reviewed_ids)).encode()).hexdigest()
                family = f'audited-family-{key}'
            eligible.extend(dict(row, family_id=family, human_family_id=review['family_id'],
                                 candidate_family_id=row['family_id'], test_only_reservation=reserved)
                            for row, review in zip(group, annotations))
    return eligible, dict(excluded)


def _reserve(rows, seed):
    split_names = tuple(PARTS)
    width = len(split_names)
    if (len(rows) < sum(PARTS.values()) or len({row['family_id'] for row in rows}) < sum(FAMILIES.values())
            or any(sum(_size(row) == name for row in rows) < count for name, count in TEST_BINS.items())):
        return None
    rows = sorted(rows, key=lambda row: sha256(f"{seed}:{row['part_sha256']}".encode()).digest())
    families = defaultdict(list)
    for i, row in enumerate(rows):
        families[row['family_id']].append(i)
    model_size = width * (len(rows) + len(families))
    columns, axes, values, lower, upper = [], [], [], [], []

    def limit(coefficients, low, high):
        for column, value in coefficients:
            columns.append(column)
            axes.append(len(lower))
            values.append(value)
        lower.append(low)
        upper.append(high)

    objective = np.zeros(model_size)
    ceiling = np.ones(model_size)
    for split, name in enumerate(split_names):
        parts = [width * i + split for i in range(len(rows))]
        limit(((i, 1) for i in parts), PARTS[name], PARTS[name])
        memberships = [width * (len(rows) + i) + split for i in range(len(families))]
        limit(((i, 1) for i in memberships), FAMILIES[name], np.inf)
        for row_index, column in enumerate(parts):
            digest = sha256(f"{seed}:{name}:{rows[row_index]['part_sha256']}".encode()).digest()
            objective[column] = int.from_bytes(digest[:4], 'big') / 2**32
            if name != 'test' and rows[row_index]['test_only_reservation']:
                ceiling[column] = 0
        if name == 'test':
            for tag, count in TEST_BINS.items():
                limit(((column, 1) for column, row in zip(parts, rows) if _size(row) == tag), count, count)
    for index, indices in enumerate(families.values(), len(rows)):
        limit(((width * index + split, 1) for split in range(width)), 0, 1)
        for split in range(width):
            family_col = width * index + split
            members = [(width * i + split, -1) for i in indices]
            # The family variable is one exactly when there is a selected member.
            limit([*members, (family_col, 1)], -np.inf, 0)
            for member, _ in members:
                limit(((member, 1), (family_col, -1)), -np.inf, 0)
    by_name = defaultdict(list)
    for index, row in enumerate(rows):
        by_name[_slug(row).casefold()].append(index)
    for indices in by_name.values():
        if len(indices) > 1:
            limit(((width * i + split, 1) for i in indices for split in range(width)), 0, 1)
    matrix = coo_matrix((values, (axes, columns)), shape=(len(lower), model_size)).tocsc()
    result = milp(objective, integrality=np.ones(model_size), bounds=Bounds(0, ceiling),
                  constraints=LinearConstraint(matrix, lower, upper))
    if result.status == 2:
        return None
    if not result.success:
        raise ValueError(f'Could not reserve a reviewed family split: {result.message}')
    return [dict(row, annotation_split=name, family_reserved_split=name, face_count_bin=_size(row))
            for split, name in enumerate(split_names) for index, row in enumerate(rows)
            if result.x[width * index + split] > .5]


def _review_queue(groups, seed):
    """Prioritize complete candidate families using inventory metadata only."""
    inventory, grouped = [], {}
    for group in groups:
        rows = sorted(group, key=lambda row: row['part_sha256'])
        review_group_id = rows[0]['part_sha256']
        reserved = any(row.get('family_reserved_split') == 'test' for row in rows)
        inventory.extend(dict(row, family_id=review_group_id, test_only_reservation=reserved) for row in rows)
        grouped[review_group_id] = dict(group_id=review_group_id, test_only_reservation=reserved,
            face_bins=dict(Counter(_size(row) for row in rows)), members=[
                dict(step_sha256=row['part_sha256'], filename=row['filename'], source=row['source'],
                     path=row['path'], num_faces=row['num_faces'], candidate_family_id=row['family_id']) for row in rows])
    # This allocation estimates the review workload. It is never published as a split.
    plan = _reserve(inventory, seed) or []
    priority = {row['family_id'] for row in plan}
    queue = sorted(grouped.values(), key=lambda row: (row['group_id'] not in priority, row['group_id']))
    for family in queue:
        family['priority'] = family['group_id'] in priority
    return dict(schema_version=1, formal_evaluation_eligible=False, requires_human_review=True,
                priority_families=len(priority), priority_parts=sum(len(grouped[key]['members']) for key in priority),
                candidate_families=len(queue), candidate_parts=len(inventory),
                priority_queue_available=bool(plan), families=queue)


def prepare(inventory, output, *, family_review=None, exposure_manifests=(), seed=42):
    inventory, output = Path(inventory).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a fresh output directory to preserve review decisions and annotations')
    records = _inventory(inventory)
    reviews, reviewer = _human_review(family_review, records)
    hashes, families = _exposures(exposure_manifests)
    pending_groups = []
    eligible, excluded = _families(records, reviews, hashes, families, pending_groups=pending_groups)
    selected = _reserve(eligible, seed)
    report = dict(schema_version=1, status='awaiting_instance_review' if selected else 'review_intake_blocked',
                  source_inventory_sha256=file_sha256(inventory),
                  family_review_sha256=file_sha256(family_review) if family_review else None,
                  exposure_manifest_sha256=[file_sha256(path) for path in exposure_manifests],
                  protocol=PROTOCOL, inventory_parts=len(records), excluded=excluded,
                  audited_unseen_parts=len(eligible), audited_unseen_families=len({row['family_id'] for row in eligible}),
                  audited_unseen_face_bins=dict(Counter(_size(row) for row in eligible)),
                  ready_for_labeled_training=False)
    if selected:
        slugs = set()
        for row in selected:
            path = Path(row['path']).resolve()
            slug = _slug(row)
            if (path.suffix.casefold() not in ('.step', '.stp') or path.name != row['filename']
                    or Path(slug).name != slug or slug.casefold() in slugs
                    or file_sha256(path) != row['part_sha256']):
                raise ValueError('Selected STEP identity or annotation export name has changed or collides')
            slugs.add(slug.casefold())
            row.update(path=str(path), annotation_path=str(output / 'annotations' / f'{slug}.json'),
                       family_review_required=False, exposure_confirmed='never_used',
                       blind_review=row['annotation_split'] == 'test')
    output.mkdir(parents=True, exist_ok=True)
    _write(output / 'preflight.json', report)
    if not selected:
        if family_review is None:
            queue = _review_queue(pending_groups, seed)
            _write(output / 'family_review_queue.json', queue)
            ordered = [member['step_sha256'] for family in queue['families'] for member in family['members']]
            queued = set(ordered)
            ordered.extend(sorted(records.keys() - queued))
            template = dict(schema_version=1, reviewer='', entries=[
                dict(step_sha256=digest, family_id=None, exposure='unknown',
                     candidate_family_id=row['family_id'], filename=row['filename'], source=row['source'],
                     num_faces=row['num_faces']) for digest, row in ((key, records[key]) for key in ordered)])
            _write(output / 'family_review_template.json', template)
            if queue['priority_parts']:
                first = template['entries'][:queue['priority_parts']]
                _write(output / 'priority_family_review_template.json', dict(template, entries=first))
        return report
    (output / 'annotations').mkdir()
    for row in selected:
        count = row['num_faces']
        draft = dict(schema_version='brep-instance-annotation-v1', part_sha256=row['part_sha256'],
                     part=row['filename'], num_faces=count, semantic_labels=[None] * count, instances=[],
                     ignored_face_ids=[], unlabeled_face_ids=list(range(count)), annotation_complete=False,
                     review_confirmed=False, family_id=row['family_id'], family_review_required=False)
        _write(Path(row['annotation_path']), draft)
    intake = dict(schema_version=1, source='human_reviewed_industrial_intake',
                  formal_evaluation_eligible=True, reviewer=reviewer, seed=seed,
                  sources=sorted({str(Path(row['path']).parent) for row in selected}),
                  cohort_protocol=PROTOCOL, source_inventory_sha256=report['source_inventory_sha256'],
                  family_review_sha256=report['family_review_sha256'],
                  exposure_manifest_sha256=report['exposure_manifest_sha256'],
                  selected_counts=PARTS, status=report['status'], selected=selected)
    _write(output / 'manifest.json', intake)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--family-review', type=Path)
    parser.add_argument('--exposure-manifest', type=Path, action='append', default=[])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    result = prepare(args.inventory, args.output_dir, family_review=args.family_review,
                     exposure_manifests=args.exposure_manifest, seed=args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
