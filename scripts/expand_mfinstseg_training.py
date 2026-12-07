"""Grow an official MFInstSeg training split while preserving its frozen evaluation rows."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.audit_mfinstseg import collect_official_records, verify_step_geometry
from scripts.materialize_mfinstseg_frozen import check_existing_manifest, portable_manifest, publish_json
from src.instances.data import class_covering_subset, file_sha256


def _verify(record, cache_dir):
    try:
        if cache_dir is None:
            verify_step_geometry(record)
        else:
            from src.instances.data import load_instance_sample
            from src.instances.unified_data import add_geometry_evidence
            sample = load_instance_sample(record['step_path'], record['label_path'], cache_dir)
            add_geometry_evidence(sample, cache_dir)
    except (ValueError, RuntimeError) as error:
        return str(error)
    return None


def expand_training_split(dataset_root, partition_dir, frozen_path, train_parts, seed, workers, cache_dir=None):
    frozen = portable_manifest(json.loads(frozen_path.read_text(encoding='utf-8-sig')))
    retained = frozen['splits']
    added_count = train_parts - len(retained['train'])
    if added_count < 1 or workers < 1:
        raise ValueError('Request more training rows than the frozen set and at least one worker')
    if not all(row.get('face_order_verified') for rows in retained.values() for row in rows):
        raise ValueError('The frozen manifest must have verified canonical face order')
    print('Auditing source partitions, labels and STEP hashes', flush=True)
    candidates, excluded = collect_official_records(dataset_root, partition_dir)
    available = {split: len(rows) for split, rows in candidates.items()}
    for split, rows in retained.items():
        source_by_id = {row['part_id']: row for row in candidates[split]}
        for row in rows:
            source = source_by_id.get(row['part_id'])
            if source is None or any(row[key] != source[key] for key in ('step_sha256', 'label_sha256')):
                raise ValueError(f"Frozen {split} row is missing or changed in the official source: {row['part_id']}")

    existing_train = {row['part_id'] for row in retained['train']}
    pending = [row for row in candidates['train'] if row['part_id'] not in existing_train]
    verified, attempts = [], 0
    with ProcessPoolExecutor(max_workers=workers) as executor:
        while len(verified) < added_count:
            need = added_count - len(verified)
            if len(pending) < need:
                raise ValueError(f'Insufficient verified training additions for {train_parts} total parts')
            selected = class_covering_subset(pending, need, seed)
            selected_ids = {row['part_id'] for row in selected}
            pending = [row for row in pending if row['part_id'] not in selected_ids]
            for row, error in zip(selected, executor.map(_verify, selected, repeat(cache_dir), chunksize=4), strict=True):
                attempts += 1
                if error is None:
                    verified.append({**row, 'face_order_verified': True})
                else:
                    excluded.append({'part_id': row['part_id'], 'excluded_split': 'train',
                                     'reason': 'invalid_selected_geometry', 'error': error})
                if attempts % 250 == 0 or len(verified) == added_count:
                    print(f'Verified {len(verified)}/{added_count} new training parts ({attempts} checked)', flush=True)

    splits = {**retained, 'train': retained['train'] + verified}
    counts = {split: len(rows) for split, rows in splits.items()}
    document = {**frozen, 'splits': splits, 'seed': seed, 'requested_counts': counts,
                'available_counts': available, 'label_valid_counts': available, 'selected_counts': counts,
                'geometry_parse_attempts': attempts, 'geometry_audit_scope': 'new_train_rows_and_verified_frozen_rows',
                'feature_cache_records': added_count if cache_dir is not None else 0,
                'class_part_counts': {split: dict(Counter(class_id for row in rows for class_id in row['class_ids']))
                                      for split, rows in splits.items()},
                'shortfall': dict.fromkeys(counts, 0), 'excluded': excluded,
                'expansion': {'frozen_manifest_sha256': file_sha256(frozen_path),
                              'partition_sha256': {split: file_sha256(partition_dir / f'{split}.txt') for split in counts},
                              'preserved_counts': {split: len(rows) for split, rows in retained.items()},
                              'added_train_parts': added_count}}
    output = portable_manifest(document)
    return {**output, 'dataset_root': str(dataset_root.resolve()), 'path_base': str(dataset_root.resolve())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', required=True, type=Path)
    parser.add_argument('--partition-dir', required=True, type=Path)
    parser.add_argument('--frozen-manifest', required=True, type=Path)
    parser.add_argument('--train-parts', required=True, type=int)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--workers', default=4, type=int)
    parser.add_argument('--cache-dir', type=Path, help='Also prepare neural and hole-geometry caches for the new train rows')
    args = parser.parse_args()
    if args.output.resolve() == args.frozen_manifest.resolve() or args.output.exists() or args.output.is_symlink():
        parser.error('Use a fresh output path for the expanded manifest')
    result = expand_training_split(args.dataset_root, args.partition_dir, args.frozen_manifest,
                                   args.train_parts, args.seed, args.workers, args.cache_dir)
    if not check_existing_manifest(args.output, result):
        publish_json(args.output, result)
    print(json.dumps({'output': str(args.output), 'selected_counts': result['selected_counts'],
                      'added_train_parts': result['expansion']['added_train_parts']}), flush=True)


if __name__ == '__main__':
    main()
