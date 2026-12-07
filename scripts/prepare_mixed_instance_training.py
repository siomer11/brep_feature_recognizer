"""Append audited MFTRCAD training rows to MFInstSeg with the original locked evaluation splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.materialize_mfinstseg_frozen import check_existing_manifest, publish_json
from src.instances.data import DATA_VERSION, file_sha256
from src.instances.subtype_supplement import validate_supplement
from src.instances.training import manifest_digest, read_manifest


MIXED_SOURCE = 'MFInstSeg_plus_MFTRCAD'


def _absolute_rows(manifest_path, document, split):
    base = manifest_path.parent / document.get('path_base', '.')
    return [{**row, **{key: str((base / row[key]).resolve()) for key in ('step_path', 'label_path')}}
            for row in document['splits'][split]]


def prepare_mixed_training(base_path, external_path):
    from scripts.audit_mftrcad import SOURCE as mftrcad_source

    base, external = read_manifest(base_path), read_manifest(external_path)
    if base.get('source') != 'official_MFInstSeg' or base.get('data_version') != DATA_VERSION:
        raise ValueError('Expected the audited MFInstSeg base manifest')
    if (external.get('source') != mftrcad_source or external.get('data_version') != DATA_VERSION
            or external.get('materialized') is not True):
        raise ValueError('Expected the audited MFTRCAD manifest in the MFInstSeg label format')
    validate_supplement(base, external)
    external_train = _absolute_rows(external_path, external, 'train')
    if not external_train or not all(row.get('face_order_verified') is True for row in external_train):
        raise ValueError('MFTRCAD requires nonempty training with verified canonical face order')
    for row in external_train:
        for kind in ('step', 'label'):
            if file_sha256(row[f'{kind}_path']) != row[f'{kind}_sha256']:
                raise ValueError(f"MFTRCAD {kind} changed after audit: {row['part_id']}")
    splits = {split: _absolute_rows(base_path, base, split) for split in ('train', 'val', 'test')}
    splits['train'].extend({**row, 'dataset_source': external['source']} for row in external_train)
    return {'source': MIXED_SOURCE, 'data_version': DATA_VERSION, 'splits': splits,
            'selected_counts': {split: len(rows) for split, rows in splits.items()},
            'training_sources': {
                'base_manifest_digest': manifest_digest(base_path),
                'additional_source': external['source'],
                'additional_manifest_digest': manifest_digest(external_path),
                'additional_train_parts': len(external_train),
                'additional_part_ids': [row['part_id'] for row in external_train],
            }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-manifest', type=Path, required=True)
    parser.add_argument('--mftrcad-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (args.base_manifest.resolve(), args.mftrcad_manifest.resolve()):
        parser.error('Use a separate output path for the mixed manifest')
    report = prepare_mixed_training(args.base_manifest, args.mftrcad_manifest)
    if not check_existing_manifest(args.output, report):
        publish_json(args.output, report)
    print(json.dumps({'output': str(args.output), 'counts': report['selected_counts'],
                      'additional_train_parts': report['training_sources']['additional_train_parts']}), flush=True)


if __name__ == '__main__':
    main()
