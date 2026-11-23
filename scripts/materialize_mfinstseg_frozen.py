"""Materialize an audited MFInstSeg split without selecting or reordering parts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.import_mfinstseg_archive import (
    SPLITS,
    check_output_directories,
    import_member,
    selected_archive_members,
    validate_part_id,
)


def portable_manifest(source):
    """Preserve record identity, order, and split membership while rebasing paths."""
    if not isinstance(source, dict) or source.get('source') != 'official_MFInstSeg':
        raise ValueError('Expected an audited official MFInstSeg manifest')
    splits = source.get('splits')
    if not isinstance(splits, dict) or set(splits) != set(SPLITS):
        raise ValueError('Expected frozen train, validation, and test splits')
    portable = {**source, 'dataset_root': '.', 'path_base': '.', 'splits': {}}
    ids, step_hashes = set(), set()
    for split in SPLITS:
        rows = splits[split]
        if not isinstance(rows, list):
            raise ValueError(f'Frozen split {split} must contain a record list')
        portable['splits'][split] = []
        for row in rows:
            part_id = row.get('part_id') if isinstance(row, dict) else None
            validate_part_id(part_id, split)
            for field in ('step_sha256', 'label_sha256'):
                if not isinstance(row.get(field), str) or re.fullmatch(r'[0-9a-f]{64}', row[field]) is None:
                    raise ValueError(f'Missing frozen SHA-256: {part_id} {field}')
            if part_id.casefold() in ids or row['step_sha256'] in step_hashes:
                raise ValueError(f'Duplicate frozen part ID or STEP content: {part_id}')
            ids.add(part_id.casefold())
            step_hashes.add(row['step_sha256'])
            portable['splits'][split].append({**row, 'step_path': f'steps/{part_id}.step',
                                             'label_path': f'labels/{part_id}.json'})
    counts = {split: len(rows) for split, rows in portable['splits'].items()}
    if not ids or source.get('selected_counts', counts) != counts:
        raise ValueError('Frozen split counts differ from the audited manifest')
    return portable


def publish_json(path, document, *, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, prefix='.mfinstseg-',
                                         suffix='.partial', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(document, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        if replace:
            temporary.replace(path)
        elif os.name == 'nt':
            temporary.rename(path)
        else:
            os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def check_existing_manifest(path, expected):
    exists = path.exists()
    if path.is_symlink() or (exists and json.loads(path.read_text(encoding='utf-8-sig')) != expected):
        raise ValueError(f'Existing manifest differs from the frozen subset; preserved: {path}')
    return exists


def materialize_frozen_subset(source_path, archive_path, output, audit_path=None):
    source_path, archive_path, output = (Path(path).resolve() for path in (source_path, archive_path, output))
    manifest_path = output / 'manifest.json'
    audit_path = Path(audit_path).resolve() if audit_path is not None else None
    if source_path == manifest_path:
        raise ValueError('Output must preserve the original frozen manifest')
    if audit_path is not None and (audit_path in (source_path, archive_path, manifest_path)
            or any(audit_path.is_relative_to(output / name) for name in ('steps', 'labels'))):
        raise ValueError('Audit output must be separate from the dataset and source manifests')
    original_bytes = source_path.read_bytes()
    manifest = portable_manifest(json.loads(original_bytes.decode('utf-8-sig')))
    rows = [row for split in SPLITS for row in manifest['splits'][split]]
    check_output_directories(output)
    check_existing_manifest(manifest_path, manifest)
    audit = {
        'source_manifest': str(source_path), 'source_manifest_file_sha256': hashlib.sha256(original_bytes).hexdigest(),
        'archive': str(archive_path), 'manifest': str(manifest_path),
        'split_counts': {split: len(manifest['splits'][split]) for split in SPLITS},
        'expected_files': len(rows) * 2, 'extracted_files': 0, 'verified_existing_files': 0,
        'verified_bytes': 0, 'errors': [], 'ready': False,
    }
    with zipfile.ZipFile(archive_path) as archive:
        all_members = archive.infolist()
        members = selected_archive_members(all_members, {row['part_id'] for row in rows})
        for row in rows:
            for kind in ('step', 'label'):
                count = len(members.get((row['part_id'], kind), ()))
                if count != 1:
                    audit['errors'].append({'part_id': row['part_id'], 'kind': kind,
                                            'reason': f'Expected one archive member, found {count}'})
        if not audit['errors']:
            for i, row in enumerate(rows, 1):
                for kind in ('step', 'label'):
                    info, = members[row['part_id'], kind]
                    try:
                        verified = import_member(archive, info, output / row[f'{kind}_path'],
                                                 expected_sha256=row[f'{kind}_sha256'])
                    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as error:
                        audit['errors'].append({'part_id': row['part_id'], 'kind': kind, 'reason': str(error)})
                    else:
                        audit[verified['status'] + '_files'] += 1
                        audit['verified_bytes'] += verified['bytes']
                if i % 1000 == 0:
                    print(f'Checked {i}/{len(rows)} frozen pairs', flush=True)
    if not audit['errors']:
        if not check_existing_manifest(manifest_path, manifest):
            try:
                publish_json(manifest_path, manifest)
            except FileExistsError:
                if not check_existing_manifest(manifest_path, manifest):
                    raise
        audit['portable_manifest_file_sha256'] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        audit['ready'] = True
    if audit_path is not None:
        publish_json(audit_path, audit, replace=True)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen-manifest', type=Path, default=ROOT / 'outputs/mfinstseg_official_manifest.json')
    parser.add_argument('--archive', type=Path, default=ROOT / 'data/external_benchmarks/MFInstSeg/data2.zip')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/MFInstSeg_frozen')
    parser.add_argument('--audit-output', type=Path, default=ROOT / 'outputs/mfinstseg_frozen_materialization.json')
    args = parser.parse_args()
    result = materialize_frozen_subset(args.frozen_manifest, args.archive, args.output, args.audit_output)
    print(json.dumps(result, ensure_ascii=False))
    if not result['ready']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
