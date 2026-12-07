"""Audit MFTRCAD v1 and materialize only eligible final STEP/label triples."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.import_mfinstseg_archive import safe_member, validate_part_id
from src.instances.data import DATA_VERSION, STOCK_ID, file_sha256, label_vector, validate_face_order, validate_labels


SOURCE = 'MFTRCAD_v1_Kaggle_4762595'
RELATION_TYPES = {
    'superpose_on', 'transition', 'general_paratactic', 'line_array', 'circle_array', 'mirror', 'intersecting',
}
MAX_STEP_BYTES = 64 * 1024 * 1024
MAX_LABEL_BYTES = 4 * 1024 * 1024
MAX_FACES = 1000


def index_archive(archive):
    """Select exact published result triples, without opening AAG or intermediate geometry."""
    suffixes = {'steps': (('_result.step', 'step'),),
                'labels': (('_result_rel.json', 'relation'), ('_result.json', 'label'))}
    entries = {}
    partitions = {}
    for info in archive.infolist():
        path = safe_member(info)
        if info.is_dir():
            continue
        if path.parent.name == 'partition' and path.name in {'train.txt', 'val.txt', 'test.txt'}:
            if path.stem in partitions:
                raise ValueError(f'Duplicate MFTRCAD partition {path.stem}')
            partitions[path.stem] = info
        for suffix, field in suffixes.get(path.parent.name, ()):
            if not path.name.endswith(suffix):
                continue
            part_id = path.name[:-len(suffix)]
            validate_part_id(part_id, path)
            row = entries.setdefault(part_id, {})
            if field in row:
                raise ValueError(f'Duplicate MFTRCAD {field} for {part_id}')
            row[field] = info
            break
    if len({part_id.casefold() for part_id in entries}) != len(entries):
        raise ValueError('MFTRCAD part IDs collide on a case-insensitive filesystem')
    return entries, partitions


def canonical_face_map(step_path):
    """Map the author’s TopologyExplorer face indices to canonical parser IDs."""
    from OCC.Core.TopTools import TopTools_IndexedMapOfShape
    from OCC.Extend.TopologyUtils import TopologyExplorer
    from src.holes.solids import partition_solids
    from src.parsing.step_parser import STEPParser

    part = STEPParser(heal_topology=False).parse(step_path)
    if not 0 < part.num_faces <= MAX_FACES:
        raise ValueError('STEP face count is outside audit bounds')
    validate_face_order(part)
    solids, owners = partition_solids(part)
    if len(solids) != 1 or any(owner is None for owner in owners):
        raise ValueError('Expected one uniquely owned final solid')
    canonical = TopTools_IndexedMapOfShape()
    for face in part.faces:
        canonical.Add(face)
    mapping = [canonical.FindIndex(face) - 1 for face in TopologyExplorer(part.shape).faces()]
    if len(mapping) != part.num_faces or set(mapping) != set(range(part.num_faces)):
        raise ValueError('Author and canonical STEP face indices do not map bijectively')
    return mapping, [info['type_id'] for info in part.face_analytical_info]


def convert_labels(label, relationships, mapping, surface_types):
    """Validate author masks and retain their zero-based instance IDs for relation audit."""
    count = len(mapping)
    classes = label_vector(label['cls'], 'cls', count)
    bottom = label_vector(label['bottom'], 'bottom', count)
    groups = label['seg']
    relation_rows = relationships['relation']
    if np.any((classes < 0) | (classes > 26)) or np.any((bottom != 0) & (bottom != 1)):
        raise ValueError('Invalid author class or bottom label')
    if not isinstance(groups, list) or not isinstance(relation_rows, list):
        raise ValueError('Author groups and relations must be lists')
    # Published 24/25/26 distinguish base surface kinds. Check cylindrical and
    # conical source classes against the independently parsed surface kind.
    for author_id, class_id in enumerate(classes):
        if class_id in (25, 26) and surface_types[mapping[author_id]] != class_id - 24:
            raise ValueError('Author stock surface class disagrees with STEP geometry')
    semantic = np.empty(count, dtype=np.int64)
    semantic[mapping] = np.minimum(classes, STOCK_ID)
    instance_matrix = np.zeros((count, count), dtype=np.uint8)
    owner = set()
    source_instances = []
    for group in groups:
        if not isinstance(group, list) or any(type(face) is not int or not 0 <= face < count for face in group):
            raise ValueError('Invalid author instance face ID')
        faces = sorted(mapping[face] for face in group)
        source_instances.append(faces)
        if not faces:
            continue
        if len(set(faces)) != len(faces) or owner.intersection(faces):
            raise ValueError('Author instance masks repeat or overlap faces')
        owner.update(faces)
        instance_matrix[np.ix_(faces, faces)] = 1
    if not owner:
        raise ValueError('No eligible feature instances')
    for row in relation_rows:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError('Invalid author relation record')
        name, instance_ids = row
        if (not isinstance(name, str) or name not in RELATION_TYPES or not isinstance(instance_ids, list)
                or len(instance_ids) < (3 if name in {'line_array', 'circle_array'} else 2)
                or any(type(index) is not int or not 0 <= index < len(source_instances) or not source_instances[index]
                       for index in instance_ids)
                or len(set(instance_ids)) != len(instance_ids)):
            raise ValueError('Author relation has unsupported type or incomplete instance IDs')
    training_record = {'seg': semantic.tolist(), 'inst': instance_matrix.tolist(), 'label_source': SOURCE}
    checked = validate_labels(training_record)
    return {**training_record, 'mftrcad_source': {'canonical_face_ids': mapping,
            'author_face_classes': classes.tolist(), 'author_bottom_labels': bottom.tolist(),
            'instance_face_ids': source_instances, 'relations': relation_rows}}, checked['instances']


def audit_sample(archive, output, part_id, members, materialize):
    try:
        with TemporaryDirectory() as directory:
            sizes = {kind: info.file_size for kind, info in members.items()}
            if any(not 0 < size <= (MAX_STEP_BYTES if kind == 'step' else MAX_LABEL_BYTES) for kind, size in sizes.items()):
                raise ValueError('Result member size outside audit bounds')
            step_path = Path(directory) / f'{part_id}.step'
            step_path.write_bytes(archive.read(members['step']))
            source_label = archive.read(members['label'])
            source_relation = archive.read(members['relation'])
            mapping, surface_types = canonical_face_map(step_path)
            converted, instances = convert_labels(json.loads(source_label), json.loads(source_relation), mapping, surface_types)
            payload = json.dumps(converted, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
            step_digest = file_sha256(step_path)
            if materialize:
                shutil.move(step_path, output / 'steps' / step_path.name)
                (output / 'labels' / f'{part_id}.json').write_bytes(payload)
            return {'part_id': part_id, 'step_path': f'steps/{part_id}.step', 'label_path': f'labels/{part_id}.json',
                    'family_id': f'mftrcad-v1:{part_id}',
                    'step_sha256': step_digest, 'label_sha256': hashlib.sha256(payload).hexdigest(),
                    'source_label_sha256': hashlib.sha256(source_label).hexdigest(),
                    'source_relation_sha256': hashlib.sha256(source_relation).hexdigest(),
                    'num_faces': len(mapping), 'num_instances': len(instances),
                    'class_ids': sorted({row['class_id'] for row in instances}), 'face_order_verified': True,
                    'relation_counts': dict(Counter(row[0] for row in converted['mftrcad_source']['relations']))}
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, zipfile.BadZipFile) as exc:
        return {'part_id': part_id, 'error': str(exc)}


def audit_batch(args):
    archive_path, output, batch, materialize = args
    with zipfile.ZipFile(archive_path) as archive:
        return [audit_sample(archive, output, part_id, members, materialize) for part_id, members in batch]


def _install_samples(staging, output, splits):
    for rows in splits.values():
        for row in rows:
            for kind in ('step', 'label'):
                relative = row[f'{kind}_path']
                source = staging / relative
                destination = output / relative
                if destination.is_symlink():
                    raise ValueError(f'Refusing symlink {destination}')
                try:
                    if os.name == 'nt':
                        source.rename(destination)
                    else:
                        os.link(source, destination)
                except FileExistsError:
                    if file_sha256(destination) != row[f'{kind}_sha256']:
                        raise ValueError(f'Existing file conflicts with audited member: {destination}')


def audit_archive(archive_path, output, limit, seed, workers, materialize):
    archive_path, output = Path(archive_path).resolve(), Path(output).resolve()
    with zipfile.ZipFile(archive_path) as archive:
        entries, partitions = index_archive(archive)
        complete = {part_id: members for part_id, members in entries.items() if len(members) == 3}
        if not complete:
            raise ValueError('Archive contains no complete _result STEP/label/relation triples')
        assignments = {}
        if set(partitions) == {'train', 'val', 'test'}:
            for split in ('test', 'val', 'train'):
                for value in archive.read(partitions[split]).decode('utf-8-sig').splitlines():
                    part_id = Path(value.strip()).stem.removesuffix('_result')
                    assignments.setdefault(part_id, split)
        else:
            for part_id in complete:
                score = int(hashlib.sha256(f'{seed}:{part_id}'.encode()).hexdigest()[:8], 16) % 100
                assignments[part_id] = 'train' if score < 70 else 'val' if score < 85 else 'test'
        chosen = sorted(complete.keys() & assignments.keys())
        random.Random(seed).shuffle(chosen)
        tasks = [(part_id, complete[part_id]) for part_id in chosen[:limit]]
    output.mkdir(parents=True, exist_ok=True)
    if materialize:
        for name in ('steps', 'labels'):
            path = output / name
            if path.is_symlink():
                raise ValueError(f'Refusing symlink {path}')
            path.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary)
        if materialize:
            (staging / 'steps').mkdir()
            (staging / 'labels').mkdir()
        batches = [(archive_path, staging, tasks[index::workers], materialize) for index in range(min(workers, len(tasks)))]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                audited = [row for batch in executor.map(audit_batch, batches) for row in batch]
        else:
            audited = audit_batch(batches[0]) if batches else []
        splits = {split: [] for split in ('train', 'val', 'test')}
        rejected, digests = [], set()
        order = {'test': 0, 'val': 1, 'train': 2}
        for row in sorted(audited, key=lambda candidate: (order[assignments[candidate['part_id']]], candidate['part_id'])):
            if 'error' in row:
                rejected.append(row)
            elif row['step_sha256'] in digests:
                rejected.append({'part_id': row['part_id'], 'error': 'Duplicate exact STEP content'})
            else:
                digests.add(row['step_sha256'])
                splits[assignments[row['part_id']]].append(row)
        if materialize:
            _install_samples(staging, output, splits)
    report = {'data_version': DATA_VERSION, 'source': SOURCE, 'dataset_license': 'MIT', 'path_base': '.',
              'archive_sha256': file_sha256(archive_path), 'archive_bytes': archive_path.stat().st_size,
              'official_split_available': set(partitions) == {'train', 'val', 'test'}, 'seed': seed,
              'split_method': 'publisher_partition' if set(partitions) == {'train', 'val', 'test'} else 'part_id_hash',
              'grouping_scope': 'author_result_part_id_and_exact_step_bytes; publisher_family_ids_unavailable',
              'archive_complete_triples': len(complete), 'archive_incomplete_triples': len(entries) - len(complete),
              'audited_parts': len(tasks), 'materialized': materialize, 'rejected': rejected,
              'selected_counts': {split: len(rows) for split, rows in splits.items()}, 'splits': splits}
    name = 'manifest.json' if materialize else 'audit.json'
    destination = output / name
    if destination.is_symlink():
        raise ValueError(f'Refusing symlink {destination}')
    with TemporaryDirectory(dir=output) as temporary:
        staged = Path(temporary) / name
        staged.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        staged.replace(destination)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--limit', default=128, type=int)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--workers', default=1, type=int)
    parser.add_argument('--materialize', action='store_true')
    args = parser.parse_args()
    if args.limit < 1 or args.workers < 1:
        parser.error('--limit and --workers must be positive')
    report = audit_archive(args.archive, args.output_dir, args.limit, args.seed, args.workers, args.materialize)
    print(json.dumps({key: report[key] for key in ('archive_complete_triples', 'audited_parts', 'selected_counts')},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
