"""Inventory real STEP sources and prepare unlabelled, family-separated annotation candidates.

This script reads source files only. Geometric family hashes are candidates for
human review, not a proof of geometric equivalence or independently labelled data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def inspect_geometry(path):
    from OCC.Core.STEPControl import STEPControl_Reader
    from OCC.Core.IFSelect import IFSelect_RetDone
    from OCC.Core.TopExp import topexp
    from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_SOLID, TopAbs_EDGE
    from OCC.Core.TopTools import TopTools_IndexedMapOfShape
    from OCC.Core.TopoDS import topods
    from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
    from OCC.Core.BRepCheck import BRepCheck_Analyzer
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.GProp import GProp_GProps
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError('STEP ReadFile failed')
    if reader.TransferRoots() == 0:
        raise ValueError('No transferable roots')
    shape = reader.OneShape()
    if shape.IsNull():
        raise ValueError('Null STEP shape')
    faces = TopTools_IndexedMapOfShape()
    edges = TopTools_IndexedMapOfShape()
    solids = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_FACE, faces)
    topexp.MapShapes(shape, TopAbs_EDGE, edges)
    topexp.MapShapes(shape, TopAbs_SOLID, solids)
    descriptors = []
    for index in range(1, faces.Extent() + 1):
        face = topods.Face(faces.FindKey(index))
        prop = GProp_GProps()
        brepgprop.SurfaceProperties(face, prop)
        descriptors.append((int(BRepAdaptor_Surface(face, True).GetType()), float(prop.Mass())))
    total_area = sum(a for _, a in descriptors)
    if not descriptors or total_area <= 0:
        raise ValueError('No positive-area faces')
    # Sorted surface types and normalized areas survive face permutations and
    # rigid transforms; the coarse rounding deliberately groups near variants.
    signature = {'faces': faces.Extent(), 'edges': edges.Extent(), 'solids': solids.Extent(),
                 'type_area_ratios': sorted((t, round(a / total_area, 3)) for t, a in descriptors)}
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    return dict(num_faces=faces.Extent(), num_edges=edges.Extent(), num_solids=solids.Extent(),
                shape_valid=bool(BRepCheck_Analyzer(shape).IsValid()), surface_area=total_area,
                surface_types=dict(Counter(str(t) for t, _ in descriptors)),
                geometric_family_candidate=digest)


def assign_families(records):
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, record in enumerate(records):
        keys = ['geometry:' + record['geometric_family_candidate']]
        match = re.search(r'_([a-fA-F0-9]{32})_step_', record['filename'])
        if match:
            keys.append('source:' + match.group(1).lower())
        for key in keys:
            if key in seen:
                a, b = find(i), find(seen[key])
                parent[max(a, b)] = min(a, b)
            else:
                seen[key] = i
    groups = defaultdict(list)
    for i, record in enumerate(records):
        groups[find(i)].append(record)
    for members in groups.values():
        token = hashlib.sha256('|'.join(sorted(r['part_sha256'] for r in members)).encode()).hexdigest()[:16]
        for record in members:
            record['family_id'] = 'candidate-' + token
            record['family_review_required'] = True
    return records


def select_candidates(records, dev_count=10, test_count=20, seed=42):
    # One representative per candidate family, alternating sources. Other
    # family members inherit the selected split and cannot enter the other set.
    families = {}
    for record in sorted(records, key=lambda r: (r['num_faces'], r['path'])):
        if record['shape_valid'] and record.get('duplicate_of') is None:
            families.setdefault(record['family_id'], record)
    buckets = defaultdict(list)
    for record in families.values():
        buckets[record['source']].append(record)
    rng = random.Random(seed)
    for items in buckets.values():
        rng.shuffle(items)
    selected = []
    while len(selected) < dev_count + test_count and any(buckets.values()):
        for source in sorted(buckets):
            if buckets[source] and len(selected) < dev_count + test_count:
                selected.append(buckets[source].pop())
    family_splits = {}
    for i, record in enumerate(selected):
        # Interleave development selection across source buckets.
        record['annotation_split'] = 'dev' if i % 3 == 0 and sum(v == 'dev' for v in family_splits.values()) < dev_count else 'test'
        family_splits[record['family_id']] = record['annotation_split']
    if len(selected) == dev_count + test_count:
        assert sum(r['annotation_split'] == 'dev' for r in selected) == dev_count
    for record in records:
        record['family_reserved_split'] = family_splits.get(record['family_id'])
    return selected


def prepare_difficult_cases(intake_path, output):
    intake_path, output = Path(intake_path), Path(output).resolve()
    if output == intake_path.resolve().parent:
        raise ValueError('Use a separate output directory for difficult development cases')
    intake = json.loads(intake_path.read_text(encoding='utf-8-sig'))
    valid = [r for r in intake['records'] if r.get('shape_valid') and not r.get('duplicate_of')]
    reserves = {r['family_id']: r['annotation_split'] for r in intake['selected']}
    locked = [r for r in intake['selected'] if r['annotation_split'] == 'test']
    selected, used = [], set()

    def select(record, reason):
        family = record['family_id']
        if family in used:
            raise ValueError(f'Overlapping difficult-case family: {family}')
        if file_hash(record['path']) != record['part_sha256']:
            raise ValueError(f"STEP changed since inventory: {record['filename']}")
        used.add(family)
        selected.append(dict(record, annotation_split='dev', family_reserved_split='dev',
                             family_review_required=True, selection_reason=reason))

    for filename in ('71.step', '54.step', '364.step'):
        matches = [r for r in valid if r['source'].casefold() == 'hole' and r['filename'].lower() == filename]
        if len(matches) != 1:
            raise ValueError(f'Expected one valid Hole/{filename} in inventory')
        select(matches[0], 'previously_debugged_regression')

    def surfaces(record, type_id):
        return record.get('surface_types', {}).get(type_id, 0)

    # Prefer established development cases when a proxy can be satisfied there.
    # Surface counts indicate review priorities, not predicted instance labels.
    proxies = (
        ('assembly_candidate', lambda r: r.get('num_solids', 0) > 1,
         lambda r: (r['num_solids'], r['num_faces'])),
        ('mixed_cylindrical_conical_candidate', lambda r: surfaces(r, '1') and surfaces(r, '2'),
         lambda r: (surfaces(r, '2'), surfaces(r, '1'))),
        ('cylindrical_detail_candidate', lambda r: surfaces(r, '1') > 0,
         lambda r: (surfaces(r, '1'), r['num_faces'])),
    )
    for reason, eligible, rank in proxies:
        candidates = [r for r in valid if r['family_id'] not in used
                      and reserves.get(r['family_id']) != 'test' and eligible(r)]
        if not candidates:
            raise ValueError(f'No independently reserved candidate for {reason}')
        best = min(candidates, key=lambda r: (reserves.get(r['family_id']) != 'dev',
                                              *(-value for value in rank(r)), r['path']))
        select(best, reason)

    # Audit original reservations and propose replacement families if needed.
    # Proposals remain outside the original benchmark manifest and holdout.
    conflicts = [r for r in locked if r['family_id'] in used]
    replacements = []
    free = [r for r in valid if r['family_id'] not in used and r['family_id'] not in reserves]
    for record in sorted(free, key=lambda r: (r['source'], r['num_faces'], r['path'])):
        if len(replacements) == len(conflicts):
            break
        if all(r['family_id'] != record['family_id'] for r in replacements):
            replacements.append(record)

    annotation_dir = output / 'annotations'
    annotation_dir.mkdir(parents=True, exist_ok=True)
    for record in selected:
        destination = annotation_dir / f"{record['source']}_{Path(record['filename']).stem}.json"
        previous = Path(record['annotation_path']) if record.get('annotation_path') else None
        if not destination.exists():
            empty = dict(schema_version='brep-instance-annotation-v1', part_sha256=record['part_sha256'],
                         part=record['filename'], num_faces=record['num_faces'],
                         semantic_labels=[None] * record['num_faces'], instances=[], ignored_face_ids=[],
                         unlabeled_face_ids=list(range(record['num_faces'])), annotation_complete=False,
                         review_confirmed=False, family_id=record['family_id'], family_review_required=True)
            if previous is not None and previous.is_file():
                old = json.loads(previous.read_text(encoding='utf-8-sig'))
                if old.get('part_sha256') != record['part_sha256']:
                    raise ValueError(f"Previous annotation SHA256 mismatch: {record['filename']}")
                empty = old
            try:
                with destination.open('x', encoding='utf-8') as stream:
                    json.dump(empty, stream, ensure_ascii=False, indent=2)
            except FileExistsError:
                pass  # A concurrent reviewer created the draft.
        record['annotation_path'] = str(destination)

    result = dict(schema_version=1, sources=intake['sources'], source_manifest=str(intake_path.resolve()),
                  status='development_candidates_require_manual_family_and_instance_review',
                  selected_counts={'dev': len(selected)}, selected=selected,
                  locked_family_audit=dict(original_rows=len(locked), conflicts=conflicts,
                                           replacement_proposals=replacements))
    (output / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


def prepare(sources, output, parse=True, seed=42):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records, invalid, seen = [], [], {}
    paths = [(Path(source).name, path) for source in sources
             for path in sorted(Path(source).rglob('*')) if path.is_file() and path.suffix.lower() in ('.step', '.stp')]
    progress_path = output / 'inventory_progress.jsonl'
    with progress_path.open('w', encoding='utf-8') as progress:
        for index, (source, path) in enumerate(paths):
            record = dict(source=source, filename=path.name, path=str(path.resolve()),
                          bytes=path.stat().st_size, part_sha256=file_hash(path), annotation_status='unlabelled')
            try:
                if parse:
                    record.update(inspect_geometry(path))
                else:
                    record.update(num_faces=None, shape_valid=None, geometric_family_candidate=record['part_sha256'])
                record['duplicate_of'] = seen.get(record['part_sha256'])
                seen.setdefault(record['part_sha256'], record['path'])
                records.append(record)
            except Exception as exc:
                record['error'] = f'{type(exc).__name__}: {exc}'
                invalid.append(record)
            progress.write(json.dumps(record, ensure_ascii=False) + '\n')
            progress.flush()
            if (index + 1) % 25 == 0:
                print(f'Inspected {index + 1}/{len(paths)}', flush=True)
    assign_families(records)
    selected = select_candidates(records, seed=seed) if parse else []
    annotation_dir = output / 'annotations'
    annotation_dir.mkdir(exist_ok=True)
    for record in selected:
        slug = record['source'] + '_' + Path(record['filename']).stem
        annotation_path = annotation_dir / (slug + '.json')
        empty = dict(schema_version='brep-instance-annotation-v1', part_sha256=record['part_sha256'],
                     part=record['filename'], num_faces=record['num_faces'],
                     semantic_labels=[None] * record['num_faces'], instances=[], ignored_face_ids=[],
                     unlabeled_face_ids=list(range(record['num_faces'])), annotation_complete=False,
                     family_id=record['family_id'], family_review_required=True)
        # Preserve any human work if the inventory is rerun.
        if not annotation_path.exists():
            annotation_path.write_text(json.dumps(empty, ensure_ascii=False, indent=2), encoding='utf-8')
        record['annotation_path'] = str(annotation_path.resolve())
    summary = dict(schema_version=1, seed=seed, sources=[str(Path(p).resolve()) for p in sources],
                   total_files=len(paths), parsed_files=len(records), invalid_files=len(invalid),
                   source_counts=dict(Counter(s for s, _ in paths)),
                   byte_duplicate_count=sum(r['duplicate_of'] is not None for r in records),
                   candidate_family_count=len({r['family_id'] for r in records}),
                   selected_counts=dict(Counter(r['annotation_split'] for r in selected)),
                   status='unlabelled_candidates_require_manual_family_and_instance_review',
                   note='This is an annotation intake manifest, not training ground truth or a scored benchmark.',
                   selected=selected, records=records, invalid=invalid)
    (output / 'manifest.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('total_files', 'parsed_files', 'invalid_files', 'source_counts', 'byte_duplicate_count', 'candidate_family_count', 'selected_counts')}, ensure_ascii=False), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--sources', nargs='+')
    source.add_argument('--difficult-from', type=Path, help='Use an existing parsed inventory for six development cases')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--inventory-only', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.difficult_from:
        if args.inventory_only:
            parser.error('--inventory-only requires --sources')
        output = args.output or ROOT / 'outputs/industrial_difficult'
        result = prepare_difficult_cases(args.difficult_from, output)
        print(json.dumps({'selected_counts': result['selected_counts'],
                          'locked_conflicts': len(result['locked_family_audit']['conflicts']),
                          'manifest': str(output / 'manifest.json')}, ensure_ascii=False))
    else:
        prepare(args.sources, args.output or ROOT / 'outputs/industrial', not args.inventory_only, args.seed)
