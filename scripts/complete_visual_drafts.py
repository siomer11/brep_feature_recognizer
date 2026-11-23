"""Fill unresolved semantic faces with provisional classes and archive the original drafts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_industrial import file_hash
from scripts.prepare_visual_drafts import read_json, write_index, write_json


def draft_candidates(candidates):
    for candidate in candidates:
        category = candidate.get('class_id')
        openings = candidate.get('openings', [])
        floor = any(candidate.get('section_floor', []))
        opposite = candidate.get('opposite_walls')
        if category is None and opposite and len(openings) == 2:
            if all(openings) and not floor:
                category = 1
            elif sum(openings) == 1 and floor:
                category = 16 if candidate.get('subtype_id') == 8 else 12
        if category is not None:
            yield category, candidate['face_ids'], candidate['solid_id']


def discover_round_bores(step_path, n, available):
    """Find unused cylindrical walls with paired circles and corroborated axial void."""
    from src.holes.solids import partition_solids
    from src.parsing.step_parser import STEPParser

    parsed = STEPParser(heal_topology=False).parse(step_path)
    if parsed.num_faces != n:
        raise ValueError('STEP parser face count changed')
    regions, owners = partition_solids(parsed)
    by_solid = {solid.solid_id: solid for solid in regions}
    for i in sorted(available):
        info = parsed.face_analytical_info[i]
        sid = owners[i]
        radius = info.get('radius', 0)
        if (i not in available or sid is None or info['type_id'] != 1 or not info['is_concave_rotational']
                or not info['has_axis'] or radius <= 1e-6):
            continue
        axis, origin = info['axis_dir'], info['axis_loc']
        epsilon = max(1e-5, radius * .002)
        endpoints = {}
        for neighbor, edge_id in parsed.face_adj_list[i]:
            edge = parsed.edge_info_list[edge_id]
            if (owners[neighbor] != sid or parsed.face_analytical_info[neighbor]['type_id'] != 0
                    or not edge['is_closed_circle'] or edge['circle_axis'] is None
                    or abs(edge['circle_axis'] @ axis) < .999 or abs(edge['radius']-radius)>epsilon):
                continue
            delta = edge['center'] - origin
            position = float(delta @ axis)
            if np.linalg.norm(delta-position*axis) < epsilon:
                endpoints[edge_id] = (position, neighbor)
        if len(endpoints) != 2:
            continue
        (low, first), (high, last) = sorted(endpoints.values())
        if high-low < 4*epsilon or first == last:
            continue
        volume = by_solid[sid]
        if any(volume.contains(origin+axis*t, epsilon*.01) for t in np.linspace(low+epsilon,high-epsilon,3)):
            continue
        closed = [volume.contains(origin+axis*t, epsilon*.01) for t in (low-epsilon,high+epsilon)]
        if not any(closed):
            yield 1, [i], sid
        elif sum(closed) == 1:
            floor = first if closed[0] else last
            if floor in available and .90 <= parsed.face_areas[floor]/(np.pi*radius**2) <= 1.08:
                yield 12, [i, floor], sid


def stage_case(record, output, stage):
    target = Path(record['annotation_path']).resolve()
    if not target.is_relative_to(output/'annotations'):
        raise ValueError('Annotation path escapes the library')
    sha = record['part_sha256']
    draft = read_json(target)
    if file_hash(record['path']) != sha or draft['part_sha256'] != sha:
        raise ValueError(f'{record["filename"]}: STEP hash changed')
    original = file_hash(target)
    labels = draft['semantic_labels']
    pending = {i for i, label in enumerate(labels) if label is None or label < 0}
    ignored = set(draft.get('ignored_face_ids', []))
    if draft['review_confirmed'] and pending:
        raise ValueError(f'{record["filename"]}: reviewed file with missing labels')
    if not pending:
        return (target, original, None, {}, [])
    if ignored:
        raise ValueError(f'{record["filename"]}: explicit ignored faces need separate handling')

    sources = defaultdict(list)
    exterior = pending & set(draft.get('confirmed_exterior_fastener_face_ids', []))
    reserved = exterior | {i for row in draft.get('thread_truth', []) if row['scope']=='solid' for i in row['face_ids']}
    available = pending-reserved
    next_id = max((row['instance_id'] for row in draft['instances']), default=-1)+1
    warnings = []

    def add_instances(proposals, source):
        nonlocal next_id
        for category, face_ids, sid in proposals:
            faces = set(face_ids)
            if not faces or sid is None or not faces <= available:
                continue
            ids = sorted(faces)
            for i in ids:
                labels[i] = category
            sources[source].extend(ids)
            available.difference_update(faces)
            draft['instances'].append(dict(instance_id=next_id,class_id=category,face_ids=ids,solid_id=sid))
            next_id += 1

    if record['shape_valid']:
        evidence = read_json(output/'cases'/f'{sha}.json')
        add_instances(draft_candidates(evidence['candidates']), 'relaxed_section_candidate')
        try:
            add_instances(discover_round_bores(record['path'],len(labels),available), 'analytic_round_bore')
        except Exception as error:
            warnings.append(f'Analytic candidates unavailable: {error}')
    for i in sorted(pending):
        if labels[i] is not None and labels[i] >= 0:
            continue
        source = ('exterior_stock_guess' if i in exterior else 'background_placeholder' if record['shape_valid']
                  else 'invalid_topology_placeholder')
        labels[i] = 24
        sources[source].append(i)
    recorded = draft.get('provisional_face_sources', {})
    draft['provisional_face_sources'] = {key: sorted(set(recorded.get(key, [])) | set(sources.get(key, [])))
                                         for key in sorted(recorded.keys() | sources.keys())}
    draft.update(annotation_complete=True,review_confirmed=False,unlabeled_face_ids=[],
                 annotation_status='human_draft_requires_review')
    saved = stage/target.name
    write_json(saved,draft)
    return target, original, saved, {key:len(ids) for key,ids in sources.items()}, warnings


def main():
    from src.inference import normalize_ground_truth

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=7)
    args=parser.parse_args()
    output=args.library.resolve()
    manifest=read_json(output/'manifest.json')
    if manifest.get('formal_evaluation_eligible') is not False:
        raise ValueError('Only the review-only inventory can be provisionally filled')
    run=output/'completion_history'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    stage=run/'staging'
    jobs=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records=sorted(manifest['selected'], key=lambda row: row['num_faces'], reverse=True)
        futures=[pool.submit(stage_case,row,output,stage) for row in records]
        for n,future in enumerate(as_completed(futures),1):
            jobs.append(future.result())
            if n%50==0 or n==len(futures):
                print(f'{n}/{len(futures)} drafts staged',flush=True)

    summary=read_json(output/'summary.json')
    report=Counter()
    changed={}
    for target, original, saved, count, warnings in jobs:
        if file_hash(target)!=original:
            raise ValueError(f'Draft changed while processing: {target.name}. No files replaced.')
        draft=read_json(saved or target)
        checked=normalize_ground_truth(draft, draft['num_faces'], draft['part_sha256'])
        if not checked['complete'] or (saved is not None and checked['review_confirmed']):
            raise ValueError(f'Draft completeness/review check failed: {target.name}')
        if saved is not None:
            changed[draft['part_sha256']]=dict(instances=len(draft['instances']),provisional_faces=sum(count.values()),
                                              part=draft['part'],source_counts=count,warnings=warnings)
            report.update(count)
    if not changed:
        print('No unresolved faces remain.',flush=True)
        return

    archive=run/'before_completion.zip'
    with ZipFile(archive,'w',compression=ZIP_DEFLATED) as backup:
        for filename in ('manifest.json','summary.json','verification.json','index.html'):
            if (output/filename).is_file():
                backup.write(output/filename,filename)
        for target,_,saved,_,_ in jobs:
            if saved is not None:
                backup.write(target,target.relative_to(output))
    if any(file_hash(target)!=original for target,original,_,_,_ in jobs):
        raise ValueError('A draft changed while backing up; no files replaced.')
    for target,_,saved,_,_ in jobs:
        if saved is not None:
            saved.replace(target)
    for row in summary['files']:
        update=changed.get(row['part_sha256'])
        if update:
            row.update(pending_faces=0,instances=update['instances'],provisional_faces=update['provisional_faces'])
    unique=[row for row in summary['files'] if not row['byte_duplicate']]
    result=dict(files=summary['processed_files'],unique_drafts=len(unique),modified_drafts=len(changed),
                filled_faces=sum(report.values()),pending_faces=sum(row['pending_faces'] for row in unique),
                source_counts=dict(report),instances=sum(row['instances'] for row in unique),
                backup=str(archive),cases=list(changed.values()))
    write_json(output/'summary.json',summary)
    write_json(output/'provisional_completion.json',result)
    if (output/'verification.json').is_file():
        verification=read_json(output/'verification.json')
        verification.update(pending_faces=result['pending_faces'],complete_semantic_drafts=len(unique),
                            regions=result['instances'],provisional_completion='provisional_completion.json',
                            provisionally_filled_faces=result['filled_faces'])
        write_json(output/'verification.json',verification)
    write_index(output,summary)
    print({key:value for key,value in result.items() if key!='cases'},flush=True)


if __name__=='__main__':
    main()
