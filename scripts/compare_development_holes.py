"""Measure frozen checkpoints on hash-bound development parts and positive references."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.regress_industrial_holes import observe_case, publish
from src.holes.crosswalk import HOLE_PARENT_IDS
from src.instances.annotation_review import validate_instance_owners
from src.instances.data import file_sha256
from src.instances.metrics import _match


IOU_THRESHOLD = 0.5


def _reference(path, case):
    from src.inference import normalize_ground_truth

    content = path.read_bytes()
    data = json.loads(content.decode('utf-8-sig'))
    count = case['canonical_faces']
    if data.get('part_sha256') != case['part_sha256'] or data.get('num_faces', count) != count:
        raise ValueError(f'{path.name} is not bound to this canonical STEP revision')
    owners = [None] * count
    for solid in case['solids']:
        for face_id in solid['face_ids']:
            if owners[face_id] is not None:
                raise ValueError(f'Multiple solid owners for canonical face {face_id}')
            owners[face_id] = solid['solid_id']

    draft = 'semantic_labels' in data or 'seg' in data
    if not draft:
        # Explicitly annotated groups only. Unreviewed faces stay unknown.
        labels = [None] * count
        for row in data['instances']:
            for face_id in row['face_ids']:
                if type(face_id) is not int or not 0 <= face_id < count or labels[face_id] is not None:
                    raise ValueError(f'{path.name} has invalid or overlapping canonical faces')
                labels[face_id] = row['class_id']
        data = dict(data, semantic_labels=labels)
    checked = normalize_ground_truth(data, count, case['part_sha256'], owners)
    validate_instance_owners(checked['instances'], owners)
    provisional = {face_id for faces in checked.get('provisional_face_sources', {}).values() for face_id in faces}
    eligible, excluded = [], []
    for row in checked['instances']:
        if row['class_id'] not in HOLE_PARENT_IDS:
            continue
        (excluded if provisional.intersection(row['face_ids']) else eligible).append(row)
    visual = data.get('assistant_visual_review', {})
    return dict(file=path.name, file_sha256=sha256(content).hexdigest(),
                kind='unconfirmed_annotation_draft' if draft else 'partial_visual_reference',
                label_source=visual.get('label_source'), review_confirmed=checked['review_confirmed'],
                positive_holes=eligible, excluded_provisional_hole_ids=[row['instance_id'] for row in excluded])


def _masks(rows, key, category, label):
    masks = [dict(mask_id=row[key], solid_id=row['solid_id'], category_id=row[category],
                  label=row[label], face_ids=row['face_ids']) for row in rows]
    faces = {face_id for row in masks for face_id in row['face_ids']}
    return dict(mask_count=len(masks), face_count=len(faces), largest_mask=max((len(row['face_ids']) for row in masks), default=0),
                count_by_label=dict(Counter(row['label'] for row in masks)), masks=masks)


def _hole_matches(predicted, targets):
    a = [set(row['face_ids']) for row in predicted]
    b = [set(row['face_ids']) for row in targets]
    # The benchmark assignment also works with overlapping axis candidates.
    iou = np.zeros((len(a), len(b)))
    for i, first in enumerate(a):
        for j, second in enumerate(b):
            iou[i, j] = len(first & second) / len(first | second)
    pairs = _match(iou, iou >= IOU_THRESHOLD)
    matched_targets = {j for _, j in pairs}
    first_faces = set().union(*a)
    target_faces = set().union(*b)
    return dict(matched_count=len(pairs), target_count=len(b), covered_target_faces=len(first_faces & target_faces),
                target_face_count=len(target_faces), unmatched_target_ids=[row['mask_id'] for j, row in enumerate(targets)
                                                                          if j not in matched_targets],
                matches=[dict(prediction_id=predicted[i]['mask_id'], target_id=targets[j]['mask_id'], iou=float(iou[i, j]))
                         for i, j in pairs])


def compare_case(engine, name, step, reference_path):
    step_hash = file_sha256(step)
    case = observe_case(engine, step)
    if case['part_sha256'] != step_hash:
        raise ValueError(f'{step.name} changed during inference preparation')
    all_queries = case['query_instances']
    holes = [row for row in all_queries if row['class_id'] in HOLE_PARENT_IDS]
    geometry = case['hole_geometry_view']
    sources = dict(query_all=_masks(all_queries, 'instance_id', 'class_id', 'class_en'),
                   query_holes=_masks(holes, 'instance_id', 'class_id', 'class_en'),
                   rule_observations=_masks(case['rule_observations'], 'observation_id', 'subtype_id', 'subtype'),
                   geometry_candidates=_masks(geometry['candidates'], 'candidate_id', 'subtype_id', 'subtype_label'))
    report = dict(case=name, part=step.name, part_sha256=step_hash, num_faces=case['canonical_faces'],
                  sources=sources, geometry_alignment=dict(workbench=geometry['alignment'],
                                                           axis_mask_assignment=_hole_matches(sources['query_holes']['masks'],
                                                                                               sources['geometry_candidates']['masks'])),
                  landmarks=case['landmarks'])
    if reference_path is not None:
        reference = _reference(reference_path, case)
        target = [dict(mask_id=row['instance_id'], face_ids=row['face_ids']) for row in reference['positive_holes']]
        reference['matches_by_source'] = {source: _hole_matches(rows['masks'], target) for source, rows in sources.items()
                                          if source != 'query_all'}
        report['reference'] = reference
    return report


def _paths(parser, pairs, argument):
    result = {key: Path(path).resolve() for key, path in pairs}
    if len(result) != len(pairs):
        parser.error(f'Duplicate case in {argument}')
    return result


def main():
    from src.inference import create_inference_engine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--case', nargs=2, metavar=('NAME', 'STEP'), action='append', required=True)
    parser.add_argument('--reference', nargs=2, metavar=('NAME', 'JSON'), action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    steps, refs = _paths(parser, args.case, '--case'), _paths(parser, args.reference, '--reference')
    if refs.keys() - steps.keys():
        parser.error('Each reference needs a matching --case name')
    output = args.output.resolve()
    if output.suffix.lower() != '.json' or output in {args.ckpt.resolve(), *steps.values(), *refs.values()} or output.exists():
        parser.error('--output must be a new JSON report separate from all inputs')

    checkpoint_hash = file_sha256(args.ckpt)
    engine = create_inference_engine(args.ckpt, args.device, 'unified', assembly_scope='solid',
                                     direct_local_graph=True, fast_face_preprocessing=True)
    report = dict(schema_version=1, evaluation_kind='development_only_positive_reference_comparison',
                  eligible_for_industrial_accuracy=False, complete_ground_truth_used=False,
                  checkpoint=args.ckpt.name, checkpoint_sha256=checkpoint_hash, thresholds=engine.thresholds,
                  device=str(engine.device), assembly_scope='solid', iou_threshold=IOU_THRESHOLD, cases=[])
    for name, path in steps.items():
        case = compare_case(engine, name, path, refs.get(name))
        report['cases'].append(case)
        counts = {source: rows['mask_count'] for source, rows in case['sources'].items()}
        print(name, counts, flush=True)
    if file_sha256(args.ckpt) != checkpoint_hash:
        raise ValueError('Checkpoint changed during the comparison')
    output.parent.mkdir(parents=True, exist_ok=True)
    publish(output, report)


if __name__ == '__main__':
    main()
