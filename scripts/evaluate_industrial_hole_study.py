"""Compare hole recognition on independently reviewed industrial STEP families."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.regress_industrial_holes import publish
from src.holes.crosswalk import HOLE_PARENT_IDS
from src.instances.annotation_review import normalize_annotation_provenance, normalize_review, validate_instance_owners
from src.instances.data import file_sha256, validate_labels
from src.instances.metrics import aggregate_instance_reports
from src.instances.release_gate import _assert_independent, _hole_report, _reviewed_labels, industrial_readiness
from src.instances.training import _lineage_values, manifest_digest, read_manifest


ROLES = ('main_bore', 'branch_bore')
PAIR_RELATIONS = ('separated', 'connected', 'unknown')


def load_study_split(manifest_path, split, *, locked=False):
    """Audit one split. Locked asset reads require an explicit separate caller."""
    if split not in ('val', 'test') or (split == 'test') != locked:
        raise ValueError('Use val for validation, or explicitly authorize the locked test split')
    path = Path(manifest_path).resolve()
    manifest = read_manifest(path)
    if manifest.get('source') != 'human_annotated_industrial' or manifest.get('family_splits_confirmed') is not True:
        raise ValueError('Human-reviewed industrial labels and confirmed family splits are required')
    if locked:
        readiness = industrial_readiness(path)
        if readiness['status'] != 'passed':
            raise ValueError('Locked release cohort is unverified: ' + '; '.join(readiness['reasons']))
    records = manifest['splits'].get(split, [])
    if not records:
        raise ValueError(f'The audited industrial {split} split is empty')
    base = path.parent / manifest.get('path_base', '.')
    parts = []
    for row in records:
        if (row.get('label_source') != 'human_confirmed_instances'
                or not all(row.get(key) for key in ('family_id', 'step_sha256', 'label_sha256'))
                or type(row.get('num_faces')) is not int or row['num_faces'] < 1):
            raise ValueError(f'Missing reviewed source metadata for {row["part_id"]}')
        step, raw = _reviewed_labels(base, row)
        labels = validate_labels(raw, row['num_faces'])
        normalize_annotation_provenance(raw, labels['semantic'], (), trusted=True)
        if raw.get('ignored_face_ids') or raw.get('unlabeled_face_ids'):
            raise ValueError(f'Unreviewed faces in {row["part_id"]}')
        parts.append({**row, 'resolved_step_path': step, 'labels': raw, 'truth': labels['instances']})
    return dict(split=split, manifest_digest=manifest_digest(path), parts=parts)


def _check_lineage(study, provenance):
    parts = study['parts']
    if not provenance.get('train_step_hashes'):
        raise ValueError('Industrial study requires traceable checkpoint training sources')
    if study['split'] == 'test':
        _assert_independent(parts, provenance)
    lineage_splits = ('train', 'val') if study['split'] == 'test' else ('train',)
    for lineage, record_key in (('step_hashes', 'step_sha256'), ('family_ids', 'family_id'), ('part_ids', 'part_id')):
        sources = _lineage_values(provenance, lineage, lineage_splits)
        if sources.intersection(row[record_key] for row in parts):
            raise ValueError(f'Industrial {study["split"]} overlaps checkpoint lineage on {record_key}')


def _rate(value, support):
    return value / support if support else None


def _score_part(part, prediction):
    count = part['num_faces']
    if prediction.get('part_sha256') != part['step_sha256'] or prediction.get('num_faces') != count:
        raise ValueError(f'Prediction does not match canonical STEP revision: {part["part_id"]}')
    owners = prediction.get('face_owners')
    if (not isinstance(owners, (list, tuple)) or len(owners) != count
            or any(owner is not None and (type(owner) is not int or owner < 0) for owner in owners)):
        raise ValueError(f'Canonical solid owners required: {part["part_id"]}')
    truth = part['truth']
    validate_instance_owners(truth, owners)
    review = normalize_review(part['labels'], truth, count, owners=owners, trusted=True)
    predicted = [row for row in prediction['instances'] if row['class_id'] in HOLE_PARENT_IDS]
    holes = [row for row in truth if row['class_id'] in HOLE_PARENT_IDS]
    for row in predicted:
        ids = row.get('face_ids')
        if (not isinstance(ids, (list, tuple)) or not ids
                or any(type(face) is not int or not 0 <= face < count for face in ids) or len(ids) != len(set(ids))):
            raise ValueError(f'Invalid predicted canonical hole mask: {part["part_id"]}')
    validate_instance_owners(predicted, owners)
    result = _hole_report(predicted, holes, count)
    matched = {row['gt_index']: row['pred_index'] for row in result['thresholds']['0.5']['matches']}
    truth_by_faces = {frozenset(row['face_ids']): i for i, row in enumerate(holes)}
    predicted_faces = [set(row['face_ids']) for row in predicted]

    roles = {role: dict(holes=0, matched=0) for role in ROLES}
    for row in review.get('hole_roles', []):
        evidence = roles[row['role']]
        evidence['holes'] += 1
        evidence['matched'] += truth_by_faces[frozenset(row['face_ids'])] in matched

    relations = {kind: 0 for kind in PAIR_RELATIONS}
    pairs = []
    for row in review.get('hole_pairs', []):
        relation = row['relation']
        relations[relation] += 1
        if relation != 'separated':
            continue
        first, second = (frozenset(row[key]) for key in ('first_face_ids', 'second_face_ids'))
        left, right = matched.get(truth_by_faces[first]), matched.get(truth_by_faces[second])
        bridges = [i for i, mask in enumerate(predicted_faces) if first & mask and second & mask]
        pairs.append(dict(first_face_ids=sorted(first), second_face_ids=sorted(second),
                          evidence_face_ids=row['evidence_face_ids'], solid_id=row['solid_id'],
                          independently_matched=left is not None and right is not None and left != right,
                          matched_prediction_indices=[left, right], bridge_prediction_indices=bridges))

    exterior = review.get('confirmed_exterior_fastener_face_ids')
    false_faces = sorted(set(exterior or ()) & set().union(*predicted_faces))
    def mask_rows(rows):
        return [{key: row[key] for key in ('instance_id', 'class_id', 'face_ids', 'solid_id') if key in row}
                for row in rows]

    return dict(part_id=part['part_id'], family_id=part['family_id'], step_sha256=part['step_sha256'],
                label_sha256=part['label_sha256'], holes=result, roles=roles, reviewed_pair_counts=relations,
                separated_pairs=pairs, exterior_reviewed=exterior is not None, exterior_faces=len(exterior or ()),
                exterior_false_positive_face_ids=false_faces,
                predicted_hole_masks=mask_rows(predicted), reviewed_hole_masks=mask_rows(holes))


def _summarize(parts):
    masks = aggregate_instance_reports([part['holes'] for part in parts])
    role_counts = {}
    for role in ROLES:
        support = sum(part['roles'][role]['holes'] for part in parts)
        matched = sum(part['roles'][role]['matched'] for part in parts)
        role_counts[role] = dict(holes=support, matched=matched, recall_50=_rate(matched, support))
    pairs = [pair for part in parts for pair in part['separated_pairs']]
    independent = sum(pair['independently_matched'] for pair in pairs)
    bridged = sum(bool(pair['bridge_prediction_indices']) for pair in pairs)
    clean = sum(pair['independently_matched'] and not pair['bridge_prediction_indices'] for pair in pairs)
    exterior_parts = sum(part['exterior_reviewed'] for part in parts)
    exterior_faces = sum(part['exterior_faces'] for part in parts)
    exterior_fp = sum(len(part['exterior_false_positive_face_ids']) for part in parts)
    return dict(parts=len(parts), families=len({part['family_id'] for part in parts}), hole_masks=masks,
                hole_f1_50=masks['f1_50'] if masks['num_truth'] else None,
                hole_merge_rate=masks['merge_rate'] if masks['num_truth'] else None, roles=role_counts,
                pair_separation=dict(reviewed_pair_counts={kind: sum(part['reviewed_pair_counts'][kind] for part in parts)
                                                          for kind in PAIR_RELATIONS},
                                     separated_pairs=len(pairs), independently_matched=independent, bridged=bridged,
                                     independently_matched_without_bridge=clean,
                                     independent_rate=_rate(independent, len(pairs)), bridge_rate=_rate(bridged, len(pairs)),
                                     clean_independent_rate=_rate(clean, len(pairs))),
                exterior_fastener=dict(reviewed_parts=exterior_parts, reviewed_faces=exterior_faces,
                                       false_positive_faces=exterior_fp,
                                       fp_rate=_rate(exterior_fp, exterior_faces) if exterior_parts == len(parts) else None))


def evaluate_predictions(study, predictions_by_part, *, provenance):
    """Score decoded single-solid query masks without rerunning the model."""
    _check_lineage(study, provenance)
    return _score_predictions(study, predictions_by_part)


def _score_predictions(study, predictions_by_part):
    if predictions_by_part.keys() != {part['part_id'] for part in study['parts']}:
        raise ValueError('Predictions must cover exactly the audited split')
    details = [_score_part(part, predictions_by_part[part['part_id']]) for part in study['parts']]
    families = defaultdict(list)
    for part in details:
        families[part['family_id']].append(part)
    return dict(split=study['split'], manifest_digest=study['manifest_digest'], iou_threshold=.5,
                summary=_summarize(details), by_family={family: _summarize(parts) for family, parts in sorted(families.items())},
                per_part=details)


def _metrics(summary):
    pairs = summary['pair_separation']
    return dict(hole_f1_50=summary['hole_f1_50'], hole_merge_rate=summary['hole_merge_rate'],
                pair_independent_rate=pairs['independent_rate'], pair_bridge_rate=pairs['bridge_rate'],
                pair_clean_independent_rate=pairs['clean_independent_rate'],
                main_bore_recall_50=summary['roles']['main_bore']['recall_50'],
                branch_bore_recall_50=summary['roles']['branch_bore']['recall_50'],
                exterior_fastener_fp_rate=summary['exterior_fastener']['fp_rate'])


def _deltas(baseline, candidate):
    left, right = _metrics(baseline), _metrics(candidate)
    return {key: right[key] - value if value is not None and right[key] is not None else None for key, value in left.items()}


def compare_reports(baseline, candidate):
    def keys(report):
        return (report['split'], report['manifest_digest'], {tuple(part[key] for key in
                ('part_id', 'family_id', 'step_sha256', 'label_sha256')) for part in report['per_part']})

    if keys(baseline) != keys(candidate) or baseline['by_family'].keys() != candidate['by_family'].keys():
        raise ValueError('A paired comparison requires identical audited STEP and label revisions and families')
    micro = _deltas(baseline['summary'], candidate['summary'])
    families = {family: _deltas(summary, candidate['by_family'][family]) for family, summary in baseline['by_family'].items()}
    values = {key: [row[key] for row in families.values() if row[key] is not None] for key in micro}
    return dict(micro_delta=micro, by_family_delta=families,
                family_mean_delta={key: mean(items) if items else None for key, items in values.items()},
                contributing_families={key: len(items) for key, items in values.items()})


def _read_frozen_selection(path, expected_digest, names):
    selection = json.loads(path.read_bytes())
    if selection.get('selection_split') != 'val' or selection.get('industrial_manifest_digest') != expected_digest:
        raise ValueError('Locked study requires validation selection for this exact industrial manifest')
    checkpoints = selection.get('checkpoints', {})
    if not checkpoints.get('candidate'):
        raise ValueError('No candidate passed the validation selection; locked test remains closed')
    if any(name not in checkpoints for name in names):
        raise ValueError('The requested checkpoints were not recorded in validation selection')
    return {name: checkpoints[name] for name in names}


def _checkpoint(path, frozen=None):
    import torch

    fingerprint = file_sha256(path)
    if frozen is not None and frozen.get('sha256') != fingerprint:
        raise ValueError(f'Checkpoint SHA-256 differs from frozen validation selection: {path}')
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('model_config', {}).get('variant') != 'unified' or state.get('assembly_scope') != 'solid':
        raise ValueError(f'Industrial pair comparison requires a solid-scoped unified checkpoint: {path}')
    thresholds = state['thresholds']
    if frozen is not None and frozen.get('thresholds') != thresholds:
        raise ValueError(f'Checkpoint thresholds differ from frozen validation selection: {path}')
    return dict(path=path, sha256=fingerprint, thresholds=thresholds, provenance=state['provenance'])


def _collect_predictions(study, engine, *, rule=False):
    predictions = {}
    for part in study['parts']:
        result = engine.infer_part(part['resolved_step_path'])
        if [face['face_id'] for face in result['per_face']] != list(range(result['num_faces'])):
            raise ValueError(f'Inference changed canonical face order: {part["part_id"]}')
        instances = result['instances']
        if rule:
            # Hole-mode subtype IDs belong to a different taxonomy. Score every rule mask as a hole.
            instances = [dict(instance, class_id=1) for instance in instances]
        predictions[part['part_id']] = dict(part_sha256=result['part_sha256'], num_faces=result['num_faces'],
                                            face_owners=[face['solid_id'] for face in result['per_face']],
                                            instances=instances)
    return predictions


def _infer_study(study, checkpoint, device):
    from src.inference import create_inference_engine

    engine = create_inference_engine(checkpoint['path'], device, 'unified', assembly_scope='solid',
                                     direct_local_graph=True, fast_face_preprocessing=True)
    predictions = _collect_predictions(study, engine)
    if file_sha256(checkpoint['path']) != checkpoint['sha256']:
        raise ValueError('Checkpoint changed during industrial comparison')
    metrics = evaluate_predictions(study, predictions, provenance=checkpoint['provenance'])
    return {**metrics, 'checkpoint_sha256': checkpoint['sha256'], 'thresholds': checkpoint['thresholds']}


def _infer_rule_reference(study):
    from src.inference import create_inference_engine

    engine = create_inference_engine(model_variant='hole')
    metrics = _score_predictions(study, _collect_predictions(study, engine, rule=True))
    return {**metrics, 'recognition_source': 'brep_rule_hole_instances'}


def _read_frozen_comparison(path, names):
    selection = json.loads(path.read_text(encoding='utf-8-sig'))
    if (not isinstance(selection, dict)
            or selection.get('status') != 'awaiting_reviewed_industrial_cohort'
            or selection.get('industrial_test_read') is not False
            or selection.get('industrial_scores_computed') is not False
            or not selection.get('selection_basis')):
        raise ValueError('Frozen comparison requires a checkpoint pair predeclared before industrial testing')
    checkpoints = selection.get('checkpoints')
    if not isinstance(checkpoints, dict) or set(checkpoints) != set(names):
        raise ValueError('Checkpoint names must match the predeclared industrial comparison pair')
    if any(not isinstance(record, dict) or not record.get('sha256')
           or not isinstance(record.get('thresholds'), dict) for record in checkpoints.values()):
        raise ValueError('Each predeclared checkpoint needs a SHA-256 digest and frozen thresholds')
    if len({record['sha256'] for record in checkpoints.values()}) != 2:
        raise ValueError('The predeclared industrial comparison must contain two distinct checkpoints')
    return checkpoints


def run(args):
    names = (args.baseline_name, args.candidate_name)
    if len(set(names)) != 2:
        raise ValueError('Baseline and candidate need distinct checkpoint names')
    paths = (args.baseline_checkpoint, args.candidate_checkpoint)
    digest = manifest_digest(args.manifest)
    locked = args.split == 'test'
    comparison_path = getattr(args, 'frozen_comparison', None)
    comparison_sha = None
    if locked and not (args.validation_selection or comparison_path):
        raise ValueError('Locked evaluation requires --validation-selection or --frozen-comparison')
    if comparison_path:
        if not locked or args.validation_selection or getattr(args, 'all_frozen', False) or 'geometry_rule' in names:
            raise ValueError('Use --frozen-comparison with the predeclared pair on the test split only')
        comparison_sha = file_sha256(comparison_path)
        frozen = _read_frozen_comparison(comparison_path, names)
    else:
        frozen = {}
    if getattr(args, 'all_frozen', False):
        if not locked or any(path is not None for path in paths):
            raise ValueError('All-frozen comparison uses locked selection checkpoint paths')
        stored = json.loads(args.validation_selection.read_text(encoding='utf-8'))
        names = tuple(stored.get('checkpoints', {}))
        if args.baseline_name not in names or args.candidate_name not in names:
            raise ValueError('No candidate passed validation, or requested baseline is missing')
        paths = (None,) * len(names)
    if args.validation_selection:
        frozen = _read_frozen_selection(args.validation_selection, digest, names)
    checkpoints = {}
    for name, path in zip(names, paths, strict=True):
        selected = frozen.get(name)
        if path is None:
            if not selected or not selected.get('path'):
                raise ValueError(f'Provide the {name} checkpoint file')
            path = (comparison_path or args.validation_selection).resolve().parent / selected['path']
        checkpoints[name] = _checkpoint(path.resolve(), selected)

    # Only manifest metadata is inspected before validating both checkpoint lineages.
    manifest = read_manifest(args.manifest)
    if comparison_path and manifest.get('ready') is not True:
        raise ValueError('Complete the reviewed industrial cohort before running the predeclared comparison')
    declared = dict(split=args.split, parts=manifest['splits'].get(args.split, []))
    for checkpoint in checkpoints.values():
        _check_lineage(declared, checkpoint['provenance'])
    output = args.output.resolve()
    if output.suffix.lower() != '.json' or output.exists():
        raise ValueError('Choose a new .json report path')
    study = load_study_split(args.manifest, args.split, locked=locked)
    if study['manifest_digest'] != digest:
        raise ValueError('Manifest changed after checkpoint validation')
    reports = {name: _infer_study(study, checkpoint, args.device) for name, checkpoint in checkpoints.items()}
    before, after = args.baseline_name, args.candidate_name
    confirmations = {f'seed{seed}': compare_reports(reports[f'synthetic_control_seed{seed}'], reports[f'candidate_seed{seed}'])
                     for seed in (43, 44) if {f'synthetic_control_seed{seed}', f'candidate_seed{seed}'} <= reports.keys()}
    threshold_source = 'frozen_validation_selection' if locked else 'checkpoint'
    if comparison_path:
        threshold_source = 'frozen_predeclared_checkpoint'
        reports['geometry_rule'] = _infer_rule_reference(study)
        if file_sha256(comparison_path) != comparison_sha:
            raise ValueError('Frozen comparison changed during industrial evaluation')
    report = dict(evaluation_kind='narrow_industrial_hole_study', split=args.split, manifest_digest=digest,
                  threshold_source=threshold_source,
                  release_gate_scope='separate_gate_unified_release_command',
                  reports=reports, comparison=compare_reports(reports[before], reports[after]),
                  confirmation_comparisons=confirmations)
    if comparison_path:
        report['comparison_input_sha256'] = comparison_sha
        report['geometry_rule_comparisons'] = {
            name: compare_reports(reports['geometry_rule'], reports[name]) for name in (before, after)
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    publish(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--validation-selection', type=Path)
    selection.add_argument('--frozen-comparison', type=Path,
                           help='Evaluate a predeclared checkpoint pair and the B-Rep rule baseline on locked test')
    parser.add_argument('--baseline-name', default='baseline')
    parser.add_argument('--candidate-name', default='candidate')
    parser.add_argument('--baseline-checkpoint', type=Path)
    parser.add_argument('--candidate-checkpoint', type=Path)
    parser.add_argument('--all-frozen', action='store_true', help='Evaluate all frozen checkpoints and paired confirmations')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    report = run(parser.parse_args())
    print(json.dumps(report['comparison'], ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
