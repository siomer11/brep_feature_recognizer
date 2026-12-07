"""Fit paired query models on reviewed industrial training and validation only."""

from __future__ import annotations

import argparse
from collections import defaultdict
from math import ceil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from scripts.finetune_housing_transfer import _absolute_rows, _check_unseen, _model, _ordered, _read, _rehearsal
from scripts.materialize_mfinstseg_frozen import check_existing_manifest, publish_json
from src.holes.crosswalk import HOLE_PARENT_IDS
from src.holes.evidence import HOLE_EVIDENCE_VERSION
from src.instances.data import file_sha256
from src.instances.release_gate import industrial_training_readiness, _hole_report
from src.instances.metrics import aggregate_instance_reports
from src.instances.scoped_training import decode_training_predictions
from src.instances.subtype_calibration import trusted_validation_support
from src.instances.subtype_supplement import validate_supplement
from src.instances.training import (
    _lineage_values, collect_predictions, evaluate_cached_predictions, load_manifest_samples,
    manifest_digest, read_manifest, seed_everything, select_subtype_threshold, train_epoch,
)


EPOCHS = 4
TARGET_SLOTS = 48
ACCUMULATION = 4
SEEDS = (42, 43, 44)
ARMS = {'synthetic_control': 0.0, 'real': 0.0, 'real_pair': 0.25}
FORMAL_COUNTS = {'train': (24, 8), 'val': (12, 4), 'test': (24, 6)}
MARGIN = 0.01


def _freeze(path, document):
    if not check_existing_manifest(path, document):
        publish_json(path, document)


def _snapshot(path, state=None):
    saved = torch.load(path, map_location='cpu', weights_only=False) if state is None else state
    return dict(path=str(path), sha256=file_sha256(path), thresholds=saved['thresholds'], epoch=saved['epoch'])


def _public_inputs(args):
    paths = {'official': args.official, 'v2': args.v2, 'v1': args.v1}
    documents = {domain: read_manifest(path) for domain, path in paths.items()}
    for domain, (version, source, counts) in {
        'official': ('mfinstseg-instance-v2', 'official_MFInstSeg', (3000, 500, 1000)),
        'v2': ('assembly-complex-housing-v2', 'parametric_complex_assembly_benchmark', (90, 30, 30)),
        'v1': ('industrial-housing-v1', 'parametric_complex_assembly_benchmark', (36, 18, 18)),
    }.items():
        doc = documents[domain]
        if (doc['source'] != source or doc['data_version'] != version or
                tuple(len(doc['splits'][s]) for s in FORMAL_COUNTS) != counts):
            raise ValueError(f'Unexpected frozen public source for {domain}')
    for first, second in (('official', 'v2'), ('official', 'v1'), ('v1', 'v2')):
        validate_supplement(documents[first], documents[second])

    initial = torch.load(args.initial_checkpoint, map_location='cpu', weights_only=False)
    reference = _read(args.initial_selection)['winner']
    snapshot = _snapshot(args.initial_checkpoint, initial)
    config, prior = initial['model_config'], initial['provenance']
    if (reference['configuration'] != 'official12000_housing' or
            reference['checkpoint_sha256'] != snapshot['sha256'] or reference['thresholds'] != snapshot['thresholds'] or
            reference['epoch'] != snapshot['epoch'] or prior.get('test_accessed') is not False or
            config.get('num_queries') != 64 or config.get('variant') != 'unified' or
            not config.get('hole_subtypes') or not config['backbone_kwargs'].get('multiscale_physical_attention') or
            initial['assembly_scope'] != 'solid' or initial['hole_evidence_version'] != HOLE_EVIDENCE_VERSION):
        raise ValueError('The initial checkpoint does not match the frozen 12k housing winner')
    for domain, doc in documents.items():
        for split in ('train', 'val'):
            # V1 validation was used for configuration choice in the 12k study,
            # but its STEP hashes are not part of that checkpoint's fitting lineage.
            if domain == 'v1' and split == 'val':
                continue
            expected = _lineage_values(prior, 'step_hashes', (split,))
            if not {row['step_sha256'] for row in doc['splits'][split]} <= expected:
                raise ValueError(f'{domain} {split} does not match canonical initialization data. Use the exact public replay bundle.')
        _check_unseen(doc['splits']['test'], prior, f'{domain} locked test')
    return paths, documents, initial, snapshot


def _reviewed_document(path, public_documents, initial):
    data = read_manifest(path)
    for domain, doc in public_documents.items():
        validate_supplement(data, doc)
    if data.get('source') != 'human_annotated_industrial' or data.get('family_splits_confirmed') is not True:
        raise ValueError('A formal human-reviewed industrial manifest is required')
    if data.get('ready') is not True or not data.get('intake_manifest_sha256') or not data.get('family_review_sha256'):
        raise ValueError('Export the complete audited study cohort, including the required test and validation coverage')
    for split, (parts, families) in FORMAL_COUNTS.items():
        rows = data['splits'][split]
        if len(rows) != parts or len({row['family_id'] for row in rows}) < families:
            raise ValueError(f'{split} must have {parts} reviewed records from at least {families} families')
        _check_unseen(rows, initial['provenance'], f'Industrial {split}')
    counts = [0, 0, 0]
    for row in data['splits']['test']:
        counts[int(row['num_faces'] >= 60) + int(row['num_faces'] >= 200)] += 1
    if counts != [8, 8, 8]:
        raise ValueError('Reserve 8 locked parts in each of the three face-count strata')
    return data


def _sample_scopes(sample, reviewed_pairs=()):
    """Project peer instance IDs into each entity's ground-truth list order."""
    result = []
    for scope in sample['scopes']:
        owned = {frozenset(scope['face_ids'][face] for face in instance['face_ids']): index
                 for index, instance in enumerate(scope['gt_instances'])}
        pairs = tuple((owned[first], owned[second]) for first, second in reviewed_pairs
                      if first in owned and second in owned)
        result.append({**scope, 'reviewed_hole_pairs': pairs})
    if sum(len(scope['reviewed_hole_pairs']) for scope in result) != len(reviewed_pairs):
        raise ValueError(f"Reviewed pair does not identify two local instances: {sample['manifest_part_id']}")
    return result


def _target_schedule(target, seed, epoch):
    """Stable family/part round-robin independent of number of entities per CAD file."""
    by_family = defaultdict(list)
    for sample in _ordered(target):
        by_family[sample['family_id']].append(sample)
    families = sorted(by_family)
    offset = (seed + epoch) % len(families)
    order = families[offset:] + families[:offset]
    walking = [by_family[family][(index + epoch - 1) % len(by_family[family])]
               for index in range(max(map(len, by_family.values()))) for family in order
               if index < len(by_family[family])]
    return [sample['scopes'][(visit + epoch - 1) % len(sample['scopes'])]
            for visit in range(TARGET_SLOTS // len(walking)) for sample in walking]


def _attach_targets(samples, *, real=False):
    from src.instances.annotation_review import normalize_review

    targets = []
    for sample in samples:
        pairs = ()
        if real:
            labels = _read(Path(sample['label_path']))
            review = normalize_review(labels, sample['gt_instances'], len(sample['face_ids']),
                                      owners=sample['solid_owners'], trusted=True)
            pairs = tuple((frozenset(pair['first_face_ids']), frozenset(pair['second_face_ids']))
                          for pair in review.get('hole_pairs', ()) if pair['relation'] == 'separated'
                          and pair['source'] == 'human_reviewed')
        targets.append({**sample, 'part_id': sample['manifest_part_id'], 'scopes': _sample_scopes(sample, pairs)})
    return targets


def _synthetic_targets(real, available):
    def profile(sample):
        return len(sample['face_ids']), sum(i['class_id'] in HOLE_PARENT_IDS for i in sample['gt_instances'])

    pool, result = list(available), []
    for row in sorted(real, key=lambda item: (profile(item), item['part_id'])):
        faces, holes = profile(row)
        index = min(range(len(pool)), key=lambda i: (abs(profile(pool[i])[0] - faces),
                    abs(profile(pool[i])[1] - holes), pool[i]['part_id']))
        result.append(pool.pop(index))
    return result


def _validation(model, datasets, device):
    return {domain: collect_predictions(model, samples, device) for domain, samples in datasets.items()}


def _score(predictions, data, study, thresholds, lineage):
    from scripts.evaluate_industrial_hole_study import evaluate_predictions

    actual = {}
    for sample, output in zip(data['real'], predictions['real'], strict=True):
        actual[sample['manifest_part_id']] = dict(part_sha256=sample['study_step_sha256'],
            num_faces=len(sample['face_ids']), face_owners=sample['solid_owners'],
            instances=decode_training_predictions(output, 'unified', thresholds))
    official = evaluate_cached_predictions(predictions['official'], data['official'], 'unified', thresholds,
                                           summary_only=True)['instances']['pq']
    v2_parts = []
    for sample, output in zip(data['v2'], predictions['v2'], strict=True):
        predicted = decode_training_predictions(output, 'unified', thresholds)
        v2_parts.append(_hole_report([x for x in predicted if x['class_id'] in HOLE_PARENT_IDS],
            [x for x in sample['gt_instances'] if x['class_id'] in HOLE_PARENT_IDS], len(sample['face_ids'])))
    real = evaluate_predictions(study, actual, provenance=lineage)['summary']
    return dict(official_pq=official, v2_hole_f1=aggregate_instance_reports(v2_parts)['f1_50'], real=real)


def _guard(metrics, baseline):
    main = metrics['real']['roles']['main_bore']['recall_50']
    anchor = baseline['real']['roles']['main_bore']['recall_50']
    return (main is not None and anchor is not None and main >= anchor and
            metrics['official_pq'] >= baseline['official_pq'] - MARGIN - 1e-12 and
            metrics['v2_hole_f1'] >= baseline['v2_hole_f1'] - MARGIN - 1e-12)


def _ranking(metrics):
    real = metrics['real']
    bridge = real['pair_separation']['bridge_rate']
    return real['hole_f1_50'], -bridge if bridge is not None else 0., metrics['official_pq']


def _select_epoch(predictions, validation, study, baseline, lineage, fixed_thresholds):
    choices = [dict(score_threshold=score, mask_threshold=mask, join_threshold=.5)
               for score in (.5, .75) for mask in (.4, .5, .6)]
    fixed = {key: fixed_thresholds[key] for key in choices[0]}
    if fixed not in choices:
        choices.append(fixed)
    ranked = []
    for thresholds in choices:
        report = _score(predictions, validation, study, thresholds, lineage)
        ranked.append(((_guard(report, baseline), *_ranking(report), thresholds == fixed), thresholds, report))
    key, thresholds, metrics = max(ranked, key=lambda row: row[0])
    return key, thresholds, metrics


def _lineage(train, validation, initial, seed, name):
    result = dict(seed=seed, source='reviewed_industrial_paired_study', test_accessed=False,
                  arm=name, initialization={'sha256': initial['sha256'], 'kind': 'frozen_unified_transfer',
                                            'provenance': initial['provenance']})
    for split, rows in (('train', train), ('val', validation)):
        for key, field in (('part_ids', 'manifest_part_id'), ('step_hashes', 'study_step_sha256'),
                           ('family_ids', 'family_id')):
            result[f'{split}_{key}'] = sorted({row[field] for row in rows if row.get(field)})
    return result


def _fit_arm(args, name, seed, target, replay, validation, study, baseline, initial, initial_snapshot):
    root = args.output_dir / 'runs' / name / f'seed-{seed}'
    model_path, summary = root / 'best.pt', root / 'selection.json'
    if summary.is_file():
        frozen = _read(summary)
        if file_sha256(model_path) != frozen['sha256']:
            raise ValueError(f'Frozen study weight changed: {model_path}')
        return frozen
    root.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    model = _model(initial, torch.device(args.device))
    optimizer = torch.optim.AdamW([
        dict(params=model.backbone.parameters(), lr=5e-5),
        dict(params=[p for n, p in model.named_parameters() if not n.startswith('backbone.')], lr=1e-4),
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    lineage = _lineage(target + replay, sum(validation.values(), []),
                        {**initial, 'sha256': initial_snapshot['sha256']}, seed, name)
    lineage['source_manifest_digest'] = study['manifest_digest']
    subtype_support = initial['hole_subtype_supervision']
    trusted = trusted_validation_support(target + replay)
    subtype_ids = sorted(set(subtype_support['trained_class_ids']) | trusted.keys())
    supervision = dict(trained_class_ids=subtype_ids,
                       matched_training_instances=subtype_support['matched_training_instances'] + sum(trusted.values()))
    replay_scopes = [scope for sample in replay for scope in sample['scopes']]
    best = None
    history = []
    for epoch in range(1, EPOCHS + 1):
        training = replay_scopes + _target_schedule(target, seed, epoch)
        losses = train_epoch(model, training, optimizer, args.device, seed=seed + epoch,
                             accumulation_steps=ACCUMULATION, boundary_weight=initial.get('boundary_weight', 1.0),
                             hole_separation_weight=ARMS[name])
        predictions = _validation(model, validation, args.device)
        key, thresholds, report = _select_epoch(predictions, validation, study, baseline, lineage, initial['thresholds'])
        history.append(dict(epoch=epoch, losses=losses, metrics=report, passes_guard=key[0],
                            target_slots=TARGET_SLOTS, updates=ceil(len(training) / ACCUMULATION)))
        if best is None or key > best['ranking']:
            subtype = select_subtype_threshold(predictions['v2'], validation['v2'], 'unified', thresholds,
                                               subtype_ids, validation_domain='frozen_v2')
            if subtype['status'] == 'validated':
                thresholds['subtype_threshold'] = subtype['threshold']
            stage = model_path.with_suffix('.partial')
            torch.save(dict(model_config=initial['model_config'], model_state_dict=model.state_dict(),
                thresholds=thresholds, epoch=epoch, provenance=lineage, assembly_scope='solid', report_holes=True,
                boundary_weight=initial.get('boundary_weight', 1.0), hole_evidence_version=HOLE_EVIDENCE_VERSION,
                hole_subtype_supervision=supervision, hole_subtype_calibration=subtype,
                best_val_pq=report['official_pq']), stage)
            stage.replace(model_path)
            best = {**_snapshot(model_path, dict(thresholds=thresholds, epoch=epoch)), 'ranking': key,
                    'metrics': report, 'fixed_threshold_metrics': _score(predictions, validation, study,
                        initial['thresholds'], lineage), 'passes_guard': key[0], 'arm': name, 'seed': seed}
        publish_json(root / 'history.json', history, replace=True)
        scheduler.step()
        print(f'{name} seed {seed} epoch {epoch}/{EPOCHS}, val hole F1 {report["real"]["hole_f1_50"]:.4f}', flush=True)
    _freeze(summary, {**best, 'ranking': list(best['ranking'])})
    return _read(summary)


def _eligible(candidate, control, real, anchor):
    metrics = candidate['metrics']
    if (not candidate['passes_guard'] or
            metrics['real']['hole_f1_50'] <= max(anchor['real']['hole_f1_50'], control['metrics']['real']['hole_f1_50'])):
        return False
    if candidate['arm'] == 'real_pair':
        measured, reference = metrics['real'], real['metrics']['real']
        fixed, fixed_reference = candidate['fixed_threshold_metrics']['real'], real['fixed_threshold_metrics']['real']
        return _separation_guard(measured, reference) and _separation_guard(fixed, fixed_reference)
    return True


def _separation_guard(measured, reference):
    merge, prior = measured['hole_merge_rate'], reference['hole_merge_rate']
    return (merge is not None and prior is not None and prior > 0 and merge <= prior * .8
            and measured['pair_separation']['separated_pairs'] > 0
            and measured['roles']['main_bore']['recall_50'] >= reference['roles']['main_bore']['recall_50']
            and measured['hole_f1_50'] >= reference['hole_f1_50'] - MARGIN - 1e-12)


def _load(path, split, args, initial):
    rows = read_manifest(path)['splits'][split]
    samples = load_manifest_samples(path, split, args.cache_dir, geometry=True, assembly_scope='solid',
        solid_geo_normalization=initial['model_config']['backbone_kwargs'].get('solid_geo_normalization', False))
    for sample, row in zip(samples, rows, strict=True):
        sample['study_step_sha256'] = row['step_sha256']
        if any(len(scope['gt_instances']) > 64 for scope in sample['scopes']):
            raise ValueError(f'{row["part_id"]} exceeds the 64-query study budget')
    return samples


def run(args, paths, documents, initial, initial_snapshot):
    from scripts.evaluate_industrial_hole_study import load_study_split

    _reviewed_document(args.industrial, documents, initial)
    deployed = _snapshot(args.deployed_checkpoint) if args.deployed_checkpoint else None
    protocol = dict(industrial_manifest_digest=manifest_digest(args.industrial), init=initial_snapshot,
        public_digests={d: manifest_digest(p) for d, p in paths.items()}, epochs=EPOCHS, seeds=list(SEEDS),
        weight_by_arm=ARMS, queries_per_solid=64, slots_per_epoch=TARGET_SLOTS,
        accumulation=ACCUMULATION, device=args.device, deployed=deployed,
        implementation_sha256={path.name: file_sha256(path) for path in (
            Path(__file__), ROOT / 'src/instances/losses.py', ROOT / 'src/instances/training.py',
            ROOT / 'scripts/evaluate_industrial_hole_study.py')})
    _freeze(args.output_dir / 'protocol.json', protocol)
    replay_rows = _ordered(_absolute_rows(paths['official'], documents['official'], 'train'))[:120]
    replay_rows += _rehearsal(_absolute_rows(paths['v2'], documents['v2'], 'train'))
    replay_manifest = args.output_dir / 'replay.json'
    _freeze(replay_manifest, dict(splits={'train': replay_rows, 'val': [], 'test': []}))
    replay = _attach_targets(_load(replay_manifest, 'train', args, initial))
    real = _attach_targets(_load(args.industrial, 'train', args, initial), real=True)
    synthetic = _synthetic_targets(real, _attach_targets(_load(paths['v1'], 'train', args, initial)))
    study = load_study_split(args.industrial, 'val')
    validation = {'real': _load(args.industrial, 'val', args, initial),
                  **{domain: _load(paths[domain], 'val', args, initial) for domain in ('official', 'v2')}}
    model = _model(initial, torch.device(args.device))
    baseline = _score(_validation(model, validation, args.device), validation, study,
                      initial['thresholds'], initial['provenance'])
    del model
    has_reviewed_pairs = any(scope['reviewed_hole_pairs'] for row in real for scope in row['scopes'])
    checkpoints = {'baseline': initial_snapshot}
    if deployed:
        checkpoints['deployed'] = deployed

    def fit(name, seed):
        return _fit_arm(args, name, seed, synthetic if name == 'synthetic_control' else real,
                        replay, validation, study, baseline, initial, initial_snapshot)

    control = checkpoints['synthetic_control'] = fit('synthetic_control', SEEDS[0])
    ordinary = fit('real', SEEDS[0])
    trials = [ordinary] + ([fit('real_pair', SEEDS[0])] if has_reviewed_pairs else [])
    eligible = [row for row in trials if _eligible(row, control, ordinary, baseline)]
    confirmations = []
    state = 'no_candidate_passed_validation'
    if eligible:
        winner = max(eligible, key=lambda row: _ranking(row['metrics']))
        for seed in SEEDS[1:]:
            synthetic_seed = fit('synthetic_control', seed)
            real_seed = fit('real', seed)
            candidate_seed = fit('real_pair', seed) if winner['arm'] == 'real_pair' else real_seed
            passed = _eligible(candidate_seed, synthetic_seed, real_seed, baseline)
            confirmations.append(dict(seed=seed, passes=passed, candidate=candidate_seed, control=synthetic_seed))
            checkpoints[f'synthetic_control_seed{seed}'] = synthetic_seed
            checkpoints[f'candidate_seed{seed}'] = candidate_seed
        if all(row['passes'] for row in confirmations):
            checkpoints['candidate'] = winner
            state = 'frozen_for_locked_evaluation'
        else:
            state = 'seed_confirmation_failed'
    selection = dict(selection_split='val', industrial_manifest_digest=protocol['industrial_manifest_digest'],
                     status=state, checkpoints=checkpoints, initial_validation=baseline, trials=trials,
                     confirmations=confirmations, reviewed_pair_arm_available=has_reviewed_pairs,
                     test_files_opened=False)
    _freeze(args.output_dir / 'validation_selection.json', selection)
    return selection


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('preflight', 'fit'), required=True)
    for name in ('industrial', 'official', 'v2', 'v1', 'initial-checkpoint', 'initial-selection', 'cache-dir', 'output-dir'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--deployed-checkpoint', type=Path)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    paths, documents, initial, snapshot = _public_inputs(args)
    readiness = industrial_training_readiness(args.industrial)
    if args.phase == 'preflight':
        status = dict(status='ready' if readiness['status'] == 'passed' else 'awaiting_human_review',
                      initialization=snapshot, industrial_training=readiness, test_files_opened=False)
        if readiness['status'] == 'passed':
            _reviewed_document(args.industrial, documents, initial)
        publish_json(args.output_dir / 'preflight.json', status, replace=True)
        print(json.dumps(status, indent=2))
    elif readiness['status'] != 'passed':
        parser.error('Training requires complete human review and independent fit families. Run --phase preflight for details.')
    else:
        print(json.dumps(run(args, paths, documents, initial, snapshot), indent=2))


if __name__ == '__main__':
    main()
