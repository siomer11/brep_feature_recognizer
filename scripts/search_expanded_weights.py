"""Train nested 12k data configurations and select a unified checkpoint on validation only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copy2
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from scripts.expand_mfinstseg_training import expand_training_split
from scripts.materialize_mfinstseg_frozen import publish_json
from scripts.prepare_mixed_instance_training import prepare_mixed_training
from scripts.run_training_data_expansion import EPOCHS, QUERIES, _check_budget, validate_nested
from scripts.train_instances import build_parser
from src.holes.evidence import HOLE_EVIDENCE_VERSION
from src.instances.data import file_sha256
from src.instances.model import InstanceRecognizer
from src.instances.subtype_calibration import checkpoint_subtype_calibration
from src.instances.subtype_supplement import validate_supplement
from src.instances.training import (
    collect_predictions, evaluate_cached_predictions, evaluate_test_from_manifest, load_manifest_samples,
    manifest_digest, read_manifest, train_from_manifest,
)


FIRST_SEED = 42
CONFIRMATION_SEEDS = (43, 44)
TRAIN_PARTS = 12000
OFFICIAL_PQ_MARGIN = .01


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _rows(manifest, split, field):
    return {row[field] for row in manifest['splits'][split] if row.get(field) is not None}


def _check_validation_isolation(primary, supplement, challenge):
    for field in ('part_id', 'step_sha256', 'family_id'):
        training_and_calibration = set().union(*(_rows(doc, split, field)
            for doc in (primary, supplement) for split in ('train', 'val')))
        if training_and_calibration & _rows(challenge, 'val', field):
            raise ValueError(f'Hard-housing selection rows overlap training or calibration on {field}')


def _load_inputs(args):
    base, housing, challenge, extra = map(read_manifest, (args.official_6000, args.housing,
                                                        args.hard_housing, args.mftrcad))
    for doc, sizes in ((base, (6000, 500, 1000)), (housing, (126, 30, 30)), (challenge, (36, 18, 18))):
        if tuple(len(doc['splits'][split]) for split in ('train', 'val', 'test')) != sizes:
            raise ValueError(f'Unexpected baseline domain counts for {doc.get("source")}')
    if base['source'] != 'official_MFInstSeg' or challenge['data_version'] != 'industrial-housing-v1':
        raise ValueError('Expected the nested official expansion and independent v1 housing domain')
    validate_supplement(base, housing)
    validate_supplement(base, extra)
    validate_supplement(housing, extra)
    _check_validation_isolation(base, housing, challenge)
    path, state, _ = _existing_checkpoint(_training_args(args, args.official_6000, FIRST_SEED, args.reference_run))
    reference = _read(args.reference_selection)['arms']['expanded_official_and_housing']['checkpoints']['physical_multiscale']
    if file_sha256(path) != reference['sha256'] or state['thresholds'] != reference['thresholds']:
        raise ValueError('Reference weights do not match the previous validation selection')


def _training_args(args, manifest, seed, run, *, supplement_repeats=1):
    arguments = build_parser().parse_args([
        '--variant', 'unified', '--manifest', str(manifest), '--subtype-supplement-manifest', str(args.housing),
        '--cache-dir', str(args.cache_dir), '--assembly-scope', 'solid', '--multiscale-physical-attention',
        '--epochs', str(EPOCHS), '--num-queries', str(QUERIES), '--hole-metrics', '--seed', str(seed),
        '--device', args.device, '--output-dir', str(run),
    ])
    arguments.supplement_repeats = supplement_repeats
    return arguments


def _existing_checkpoint(arguments):
    root = Path(arguments.output_dir)
    _check_budget(root, arguments)
    path = root / 'best.pt'
    state = torch.load(path, weights_only=False, map_location='cpu')
    provenance, model_config = state['provenance'], state['model_config']
    val = _read(root / 'best_val_report.json')
    history = _read(root / 'history.json')
    if (len(history) != EPOCHS or provenance['seed'] != arguments.seed or provenance['test_accessed'] is not False
            or provenance['source_manifest_digest'] != manifest_digest(arguments.manifest)
            or provenance['subtype_supplement']['manifest_digest'] != manifest_digest(arguments.subtype_supplement_manifest)
            or provenance['subtype_supplement'].get('repeats_per_epoch', 1) != arguments.supplement_repeats
            or state['assembly_scope'] != 'solid' or state['hole_evidence_version'] != HOLE_EVIDENCE_VERSION
            or model_config['variant'] != 'unified' or not model_config.get('hole_subtypes')
            or not model_config['backbone_kwargs'].get('multiscale_physical_attention')
            or model_config['backbone_kwargs'].get('solid_geo_normalization', False)
            or val['checkpoint_epoch'] != state['epoch'] or val['instances']['pq'] != state['best_val_pq']):
        raise ValueError(f'{path} does not match the frozen run protocol')
    return path, state, val


def _candidate(args, name, manifest, seed, directory, challenge_samples, train=True, *, supplement_repeats=1,
               mftrcad_validation=None):
    print(f'Candidate {name}, seed {seed}, manifest {manifest}', flush=True)
    arguments = _training_args(args, manifest, seed, directory, supplement_repeats=supplement_repeats)
    if train:
        train_from_manifest(arguments)
    path, state, val = _existing_checkpoint(arguments)
    model = InstanceRecognizer(**state['model_config']).to(args.device)
    model.load_state_dict(state['model_state_dict'], strict=True)
    predictions = collect_predictions(model, challenge_samples, args.device)
    calibration = checkpoint_subtype_calibration(state, head_enabled=True)
    hard = evaluate_cached_predictions(predictions, challenge_samples, 'unified', state['thresholds'],
        report_holes=True, trained_subtypes=calibration['validated_class_ids'])
    holes = hard['holes']['instances']
    row = dict(configuration=name, seed=seed, manifest=str(manifest), checkpoint=str(path),
               supplement_repeats=supplement_repeats,
               checkpoint_sha256=file_sha256(path), epoch=state['epoch'], thresholds=state['thresholds'],
               official_val_pq=val['instances']['pq'], hard_housing_val_pq=hard['instances']['pq'],
               hard_housing_val_hole_f1=holes['f1_50'], hard_housing_val_merge_count=holes['merge_count'],
               housing_val=val['complex_housing_validation'])
    if mftrcad_validation is not None:
        outputs = collect_predictions(model, mftrcad_validation, args.device)
        mftrcad = evaluate_cached_predictions(outputs, mftrcad_validation, 'unified', state['thresholds'],
                                              report_holes=True)
        row['mftrcad_val'] = dict(pq=mftrcad['instances']['pq'], hole_f1_50=mftrcad['holes']['instances']['f1_50'])
    print(json.dumps(row), flush=True)
    return row


def rank_candidates(candidates, reference_pq):
    eligible = [row for row in candidates if row['official_val_pq'] + 1e-12 >= reference_pq - OFFICIAL_PQ_MARGIN]
    return sorted(eligible, key=lambda row: (-row['hard_housing_val_hole_f1'], -row['hard_housing_val_pq'],
                  row['hard_housing_val_merge_count'], -row['official_val_pq'], row['configuration'], row['seed']))


def run(args):
    _load_inputs(args)
    output = args.output_dir
    report = dict(official_train_parts=TRAIN_PARTS, epochs=EPOCHS, num_queries=QUERIES,
                  initial_seeds=[FIRST_SEED], confirmation_seeds=list(CONFIRMATION_SEEDS),
                  official_validation_pq_max_drop=OFFICIAL_PQ_MARGIN,
                  validation_priority=['hard_housing_hole_f1', 'hard_housing_pq', 'fewer_hard_housing_merges', 'official_pq'],
                  validation_manifest_digests={name: manifest_digest(path) for name, path in (
                      ('official_6000', args.official_6000), ('housing', args.housing),
                      ('hard_housing', args.hard_housing), ('mftrcad', args.mftrcad))})
    publish_json(output / 'protocol.json', report)
    expanded = output / 'official_12000.json'
    mix = output / 'official_12000_plus_mftrcad.json'
    document = expand_training_split(args.dataset_root, args.partition_dir, args.official_6000,
                                     TRAIN_PARTS, FIRST_SEED, args.workers, args.cache_dir)
    validate_nested(read_manifest(args.official_6000), document, domain='Official MFInstSeg')
    publish_json(expanded, document)
    publish_json(mix, prepare_mixed_training(expanded, args.mftrcad))
    housing, challenge = read_manifest(args.housing), read_manifest(args.hard_housing)
    for path in (expanded, mix):
        primary = read_manifest(path)
        validate_supplement(primary, housing)
        _check_validation_isolation(primary, housing, challenge)
    samples = load_manifest_samples(args.hard_housing, 'val', args.cache_dir, geometry=True, assembly_scope='solid')
    configurations = {'official6000_housing': args.official_6000, 'official12000_housing': expanded,
                      'official12000_mftrcad_housing': mix}
    reference = _candidate(args, 'official6000_housing', args.official_6000, FIRST_SEED,
                           args.reference_run, samples, train=False)
    candidates = [reference]
    for name, manifest in configurations.items():
        if name != reference['configuration']:
            candidates.append(_candidate(args, name, manifest, FIRST_SEED, output / name / 'seed-42', samples))
    reference_pq = reference['official_val_pq']
    preliminary = rank_candidates(candidates, reference_pq)[0]
    for seed in CONFIRMATION_SEEDS:
        name = preliminary['configuration']
        candidates.append(_candidate(args, name, configurations[name], seed, output / name / f'seed-{seed}', samples))
    ranked = rank_candidates(candidates, reference_pq)
    winner = ranked[0]
    selection = dict(protocol=report, reference=reference, candidates=candidates, winner=winner,
                     eligible_order=[dict(configuration=row['configuration'], seed=row['seed']) for row in ranked])
    _publish_winner(args, selection)


def _publish_winner(args, selection):
    output = args.output_dir
    winner = selection['winner']
    publish_json(output / 'validation_selection.json', selection)
    checkpoint = output / 'best.pt'
    staged_checkpoint = checkpoint.with_suffix('.partial')
    copy2(winner['checkpoint'], staged_checkpoint)
    if file_sha256(staged_checkpoint) != winner['checkpoint_sha256']:
        raise ValueError('Selected checkpoint changed during publication')
    staged_checkpoint.replace(checkpoint)
    metrics = {}
    for domain, manifest in [('official', Path(winner['manifest'])), ('housing', args.housing),
                             ('hard_housing', args.hard_housing), ('mftrcad', args.mftrcad)]:
        directory = output / 'locked' / domain
        result = evaluate_test_from_manifest(argparse.Namespace(
            checkpoint=str(checkpoint), manifest=str(manifest), output_dir=str(directory), cache_dir=str(args.cache_dir),
            device=args.device, assembly_scope='solid', external_evaluation=domain != 'official', hole_metrics=True))
        raw = _read(Path(result['report']))
        if raw['checkpoint_sha256'] != winner['checkpoint_sha256']:
            raise ValueError('Locked evaluation used a different checkpoint')
        metrics[domain] = dict(parts=raw['instances']['num_parts'], pq=raw['instances']['pq'],
                               hole_f1_50=raw['holes']['instances']['f1_50'],
                               subtype_macro_f1=raw['holes']['subtypes']['macro_f1'], report=result['report'])
    publish_json(output / 'locked_summary.json', dict(winner=winner, test=metrics, industrial_status='unverified'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('official-6000', 'housing', 'hard-housing', 'mftrcad', 'reference-run', 'reference-selection',
                 'dataset-root', 'partition-dir', 'cache-dir', 'output-dir'):
        parser.add_argument(f'--{name}', type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Use positive workers and a new or empty output directory')
    if args.preflight:
        _load_inputs(args)
        print('Frozen inputs and reference checkpoint verified', flush=True)
    else:
        run(args)


if __name__ == '__main__':
    main()
