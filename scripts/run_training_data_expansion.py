"""Compare a nested official training expansion against the frozen housing study control."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copy2
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.prepare_mixed_instance_training import MIXED_SOURCE
from scripts.train_instances import build_parser
from scripts.train_unified import evaluate_comparison_domain, freeze_comparison
from src.instances.data import sanitize_splits
from src.instances.subtype_supplement import validate_supplement
from src.instances.training import manifest_digest, read_manifest, save_json, train_from_manifest


ARCHITECTURE = 'physical_multiscale'
SEED = 42
EPOCHS = 16
QUERIES = 64
OFFICIAL_COUNTS = (3000, 500, 1000)
HOUSING_COUNTS = (90, 30, 30)
_SPLITS = ('train', 'val', 'test')
_RUN_FILES = ('best.pt', 'best_val_report.json', 'run_config.json', 'history.json')


def _sizes(manifest):
    return tuple(len(manifest['splits'][split]) for split in _SPLITS)


def _identity(row):
    for key in ('step_sha256', 'label_sha256'):
        value = row.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(char not in '0123456789abcdef' for char in value):
            raise ValueError(f'{row["part_id"]}: missing audited {key}')
    return tuple(row.get(key) for key in ('part_id', 'step_sha256', 'label_sha256', 'family_id'))


def validate_nested(control, expanded, *, domain, check_source=True):
    """Accept path relocation, while preserving every source, label, and evaluation row."""
    for key in ('data_version', 'source') if check_source else ('data_version',):
        if control.get(key) != expanded.get(key):
            raise ValueError(f'{domain}: {key} differs between control and expansion')
    baseline = {_identity(row) for row in control['splits']['train']}
    extended = {_identity(row) for row in expanded['splits']['train']}
    if not baseline < extended:
        raise ValueError(f'{domain}: expanded training must strictly contain every audited control row')
    for split in ('val', 'test'):
        if [_identity(row) for row in control['splits'][split]] != [_identity(row) for row in expanded['splits'][split]]:
            raise ValueError(f'{domain}: frozen {split} rows or order were changed')


def _validate_partitions(manifest, partition_dir):
    raw = {split: (partition_dir / f'{split}.txt').read_text(encoding='utf-8').splitlines() for split in _SPLITS}
    partitions, _ = sanitize_splits(raw)
    for split in _SPLITS:
        ids = {row['part_id'] for row in manifest['splits'][split]}
        unexpected = ids - set(partitions[split])
        if unexpected:
            raise ValueError(f'Expanded official {split} uses IDs from another partition: {sorted(unexpected)[:3]}')


def _arm_inputs(args):
    control = read_manifest(args.control_manifest)
    expanded = read_manifest(args.expanded_manifest)
    housing = read_manifest(args.housing_manifest)
    if control.get('source') != 'official_MFInstSeg' or _sizes(control) != OFFICIAL_COUNTS:
        raise ValueError('Control must use the original official 3000/500/1000 manifest')
    if args.expanded_train_parts <= OFFICIAL_COUNTS[0] or _sizes(expanded) != (args.expanded_train_parts, *OFFICIAL_COUNTS[1:]):
        raise ValueError('Expanded manifest must have the requested training count and unchanged 500/1000 evaluation counts')
    if housing.get('source') != 'parametric_complex_assembly_benchmark' or _sizes(housing) != HOUSING_COUNTS:
        raise ValueError('Housing control must use the original 90/30/30 family-separated manifest')
    validate_nested(control, expanded, domain='Official MFInstSeg')
    if args.official_partition_dir is not None:
        _validate_partitions(expanded, args.official_partition_dir)
    validate_supplement(control, housing)
    validate_supplement(expanded, housing)
    arms = {'control': (args.control_manifest, args.housing_manifest),
            'expanded_official': (args.expanded_manifest, args.housing_manifest)}
    if args.expanded_supplement_manifest is not None:
        extra = read_manifest(args.expanded_supplement_manifest)
        validate_nested(housing, extra, domain='Complex housing supplement')
        validate_supplement(expanded, extra)
        arms['expanded_official_and_housing'] = (args.expanded_manifest, args.expanded_supplement_manifest)
    if args.mixed_training_manifest is not None:
        mixed = read_manifest(args.mixed_training_manifest)
        provenance = mixed.get('training_sources', {})
        if (mixed.get('source') != MIXED_SOURCE or
                provenance.get('base_manifest_digest') != manifest_digest(args.expanded_manifest)):
            raise ValueError('Mixed training requires an audited extension of the exact expanded official manifest')
        validate_nested(expanded, mixed, domain='MFTRCAD mixture', check_source=False)
        base_ids = {row['part_id'] for row in expanded['splits']['train']}
        added = [row for row in mixed['splits']['train'] if row['part_id'] not in base_ids]
        extra_ids = [row['part_id'] for row in added]
        dataset_source = provenance.get('additional_source')
        if (provenance.get('additional_train_parts') != len(added) or
                provenance.get('additional_part_ids') != extra_ids or any(
                    row.get('dataset_source') != dataset_source or row.get('face_order_verified') is not True
                    for row in added)):
            raise ValueError('MFTRCAD mixture rows do not match their audit provenance')
        validate_supplement(mixed, housing)
        arms['expanded_official_and_mftrcad'] = (args.mixed_training_manifest, args.housing_manifest)
    return arms


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _immutable_json(path, value, *, exist=False):
    if path.is_file():
        if _read(path) != value:
            raise ValueError(f'Existing {path} uses a different frozen protocol')
    elif exist:
        raise ValueError(f'{path} is missing. Complete validation before reading either test split.')
    else:
        save_json(path, value)


def _check_budget(directory, arguments):
    import torch

    config = _read(directory / 'run_config.json')
    keys = ('device', 'lr', 'backbone_lr', 'weight_decay', 'accumulation_steps', 'boundary_weight',
            'separate_relations', 'freeze_backbone', 'hole_metrics')
    if any(config.get(key) != getattr(arguments, key) for key in keys):
        raise ValueError(f'{directory} uses a different fixed optimization budget')
    checkpoint = torch.load(directory / 'best.pt', map_location='cpu', weights_only=False)
    if (checkpoint['model_config']['num_queries'] != QUERIES
            or checkpoint['provenance'].get('initialization', {}).get('kind') != 'random_clean_initialization'):
        raise ValueError(f'{directory} does not use 64 queries and a clean initialization')


def _stage_run(source, destination):
    if not all((source / name).is_file() for name in _RUN_FILES):
        raise ValueError(f'Previous training run is incomplete: {source}')
    destination.mkdir(parents=True, exist_ok=True)
    for name in _RUN_FILES:
        target = destination / name
        if not target.exists():
            copy2(source / name, target)


def _reuse_directory(args, arm):
    return {'control': args.reuse_control_dir, 'expanded_official': args.reuse_expanded_official_dir}.get(arm)


def _prepare_run(args, arm, manifest, supplement):
    arm_root = args.output_dir / arm
    run_dir = arm_root / ARCHITECTURE
    arguments = build_parser().parse_args([
        '--variant', 'unified', '--manifest', str(manifest), '--subtype-supplement-manifest', str(supplement),
        '--device', args.device, '--seed', str(SEED), '--epochs', str(EPOCHS), '--num-queries', str(QUERIES),
        '--assembly-scope', 'solid', '--multiscale-physical-attention', '--cache-dir', str(args.cache_dir),
        '--hole-metrics', '--output-dir', str(run_dir),
    ])
    if args.phase == 'test' and not (arm_root / 'selection.json').is_file():
        raise ValueError(f'Missing validation selection for {arm}')
    reuse = _reuse_directory(args, arm)
    if reuse is not None and args.phase != 'test':
        _stage_run(reuse, run_dir)
    if all((run_dir / name).is_file() for name in _RUN_FILES):
        if len(_read(run_dir / 'history.json')) != EPOCHS:
            raise ValueError(f'{run_dir} contains an incomplete training run. Keep the artifacts and use a new study directory.')
    elif args.phase == 'test' or run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError(f'{run_dir} is incomplete. Keep the artifacts and use a new study directory.')
    else:
        train_from_manifest(arguments)
    _check_budget(run_dir, arguments)
    runs = {ARCHITECTURE: arguments}
    selection = freeze_comparison(arm_root, runs, manifest, supplement)
    return arm_root, runs, selection


def _reuse_frozen_tests(source, destination, selection):
    if source is None:
        return
    checkpoint = selection['checkpoints'][ARCHITECTURE]
    for domain, report in (('primary', Path('test_report.json')), ('synthetic', Path('synthetic_locked/test_report.json'))):
        previous, target = source / report, destination / report
        if not target.exists() and previous.is_file():
            metadata = _read(previous)
            if (metadata.get('checkpoint_sha256') == checkpoint['sha256']
                    and metadata.get('thresholds') == checkpoint['thresholds']
                    and metadata.get('source_manifest_digest') == selection['domains'][domain]['digest']
                    and metadata.get('external_evaluation') is (domain == 'synthetic')):
                target.parent.mkdir(parents=True, exist_ok=True)
                copy2(previous, target)


def run(args):
    arms = _arm_inputs(args)
    protocol = dict(seed=SEED, epochs=EPOCHS, num_queries=QUERIES, architecture=ARCHITECTURE,
                    assembly_scope='solid', device=args.device, selection_split='val',
                    arms={arm: dict(official=manifest_digest(manifest), housing=manifest_digest(supplement))
                          for arm, (manifest, supplement) in arms.items()})
    _immutable_json(args.output_dir / 'protocol.json', protocol, exist=args.phase == 'test')
    active = {arm: _prepare_run(args, arm, *inputs) for arm, inputs in arms.items()}
    selection = dict(protocol=protocol, arms={arm: selection for arm, (_, _, selection) in active.items()})
    _immutable_json(args.output_dir / 'validation_selection.json', selection, exist=args.phase == 'test')
    if args.phase == 'validation':
        return selection

    reports = {}
    for arm, (manifest, supplement) in arms.items():
        root, runs, frozen = active[arm]
        _reuse_frozen_tests(_reuse_directory(args, arm), root / ARCHITECTURE, frozen)
        reports[arm] = {
            'official': evaluate_comparison_domain(runs, frozen, root, 'primary', manifest)[ARCHITECTURE],
            'complex_housing': evaluate_comparison_domain(runs, frozen, root, 'synthetic', supplement)[ARCHITECTURE],
        }
    baseline = reports['control']
    deltas = {arm: {domain: {key: row[key] - baseline[domain][key] for key in ('pq', 'hole_f1_50')}
                    for domain, row in values.items()} for arm, values in reports.items() if arm != 'control'}
    result = dict(selection=selection, reports=reports, deltas_from_control=deltas,
                  industrial_status='unverified_pending_independent_review')
    _immutable_json(args.output_dir / 'locked_comparison.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('validation', 'test', 'all'), default='all')
    parser.add_argument('--control-manifest', type=Path, required=True)
    parser.add_argument('--expanded-manifest', type=Path, required=True)
    parser.add_argument('--expanded-train-parts', type=int, default=6000)
    parser.add_argument('--housing-manifest', type=Path, required=True)
    parser.add_argument('--expanded-supplement-manifest', type=Path)
    parser.add_argument('--mixed-training-manifest', type=Path)
    parser.add_argument('--official-partition-dir', type=Path)
    parser.add_argument('--reuse-control-dir', type=Path)
    parser.add_argument('--reuse-expanded-official-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'data' / 'instance_cache')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    for name, path in vars(args).items():
        if isinstance(path, Path):
            setattr(args, name, path.expanduser().resolve())
    report = run(args)
    print(json.dumps(report.get('deltas_from_control', report.get('protocol')),
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
