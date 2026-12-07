"""Freeze the complex housing recognition study before reading either test split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_instances import build_parser
from scripts.train_unified import ARMS, evaluate_comparison_domain, freeze_comparison
from src.instances.training import manifest_digest, read_manifest, save_json, train_from_manifest


ARCHITECTURES = {
    'without_dfs_absolute': '--no-absolute-position',
    'physical_multiscale': '--multiscale-physical-attention',
    'solid_geo_normalized': '--solid-geo-normalization',
}
SEEDS = (42, 43, 44)


def experiment_runs(args, seed, architectures):
    common = [
        '--manifest', str(args.manifest), '--subtype-supplement-manifest', str(args.housing_manifest),
        '--device', args.device, '--seed', str(seed), '--epochs', '16', '--num-queries', '64',
        '--assembly-scope', 'solid', '--cache-dir', str(args.cache_dir), '--hole-metrics',
    ]
    variants = {**ARMS, **{name: ['--variant', 'unified', ARCHITECTURES[name]] for name in architectures}}
    return {name: build_parser().parse_args(common + flags +
                ['--output-dir', str(args.output_dir / f'seed-{seed}' / name)])
            for name, flags in variants.items()}


def complete_validation(arguments):
    output = Path(arguments.output_dir)
    history = output / 'history.json'
    if (history.is_file() and (output / 'best.pt').is_file() and (output / 'best_val_report.json').is_file()
            and len(json.loads(history.read_text(encoding='utf-8'))) == arguments.epochs):
        return
    train_from_manifest(arguments)


def freeze_seed(args, seed, runs, *, train):
    root = args.output_dir / f'seed-{seed}'
    if train and not (root / 'selection.json').exists():
        for name, run in runs.items():
            print(f'Validation seed {seed}, arm {name}', flush=True)
            complete_validation(run)
    frozen = freeze_comparison(root, runs, args.manifest, args.housing_manifest)
    import torch

    for name, choice in frozen['checkpoints'].items():
        checkpoint = torch.load(root / name / 'best.pt', map_location='cpu', weights_only=False)
        if checkpoint['model_config']['num_queries'] != 64:
            raise ValueError(f'{name} exceeds the fixed 64-query budget')
        if choice['thresholds'] != checkpoint['thresholds']:
            raise ValueError(f'{name} does not match frozen thresholds')
    return frozen


def architecture_choice(args):
    """Only the housing validation set decides between the full and one-factor variants."""
    candidates = ('query_geometry_subtypes', *ARCHITECTURES)
    scores = {}
    for name in candidates:
        path = args.output_dir / 'seed-42' / name / 'best_val_report.json'
        report = json.loads(path.read_text(encoding='utf-8'))
        scores[name] = report['complex_housing_validation']
    winner = max(candidates, key=lambda name: (scores[name]['pq'], scores[name]['hole_f1_50']))
    return winner, scores


def run(args):
    official = read_manifest(args.manifest)
    housing = read_manifest(args.housing_manifest)
    for payload, source, sizes in (
        (official, 'official_MFInstSeg', (3000, 500, 1000)),
        (housing, 'parametric_complex_assembly_benchmark', (90, 30, 30)),
    ):
        if payload.get('source') != source or tuple(len(payload['splits'][name])
                for name in ('train', 'val', 'test')) != sizes:
            raise ValueError(f'{source} needs the original frozen split counts {sizes}')
    study_path = args.output_dir / 'validation_selection.json'
    digests = dict(official=manifest_digest(args.manifest), housing=manifest_digest(args.housing_manifest))
    if args.phase == 'validation':
        selections = {'42': freeze_seed(args, 42, experiment_runs(args, 42, ARCHITECTURES), train=True)}
        winner, scores = architecture_choice(args)
        later = [winner] if winner in ARCHITECTURES else []
        for seed in SEEDS[1:]:
            selections[str(seed)] = freeze_seed(args, seed, experiment_runs(args, seed, later), train=True)
        study = dict(digests=digests, winner=winner, scores=scores, selections=selections,
                     selection_split='complex_housing_validation', assembly_scope='solid', epochs=16, queries=64)
        if study_path.exists() and json.loads(study_path.read_text(encoding='utf-8')) != study:
            raise ValueError('The study selection already exists with different provenance')
        save_json(study_path, study)
        return study
    study = json.loads(study_path.read_text(encoding='utf-8'))
    if study['digests'] != digests:
        raise ValueError('The manifests differ from the validation selection')
    reports = {}
    for seed in SEEDS:
        frozen = study['selections'][str(seed)]
        lineup = [name for name in frozen['checkpoints'] if name in ARCHITECTURES]
        runs = experiment_runs(args, seed, lineup)
        expected = args.output_dir / f'seed-{seed}' / 'selection.json'
        if not expected.is_file() or freeze_seed(args, seed, runs, train=False) != frozen:
            raise ValueError(f'Frozen checkpoint selection changed for seed {seed}')
        root = expected.parent
        reports[str(seed)] = {
            'official': evaluate_comparison_domain(runs, frozen, root, 'primary', args.manifest),
            'complex_housing': evaluate_comparison_domain(runs, frozen, root, 'synthetic', args.housing_manifest),
        }
    result = dict(validation_winner=study['winner'], reports=reports,
                  industrial_status='unverified_pending_independent_review')
    save_json(args.output_dir / 'locked_comparison.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('validation', 'test'), required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--housing-manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'data' / 'instance_cache')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    for key in ('manifest', 'housing_manifest', 'output_dir', 'cache_dir'):
        setattr(args, key, getattr(args, key).resolve())
    print(json.dumps(run(args), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
