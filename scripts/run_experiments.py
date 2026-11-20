"""Build or execute a reproducible, validation-only experiment matrix.

Default operation writes commands and dependencies without starting training.
Locked test evaluation remains a separate explicit train_instances CLI action.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def build_matrix(manifest, output_dir, seeds=(42, 43, 44), epochs=80,
                 pretrain_epochs=30, device='cuda', python=sys.executable):
    output_dir = Path(output_dir).resolve()
    manifest = str(Path(manifest).resolve())
    jobs = []

    def add_train(name, seed, fraction=1., extra=(), dependency=None, variant='query'):
        job_id = f'{name}_seed{seed}'
        target = output_dir/job_id
        command = [python, str(ROOT/'scripts/train_instances.py'), '--manifest', manifest,
            '--variant', variant, '--epochs', str(epochs), '--output-dir', str(target),
            '--seed', str(seed), '--device', device, '--label-fraction', str(fraction), *extra]
        jobs.append(dict(id=job_id, experiment=name, stage='supervised', seed=seed,
            label_fraction=fraction, variant=variant, dependencies=[dependency] if dependency else [],
            output_dir=str(target), command=command))

    for seed in seeds:
        add_train('semantic_full', seed, variant='semantic')
        add_train('boundary_full', seed, variant='boundary')
        add_train('query_full', seed)
        add_train('query_no_boundary', seed, extra=['--boundary-weight', '0'])
        add_train('query_separate_relations', seed, extra=['--separate-relations'])
        add_train('query_no_absolute_position', seed, extra=['--no-absolute-position'])
        for fraction in (.01, .1):
            add_train(f'query_scratch_{int(fraction*100)}pct', seed, fraction)
        for strategy in ('random', 'salient'):
            pretrain_id = f'mae_{strategy}_seed{seed}'
            target = output_dir/pretrain_id
            jobs.append(dict(id=pretrain_id, experiment=f'mae_{strategy}', stage='pretraining',
                seed=seed, dependencies=[], output_dir=str(target),
                command=[python, str(ROOT/'scripts/pretrain_instances.py'), '--manifest', manifest,
                    '--output-dir', str(target), '--seed', str(seed), '--device', device,
                    '--epochs', str(pretrain_epochs), '--strategy', strategy, '--mask-ratio', '.7']))
            for fraction in (.01, .1, 1.):
                add_train(f'query_mae_{strategy}_{int(fraction*100)}pct', seed, fraction,
                    ['--pretrained-backbone', str(target/'backbone.pt')], pretrain_id)
    return dict(schema_version=1, manifest=manifest, seeds=list(seeds), jobs=jobs,
        num_jobs=len(jobs), locked_test_access=False, selection_split='val',
        note='Commands are planned runs. Only completed reports contribute measured metrics.')


def summarize(matrix):
    import numpy as np
    from src.instances.metrics import paired_pq_bootstrap
    from scripts.train_instances import build_parser
    grouped, by_id, pending = {}, {}, []
    for job in matrix['jobs']:
        if job['stage'] != 'supervised':
            continue
        report_path = Path(job['output_dir'])/'best_val_report.json'
        if not report_path.is_file():
            pending.append(job['id'])
            continue
        report = json.loads(report_path.read_text(encoding='utf-8'))
        if report.get('split') != 'val':
            raise ValueError(f'Report must be completed validation evaluation: {report_path}')
        config_path = Path(job['output_dir'])/'run_config.json'
        if not config_path.is_file():
            raise ValueError(f'Completed report needs its run configuration: {report_path}')
        actual = json.loads(config_path.read_text(encoding='utf-8'))
        expected = vars(build_parser().parse_args(job['command'][2:]))
        for key in ('variant', 'epochs', 'seed', 'label_fraction', 'separate_relations',
                    'no_absolute_position', 'boundary_weight', 'freeze_backbone', 'lr',
                    'backbone_lr', 'weight_decay', 'accumulation_steps'):
            if actual.get(key) != expected[key]:
                raise ValueError(f'Report configuration differs from planned {key}: {report_path}')
        if report.get('provenance', {}).get('test_accessed') is not False:
            raise ValueError(f'Validation report must record test isolation: {report_path}')
        grouped.setdefault(job['experiment'], []).append((job, report))
        by_id[job['id']] = report
    aggregates = {}
    for name, items in grouped.items():
        aggregates[name] = dict(completed_seeds=[job['seed'] for job, _ in items],
            num_completed=len(items), required_seeds=matrix['seeds'])
        for metric in ('pq', 'f1_50', 'f1_75', 'f1_exact', 'merge_rate', 'split_rate',
                       'mean_count_absolute_error'):
            values = [report['instances'][metric] for _, report in items]
            aggregates[name][metric] = dict(mean=float(np.mean(values)),
                std=float(np.std(values, ddof=1)) if len(values) > 1 else None)
        for metric in ('macro_f1', 'miou'):
            values = [report['semantic'][metric] for _, report in items]
            aggregates[name]['semantic_'+metric] = dict(mean=float(np.mean(values)),
                std=float(np.std(values, ddof=1)) if len(values) > 1 else None)
    comparisons = {'semantic': {}, 'boundary': {}}
    for seed in matrix['seeds']:
        candidate = by_id.get(f'query_full_seed{seed}')
        for variant in ('semantic', 'boundary'):
            baseline = by_id.get(f'{variant}_full_seed{seed}')
            if baseline is None or candidate is None:
                continue
            left = {item['part_id']: item['metrics'] for item in baseline['per_part']}
            right = {item['part_id']: item['metrics'] for item in candidate['per_part']}
            if left.keys() != right.keys():
                raise ValueError('Bootstrap requires the same validation parts')
            order = sorted(left)
            comparisons[variant][str(seed)] = paired_pq_bootstrap([left[k] for k in order], [right[k] for k in order])
    return dict(split='val', aggregates=aggregates, paired_query_minus_semantic=comparisons['semantic'],
                paired_query_minus_boundary=comparisons['boundary'], primary_baseline='semantic_connected_components',
                pending_supervised_jobs=pending, locked_test_access=False,
                caveat='Validation results are for model selection, not final generalization claims.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--pretrain-epochs', type=int, default=30)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Skip jobs recorded as successful with the identical command')
    parser.add_argument('--summarize', action='store_true', help='Read completed validation reports only')
    args = parser.parse_args()
    if args.epochs < 1 or args.pretrain_epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Epochs must be positive and seeds must be distinct')
    target = Path(args.output_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)
    matrix = build_matrix(args.manifest, target, args.seeds, args.epochs, args.pretrain_epochs, args.device)
    (target/'matrix.json').write_text(json.dumps(matrix, indent=2, ensure_ascii=False), encoding='utf-8')
    if args.execute:
        completed = set()
        for job in matrix['jobs']:
            directory = Path(job['output_dir'])
            status_path = directory/'job_status.json'
            if args.resume and status_path.exists():
                status = json.loads(status_path.read_text(encoding='utf-8'))
                if status.get('success') and status.get('command') == job['command']:
                    completed.add(job['id'])
                    continue
            if not set(job['dependencies']).issubset(completed):
                raise RuntimeError(f"Missing completed dependency: {job['id']}")
            if (directory/'best.pt').exists() or (directory/'backbone.pt').exists():
                raise FileExistsError(f'Refusing to overwrite existing experiment: {directory}')
            directory.mkdir(parents=True, exist_ok=True)
            with (directory/'console.log').open('w', encoding='utf-8') as log:
                process = subprocess.run(job['command'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            status = dict(command=job['command'], returncode=process.returncode, success=process.returncode == 0)
            status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
            if process.returncode:
                raise RuntimeError(f"Experiment failed: {job['id']}; inspect console.log")
            completed.add(job['id'])
    if args.summarize or args.execute:
        (target/'validation_summary.json').write_text(json.dumps(summarize(matrix), indent=2), encoding='utf-8')
    print(json.dumps(dict(matrix=str(target/'matrix.json'), num_jobs=matrix['num_jobs'], executed=args.execute)))


if __name__ == '__main__':
    main()
