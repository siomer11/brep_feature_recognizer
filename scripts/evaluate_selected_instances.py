"""Freeze the validation winner, then evaluate it and the semantic baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch
from filelock import FileLock, Timeout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_experiments import summarize
from src.instances.data import file_sha256
from src.instances.metrics import paired_pq_bootstrap
from src.instances.training import evaluate_test_from_manifest, manifest_digest, read_manifest


def write_json(path: Path, value: dict):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    pending.replace(path)


def freeze_selection(matrix, matrix_path, destination):
    manifest = matrix['manifest']
    source = read_manifest(manifest)
    if source.get('source') != 'official_MFInstSeg' or len(source['splits'].get('test', [])) != 1000:
        raise ValueError('Official selection requires the audited MFInstSeg split with 1000 locked test parts')
    digest = manifest_digest(manifest)
    matrix_sha = file_sha256(matrix_path)
    if destination.exists():
        selection = json.loads(destination.read_text(encoding='utf-8'))
        if selection['manifest_digest'] != digest or selection['matrix_sha256'] != matrix_sha:
            raise ValueError('Frozen selection is for a different manifest or experiment matrix')
        return selection

    validation = summarize(matrix)
    if validation['pending_supervised_jobs']:
        raise ValueError('Validation is incomplete. The test split remains locked.')
    seeds = set(matrix['seeds'])
    experiments = {j['experiment'] for j in matrix['jobs'] if j['stage'] == 'supervised'
                   and j['label_fraction'] == 1.0 and j['variant'] in ('boundary', 'query')}
    aggregates = validation['aggregates']
    candidates = [name for name in sorted(experiments)
                  if set(aggregates.get(name, {}).get('completed_seeds', [])) == seeds]
    if not candidates or set(aggregates.get('semantic_full', {}).get('completed_seeds', [])) != seeds:
        raise ValueError('Missing complete candidate or matched semantic baseline')
    winner = max(candidates, key=lambda name: (aggregates[name]['pq']['mean'], aggregates[name]['f1_exact']['mean']))
    jobs = []
    for job in matrix['jobs']:
        if job['stage'] != 'supervised' or job['experiment'] not in (winner, 'semantic_full'):
            continue
        path = Path(job['output_dir']) / 'best.pt'
        state = torch.load(path, map_location='cpu', weights_only=False)
        provenance = state['provenance']
        if (provenance.get('source_manifest_digest') != digest or provenance.get('test_accessed') is not False
                or provenance.get('seed') != job['seed'] or state['model_config']['variant'] != job['variant']):
            raise ValueError(f'Invalid checkpoint provenance: {path}')
        jobs.append(dict(id=job['id'], seed=job['seed'], experiment=job['experiment'],
                         checkpoint=str(path), checkpoint_sha256=file_sha256(path), thresholds=state['thresholds']))
    selection = dict(manifest=manifest, manifest_digest=digest, matrix_sha256=matrix_sha,
                     winner=winner, baseline='semantic_full', selection_split='val',
                     validation={name: aggregates[name] for name in (winner, 'semantic_full')}, jobs=jobs)
    write_json(destination, selection)
    return selection


def evaluate(selection, output, device, cache_dir, external_manifest=None):
    manifest = external_manifest or selection['manifest']
    if external_manifest:
        external = read_manifest(external_manifest)
        if (external.get('source') != 'human_annotated_industrial' or external.get('ready') is not True
                or external.get('family_splits_confirmed') is not True):
            raise ValueError('External test requires the completed and reviewed industrial annotation manifest')
    test_digest = manifest_digest(manifest)
    reports = {selection['winner']: {}, selection['baseline']: {}}
    for job in selection['jobs']:
        checkpoint = Path(job['checkpoint'])
        if file_sha256(checkpoint) != job['checkpoint_sha256']:
            raise ValueError(f'Checkpoint changed after validation selection: {checkpoint}')
    for job in selection['jobs']:
        checkpoint = Path(job['checkpoint'])
        directory = output / job['id']
        report_path = directory / 'test_report.json'
        if not report_path.exists():
            evaluate_test_from_manifest(SimpleNamespace(checkpoint=str(checkpoint), manifest=manifest,
                device=device, cache_dir=cache_dir, output_dir=directory, external_evaluation=bool(external_manifest)))
        report = json.loads(report_path.read_text(encoding='utf-8'))
        if (report['checkpoint_sha256'] != job['checkpoint_sha256'] or report['source_manifest_digest'] != test_digest
                or report['thresholds'] != job['thresholds']):
            raise ValueError(f'Existing test result differs from the frozen configuration: {report_path}')
        reports[job['experiment']][job['seed']] = report

    statistics = {}
    keys = ('pq', 'f1_50', 'f1_75', 'f1_exact', 'merge_rate', 'split_rate', 'mean_count_absolute_error')
    for experiment, runs in reports.items():
        stats = {}
        for section, metrics in (('instances', keys), ('semantic', ('macro_f1', 'miou'))):
            for metric in metrics:
                values = [r[section][metric] for r in runs.values()]
                stats[metric] = dict(mean=float(np.mean(values)), std=float(np.std(values, ddof=1)) if len(values) > 1 else None)
        statistics[experiment] = stats
    comparisons = {}
    for seed, run in reports[selection['winner']].items():
        baseline = reports[selection['baseline']][seed]
        left = {p['part_id']: p['metrics'] for p in baseline['per_part']}
        right = {p['part_id']: p['metrics'] for p in run['per_part']}
        if left.keys() != right.keys():
            raise ValueError('Test reports do not share identical parts')
        order = sorted(left)
        comparisons[str(seed)] = paired_pq_bootstrap([left[k] for k in order], [right[k] for k in order])
    delta = statistics[selection['winner']]['pq']['mean'] - statistics[selection['baseline']]['pq']['mean']
    result = dict(split='test', manifest_digest=test_digest, external_evaluation=bool(external_manifest),
                  winner=selection['winner'], baseline=selection['baseline'], statistics=statistics,
                  pq_delta=delta, improvement_target_met=delta >= .05, paired_pq_by_seed=comparisons)
    write_json(output / 'test_summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--external-manifest')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--cache-dir', default=str(ROOT/'data/instance_cache'))
    parser.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    matrix = json.loads(args.matrix.read_text(encoding='utf-8'))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(args.output_dir/'evaluation.lock', timeout=0):
            selection = freeze_selection(matrix, args.matrix, args.output_dir/'selection.json')
            if args.evaluate:
                report_dir = args.output_dir / ('actual' if args.external_manifest else 'official')
                report_dir.mkdir(exist_ok=True)
                result = evaluate(selection, report_dir, args.device, args.cache_dir, args.external_manifest)
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print(json.dumps(dict(winner=selection['winner'], selection=str(args.output_dir/'selection.json'))))
    except Timeout:
        print('Evaluation already running in this output directory')


if __name__ == '__main__':
    main()
