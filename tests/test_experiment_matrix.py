"""Controlled experiment scheduling and truthful result aggregation regressions."""
import json
from pathlib import Path

import pytest

from scripts.run_experiments import build_matrix, summarize


def test_matrix_contains_matched_semantic_baseline_and_no_implicit_test(tmp_path):
    matrix = build_matrix(tmp_path/'manifest.json', tmp_path/'runs')
    assert matrix['num_jobs'] == 48
    seen = set()
    for job in matrix['jobs']:
        assert set(job['dependencies']).issubset(seen)
        assert '--evaluate-test' not in job['command']
        assert '--external-evaluation' not in job['command']
        seen.add(job['id'])
    for seed in matrix['seeds']:
        semantic = next(job for job in matrix['jobs'] if job['id'] == f'semantic_full_seed{seed}')
        query = next(job for job in matrix['jobs'] if job['id'] == f'query_full_seed{seed}')
        assert semantic['variant'] == 'semantic'
        for option in ('--epochs', '--manifest', '--seed', '--label-fraction'):
            assert semantic['command'][semantic['command'].index(option)+1] == query['command'][query['command'].index(option)+1]


def test_unexecuted_matrix_reports_pending_without_inventing_metrics(tmp_path):
    summary = summarize(build_matrix(tmp_path/'manifest.json', tmp_path/'runs'))
    assert summary['aggregates'] == {}
    assert len(summary['pending_supervised_jobs']) == 42
    assert summary['paired_query_minus_semantic'] == {}
    assert not summary['locked_test_access']


def test_summarizer_rejects_test_reports(tmp_path):
    matrix = build_matrix(tmp_path/'manifest.json', tmp_path/'runs', seeds=[42])
    target = Path(matrix['jobs'][0]['output_dir'])
    target.mkdir(parents=True)
    (target/'best_val_report.json').write_text(json.dumps({'split': 'test'}))
    with pytest.raises(ValueError, match='validation evaluation'):
        summarize(matrix)


def test_summarizer_rejects_stale_report_from_different_budget(tmp_path):
    from scripts.train_instances import build_parser
    matrix = build_matrix(tmp_path/'manifest.json', tmp_path/'runs', seeds=[42])
    job = matrix['jobs'][0]
    target = Path(job['output_dir'])
    target.mkdir(parents=True)
    config = vars(build_parser().parse_args(job['command'][2:]))
    config['epochs'] = 1
    (target/'run_config.json').write_text(json.dumps(config))
    (target/'best_val_report.json').write_text(json.dumps({'split': 'val'}))
    with pytest.raises(ValueError, match='planned epochs'):
        summarize(matrix)


def test_completed_seeds_and_part_bootstrap_are_measured_only(tmp_path):
    from scripts.train_instances import build_parser
    from src.instances.metrics import evaluate_instances, aggregate_instance_reports
    matrix = build_matrix(tmp_path/'manifest.json', tmp_path/'runs', seeds=[42, 43])
    truth = [{'class_id': 1, 'face_ids': [0]}]
    for job in matrix['jobs']:
        if job['experiment'] not in ('semantic_full', 'boundary_full', 'query_full'):
            continue
        target = Path(job['output_dir'])
        target.mkdir(parents=True)
        prediction = truth if job['experiment'] == 'query_full' and job['seed'] == 42 else []
        part = evaluate_instances(prediction, truth, 1)
        report = dict(split='val', provenance=dict(test_accessed=False),
            instances=aggregate_instance_reports([part]), semantic=dict(macro_f1=.5, miou=.5),
            per_part=[dict(part_id='heldout', metrics=part)])
        config = vars(build_parser().parse_args(job['command'][2:]))
        (target/'run_config.json').write_text(json.dumps(config))
        (target/'best_val_report.json').write_text(json.dumps(report))
    summary = summarize(matrix)
    assert summary['aggregates']['query_full']['pq']['mean'] == .5
    assert summary['aggregates']['query_full']['pq']['std'] == pytest.approx(2**-.5)
    assert summary['paired_query_minus_semantic']['42']['ci95'] == [1., 1.]
    assert summary['paired_query_minus_boundary']['43']['pq_delta'] == 0
    assert summary['aggregates']['query_full']['completed_seeds'] == [42, 43]
