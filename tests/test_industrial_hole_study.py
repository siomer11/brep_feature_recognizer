"""Check canonical hole metrics and locked split handling for reviewed parts."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from scripts.evaluate_industrial_hole_study import compare_reports, evaluate_predictions, load_study_split, run
from scripts.train_industrial_hole_study import _sample_scopes, _target_schedule, _eligible
from src.instances.data import file_sha256
from src.instances.training import manifest_digest


def _input(directory, name, family, *, review_exterior=True):
    step = directory / f'{name}.step'
    step.write_text(name, encoding='utf-8')
    digest = file_sha256(step)
    groups = [[0, 1], [2, 3, 4], [5]]
    rows = [[int(any(i in group and j in group for group in groups)) for j in range(8)] for i in range(8)]
    labels = dict(part_sha256=digest, review_confirmed=True, seg=[1] * 6 + [24] * 2, inst=rows,
                  hole_roles=[dict(role=role, face_ids=faces, solid_id=0, source='human_reviewed')
                              for role, faces in zip(('main_bore', 'branch_bore'), groups, strict=False)],
                  hole_pairs=[dict(first_face_ids=groups[a], second_face_ids=groups[b], evidence_face_ids=[7],
                                   relation=kind, source='human_reviewed', solid_id=0)
                              for a, b, kind in ((0, 1, 'separated'), (1, 2, 'connected'), (0, 2, 'unknown'))])
    if review_exterior:
        labels['confirmed_exterior_fastener_face_ids'] = [6, 7]
    label = directory / f'{name}.json'
    label.write_text(json.dumps(labels), encoding='utf-8')
    return dict(part_id=name, family_id=family, label_source='human_confirmed_instances', num_faces=8,
                step_path=step.name, label_path=label.name, step_sha256=digest, label_sha256=file_sha256(label))


def _manifest(directory, val, test=()):
    path = directory / 'manifest.json'
    path.write_text(json.dumps(dict(source='human_annotated_industrial', family_splits_confirmed=True,
                                   splits=dict(train=[], val=val, test=list(test)))), encoding='utf-8')
    return path


def _prediction(row, masks):
    return dict(part_sha256=row['step_sha256'], num_faces=8, face_owners=[0] * 8,
                instances=[dict(class_id=1, face_ids=faces, solid_id=0) for faces in masks])


def test_scores_family_paired_recall_pair_bridge_and_exterior(tmp_path):
    first, second = _input(tmp_path, 'first', 'family-a'), _input(tmp_path, 'second', 'family-b')
    study = load_study_split(_manifest(tmp_path, [first, second]), 'val')
    lineage = dict(train_step_hashes=['different-training-step'], val_step_hashes=[first['step_sha256']])
    clean = [[0, 1], [2, 3, 4], [5]]
    baseline = evaluate_predictions(study, {'first': _prediction(first, [[0, 1, 2, 3, 4], [5], [6]]),
                                            'second': _prediction(second, clean)}, provenance=lineage)
    candidate = evaluate_predictions(study, {'first': _prediction(first, clean),
                                             'second': _prediction(second, clean)}, provenance=lineage)
    row = baseline['summary']
    assert row['hole_f1_50'] == 10 / 12
    assert row['hole_masks']['merge_count'] == 1
    assert row['pair_separation']['reviewed_pair_counts'] == {'separated': 2, 'connected': 2, 'unknown': 2}
    assert row['pair_separation']['independent_rate'] == .5
    assert row['pair_separation']['bridge_rate'] == .5
    assert row['exterior_fastener']['fp_rate'] == .25
    assert candidate['summary']['roles']['main_bore']['recall_50'] == 1.
    assert candidate['summary']['roles']['branch_bore']['recall_50'] == 1.
    assert candidate['summary']['pair_separation']['clean_independent_rate'] == 1.
    delta = compare_reports(baseline, candidate)
    assert delta['by_family_delta']['family-a']['pair_bridge_rate'] == -1.
    assert delta['family_mean_delta']['pair_independent_rate'] == .5
    with pytest.raises(ValueError, match='identical audited'):
        alternate = deepcopy(candidate)
        alternate['per_part'][0]['label_sha256'] = 'different-label'
        compare_reports(baseline, alternate)


def test_independent_and_bridge_are_distinct_and_missing_exterior_is_unscored(tmp_path):
    row = _input(tmp_path, 'one', 'a', review_exterior=False)
    study = load_study_split(_manifest(tmp_path, [row]), 'val')
    prediction = _prediction(row, [[0, 1, 2], [3, 4], [5]])
    report = evaluate_predictions(study, {'one': prediction}, provenance={'train_step_hashes': ['unrelated']})
    pair = report['summary']['pair_separation']
    assert (pair['independent_rate'], pair['bridge_rate'], pair['clean_independent_rate']) == (1., 1., 0.)
    detail, = report['per_part']
    witness, = detail['separated_pairs']
    assert witness['evidence_face_ids'] == [7]
    assert detail['predicted_hole_masks'][witness['bridge_prediction_indices'][0]]['face_ids'] == [0, 1, 2]
    assert report['summary']['exterior_fastener']['fp_rate'] is None


def test_validation_never_loads_locked_assets_and_checks_nested_training_lineage(tmp_path):
    val = _input(tmp_path, 'val', 'validation-family')
    locked = _input(tmp_path, 'test', 'locked-family')
    path = _manifest(tmp_path, [val], [locked])
    (tmp_path / locked['label_path']).unlink()
    study = load_study_split(path, 'val')
    with pytest.raises(ValueError, match='explicitly authorize'):
        load_study_split(path, 'test')
    with pytest.raises(ValueError, match='overlaps checkpoint lineage on family_id'):
        evaluate_predictions(study, {'val': _prediction(val, [])}, provenance={
            'train_step_hashes': ['different-sha'],
            'initialization': {'provenance': {'train_family_ids': [val['family_id']]}},
        })
    with pytest.raises(ValueError, match='canonical STEP revision'):
        evaluate_predictions(study, {'val': dict(_prediction(val, []), part_sha256='stale')},
                             provenance={'train_step_hashes': ['different-sha']})


def test_locked_cli_requires_a_selected_candidate_before_opening_assets(tmp_path):
    val = _input(tmp_path, 'val', 'validation-family')
    locked = _input(tmp_path, 'test', 'locked-family')
    manifest = _manifest(tmp_path, [val], [locked])
    (tmp_path / locked['label_path']).unlink()
    selection = tmp_path / 'selection.json'
    selection.write_text(json.dumps({'selection_split': 'val', 'industrial_manifest_digest': manifest_digest(manifest),
                                     'checkpoints': {'baseline': {'sha256': 'irrelevant', 'thresholds': {}}}}), encoding='utf-8')
    args = SimpleNamespace(split='test', manifest=manifest, validation_selection=selection,
                           baseline_name='baseline', candidate_name='candidate', baseline_checkpoint=None,
                           candidate_checkpoint=None, output=tmp_path / 'report.json', device='cpu')
    with pytest.raises(ValueError, match='No candidate passed'):
        run(args)
    assert not args.output.exists()


def test_predeclared_pair_and_rules_use_the_same_reviewed_masks(tmp_path, monkeypatch):
    import torch

    locked = [_input(tmp_path, f'part-{index}', f'family-{index % 5}') for index in range(20)]
    manifest = _manifest(tmp_path, [], locked)
    document = json.loads(manifest.read_text(encoding='utf-8'))
    manifest.write_text(json.dumps(dict(document, ready=True)), encoding='utf-8')
    checkpoints = {}
    thresholds = {'score_threshold': .5, 'mask_threshold': .5}
    for name in ('baseline18k', 'candidate24k'):
        path = tmp_path / f'{name}.pt'
        torch.save(dict(checkpoint_label=name, assembly_scope='solid', model_config={'variant': 'unified'},
                        thresholds=thresholds,
                        provenance={'train_step_hashes': ['train'], 'val_step_hashes': ['val']}), path)
        checkpoints[name] = dict(path=path.name, sha256=file_sha256(path), thresholds=thresholds)
    comparison = tmp_path / 'comparison_inputs.json'
    inputs = dict(status='awaiting_reviewed_industrial_cohort', selection_basis='public validation',
                  industrial_test_read=False, industrial_scores_computed=False, checkpoints=checkpoints)
    comparison.write_text(json.dumps(inputs), encoding='utf-8')

    rows = {row['part_id']: row for row in locked}
    calls = []

    def engine(checkpoint=None, device=None, model_variant='auto', **kwargs):
        def infer(path):
            calls.append((model_variant, path.stem))
            result = _prediction(rows[path.stem], [[0, 1], [2, 3, 4], [5]])
            result['per_face'] = [dict(face_id=index, solid_id=0) for index in range(8)]
            if model_variant == 'hole':
                for instance in result['instances']:
                    instance['class_id'] = 0  # Hole-mode subtype ID, not a neural hole category.
            return result

        return SimpleNamespace(infer_part=infer)

    monkeypatch.setattr('src.inference.create_inference_engine', engine)
    args = SimpleNamespace(split='test', manifest=manifest, validation_selection=None,
                           frozen_comparison=comparison, baseline_name='baseline18k', candidate_name='candidate24k',
                           baseline_checkpoint=None, candidate_checkpoint=None,
                           output=tmp_path / 'report.json', device='cpu')
    report = run(args)
    assert len(calls) == 60
    assert report['threshold_source'] == 'frozen_predeclared_checkpoint'
    assert report['comparison_input_sha256'] == file_sha256(comparison)
    assert all(row['summary']['hole_f1_50'] == 1 for row in report['reports'].values())
    assert report['geometry_rule_comparisons']['candidate24k']['micro_delta']['hole_f1_50'] == 0

    checkpoints['candidate24k']['sha256'] = 'wrong digest'
    comparison.write_text(json.dumps(inputs), encoding='utf-8')
    args.output = tmp_path / 'invalid-report.json'
    with pytest.raises(ValueError, match='Checkpoint SHA-256 differs'):
        run(args)
    assert len(calls) == 60
    assert not args.output.exists()


def test_study_schedule_uses_two_target_slots_per_part_even_with_uneven_families():
    from collections import Counter

    rows = [dict(part_id=str(i), family_id='a' if i < 17 else str(i), scopes=[(i, 0), (i, 1)]) for i in range(24)]
    first = _target_schedule(rows, 42, 1)
    assert first == _target_schedule(rows[::-1], 42, 1)
    assert len(first) == 48
    assert Counter(first) == {(i, solid): 1 for i in range(24) for solid in range(2)}


def test_training_projects_reviewed_canonical_hole_pair_to_local_scope():
    sample = {'manifest_part_id': 'part', 'scopes': [
        {'face_ids': [1, 6, 11], 'gt_instances': [{'face_ids': [2]}, {'face_ids': [0, 1]}]},
        {'face_ids': [0, 3], 'gt_instances': [{'face_ids': [0]}, {'face_ids': [1]}]},
    ]}
    result = _sample_scopes(sample, ((frozenset({1, 6}), frozenset({11})),))
    assert [scope['reviewed_hole_pairs'] for scope in result] == [((1, 0),), ()]
    with pytest.raises(ValueError, match='local instances'):
        _sample_scopes(sample, ((frozenset({1, 6}), frozenset({3})),))


def test_separation_requires_fewer_merges_at_same_main_recall():
    def fitted(arm, f1, merges, main, passed=True):
        metrics = {'real': {
            'hole_f1_50': f1, 'hole_merge_rate': merges, 'pair_separation': {'separated_pairs': 6},
            'roles': {'main_bore': {'recall_50': main}},
        }}
        return dict(arm=arm, passes_guard=passed, metrics=metrics, fixed_threshold_metrics=deepcopy(metrics))

    control = fitted('synthetic_control', .5, .4, .7)
    real = fitted('real', .6, .4, .8)
    first = fitted('baseline', .4, .5, .7)['metrics']
    assert _eligible(fitted('real_pair', .61, .30, .8), control, real, first)
    assert not _eligible(fitted('real_pair', .61, .30, .7), control, real, first)
    assert not _eligible(fitted('real_pair', .61, .33, .8), control, real, first)
    candidate = fitted('real_pair', .61, .30, .8)
    candidate['fixed_threshold_metrics']['real']['hole_f1_50'] = .57
    assert not _eligible(candidate, control, real, first)
