"""Data split, source provenance and evaluation isolation regressions."""
from argparse import Namespace
import json
from pathlib import Path

import pytest
import torch

from src.instances import training


def write_manifest(tmp_path, splits, **extra):
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps({'data_version': 'test', 'splits': splits, **extra}), encoding='utf-8')
    return path


def record(name, **extra):
    return {'part_id': name, 'step_path': name+'.step', 'label_path': name+'.json', **extra}


def test_duplicate_parts_and_contents_rejected_across_splits(tmp_path):
    path = write_manifest(tmp_path, {'train': [record('a')], 'test': [record('a')]})
    with pytest.raises(ValueError, match='Duplicate part'):
        training.read_manifest(path)
    path = write_manifest(tmp_path, {'train': [record('a', step_sha256='same')],
                                    'val': [record('b', step_sha256='same')]})
    with pytest.raises(ValueError, match='Duplicate STEP'):
        training.read_manifest(path)


def test_loads_requested_split_only_and_resolves_explicit_base(tmp_path, monkeypatch):
    manifest = write_manifest(tmp_path, {'train': [record('a')], 'test': [record('unavailable')]}, path_base='files')
    calls = []
    def loader(step, label, cache):
        calls.append((step, label))
        return {'part_name': step.stem}
    monkeypatch.setattr(training, 'load_instance_sample', loader)
    samples = training.load_manifest_samples(manifest, 'train')
    assert len(calls) == 1
    assert calls[0] == (tmp_path/'files/a.step', tmp_path/'files/a.json')
    assert samples[0]['manifest_split'] == 'train'
    assert samples[0]['manifest_part_id'] == 'a'


def test_changed_source_is_rejected_before_cache_load(tmp_path, monkeypatch):
    (tmp_path/'a.step').write_text('changed')
    manifest = write_manifest(tmp_path, {'train': [record('a', step_sha256='expected')]})
    monkeypatch.setattr(training, 'load_instance_sample', lambda *args: pytest.fail('Must not use cached data'))
    with pytest.raises(ValueError, match='Source changed'):
        training.load_manifest_samples(manifest, 'train')


def test_portable_digest_ignores_paths_but_includes_split_ownership(tmp_path):
    path = write_manifest(tmp_path, {'train': [record('a', step_sha256='hash')]})
    original = training.manifest_digest(path)
    item = record('a', step_sha256='hash', step_path='/server/data/a.step')
    path = write_manifest(tmp_path, {'train': [item]}, path_base='/different')
    assert training.manifest_digest(path) == original
    path = write_manifest(tmp_path, {'val': [item]})
    assert training.manifest_digest(path) != original


def test_label_fraction_subsets_are_nested_independent_of_input_order():
    samples = [{'manifest_part_id': str(i)} for i in range(1000)]
    small = training.nested_training_subset(samples, .01)
    medium = training.nested_training_subset(samples[::-1], .1)
    assert len(small) == 10 and len(medium) == 100
    assert small == medium[:10]
    with pytest.raises(ValueError):
        training.nested_training_subset(samples, 0)


def test_family_lock_applies_even_when_step_bytes_and_ids_differ(tmp_path):
    train = record('source', step_sha256='source-hash', family_id='family-a')
    test = record('reexport', step_sha256='reexport-hash', family_id='family-a')
    path = write_manifest(tmp_path, {'train': [train], 'test': [test]})
    with pytest.raises(ValueError, match='Geometry family crosses splits'):
        training.read_manifest(path)


def test_external_evaluation_cannot_reuse_training_step(tmp_path, monkeypatch):
    step = tmp_path/'a.step'
    step.write_bytes(b'original training content')
    sha = training.file_sha256(step)
    manifest = write_manifest(tmp_path, {'test': [record('external-name')]})
    checkpoint = tmp_path/'model.pt'
    torch.save({'model_config': {'variant': 'query'}, 'model_state_dict': {},
                'thresholds': {'score_threshold': .2, 'mask_threshold': .5},
                'provenance': {'train_step_hashes': [sha], 'val_step_hashes': ['val-hash']}}, checkpoint)
    class FakeModel:
        variant = 'query'
        num_queries = 64
        def __init__(self, **kwargs): pass
        def to(self, device): return self
        def load_state_dict(self, state, strict=True): pass
    monkeypatch.setattr(training, 'InstanceRecognizer', FakeModel)
    monkeypatch.setattr(training, 'load_manifest_samples', lambda *args: [{'step_path': str(step), 'gt_instances': []}])
    args = Namespace(checkpoint=str(checkpoint), manifest=str(manifest), external_evaluation=True,
                     device='cpu', cache_dir=None, output_dir=str(tmp_path))
    with pytest.raises(ValueError, match='overlap training'):
        training.evaluate_test_from_manifest(args)


def test_frozen_test_requires_capacity_without_truncating_gt(tmp_path, monkeypatch):
    step = tmp_path/'unseen.step'
    step.write_bytes(b'unseen')
    manifest = write_manifest(tmp_path, {'test': [record('unseen')]})
    checkpoint = tmp_path/'model.pt'
    torch.save({'model_config': {}, 'model_state_dict': {}, 'thresholds': {},
                'provenance': {'source_manifest_digest': training.manifest_digest(manifest),
                               'train_step_hashes': ['train'], 'val_step_hashes': ['val']}}, checkpoint)
    class FakeModel:
        variant = 'query'
        num_queries = 1
        def __init__(self, **kwargs): pass
        def to(self, device): return self
        def load_state_dict(self, state, strict=True): pass
    monkeypatch.setattr(training, 'InstanceRecognizer', FakeModel)
    monkeypatch.setattr(training, 'load_manifest_samples', lambda *args: [{'step_path': str(step), 'gt_instances': [{}, {}]}])
    args = Namespace(checkpoint=str(checkpoint), manifest=str(manifest), external_evaluation=False,
                     device='cpu', cache_dir=None, output_dir=str(tmp_path))
    with pytest.raises(ValueError, match='exceeds frozen query capacity'):
        training.evaluate_test_from_manifest(args)


def test_semantic_checkpoint_has_only_legacy_weights_and_ce_supervision():
    from src.instances.model import InstanceRecognizer, TransferRecognizer
    from src.instances.losses import instance_loss
    from test_instance_models import TinyBackbone, inputs
    semantic = InstanceRecognizer(variant='semantic', backbone=TinyBackbone()).eval()
    legacy = TransferRecognizer(TinyBackbone()).eval()
    legacy.load_state_dict(semantic.state_dict(), strict=True)
    prep, aag = inputs()
    output = semantic(prep, aag)
    assert torch.equal(legacy(prep, aag), output['semantic_logits'])
    assert output['physical_pairs'].shape == (2, 3)
    assert 'boundary_logits' not in output and 'query_class_logits' not in output
    loss = instance_loss(output, torch.tensor([1, 24, 1, 12]), None)
    assert torch.equal(loss['total'], loss['semantic'])
    loss['total'].backward()
    assert semantic.cls_head[0].weight.grad.abs().sum() > 0


def test_semantic_evaluation_uses_cc_fallback_without_a_boundary_head():
    from test_instance_models import confident_semantics
    import numpy as np
    output = {'semantic_logits': confident_semantics([1, 1, 1]),
              'physical_pairs': torch.tensor([[0, 1], [1, 2]])}
    truth = [{'class_id': 1, 'face_ids': [0]}, {'class_id': 1, 'face_ids': [1, 2]}]
    sample = {'gt_instances': truth, 'gt_face_labels': np.array([1, 1, 1]),
              'gt_inst_matrix': np.array([[1, 0, 0], [0, 1, 1], [0, 1, 1]])}
    thresholds, _ = training.select_validation_thresholds([output], [sample], 'semantic')
    report = training.evaluate_cached_predictions([output], [sample], 'semantic', thresholds, diagnostics=True)
    assert report['boundary_prediction_source'] == 'semantic_class_equality'
    assert report['per_part'][0]['metrics']['merge_rate'] == 1
    assert report['boundary_oracle_diagnostics']['gt_foreground_gt_boundary']['pq'] == 1
    assert report['boundary_oracle_diagnostics']['full_boundary_prediction'] == report['instances']


def test_validation_threshold_selection_prioritizes_pq_then_exact(monkeypatch):
    def evaluate(predictions, samples, variant, thresholds, **kwargs):
        score = thresholds['score_threshold']
        return {'instances': {'pq': .8 if score in (.25, .5) else .7,
                             'f1_exact': 1. if score == .25 else .5, 'f1_75': .8}}
    monkeypatch.setattr(training, 'evaluate_cached_predictions', evaluate)
    thresholds, report = training.select_validation_thresholds([], [], 'query')
    assert thresholds['score_threshold'] == .25 and report['instances']['pq'] == .8


def subtype_fixture(category=None, subtype_source='human_reviewed'):
    instance = {'class_id': 1, 'face_ids': [0]}
    if category is not None:
        instance.update(hole_subtype_id=category, hole_subtype_source=subtype_source)
    sample = {'gt_instances': [instance], 'gt_face_labels': torch.tensor([1]),
              'gt_inst_matrix': torch.ones((1, 1), dtype=torch.int64)}
    semantic = torch.full((1, 25), -10.)
    semantic[0, 1] = 10.
    logits = torch.full((1, 13), -10.)
    logits[0, 0] = 10.
    output = {'semantic_logits': semantic, 'query_class_logits': semantic, 'mask_logits': torch.tensor([[10.]]),
              'physical_pairs': torch.empty((2, 0), dtype=torch.long), 'hole_subtype_logits': logits}
    return output, sample


def test_no_subtype_threshold_selected_on_official_validation_without_fine_labels(monkeypatch):
    output, sample = subtype_fixture()
    _, pseudo = subtype_fixture(0, 'geometry_rule_pseudo')
    monkeypatch.setattr(training, 'evaluate_cached_predictions',
                        lambda *args, **kwargs: pytest.fail('No trusted class is eligible for calibration'))
    calibration = training.select_subtype_threshold([output, output], [sample, pseudo], 'unified', {}, [0, 10])
    assert calibration['status'] == 'no_trusted_validation'
    assert calibration['trusted_support_by_class'] == {}
    assert 'threshold' not in calibration
    frozen = training.checkpoint_subtype_calibration({
        'hole_subtype_supervision': {'trained_class_ids': [0, 10], 'matched_training_instances': 2},
        'hole_subtype_calibration': calibration,
        'thresholds': {'subtype_threshold': .5},
    }, head_enabled=True)
    assert frozen['validated_class_ids'] == [] and frozen['threshold'] is None


def test_subtype_calibration_only_enables_classes_with_training_and_validation_true_positives():
    output, labelled = subtype_fixture(0)
    _, class_without_true_positives = subtype_fixture(1)
    calibration = training.select_subtype_threshold([output, output], [labelled, class_without_true_positives],
        'unified', {}, [0, 1, 10], validation_domain='supplemental')
    frozen = training.checkpoint_subtype_calibration({
        'hole_subtype_supervision': {'trained_class_ids': [0, 1, 10], 'matched_training_instances': 3},
        'hole_subtype_calibration': calibration,
        'thresholds': {'subtype_threshold': calibration['threshold']},
    }, head_enabled=True)
    assert frozen['validated_class_ids'] == [0]
    assert frozen['trusted_support_by_class'] == {'0': 1, '1': 1}
    assert frozen['true_positives_by_class'] == {'0': 1, '1': 0}
    assert 0 < frozen['validation_macro_f1'] < 1
    assert frozen['validation_domain'] == 'supplemental'


def test_trusted_validation_with_no_true_positives_leaves_subtype_threshold_unset():
    output, sample = subtype_fixture(0)
    output['mask_logits'] = torch.tensor([[-10.]])
    calibration = training.select_subtype_threshold([output], [sample], 'unified', {}, [0])
    assert calibration['status'] == 'no_validation_true_positives'
    assert calibration['validation_macro_f1'] == 0
    assert 'threshold' not in calibration
    frozen = training.checkpoint_subtype_calibration({
        'hole_subtype_supervision': {'trained_class_ids': [0], 'matched_training_instances': 1},
        'hole_subtype_calibration': calibration,
    }, head_enabled=True)
    assert frozen['status'] == 'no_validation_true_positives'
    assert frozen['trusted_support_by_class'] == {'0': 1}
    assert frozen['true_positives_by_class'] == {'0': 0}
    assert frozen['validated_class_ids'] == []


def test_locked_test_truth_does_not_enable_uncalibrated_subtype_output(tmp_path, monkeypatch):
    step = tmp_path / 'unseen.step'
    step.write_bytes(b'unseen')
    manifest = write_manifest(tmp_path, {'test': [record('unseen')]})
    checkpoint = tmp_path / 'model.pt'
    torch.save({'model_config': {'variant': 'unified'}, 'model_state_dict': {},
                'thresholds': {'subtype_threshold': .5},
                'hole_subtype_supervision': {'trained_class_ids': [0], 'matched_training_instances': 1},
                'hole_subtype_calibration': {'source_split': 'val', 'status': 'no_trusted_validation'},
                'provenance': {'source_manifest_digest': training.manifest_digest(manifest),
                               'train_step_hashes': ['train'], 'val_step_hashes': ['val']}}, checkpoint)

    class FakeModel:
        variant = 'unified'
        use_geometry = False
        hole_subtypes = True
        num_queries = 2

        def __init__(self, **kwargs): pass
        def to(self, device): return self
        def load_state_dict(self, state, strict=True): pass

    output, sample = subtype_fixture(0)
    sample['step_path'] = str(step)
    monkeypatch.setattr(training, 'InstanceRecognizer', FakeModel)
    monkeypatch.setattr(training, 'load_manifest_samples', lambda *args: [sample])
    monkeypatch.setattr(training, 'collect_predictions', lambda *args: [output])
    args = Namespace(checkpoint=str(checkpoint), manifest=str(manifest), external_evaluation=False,
                     device='cpu', cache_dir=None, output_dir=str(tmp_path))

    result = training.evaluate_test_from_manifest(args)
    report = json.loads(Path(result['report']).read_text(encoding='utf-8'))
    assert result['test_metrics']['pq'] == 1.0
    assert report['holes']['subtypes']['trusted_known'] == 1
    assert report['holes']['subtypes']['macro_f1'] is None
    assert report['hole_subtype_calibration']['validated_class_ids'] == []
    assert 'subtype_threshold' not in report['thresholds']


def test_merge_split_aggregation_uses_instance_counts_not_part_means():
    from src.instances.metrics import aggregate_instance_reports, evaluate_instances
    instance = lambda faces: {'class_id': 1, 'face_ids': faces}
    merged = evaluate_instances([instance([0, 1])], [instance([0]), instance([1])], 2)
    split = evaluate_instances([instance([0]), instance([1])], [instance([0, 1])], 2)
    clean = evaluate_instances([instance([0])], [instance([0])], 1)
    combined = aggregate_instance_reports([merged, split, clean])
    assert combined['merge_count'] == combined['split_count'] == 1
    assert combined['num_predicted'] == combined['num_truth'] == 4
    assert combined['merge_rate'] == combined['split_rate'] == .25
    assert combined['count_error'] == 0
    empty = aggregate_instance_reports([evaluate_instances([], [], 1)])
    assert empty['merge_rate'] == empty['split_rate'] == 0


def test_hole_separation_penalizes_other_instances_without_cutting_disconnected_truth():
    from src.instances.losses import _hole_merge_penalty, instance_targets

    classes, masks = instance_targets([
        {'class_id': 1, 'face_ids': [0, 2]},
        {'class_id': 12, 'face_ids': [1]},
        {'class_id': 23, 'face_ids': [3]},
    ], 4, 'cpu')
    assignments = torch.tensor([0, 1, 2])
    separated = torch.tensor([[6., -6., 6., 6.], [-6., 6., -6., -6.], [6., 6., 6., 6.]])
    merged = separated.clone()
    merged[0, 1] = 6.
    merged.requires_grad_()

    clean = _hole_merge_penalty(separated, assignments, classes, masks)
    penalty = _hole_merge_penalty(merged, assignments, classes, masks)
    assert penalty > clean + 2
    penalty.backward()
    assert merged.grad[0, 1] > 0
    assert merged.grad[0, [0, 2, 3]].abs().sum() == 0
    assert merged.grad[2].abs().sum() == 0


def test_reviewed_separation_keeps_true_faces_and_skips_other_holes():
    from src.instances.losses import _hole_merge_penalty, instance_targets

    classes, masks = instance_targets([
        {'class_id': 1, 'face_ids': [0, 1]},
        {'class_id': 12, 'face_ids': [2]},
        {'class_id': 12, 'face_ids': [3]},
    ], 4, 'cpu')
    logits = torch.zeros((3, 4), requires_grad=True)
    assignments = torch.tensor([0, 1, 2])
    assert _hole_merge_penalty(logits, assignments, classes, masks, ()).item() == 0.
    _hole_merge_penalty(logits, assignments, classes, masks, ((0, 1),)).backward()
    assert logits.grad[0, 2] > 0
    assert torch.all(logits.grad[0, :2] < 0)
    assert logits.grad[0, 3] == 0
    assert torch.count_nonzero(logits.grad[2]) == 0
