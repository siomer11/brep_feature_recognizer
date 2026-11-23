import hashlib
import json

from scripts.preflight_instance_training import preflight


def test_training_preflight_reads_only_supervised_splits_and_checks_frozen_hashes(tmp_path):
    source = tmp_path / 'parts'
    source.mkdir()

    def record(part_id, labels, relation):
        step = source / f'{part_id}.step'
        step.write_text(part_id, encoding='utf-8')
        label = source / f'{part_id}.json'
        label.write_text(json.dumps([[part_id, {'seg': labels, 'inst': relation}]]), encoding='utf-8')
        return {'part_id': part_id, 'step_path': step.name, 'label_path': label.name,
                'step_sha256': hashlib.sha256(step.read_bytes()).hexdigest(),
                'label_sha256': hashlib.sha256(label.read_bytes()).hexdigest(),
                'num_faces': len(labels)}

    train = record('train-example', [1, 1, 24], [[1, 0, 0], [0, 1, 0], [0, 0, 0]])
    val = record('val-example', [1, 1], [[1, 1], [1, 1]])
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'path_base': 'parts', 'source': 'unit-test', 'splits': {
        'train': [train], 'val': [val], 'test': [None, {'step_path': 'never-read.step'}]},
    }), encoding='utf-8')

    result = preflight(manifest, minimum_queries=1)
    assert result['ready'] and result['inspected_splits'] == ['train', 'val']
    assert result['query_capacity']['observed_max_instances_per_part'] == 2
    assert result['query_capacity']['whole_part_required_queries'] == 2
    assert result['query_capacity']['per_solid_verified_max'] is None
    assert result['class_support'][1]['train'] == {'faces': 2, 'instances': 2, 'parts': 1}
    assert result['class_support'][1]['val'] == {'faces': 2, 'instances': 1, 'parts': 1}
    assert result['class_support'][24]['train']['instances'] == 0
    assert result['provenance']['label_sources_by_part'] == {'unit-test': 2}

    changed_label = source / train['label_path']
    changed_label.write_text(json.dumps({'seg': [1, 1, 24], 'inst': [[1, 1, 0], [0, 1, 0], [0, 0, 0]]}),
                             encoding='utf-8')
    result = preflight(manifest, minimum_queries=1)
    assert not result['ready'] and result['query_capacity']['whole_part_required_queries'] is None
    assert result['errors'] == [{'split': 'train', 'part_id': train['part_id'],
                                 'reason': 'label SHA-256 differs from the frozen manifest'}]

    train['label_sha256'] = hashlib.sha256(changed_label.read_bytes()).hexdigest()
    manifest.write_text(json.dumps({'path_base': 'parts', 'splits': {'train': [train], 'val': [val]}}),
                        encoding='utf-8')
    assert preflight(manifest, minimum_queries=1)['errors'][0]['reason'] == 'inst must be symmetric'
