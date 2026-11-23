"""Release metrics use reviewed denominators and keep thread claims distinct."""

import json

from src.instances.data import file_sha256
from src.instances.release_gate import evaluate_industrial, industrial_readiness, industrial_training_readiness


def test_locked_gate_uses_independent_human_truth_and_separates_thread_sources(tmp_path):
    records = []
    for i in range(20):
        step, labels = tmp_path / f'{i}.step', tmp_path / f'{i}.json'
        step.write_text(str(i), encoding='utf-8')
        sha = file_sha256(step)
        labels.write_text(json.dumps({
            'seg': [1, 1, 1, 24], 'inst': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]],
            'review_confirmed': True, 'part_sha256': sha, 'confirmed_exterior_fastener_face_ids': [3],
            'thread_truth': [{'face_ids': [face], 'scope': 'instance', 'solid_id': 0,
                              'status': 'smooth_hole', 'source': 'human_reviewed'} for face in range(3)],
        }), encoding='utf-8')
        records.append({'part_id': str(i), 'family_id': f'f{i % 5}', 'step_path': step.name, 'label_path': labels.name,
                        'step_sha256': sha, 'label_sha256': file_sha256(labels), 'num_faces': 4,
                        'label_source': 'human_confirmed_instances'})
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'source': 'human_annotated_industrial', 'family_splits_confirmed': True,
                                    'splits': {'test': records}}), encoding='utf-8')

    class Engine:
        trained_subtypes = {10}

        def __init__(self, neural_claim=False):
            self.neural_claim = neural_claim

        def infer_part(self, step):
            instances = [{'class_id': 1, 'face_ids': [i]} for i in range(3)]
            if step.stem == '0':
                hole = {'geometry': {'source': 'brep_rule_measurement', 'thread': {'status': 'modeled_internal_thread'}}}
                if self.neural_claim:
                    hole['subtype'] = {'subtype_id': 10, 'status': 'neural_subtype'}
                instances[0]['hole'] = hole
            return {'num_faces': 4, 'part_sha256': file_sha256(step), 'instances': instances,
                    'per_face': [{'solid_id': 0}] * 4}

    provenance = {'train_step_hashes': ['different train'], 'val_step_hashes': ['different val']}
    assert industrial_readiness(manifest)['status'] == 'passed'
    assert industrial_training_readiness(manifest)['status'] == 'unverified'
    gates, _ = evaluate_industrial(manifest, Engine(), Engine(), provenance)
    assert gates['industrial_hole_f1']['value'] == 1.
    assert gates['exterior_fastener_face_fp_rate']['reviewed_faces'] == 20
    assert gates['exterior_fastener_face_fp_rate']['value'] == 0.
    thread_gate = gates['opt_in_internal_thread']
    assert thread_gate['reviewed_negatives'] == 60
    assert thread_gate['modeled_geometry_observation']['reviewed_negatives_with_evidence'] == 1
    assert thread_gate['status'] == 'passed'
    gates, _ = evaluate_industrial(manifest, Engine(neural_claim=True), Engine(), provenance)
    assert gates['opt_in_internal_thread']['status'] == 'failed'
    assert gates['opt_in_internal_thread']['false_positives'] == 1
