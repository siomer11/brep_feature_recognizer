"""Verify that the harder training supplement has audited, isolated STEP examples."""

import hashlib
import json

import pytest

from src.dataset import industrial_housing as housing
from src.instances.data import validate_labels


@pytest.mark.parametrize(('family', 'sample'), [(0, 0), (7, 1), (11, 1)])
def test_housing_truth_survives_step_readback(tmp_path, family, sample):
    row = housing.generate_industrial_case(tmp_path, family, sample, 42)
    assert 100 <= row['num_faces'] <= 600
    assert row['num_instances'] == 29
    assert row['subtype_ids'] == [0, 1, 3, 11]
    labels = json.loads((tmp_path / row['label_path']).read_text(encoding='utf-8'))
    evidence = labels['assembly_benchmark']
    features = {item['role']: item for item in evidence['feature_truth']}
    assert len(validate_labels(labels)['instances']) == 29
    main = features['main_bore']['feature_id']
    assert {(link['source_id'], link['target_id']) for link in evidence['connection_truth']} == {
        (features['eccentric_feed_port']['feature_id'], main),
        (features['orthogonal_feed_port']['feature_id'], main),
    }
    blind = features['isolated_side_blind']['feature_id']
    bridges = evidence['separation_truth']
    assert len(bridges) == 13
    assert any((item['first_id'], item['second_id']) == (blind, main) for item in bridges)
    assert all(item['witness_length_mm'] > .2 for item in bridges)
    outward = evidence['verified_outward_cylindrical_face_ids']
    assert len(outward) >= 8 and set(outward) <= set(evidence['verified_exterior_face_ids'])
    assert all(labels['seg'][face] == 24 for face in outward)
    if family in (7, 11):
        assert row['num_faces'] >= 330


def test_housing_family_and_pose_pairs_do_not_cross_splits(tmp_path, monkeypatch):
    def synthetic_case(root, family, sample, seed):
        identity = f'{family}-{sample}'
        return {'part_id': identity, 'family_id': str(family), 'geometry_id': f'{family}-{sample // 2}',
                'step_sha256': hashlib.sha256(identity.encode()).hexdigest()}

    monkeypatch.setattr(housing, 'generate_industrial_case', synthetic_case)
    audit = housing.generate_industrial_benchmark(tmp_path, samples_per_family=2)
    assert audit['counts'] == {'train': 12, 'val': 6, 'test': 6}
    manifest = json.loads((tmp_path / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['data_version'] == housing.VERSION
    for name in ('family_id', 'geometry_id'):
        seen = set()
        for rows in manifest['splits'].values():
            group = {row[name] for row in rows}
            assert not group & seen
            seen.update(group)
    with pytest.raises(ValueError, match='new or empty'):
        housing.generate_industrial_benchmark(tmp_path, samples_per_family=2)
