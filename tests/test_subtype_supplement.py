"""The supplemental domain cannot enter a primary validation or test partition."""
import hashlib

import pytest

from src.instances.subtype_supplement import require_subtype_labels, validate_supplement


def manifest(part_id, split):
    digest = hashlib.sha256(part_id.encode()).hexdigest()
    return {'splits': {split: [dict(part_id=part_id, step_sha256=digest, label_sha256=digest)]}}


def test_supplement_uses_audited_disjoint_manifests():
    primary = manifest('official-test', 'test')
    supplemental = manifest('generator-train', 'train')
    validate_supplement(primary, supplemental)
    test = primary['splits']['test'][0]
    train = supplemental['splits']['train'][0]
    with pytest.raises(ValueError, match='part_id'):
        validate_supplement(primary, manifest('official-test', 'train'))
    sha = train['step_sha256']
    train['step_sha256'] = test['step_sha256']
    with pytest.raises(ValueError, match='step_sha256'):
        validate_supplement(primary, supplemental)
    train['step_sha256'] = sha
    train['family_id'] = test['family_id'] = 'rotated-or-reexported'
    with pytest.raises(ValueError, match='family_id'):
        validate_supplement(primary, supplemental)
    del test['label_sha256']
    with pytest.raises(ValueError, match='audited STEP and label hashes'):
        validate_supplement(primary, supplemental)


def test_pseudo_subtype_is_not_sufficient_for_calibration():
    instance = dict(hole_subtype_id=0, hole_subtype_source='geometry_rule_pseudo')
    samples = [dict(gt_instances=[instance])]
    with pytest.raises(ValueError, match='no trusted'):
        require_subtype_labels(samples, 'val')
    instance['hole_subtype_source'] = 'parametric_generator'
    require_subtype_labels(samples, 'val')
