"""Check subset determinism and inherited leakage guards for the transfer trial."""

import pytest

from scripts.finetune_housing_transfer import _check_unseen, _rehearsal


def _rows():
    return [{
        'family_id': f'family_{family}',
        'geometry_id': f'geometry_{family}_{design}',
        'part_id': f'pose_{family}_{design}_{pose}',
        'pose': pose,
    } for family in range(9) for design in range(3) for pose in ('original', 'rotated')]


def test_v2_rehearsal_is_order_independent_and_preserves_pairs():
    rows = _rows()
    selected = _rehearsal(rows)
    assert _rehearsal(reversed(rows)) == selected
    assert len(selected) == 18 and len({row['geometry_id'] for row in selected}) == 9
    for i in range(0, len(selected), 2):
        a, b = selected[i:i + 2]
        assert a['geometry_id'] == b['geometry_id']
        assert {a['pose'], b['pose']} == {'original', 'rotated'}


@pytest.mark.parametrize(('field', 'lineage'), [
    ('step_sha256', 'train_step_hashes'),
    ('family_id', 'val_family_ids'),
    ('part_id', 'val_part_ids'),
])
def test_transfer_rejects_holdout_identity_in_inherited_lineage(field, lineage):
    data = {'initialization': {'provenance': {lineage: ['old']}}}
    _check_unseen([{field: 'new'}], data, 'v1 test')
    with pytest.raises(ValueError, match=f'intersects checkpoint lineage on {field}'):
        _check_unseen([{field: 'old'}], data, 'v1 test')
