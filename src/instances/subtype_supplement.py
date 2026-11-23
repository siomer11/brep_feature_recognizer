"""Split isolation for a separately audited hole-subtype supervision source."""
from __future__ import annotations

import re


def validate_supplement(primary, supplement):
    """Check declarations across both sources, without opening locked test files."""
    identity_fields = ('part_id', 'step_sha256', 'family_id')
    identities = []
    for document in (primary, supplement):
        rows = [row for split in ('train', 'val', 'test') for row in document['splits'].get(split, [])]
        if any(not isinstance(row.get(key), str) or not re.fullmatch('[0-9a-f]{64}', row[key])
               for row in rows for key in ('step_sha256', 'label_sha256')):
            raise ValueError('Subtype supplementation requires audited STEP and label hashes in both manifests')
        identities.append({key: {row[key] for row in rows if row.get(key) is not None}
                           for key in identity_fields})
    for key in identity_fields:
        if identities[0][key] & identities[1][key]:
            raise ValueError(f'Primary and subtype supplement manifests overlap on {key}')


def require_subtype_labels(samples, split):
    from .subtype_calibration import trusted_validation_support

    if not trusted_validation_support(samples):
        raise ValueError(f'Subtype supplement {split} has no trusted hole-subtype labels')
