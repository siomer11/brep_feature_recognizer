"""Trusted validation support and checkpoint eligibility for neural hole subtypes."""

from collections import Counter
from math import isfinite

from src.holes.crosswalk import HOLE_UNCONFIRMED_ID
from .unified_data import TRUSTED_SUBTYPE_SOURCES


def trusted_validation_support(samples):
    return Counter(
        instance['hole_subtype_id']
        for sample in samples
        for instance in sample['gt_instances']
        if type(instance.get('hole_subtype_id')) is int
        and 0 <= instance['hole_subtype_id'] < HOLE_UNCONFIRMED_ID
        and instance.get('hole_subtype_source') in TRUSTED_SUBTYPE_SOURCES
    )


def checkpoint_subtype_calibration(checkpoint, *, head_enabled):
    """Enable only trained classes with evidence in the validation checkpoint metadata."""
    supervision = checkpoint.get('hole_subtype_supervision') or {}
    trained_ids = sorted({
        category for category in supervision.get('trained_class_ids', [])
        if type(category) is int and 0 <= category <= HOLE_UNCONFIRMED_ID
    }) if head_enabled and supervision.get('matched_training_instances', 0) > 0 else []
    record = checkpoint.get('hole_subtype_calibration') or {}
    result = {
        'trained_class_ids': trained_ids,
        'validated_class_ids': [],
        'trusted_support_by_class': {},
        'true_positives_by_class': {},
        'status': 'missing_calibration_metadata' if trained_ids else 'no_trained_subtypes',
        'threshold': None,
    }
    if not record:
        return result

    recorded_support = record.get('trusted_support_by_class', {})
    support = {
        str(category): recorded_support[str(category)]
        for category in range(HOLE_UNCONFIRMED_ID)
        if type(recorded_support.get(str(category))) is int and recorded_support[str(category)] > 0
    }
    result.update(trusted_support_by_class=support, source_split=record.get('source_split'),
                  validation_domain=record.get('validation_domain'))
    if not trained_ids:
        return result
    eligible = [category for category in trained_ids if str(category) in support]
    if not eligible:
        return {**result, 'status': 'no_trusted_validation'}
    if record.get('status') == 'unscored_validation' and record.get('source_split') == 'val':
        return {**result, 'status': 'unscored_validation'}

    recorded_positives = record.get('true_positives_by_class', {})
    true_positives = {
        str(category): recorded_positives[str(category)]
        for category in eligible
        if type(recorded_positives.get(str(category))) is int
        and 0 <= recorded_positives[str(category)] <= support[str(category)]
    }
    result['true_positives_by_class'] = true_positives
    if not any(true_positives.values()):
        if record.get('status') == 'no_validation_true_positives' and record.get('validation_macro_f1') == 0:
            result['validation_macro_f1'] = 0.0
        return {**result, 'status': 'no_validation_true_positives'}

    threshold = checkpoint.get('thresholds', {}).get('subtype_threshold')
    macro_f1 = record.get('validation_macro_f1')
    if (record.get('status') != 'validated' or record.get('source_split') != 'val'
            or type(threshold) not in (int, float) or not isfinite(threshold) or not 0 <= threshold <= 1
            or type(macro_f1) not in (int, float) or not isfinite(macro_f1) or not 0 <= macro_f1 <= 1):
        return {**result, 'status': 'invalid_calibration_metadata'}
    validated = [category for category in eligible if true_positives.get(str(category), 0) > 0]
    return {**result, 'status': 'validated', 'validated_class_ids': validated,
            'threshold': threshold, 'validation_macro_f1': macro_f1}
