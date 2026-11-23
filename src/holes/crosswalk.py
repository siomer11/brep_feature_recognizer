"""Compatibility between MFInstSeg general classes and the hole-only taxonomy."""
from src.holes.taxonomy import HOLE_CLASSES
from src.utils.taxonomy import FeatureType as Kind

HOLE_UNCONFIRMED_ID = len(HOLE_CLASSES)
HOLE_PARENT_IDS = frozenset({1, 2, 3, 4, 12})
_PROFILE_SUBTYPES = frozenset({
    Kind.COUNTERBORE_HOLE, Kind.COUNTERSINK_HOLE, Kind.MULTISTEP_HOLE,
    Kind.TAPERED_HOLE, Kind.CHAMFERED_FILLETED_HOLE, Kind.INTERSECTING_HOLE, 10,
})
_COMPATIBLE = {
    1: _PROFILE_SUBTYPES | {Kind.THROUGH_HOLE},
    12: _PROFILE_SUBTYPES | {Kind.FLAT_BLIND_HOLE, Kind.CONICAL_BLIND_HOLE, 11},
}


def compatible_subtypes(general_class_id):
    """Return compatible subtype IDs, without assigning a subtype from a parent."""
    return _COMPATIBLE.get(general_class_id, frozenset())


def hole_crosswalk():
    return [
        dict(general_class_ids=[1, 12], status='many_to_many',
             compatible_subtype_ids={parent: sorted(map(int, allowed)) for parent, allowed in _COMPATIBLE.items()},
             message='直通孔、盲孔标签未细分孔口、孔底、变径、螺纹或相交结构。'),
        dict(general_class_ids=[2, 3, 4], status='no_compatible_subtype',
             message='三角、矩形、六边通孔保留通用类别。孔子类体系未收录这些形状。'),
        dict(general_class_ids=[7, 16, 18, 19], hole_subtype_ids=[int(Kind.OBROUND_SLOT_HOLE)],
             status='label_scope_conflict', message='长圆孔与圆端腔槽的集合及开口条件不同。'),
        dict(general_class_ids=[1, 12], hole_subtype_ids=[int(Kind.INTERSECTING_HOLE)],
             status='instance_scope_conflict', message='相交孔系可覆盖多条孔道，细分监督需要确认通用实例的面集合。'),
        dict(general_class_ids=[0, 23], hole_subtype_ids=[int(Kind.CHAMFERED_FILLETED_HOLE)],
             status='instance_scope_conflict', message='单独标注的倒角和圆角面与带孔口修整的整孔实例范围不同。'),
    ]


def decode_hole_subtype(outputs, query_id, general_class_id, eligible_class_ids, threshold, *, supervised_class_ids=()):
    result = dict(subtype_id=HOLE_UNCONFIRMED_ID, score=None)
    allowed = compatible_subtypes(general_class_id)
    if not allowed:
        return dict(result, status='incompatible_taxonomy')
    logits = outputs.get('hole_subtype_logits')
    if logits is None:
        return dict(result, status='no_trained_subtype_head')
    if not eligible_class_ids:
        status = 'subtype_calibration_required' if supervised_class_ids else 'no_trained_subtype_head'
        return dict(result, status=status)
    score, candidate = logits[query_id].softmax(-1).max(-1)
    candidate = int(candidate)
    if candidate in supervised_class_ids and candidate not in eligible_class_ids:
        return dict(result, status='uncalibrated_subtype')
    if candidate not in eligible_class_ids:
        return dict(result, status='untrained_subtype')
    result.update(candidate_id=candidate, score=float(score))
    if candidate == HOLE_UNCONFIRMED_ID:
        return dict(result, status='model_unconfirmed')
    if candidate not in allowed:
        return dict(result, status='incompatible_taxonomy')
    if float(score) < threshold:
        return dict(result, status='below_threshold')
    return dict(result, subtype_id=candidate, status='neural_subtype')
