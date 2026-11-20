"""Group hole geometries by a suggested operation."""
from src.utils.taxonomy import FEATURE_CN_NAMES, FEATURE_ID_TO_NAME, FeatureType

_GROUPS = (
    ('drilling', '钻削', (FeatureType.THROUGH_HOLE, FeatureType.CONICAL_BLIND_HOLE, FeatureType.INTERSECTING_HOLE)),
    ('milling', '铣削', (FeatureType.FLAT_BLIND_HOLE, FeatureType.OBROUND_SLOT_HOLE)),
    ('counterboring', '锪削与分段扩孔', (FeatureType.COUNTERBORE_HOLE, FeatureType.COUNTERSINK_HOLE, FeatureType.MULTISTEP_HOLE)),
    ('taper_machining', '锥度加工', (FeatureType.TAPERED_HOLE,)),
    ('mouth_finishing', '孔口修整', (FeatureType.CHAMFERED_FILLETED_HOLE,)),
)

_OPERATIONS = {
    FeatureType.THROUGH_HOLE: ('钻通主孔',),
    FeatureType.CONICAL_BLIND_HOLE: ('用钻削形成圆柱壁和锥底',),
    FeatureType.INTERSECTING_HOLE: ('分别加工各孔道', '检查交汇处并去毛刺'),
    FeatureType.FLAT_BLIND_HOLE: ('加工主孔', '用平底刀具加工孔底'),
    FeatureType.OBROUND_SLOT_HOLE: ('沿闭合长圆轮廓铣削',),
    FeatureType.COUNTERBORE_HOLE: ('加工主孔', '用平底锪削扩大孔口'),
    FeatureType.COUNTERSINK_HOLE: ('加工主孔', '用锥形锪削加工埋头面'),
    FeatureType.MULTISTEP_HOLE: ('加工主孔', '逐段扩孔或镗削形成台阶'),
    FeatureType.TAPERED_HOLE: ('加工底孔', '锥铰或插补加工成锥形'),
    FeatureType.CHAMFERED_FILLETED_HOLE: ('加工主孔', '按孔口几何做倒角或圆角修整'),
}

HOLE_METHODS = [dict(method_id=key, method_cn=label, subtypes=[int(kind) for kind in kinds])
                for key, label, kinds in _GROUPS]

HOLE_CLASSES = sorted([
    dict(class_id=int(kind), en=FEATURE_ID_TO_NAME[kind], cn=FEATURE_CN_NAMES[FEATURE_ID_TO_NAME[kind]],
         method_id=key, method_cn=label)
    for key, label, kinds in _GROUPS for kind in kinds
], key=lambda item: item['class_id'])

# The hole-only taxonomy is separate from the general 15/25-category models.
THREADED_HOLE_ID = 10
STEPPED_BOTTOM_BLIND_HOLE_ID = 11
HOLE_CLASSES.append(dict(class_id=THREADED_HOLE_ID, en='threaded_hole', cn='内螺纹孔',
                         method_id='internal_threading', method_cn='内螺纹加工'))
HOLE_CLASSES.append(dict(class_id=STEPPED_BOTTOM_BLIND_HOLE_ID, en='stepped_bottom_blind_hole',
                         cn='分阶平底盲孔', method_id='milling', method_cn='铣削'))
next(m for m in HOLE_METHODS if m['method_id'] == 'milling')['subtypes'].append(STEPPED_BOTTOM_BLIND_HOLE_ID)
HOLE_METHODS.append(dict(method_id='internal_threading', method_cn='内螺纹加工',
                         subtypes=[THREADED_HOLE_ID]))
HOLE_BACKGROUND_ID = 24


def hole_class(class_id: int) -> dict:
    if not 0 <= class_id < len(HOLE_CLASSES):
        raise ValueError(f'Unsupported hole subtype {class_id}')
    row = HOLE_CLASSES[class_id]
    if class_id == THREADED_HOLE_ID:
        operations = ['加工螺纹底孔', '按螺纹要求选择攻丝或螺纹铣削']
    elif class_id == STEPPED_BOTTOM_BLIND_HOLE_ID:
        operations = ['加工主孔', '按孔底轮廓加工各级平面']
    else:
        operations = list(_OPERATIONS[FeatureType(class_id)])
    return dict(class_id=class_id, class_en=row['en'], class_cn=row['cn'],
                method_id=row['method_id'], method_cn=row['method_cn'],
                suggested_operations=operations)
