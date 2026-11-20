"""全谱系孔特征细分与加工特征分类体系 (Fine-Grained Hole & Machining Feature Taxonomy).

包含 10 类细分孔特征 + 5 类典型非孔加工特征（共 15 类），以及 11 类孔内子面结构角色与标准 CAPP 工艺路线库。
"""

from enum import IntEnum
from typing import Dict, List, Any


class FeatureType(IntEnum):
    """15 类加工特征枚举（前 10 类为细分孔特征，后 5 类为典型加工特征与基面）."""

    THROUGH_HOLE = 0             # 直通孔
    FLAT_BLIND_HOLE = 1          # 平底盲孔
    CONICAL_BLIND_HOLE = 2       # 钻尖锥底盲孔 (118°/120° 钻头底)
    COUNTERBORE_HOLE = 3         # 柱形沉头孔 / 单级阶梯孔
    COUNTERSINK_HOLE = 4         # 锥形沉头孔 / 埋头孔
    MULTISTEP_HOLE = 5           # 多级阶梯孔 (>=3 段同轴变径孔)
    TAPERED_HOLE = 6             # 锥度孔
    CHAMFERED_FILLETED_HOLE = 7  # 带孔口倒角/圆角复合孔
    OBROUND_SLOT_HOLE = 8        # 腰形孔 / 长圆孔
    INTERSECTING_HOLE = 9        # 正交/偏心相交孔 (交叉孔系)
    RECT_SLOT = 10               # 矩形通槽 / 键槽
    CLOSED_POCKET = 11           # 封闭腔槽
    STEP_FEATURE = 12            # 台阶特征
    EDGE_CHAMFER_FILLET = 13     # 边缘倒角/圆角
    STOCK_BASE = 14              # 毛坯基面 (背景面)


class HoleSubFaceRole(IntEnum):
    """孔特征内部子面结构角色枚举 (用于复合孔层级化解析与分段参数计算)."""

    NON_HOLE = 0              # 非孔面片
    ENTRY_CHAMFER_FILLET = 1  # 孔口倒角锥面或圆角环面
    COUNTERBORE_WALL = 2      # 柱形沉头孔壁(大径段柱面)
    COUNTERBORE_SHOULDER = 3  # 沉头孔/阶梯孔环形台阶底面
    COUNTERSINK_CONE = 4      # 锥形沉头(埋头)锥面
    INTERMEDIATE_STEP_WALL = 5  # 多级阶梯孔中间段柱面
    MAIN_BORE_WALL = 6        # 主孔壁(圆柱面)
    TAPERED_WALL = 7          # 锥度孔壁(圆锥面)
    FLAT_BOTTOM = 8           # 平底盲孔底面(圆盘平面)
    CONICAL_DRILL_TIP = 9     # 钻尖盲孔锥底面
    OBROUND_WALL = 10         # 腰形孔侧壁(平面段+半圆柱段)


FEATURE_ID_TO_NAME: Dict[int, str] = {
    int(FeatureType.THROUGH_HOLE): "through_hole",
    int(FeatureType.FLAT_BLIND_HOLE): "flat_blind_hole",
    int(FeatureType.CONICAL_BLIND_HOLE): "conical_blind_hole",
    int(FeatureType.COUNTERBORE_HOLE): "counterbore_hole",
    int(FeatureType.COUNTERSINK_HOLE): "countersink_hole",
    int(FeatureType.MULTISTEP_HOLE): "multistep_hole",
    int(FeatureType.TAPERED_HOLE): "tapered_hole",
    int(FeatureType.CHAMFERED_FILLETED_HOLE): "chamfered_filleted_hole",
    int(FeatureType.OBROUND_SLOT_HOLE): "obround_slot_hole",
    int(FeatureType.INTERSECTING_HOLE): "intersecting_hole",
    int(FeatureType.RECT_SLOT): "rect_slot",
    int(FeatureType.CLOSED_POCKET): "closed_pocket",
    int(FeatureType.STEP_FEATURE): "step_feature",
    int(FeatureType.EDGE_CHAMFER_FILLET): "edge_chamfer_fillet",
    int(FeatureType.STOCK_BASE): "stock_base",
}

FEATURE_NAME_TO_ID: Dict[str, int] = {v: k for k, v in FEATURE_ID_TO_NAME.items()}

FEATURE_NAMES: List[str] = [FEATURE_ID_TO_NAME[i] for i in range(len(FEATURE_ID_TO_NAME))]

HOLE_FEATURE_IDS: List[int] = list(range(10))

HOLE_SUBTYPE_NAMES: List[str] = [FEATURE_ID_TO_NAME[i] for i in HOLE_FEATURE_IDS]

FEATURE_CN_NAMES: Dict[str, str] = {
    "through_hole": "直通孔",
    "flat_blind_hole": "平底盲孔",
    "conical_blind_hole": "钻尖锥底盲孔",
    "counterbore_hole": "柱形沉头孔(阶梯孔)",
    "countersink_hole": "锥形沉头孔(埋头孔)",
    "multistep_hole": "多级阶梯孔",
    "tapered_hole": "锥度孔",
    "chamfered_filleted_hole": "孔口倒角/圆角复合孔",
    "obround_slot_hole": "腰形孔(长圆孔)",
    "intersecting_hole": "相交交叉孔系",
    "rect_slot": "矩形通槽",
    "closed_pocket": "封闭腔槽",
    "step_feature": "台阶特征",
    "edge_chamfer_fillet": "边缘倒角/圆角",
    "stock_base": "毛坯基面",
}

ROLE_ID_TO_NAME: Dict[int, str] = {
    int(HoleSubFaceRole.NON_HOLE): "non_hole",
    int(HoleSubFaceRole.ENTRY_CHAMFER_FILLET): "entry_chamfer_fillet",
    int(HoleSubFaceRole.COUNTERBORE_WALL): "counterbore_wall",
    int(HoleSubFaceRole.COUNTERBORE_SHOULDER): "counterbore_shoulder",
    int(HoleSubFaceRole.COUNTERSINK_CONE): "countersink_cone",
    int(HoleSubFaceRole.INTERMEDIATE_STEP_WALL): "intermediate_step_wall",
    int(HoleSubFaceRole.MAIN_BORE_WALL): "main_bore_wall",
    int(HoleSubFaceRole.TAPERED_WALL): "tapered_wall",
    int(HoleSubFaceRole.FLAT_BOTTOM): "flat_bottom",
    int(HoleSubFaceRole.CONICAL_DRILL_TIP): "conical_drill_tip",
    int(HoleSubFaceRole.OBROUND_WALL): "obround_wall",
}

ROLE_NAME_TO_ID: Dict[str, int] = {v: k for k, v in ROLE_ID_TO_NAME.items()}


PROCESS_PLAN_TEMPLATES: Dict[str, List[str]] = {
    "through_hole": [
        "NC中心钻定位点孔",
        "硬质合金麻花钻钻削直通孔 (Φ{diameter_mm:.1f}mm, 深度{depth_mm:.1f}mm)",
        "铰刀精铰孔壁保证IT7级公差",
    ],
    "flat_blind_hole": [
        "NC中心钻定位点孔",
        "麻花钻预钻盲孔至底面余量1.0mm",
        "平底立铣刀/平底锪钻精加工平底盲孔 (Φ{diameter_mm:.1f}mm, 深{depth_mm:.1f}mm)",
    ],
    "conical_blind_hole": [
        "NC中心钻定位点孔",
        "118°顶角标准硬质合金麻花钻一次钻削盲孔 (Φ{diameter_mm:.1f}mm, 深{depth_mm:.1f}mm, 锥底角{bottom_tip_angle_deg:.1f}°)",
        "高压内冷排屑与孔口去毛刺",
    ],
    "counterbore_hole": [
        "NC中心钻定位点孔",
        "麻花钻钻削主孔段 (Φ{diameter_mm:.1f}mm, 总深{depth_mm:.1f}mm)",
        "柱形平底锪钻加工沉头台阶段 (沉头径Φ{counterbore_diameter_mm:.1f}mm, 沉头深{counterbore_depth_mm:.1f}mm)",
    ],
    "countersink_hole": [
        "NC中心钻定位点孔",
        "麻花钻钻削主底孔 (Φ{diameter_mm:.1f}mm, 总深{depth_mm:.1f}mm)",
        "锥形锪钻加工埋头锥面 (外径Φ{counterbore_diameter_mm:.1f}mm, 锥角{countersink_angle_deg:.1f}°)",
    ],
    "multistep_hole": [
        "NC中心钻定位点孔",
        "小径麻花钻贯通底孔 (Φ{diameter_mm:.1f}mm)",
        "中径阶梯锪钻/镗刀加工中间阶梯段",
        "大径平底锪钻精加工顶层沉头孔段 (外径Φ{counterbore_diameter_mm:.1f}mm, 总深{depth_mm:.1f}mm)",
    ],
    "tapered_hole": [
        "NC中心钻定位点孔",
        "阶梯钻预加工锥孔底孔",
        "锥度铰刀/五轴螺旋插补铣削锥度孔 (大端Φ{counterbore_diameter_mm:.1f}mm, 小端Φ{diameter_mm:.1f}mm, 锥角{taper_angle_deg:.1f}°)",
    ],
    "chamfered_filleted_hole": [
        "NC中心钻定位点孔",
        "硬质合金麻花钻钻削主孔 (Φ{diameter_mm:.1f}mm, 深{depth_mm:.1f}mm)",
        "90°定心倒角刀/圆角铣刀加工孔口特征 (孔口外径Φ{counterbore_diameter_mm:.1f}mm)",
    ],
    "obround_slot_hole": [
        "麻花钻在腰形孔两端圆心处钻削落刀先导孔",
        "立铣刀螺旋下刀并沿长轴往复轮廓铣削腰形孔 (宽{diameter_mm:.1f}mm, 长{slot_length_mm:.1f}mm, 深{depth_mm:.1f}mm)",
    ],
    "intersecting_hole": [
        "主轴向刚性较大孔优先钻削 (主孔Φ{diameter_mm:.1f}mm, 深{depth_mm:.1f}mm)",
        "降低进给率钻削相交交叉副孔(防止断续切削偏刀)",
        "相交孔内腔交叉口电化学/柔性刷去毛刺",
    ],
    "rect_slot": [
        "粗铣刀分层开槽",
        "立铣刀精加工槽侧壁与槽底 (槽宽{diameter_mm:.1f}mm, 深{depth_mm:.1f}mm)",
    ],
    "closed_pocket": [
        "立铣刀螺旋斜插下刀粗铣型腔",
        "精铣腔槽侧壁与底面圆角",
    ],
    "step_feature": [
        "面铣刀/立铣刀侧刃分层铣削开放式台阶面",
    ],
    "edge_chamfer_fillet": [
        "倒角刀/球头铣刀沿零件外轮廓边包络加工",
    ],
}


def get_recommended_process(feature_type: str, params: Dict[str, Any]) -> List[str]:
    """根据识别出的特征细分类别与解析参数生成实例化推荐工艺规程."""
    templates = PROCESS_PLAN_TEMPLATES.get(feature_type, ["常规数控铣削加工"])
    safe_params = {
        "diameter_mm": float(params.get("diameter_mm", 10.0) or 10.0),
        "depth_mm": float(params.get("depth_mm", 20.0) or 20.0),
        "counterbore_diameter_mm": float(
            params.get("counterbore_diameter_mm", params.get("diameter_mm", 14.0)) or 14.0
        ),
        "counterbore_depth_mm": float(params.get("counterbore_depth_mm", 5.0) or 5.0),
        "countersink_angle_deg": float(params.get("countersink_angle_deg", 90.0) or 90.0),
        "taper_angle_deg": float(params.get("taper_angle_deg", 10.0) or 10.0),
        "bottom_tip_angle_deg": float(params.get("bottom_tip_angle_deg", 118.0) or 118.0),
        "slot_length_mm": float(params.get("slot_length_mm", 20.0) or 20.0),
    }
    return [tpl.format(**safe_params) for tpl in templates]


FEATURE_CLASSES: List[str] = FEATURE_NAMES
SUBFACE_ROLES: List[str] = [ROLE_ID_TO_NAME[i] for i in range(len(ROLE_ID_TO_NAME))]
