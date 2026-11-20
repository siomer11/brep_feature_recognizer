"""通用工具模块：孔特征分类谱系、微分几何计算与日志管理."""

from .taxonomy import (
    FeatureType,
    HoleSubFaceRole,
    FEATURE_NAMES,
    FEATURE_ID_TO_NAME,
    FEATURE_NAME_TO_ID,
    HOLE_FEATURE_IDS,
    HOLE_SUBTYPE_NAMES,
    ROLE_ID_TO_NAME,
    ROLE_NAME_TO_ID,
    PROCESS_PLAN_TEMPLATES,
    get_recommended_process,
)
from .logger import get_logger

__all__ = [
    "FeatureType",
    "HoleSubFaceRole",
    "FEATURE_NAMES",
    "FEATURE_ID_TO_NAME",
    "FEATURE_NAME_TO_ID",
    "HOLE_FEATURE_IDS",
    "HOLE_SUBTYPE_NAMES",
    "ROLE_ID_TO_NAME",
    "ROLE_NAME_TO_ID",
    "PROCESS_PLAN_TEMPLATES",
    "get_recommended_process",
    "get_logger",
]
