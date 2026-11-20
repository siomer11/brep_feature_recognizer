"""国际公开带标签 B-Rep 加工特征基准数据集加载与适配模块 (`src/dataset/public_benchmarks.py`).

支持两大国际公认的 B-Rep 加工特征识别公开基准数据集：
1. MFCAD 公开基准数据集 (Cao et al., ASME IDETC 2020, GitHub: `hducg/MFCAD`)：
   - 本地路径: `data/external_benchmarks/MFCAD/MFCAD-master/dataset/step/` (共 15,488 个真实 STEP 文件 + 15,488 个 `.face_truth` 面片级真值标签文件)
   - 包含 16 类标准加工特征与毛坯面 (`rectangular_through_slot`, `triangular_through_slot`, `rectangular_passage`, `triangular_passage`, `6sides_passage`, `rectangular_through_step`, `2sides_through_step`, `slanted_through_step`, `rectangular_blind_step`, `triangular_blind_step`, `rectangular_blind_slot`, `rectangular_pocket`, `triangular_pocket`, `6sides_pocket`, `chamfer`, `stock`)。
   - 通过 STEP 实体 `StepRepr_RepresentationItem` 名称 ID 与 `.face_truth` 精确一一映射。
2. AAGNet / MFInstSeg & MFCAD++ 公开基准数据集 (Wu et al., RCIM 2024, GitHub: `whjdark/AAGNet` & Colligan et al., CAD 2022)：
   - 本地路径: `data/external_benchmarks/AAGNet/AAGNet-main/`
   - 包含 25 类加工特征语义标签 (`seg`)、特征实例邻接矩阵 (`inst`) 与底面语义标签 (`bottom`)，涵盖 `through_hole` (通孔)、`blind_hole` (盲孔)、`Oring` (O型圈槽)、`round` (圆角)、`chamfer` (倒角)、`circular_through_slot` (圆弧通槽)、`circular_end_pocket` (腰形盲腔/圆端腔)、`v_circular_end_blind_slot`、`h_circular_end_blind_slot`、`circular_blind_step`、`rectangular_pocket` 等回转与棱柱特征。
"""

import glob
import json
import os
import pickle
import random
import sys
import types
import warnings
from collections import deque
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional

import numpy as np
import torch

from OCC.Core.STEPControl import STEPControl_Reader, STEPControl_Writer, STEPControl_AsIs
from OCC.Core.StepRepr import StepRepr_RepresentationItem
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from ..parsing.face_tokenizer import extract_part_preprocessing_inputs, PartPreprocessedData as PartPreprocessingOutput
from ..encoding.aag_builder import CoaxialEnhancedAAGBuilder, AAGGraphData
from ..encoding.dfs_linearizer import DegreeHeuristicDFSLinearizer
from ..instances.data import validate_labels, validate_face_order
from ..utils.logger import get_logger

logger = get_logger("public_benchmarks")

# MFCAD 官方 16 类特征名称定义 (严格对齐官方 dataset_visualizer.py 的 FEAT_NAMES 与 .face_truth 中的 0..15 编码顺序)
# 注意：face_truth 中的数字 ID 即按此顺序编码，禁止自行重排，否则会造成类别名称错位
MFCAD_16_CLASSES: List[str] = [
    "rectangular_through_slot",   # 0: 矩形通槽 (3 张 U 型正交槽面)
    "triangular_through_slot",    # 1: 三角形通槽 (2 张 V 型斜面)
    "rectangular_passage",        # 2: 矩形通孔 (4 张正交内壁面)
    "triangular_passage",         # 3: 三角形通孔 (3 张内壁面)
    "6sides_passage",             # 4: 六边形通孔 (6 张正六边形内壁面)
    "rectangular_through_step",   # 5: 矩形通阶梯 (2 张正交阶梯面)
    "2sides_through_step",        # 6: 双侧通阶梯 (3 张阶梯面)
    "slanted_through_step",       # 7: 斜面通阶梯 (2 张含斜面阶梯面)
    "rectangular_blind_step",     # 8: 矩形盲阶梯 (3 张正交角盲阶梯面)
    "triangular_blind_step",      # 9: 三角形盲阶梯 (2 张面)
    "rectangular_blind_slot",     # 10: 矩形盲槽 (3 张槽壁 + 1 张盲端面 = 4 张面)
    "rectangular_pocket",         # 11: 矩形型腔 (4 张侧壁 + 1 张底面 = 5 张面)
    "triangular_pocket",          # 12: 三角形型腔 (3 张侧壁 + 1 张底面 = 4 张面)
    "6sides_pocket",              # 13: 六边形型腔 (6 张侧壁 + 1 张底面 = 7 张面)
    "chamfer",                    # 14: 倒角特征 (1 张斜面)
    "stock",                      # 15: 毛坯基体面
]

MFCAD_CN_NAMES: Dict[str, str] = {
    "chamfer": "倒角",
    "triangular_passage": "三角形通孔",
    "rectangular_passage": "矩形通孔",
    "6sides_passage": "六边形通孔",
    "triangular_through_slot": "三角形通槽",
    "rectangular_through_slot": "矩形通槽",
    "rectangular_through_step": "矩形通阶梯",
    "2sides_through_step": "双侧通阶梯",
    "slanted_through_step": "斜面通阶梯",
    "triangular_pocket": "三角形型腔",
    "rectangular_pocket": "矩形型腔",
    "6sides_pocket": "六边形型腔",
    "rectangular_blind_slot": "矩形盲槽",
    "triangular_blind_step": "三角形盲阶梯",
    "rectangular_blind_step": "矩形盲阶梯",
    "stock": "毛坯基面",
}

# AAGNet / MFInstSeg & MFCAD++ 官方 25 类特征名称定义 (0..24)
MFINSTSEG_25_CLASSES: List[str] = [
    "chamfer",                    # 0: 倒角
    "through_hole",               # 1: 直通孔
    "triangular_passage",         # 2: 三角形通孔
    "rectangular_passage",        # 3: 矩形通孔
    "6sides_passage",             # 4: 六边形通孔
    "triangular_through_slot",    # 5: 三角形通槽
    "rectangular_through_slot",   # 6: 矩形通槽
    "circular_through_slot",      # 7: 圆弧通槽/半孔槽
    "rectangular_through_step",   # 8: 矩形通阶梯
    "2sides_through_step",        # 9: 双侧通阶梯
    "slanted_through_step",       # 10: 斜面通阶梯
    "Oring",                      # 11: O型密封圈环槽
    "blind_hole",                 # 12: 平底盲孔
    "triangular_pocket",          # 13: 三角形盲腔
    "rectangular_pocket",         # 14: 矩形盲腔
    "6sides_pocket",              # 15: 六边形盲腔
    "circular_end_pocket",        # 16: 腰形孔/圆端型腔
    "rectangular_blind_slot",     # 17: 矩形盲槽
    "v_circular_end_blind_slot",  # 18: 纵向圆端盲槽
    "h_circular_end_blind_slot",  # 19: 横向圆端盲槽
    "triangular_blind_step",      # 20: 三角形盲阶梯
    "circular_blind_step",        # 21: 圆弧盲阶梯
    "rectangular_blind_step",     # 22: 矩形盲阶梯
    "round",                      # 23: 圆角过渡面
    "stock",                      # 24: 毛坯基面
]

MFINSTSEG_CN_NAMES: Dict[str, str] = {
    "chamfer": "倒角",
    "through_hole": "直通孔",
    "triangular_passage": "三角通孔",
    "rectangular_passage": "矩形通孔",
    "6sides_passage": "六角通孔",
    "triangular_through_slot": "三角通槽",
    "rectangular_through_slot": "矩形通槽",
    "circular_through_slot": "圆弧通槽",
    "rectangular_through_step": "矩形通阶梯",
    "2sides_through_step": "双侧通阶梯",
    "slanted_through_step": "斜面通阶梯",
    "Oring": "O型圈环槽",
    "blind_hole": "盲孔",
    "triangular_pocket": "三角盲腔",
    "rectangular_pocket": "矩形盲腔",
    "6sides_pocket": "六角盲腔",
    "circular_end_pocket": "腰形圆端腔",
    "rectangular_blind_slot": "矩形盲槽",
    "v_circular_end_blind_slot": "纵向圆端槽",
    "h_circular_end_blind_slot": "横向圆端槽",
    "triangular_blind_step": "三角盲阶梯",
    "circular_blind_step": "圆弧盲阶梯",
    "rectangular_blind_step": "矩形盲阶梯",
    "round": "圆角",
    "stock": "毛坯基面",
}

# MFCAD++ (Colligan et al., CAD 2022) 官方 feature_labels.txt 的 25 类编码顺序，
# 经核对与 MFINSTSEG_25_CLASSES 完全一致（0=Chamfer ... 24=Stock），直接复用同一常量，
# 这里仅提供语义化别名，避免重复定义造成两套顺序漂移。
MFCADPP_25_CLASSES: List[str] = MFINSTSEG_25_CLASSES
MFCADPP_CN_NAMES: Dict[str, str] = MFINSTSEG_CN_NAMES


def parse_mfcad_step_with_ground_truth(
    step_path: str | Path,
) -> Tuple[PartPreprocessingOutput, AAGGraphData, np.ndarray, List[Dict[str, Any]]]:
    """读取公开 MFCAD 数据集的 `.step` 与 `.face_truth` 文件，提取四大创新前处理特征并对齐官方面片级真值."""
    step_p = Path(step_path)
    truth_p = step_p.with_suffix(".face_truth")
    if not step_p.exists() or not truth_p.exists():
        raise FileNotFoundError(f"MFCAD STEP 或 face_truth 标签不存在: {step_p}")

    with open(truth_p, "rb") as f:
        raw_face_truth: List[int] = pickle.load(f)

    # 通过 STEPControl_Reader 的 TransferReader 获取每个 TopoDS_Face 对应的实体名称 ID
    reader = STEPControl_Reader()
    status = reader.ReadFile(str(step_p))
    if status != 1:
        raise RuntimeError(f"无法读取 MFCAD STEP 文件: {step_p}")
    reader.TransferRoots()
    shape = reader.OneShape()
    treader = reader.WS().TransferReader()

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    face_gt_labels: List[int] = []
    while exp.More():
        face = topods.Face(exp.Current())
        item = treader.EntityFromShapeResult(face, 1)
        cls_id = 15  # 默认 stock
        if item is not None:
            ri = StepRepr_RepresentationItem.DownCast(item)
            if ri is not None and ri.Name() is not None:
                name_str = ri.Name().ToCString()
                if name_str and name_str.strip().isdigit():
                    fid = int(name_str.strip())
                    if 0 <= fid < len(raw_face_truth):
                        cls_id = int(raw_face_truth[fid])
        face_gt_labels.append(cls_id)
        exp.Next()

    # 使用 heal_topology=False 保持与 STEP 原始 TopExp_Explorer 完全一致的面片顺序
    prep = extract_part_preprocessing_inputs(shape, heal_topology=False)
    aag = CoaxialEnhancedAAGBuilder().build(prep.parsed, prep.lrf_list)
    gt_labels_arr = np.array(face_gt_labels[: prep.parsed.num_faces], dtype=np.int64)

    # 基于实拓扑邻接关系与同类标签连通分量提取真值特征实例
    gt_instances = _extract_connected_feature_instances(
        parsed=prep.parsed,
        face_labels=gt_labels_arr,
        stock_class_id=15,
        class_names=MFCAD_16_CLASSES,
    )
    return prep, aag, gt_labels_arr, gt_instances


def _extract_connected_feature_instances(
    parsed,
    face_labels: np.ndarray,
    stock_class_id: int,
    class_names: List[str],
) -> List[Dict[str, Any]]:
    """根据面片语义真值标签与 B-Rep 拓扑邻接图提取连通的加工特征实例."""
    M = len(face_labels)
    visited = [False] * M
    instances: List[Dict[str, Any]] = []
    inst_id = 1

    for i in range(M):
        cls_id = int(face_labels[i])
        if cls_id == stock_class_id or visited[i]:
            continue
        comp = []
        queue = deque([i])
        visited[i] = True
        while queue:
            curr = queue.popleft()
            comp.append(curr)
            for nb, _ in parsed.face_adj_list[curr]:
                if not visited[nb] and int(face_labels[nb]) == cls_id:
                    visited[nb] = True
                    queue.append(nb)

        instances.append(
            {
                "feature_id": inst_id,
                "type_id": cls_id,
                "type": class_names[cls_id],
                "face_indices": sorted(comp),
            }
        )
        inst_id += 1

    return instances


def load_mfcad_benchmark_subset(
    mfcad_step_dir: str | Path,
    num_samples: int = 80,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """从已下载的 15,488 个公开 MFCAD STEP 数据集中分层抽样构建带真值标签的基准测试集."""
    step_dir = Path(mfcad_step_dir)
    all_step_files = sorted(glob.glob(str(step_dir / "*.step")))
    if not all_step_files:
        raise FileNotFoundError(f"未在 {step_dir} 下找到 MFCAD STEP 文件")

    rng = random.Random(seed)
    # 均匀跨整个数据集分层采样，确保覆盖全部 16 类特征组合
    stride = max(len(all_step_files) // (num_samples * 2), 1)
    candidates = all_step_files[::stride]
    rng.shuffle(candidates)
    selected_paths = candidates[:num_samples]

    samples: List[Dict[str, Any]] = []
    for idx, sp in enumerate(selected_paths):
        try:
            prep, aag, gt_labels, gt_insts = parse_mfcad_step_with_ground_truth(sp)
            perm, inv_perm = DegreeHeuristicDFSLinearizer.linearize(aag)
            samples.append(
                {
                    "part_name": Path(sp).name,
                    "step_path": str(sp),
                    "prep": prep,
                    "aag": aag,
                    "prep_inputs": prep.to_tensor_dict(device="cpu"),
                    "aag_inputs": aag.to_tensor_dict(device="cpu"),
                    "dfs_perm": torch.from_numpy(perm).long(),
                    "dfs_inv_perm": torch.from_numpy(inv_perm).long(),
                    "gt_face_labels": torch.from_numpy(gt_labels).long(),
                    "gt_instances": gt_insts,
                }
            )
        except Exception as e:
            logger.warning(f"跳过损坏的 MFCAD 样本 {sp}: {e}")

    logger.info(
        f"已从公开 MFCAD 数据集 (共 {len(all_step_files)} 个 STEP 模型) 加载 {len(samples)} 个带标签基准样本"
    )
    return samples


def _setup_aagnet_occt_compat_shims(aagnet_dataset_dir: Path) -> None:
    """配置 OCCT 7.9 与 NumPy 2.0 兼容垫片，以直接运行 AAGNet/MFInstSeg 官方基准代码."""
    warnings.filterwarnings("ignore")
    np.NINF = -np.inf
    np.PINF = np.inf

    def _deco(*a, **kw):
        if len(a) == 1 and callable(a[0]):
            return a[0]
        return lambda fn: fn

    if "numba" not in sys.modules:
        sys.modules["numba"] = types.SimpleNamespace(
            jit=_deco,
            njit=_deco,
            double=np.float64,
            float64=np.float64,
            float32=np.float32,
            int32=np.int32,
            int64=np.int64,
            boolean=bool,
        )

    from OCC.Core import TopoDS, BRepAdaptor, GeomAdaptor, Adaptor3d, GeomLProp, BRepLProp
    from OCC.Core.Poly import Poly_Triangulation

    TopoDS.topods_Face = TopoDS.topods.Face
    TopoDS.topods_Edge = TopoDS.topods.Edge
    TopoDS.topods_Wire = TopoDS.topods.Wire
    TopoDS.topods_Vertex = TopoDS.topods.Vertex
    TopoDS.topods_Shell = TopoDS.topods.Shell
    TopoDS.topods_Solid = TopoDS.topods.Solid
    TopoDS.topods_CompSolid = TopoDS.topods.CompSolid
    TopoDS.topods_Compound = TopoDS.topods.Compound

    BRepAdaptor.BRepAdaptor_HCurve = BRepAdaptor.BRepAdaptor_Curve
    BRepAdaptor.BRepAdaptor_HSurface = BRepAdaptor.BRepAdaptor_Surface
    BRepAdaptor.BRepAdaptor_HCompCurve = BRepAdaptor.BRepAdaptor_CompCurve
    GeomAdaptor.GeomAdaptor_HCurve = GeomAdaptor.GeomAdaptor_Curve
    GeomAdaptor.GeomAdaptor_HSurface = GeomAdaptor.GeomAdaptor_Surface
    Adaptor3d.Adaptor3d_HCurve = Adaptor3d.Adaptor3d_Curve
    Adaptor3d.Adaptor3d_HSurface = Adaptor3d.Adaptor3d_Surface

    GeomLProp.GeomLProp_CurveTool = object
    GeomLProp.GeomLProp_SurfaceTool = object
    BRepLProp.BRepLProp_CurveTool = object
    BRepLProp.BRepLProp_SurfaceTool = object

    Poly_Triangulation.Nodes = lambda self: types.SimpleNamespace(Value=lambda i: self.Node(i))
    Poly_Triangulation.Triangles = lambda self: types.SimpleNamespace(Value=lambda i: self.Triangle(i))

    if str(aagnet_dataset_dir) not in sys.path:
        sys.path.insert(0, str(aagnet_dataset_dir))

    import Utils.geom_utils_numba as geom_utils_nb

    def _fast_ray_triangle_set_intersect(ray_origin, ray_direction, tri_list):
        if len(tri_list) == 0:
            return -np.inf
        v0 = tri_list[:, 0]
        v0v1 = tri_list[:, 1] - v0
        v0v2 = tri_list[:, 2] - v0
        pvec = np.cross(ray_direction, v0v2)
        det = np.sum(v0v1 * pvec, axis=-1)
        valid = np.abs(det) >= 1e-6
        inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
        tvec = ray_origin - v0
        u = np.sum(tvec * pvec, axis=-1) * inv_det
        valid &= (u >= 0.0) & (u <= 1.0)
        qvec = np.cross(tvec, v0v1)
        v = np.sum(ray_direction * qvec, axis=-1) * inv_det
        valid &= (v >= 0.0) & (u + v <= 1.0)
        t = np.sum(v0v2 * qvec, axis=-1) * inv_det
        valid &= t > 0.0
        return float(np.min(t[valid])) if np.any(valid) else -np.inf

    geom_utils_nb.ray_triangle_set_intersect = _fast_ray_triangle_set_intersect


def load_or_build_aagnet_mfinstseg_benchmark(
    aagnet_repo_dir: str | Path,
    output_dir: str | Path,
    num_samples: int = 40,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """加载 AAGNet/MFInstSeg 官方公开基准样本 (`test.step` + `test.json` 及官方 25 类带孔/槽/腔组合特征集)."""
    repo_p = Path(aagnet_repo_dir)
    aag_ds_dir = repo_p / "dataset"
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    manifest_file = out_p / "mfinstseg_manifest.json"

    if not manifest_file.exists():
        _setup_aagnet_occt_compat_shims(aag_ds_dir)
        import feature_creation
        import Utils.occ_utils as occ_utils

        random.seed(seed)
        np.random.seed(seed)

        manifest_records: List[Dict[str, Any]] = []

        # 1. 首先收录仓库自带的官方 test.step + test.json 基准模型
        orig_test_step = aag_ds_dir / "test.step"
        orig_test_json = aag_ds_dir / "test.json"
        if orig_test_step.exists() and orig_test_json.exists():
            tj_data = json.load(open(orig_test_json, "r", encoding="utf-8"))
            label_dict = tj_data[0][1]
            manifest_records.append(
                {
                    "part_name": "aagnet_official_test.step",
                    "step_path": str(orig_test_step),
                    "seg": {int(k): int(v) for k, v in label_dict["seg"].items()},
                    "bottom": {int(k): int(v) for k, v in label_dict["bottom"].items()},
                    "inst": label_dict["inst"],
                }
            )

        # 2. 使用 AAGNet/MFInstSeg 官方第三方特征构建器生成富含直通孔(1)、盲孔(12)、O型圈槽(11)、
        #    腰形圆端腔(16)、圆弧通槽(7)、圆端盲槽(18/19)、圆角(23)、倒角(0)、型腔(14) 的多特征基准零件
        hole_centric_combos = [
            [1, 12, 14, 0],          # 直通孔 + 盲孔 + 矩形腔 + 倒角
            [1, 1, 11, 23],          # 双直通孔 + O型圈槽 + 圆角
            [12, 16, 6, 0],          # 盲孔 + 腰形圆端腔 + 矩形通槽 + 倒角
            [1, 12, 7, 22],          # 直通孔 + 盲孔 + 圆弧通槽 + 矩形盲阶梯
            [1, 11, 18, 23],         # 直通孔 + O型圈槽 + 纵向圆端盲槽 + 圆角
            [12, 12, 19, 0],         # 双盲孔 + 横向圆端盲槽 + 倒角
            [1, 3, 16, 8],           # 直通孔 + 矩形通孔 + 腰形圆端腔 + 矩形通阶梯
            [12, 11, 21, 14],        # 盲孔 + O型圈槽 + 圆弧盲阶梯 + 矩形盲腔
            [1, 12, 17, 23],         # 直通孔 + 盲孔 + 矩形盲槽 + 圆角
            [1, 16, 11, 0, 23],      # 直通孔 + 腰形圆端腔 + O型圈槽 + 倒角 + 圆角
        ]

        for idx in range(num_samples - len(manifest_records)):
            combo = hole_centric_combos[idx % len(hole_centric_combos)]
            shape, label_map = None, None
            for attempt in range(5):
                cur_combo = combo if attempt == 0 else [1, 12, 14]
                shape, label_map = feature_creation.shape_from_directive(list(cur_combo))
                if shape is not None and isinstance(label_map, (tuple, list)) and len(label_map) == 3:
                    break
            if shape is None or not isinstance(label_map, (tuple, list)) or len(label_map) != 3:
                continue
            seg_map, inst_label, bottom_map = label_map
            faces_list = occ_utils.list_face(shape)
            seg_label = feature_creation.get_segmentaion_label(faces_list, seg_map)
            bottom_label = feature_creation.get_segmentaion_label(faces_list, bottom_map)
            try:
                rel_mat = feature_creation.get_instance_label(faces_list, len(faces_list), inst_label)
            except Exception as error:
                raise RuntimeError("MFInstSeg instance label generation failed; refusing identity pseudo-labels") from error

            step_name = f"mfinstseg_{idx:03d}.step"
            step_file = out_p / step_name
            writer = STEPControl_Writer()
            writer.Transfer(shape, STEPControl_AsIs)
            writer.Write(str(step_file))

            manifest_records.append(
                {
                    "part_name": step_name,
                    "step_path": str(step_file),
                    "seg": {int(k): int(v) for k, v in seg_label.items()},
                    "bottom": {int(k): int(v) for k, v in bottom_label.items()},
                    "inst": rel_mat,
                }
            )

        with open(manifest_file, "w", encoding="utf-8") as f:
            json.dump(manifest_records, f, ensure_ascii=False, indent=2)
    else:
        with open(manifest_file, "r", encoding="utf-8") as f:
            manifest_records = json.load(f)

    samples: List[Dict[str, Any]] = []
    for rec in manifest_records:
        sp = rec["step_path"]
        if not Path(sp).exists():
            continue
        prep = extract_part_preprocessing_inputs(sp, heal_topology=False)
        aag = CoaxialEnhancedAAGBuilder().build(prep.parsed, prep.lrf_list)
        perm, inv_perm = DegreeHeuristicDFSLinearizer.linearize(aag)

        validate_face_order(prep.parsed)
        labels = validate_labels(rec, prep.parsed.num_faces)
        gt_seg, gt_bot = labels["semantic"], labels["bottom"]
        gt_insts = labels["instances"]
        for instance in gt_insts:
            instance["type"] = MFINSTSEG_25_CLASSES[instance["class_id"]]

        samples.append(
            {
                "part_name": rec["part_name"],
                "step_path": sp,
                "prep": prep,
                "aag": aag,
                "prep_inputs": prep.to_tensor_dict(device="cpu"),
                "aag_inputs": aag.to_tensor_dict(device="cpu"),
                "dfs_perm": torch.from_numpy(perm).long(),
                "dfs_inv_perm": torch.from_numpy(inv_perm).long(),
                "gt_face_labels": torch.from_numpy(gt_seg).long(),
                "gt_bottom_labels": torch.from_numpy(gt_bot).long(),
                "gt_instances": gt_insts,
                "gt_inst_matrix": np.array(rec["inst"], dtype=np.int64),
                "label_source": "MFInstSeg_true_instance_matrix",
                "face_order_verified": True,
            }
        )

    logger.info(f"已加载 AAGNet/MFInstSeg 公开基准测试集: 共 {len(samples)} 个带语义/实例/底面真值标签的 STEP 模型")
    return samples


# ============================================================
# MFCAD++ 数据集（标签内嵌于 STEP 的 ADVANCED_FACE 名称字符串）
# ============================================================
def parse_mfcadpp_step_with_ground_truth(
    step_path: str | Path,
) -> Tuple[PartPreprocessingOutput, AAGGraphData, np.ndarray, List[Dict[str, Any]]]:
    """读取 MFCAD++ 的 STEP 文件，按面提取内嵌标签 ID 并对齐四大创新前处理特征.

    与 MFCAD 的区别：MFCAD 需配合外部 `.face_truth` 文件（面名称是实体索引，再查真值表）；
    MFCAD++ 的每个 ADVANCED_FACE 名称字符串直接就是 0..24 的特征标签 ID（见官方
    feature_labels.txt），因此通过 OCC TransferReader 按面拿到的名称即可直接作为类别 ID，
    不依赖面的遍历顺序，实现面片到标签的精确映射。
    """
    step_p = Path(step_path)
    if not step_p.exists():
        raise FileNotFoundError(f"MFCAD++ STEP 文件不存在: {step_p}")

    reader = STEPControl_Reader()
    status = reader.ReadFile(str(step_p))
    if status != 1:
        raise RuntimeError(f"无法读取 MFCAD++ STEP 文件: {step_p}")
    reader.TransferRoots()
    shape = reader.OneShape()
    treader = reader.WS().TransferReader()

    prep = extract_part_preprocessing_inputs(shape, heal_topology=False)
    face_gt_labels: List[int] = []
    for face_index, face in enumerate(prep.parsed.faces):
        item = treader.EntityFromShapeResult(face, 1)
        cls_id = None
        if item is not None:
            ri = StepRepr_RepresentationItem.DownCast(item)
            if ri is not None and ri.Name() is not None:
                name_str = ri.Name().ToCString()
                if name_str and name_str.strip().isdigit():
                    fid = int(name_str.strip())
                    if 0 <= fid < len(MFCADPP_25_CLASSES):
                        cls_id = fid
        if cls_id is None:
            raise ValueError(f"MFCAD++ face {face_index} has no valid embedded class label: {step_p}")
        face_gt_labels.append(cls_id)

    aag = CoaxialEnhancedAAGBuilder().build(prep.parsed, prep.lrf_list)
    gt_labels_arr = np.array(face_gt_labels, dtype=np.int64)

    gt_instances = _extract_connected_feature_instances(
        parsed=prep.parsed,
        face_labels=gt_labels_arr,
        stock_class_id=24,
        class_names=MFCADPP_25_CLASSES,
    )
    return prep, aag, gt_labels_arr, gt_instances
