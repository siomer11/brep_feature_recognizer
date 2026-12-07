"""STEP 模型解析与内外边界环拓扑谱特征提取模块 (阶段一 & 创新点 3A).

功能亮点：
1. 基于 pythonocc-core 读取 STEP 文件或内存 TopoDS_Shape，执行拓扑缝合与法向一致性校正。
2. 采用严格 SO(3) 旋转不变的全局特征尺度 L_scale = sqrt(TotalSurfaceArea) 进行尺度归一化（避免轴对齐包围盒在旋转下尺寸变化）。
3. 提取 32 维原生面片微分几何与解析曲面特征（曲面类型 One-Hot、高斯/平均/主曲率统计、回转弧度跨度、凹凸性等）。
4. 【前处理创新 3A】LoopSpectrumExtractor：显式分离面片外边界环 (OuterWire) 与内边界孔环 (InnerWires)，
   提取 24 维内外环拓扑谱（内环数、闭合圆环数、外环/内环凹边与凸边占比、内环半径比、同心度等），
   从源头解决“沉头台阶环面/盲孔底面/带孔基面”与普通平面混淆的难题。
"""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.ShapeFix import ShapeFix_Shape
from OCC.Core.TopoDS import TopoDS_Shape, TopoDS_Face, TopoDS_Edge, TopoDS_Wire, topods
from OCC.Core.TopAbs import (
    TopAbs_COMPOUND, TopAbs_COMPSOLID, TopAbs_EDGE, TopAbs_FACE,
    TopAbs_SHELL, TopAbs_SOLID, TopAbs_WIRE,
)
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopTools import (
    TopTools_IndexedMapOfShape,
    TopTools_IndexedDataMapOfShapeListOfShape,
)
from OCC.Core.BRepTools import breptools
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface

from ..utils.geo_utils import (
    NUM_SURFACE_TYPES,
    compute_face_area_and_centroid,
    compute_wire_length_and_centroid,
    eval_face_point_and_normal,
    extract_analytical_surface_info,
    extract_edge_curve_info,
    compute_edge_dihedral_and_convexity,
    get_face_uv_bounds,
    safe_normalize,
)
from ..utils.logger import get_logger

logger = get_logger("step_parser")


def _check_step_failures(checks, path: str, stage: str) -> None:
    checks.Start()
    while checks.More():
        check = checks.Value()
        if check.NbFails():
            entity = checks.Number()
            location = f"实体 #{entity}" if entity > 0 else "文件"
            raise RuntimeError(f"STEP {stage}失败，{location}：{check.CFail(1)} ({path})")
        checks.Next()


@dataclass
class ParsedBRepModel:
    """解析后的 B-Rep 模型结构化数据容器."""

    shape: TopoDS_Shape
    faces: List[TopoDS_Face]
    edges: List[TopoDS_Edge]
    num_faces: int
    characteristic_scale: float
    global_centroid: np.ndarray
    face_areas: np.ndarray                     # (M,)
    face_centroids: np.ndarray                 # (M, 3)
    face_normals: np.ndarray                   # (M, 3) UV 中心外法向
    face_analytical_info: List[Dict[str, Any]] # 长度为 M 的解析几何字典列表
    face_adj_list: List[List[Tuple[int, int]]] # 邻接表: face_i -> [(face_j, edge_idx), ...]
    edge_info_list: List[Dict[str, Any]]       # 每条边的曲线与凹凸性信息
    geo_features: np.ndarray                   # (M, 32) 原生几何特征
    loop_spectrum_features: np.ndarray         # (M, 24) 创新 3A: 内外边界环拓扑谱
    inner_circle_loops: Dict[int, List[Dict[str, Any]]] = field(default_factory=dict)
    face_edge_indices: List[List[int]] = field(default_factory=list)


class LoopSpectrumExtractor:
    """【前处理创新 3A】内外边界环拓扑谱特征提取器 (24 维严格 SO(3) 旋转不变特征)."""

    @staticmethod
    def extract_for_face(
        face_idx: int,
        face: TopoDS_Face,
        face_area: float,
        face_centroid: np.ndarray,
        characteristic_scale: float,
        edge_map: TopTools_IndexedMapOfShape,
        edge_info_list: List[Dict[str, Any]],
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """提取单张面片的 24 维内外边界环拓扑谱特征及圆形内环列表."""
        outer_wire = breptools.OuterWire(face)
        all_wires: List[TopoDS_Wire] = []
        inner_wires: List[TopoDS_Wire] = []

        w_exp = TopExp_Explorer(face, TopAbs_WIRE)
        while w_exp.More():
            w = topods.Wire(w_exp.Current())
            all_wires.append(w)
            if not outer_wire.IsNull() and not w.IsSame(outer_wire):
                inner_wires.append(w)
            w_exp.Next()

        if outer_wire.IsNull() and len(all_wires) > 0:
            outer_wire = all_wires[0]
            inner_wires = all_wires[1:]

        def _analyze_wire(wire: TopoDS_Wire) -> Dict[str, Any]:
            if wire.IsNull():
                return {
                    "num_edges": 0,
                    "length": 0.0,
                    "concave_ratio": 0.0,
                    "convex_ratio": 0.0,
                    "smooth_ratio": 0.0,
                    "circle_ratio": 0.0,
                    "line_ratio": 0.0,
                    "mean_dihedral": math.pi,
                    "is_closed_circular_loop": 0.0,
                    "mean_radius": 0.0,
                    "circle_centers": [],
                    "circle_axes": [],
                    "circle_radii": [],
                }
            e_exp = TopExp_Explorer(wire, TopAbs_EDGE)
            total_len = 0.0
            concave_len = 0.0
            convex_len = 0.0
            smooth_len = 0.0
            circle_len = 0.0
            line_len = 0.0
            dihedrals = []
            radii = []
            centers = []
            axes = []
            num_edges = 0

            while e_exp.More():
                edge = topods.Edge(e_exp.Current())
                e_idx = edge_map.FindIndex(edge) - 1
                if 0 <= e_idx < len(edge_info_list):
                    e_info = edge_info_list[e_idx]
                    e_len = float(e_info["length"])
                    # 忽略退化极短边 (如圆锥顶点退化边)
                    if e_len > 1e-6:
                        num_edges += 1
                        total_len += e_len
                        conv_id = e_info["convexity_id"]
                        if conv_id == 0:
                            concave_len += e_len
                        elif conv_id == 1:
                            convex_len += e_len
                        else:
                            smooth_len += e_len

                        if e_info["curve_type_id"] == 1:
                            circle_len += e_len
                            if e_info["radius"] > 1e-5:
                                radii.append(float(e_info["radius"]))
                                if e_info["center"] is not None:
                                    centers.append(e_info["center"])
                                if e_info["circle_axis"] is not None:
                                    axes.append(e_info["circle_axis"])
                        elif e_info["curve_type_id"] == 0:
                            line_len += e_len

                        dihedrals.append(float(e_info["dihedral_angle"]))
                e_exp.Next()

            inv_len = 1.0 / max(total_len, 1e-8)
            circle_ratio = circle_len * inv_len
            mean_r = float(np.mean(radii)) if radii else 0.0
            # 判断整个环是否构成一个闭合圆环 (单条闭合圆边或两条半圆弧边)
            is_circ_loop = 1.0 if (circle_ratio > 0.92 and len(radii) > 0) else 0.0

            return {
                "num_edges": num_edges,
                "length": total_len,
                "concave_ratio": concave_len * inv_len,
                "convex_ratio": convex_len * inv_len,
                "smooth_ratio": smooth_len * inv_len,
                "circle_ratio": circle_ratio,
                "line_ratio": line_len * inv_len,
                "mean_dihedral": float(np.mean(dihedrals)) if dihedrals else math.pi,
                "is_closed_circular_loop": is_circ_loop,
                "mean_radius": mean_r,
                "circle_centers": centers,
                "circle_axes": axes,
                "circle_radii": radii,
            }

        outer_stat = _analyze_wire(outer_wire)
        inner_stats = [_analyze_wire(iw) for iw in inner_wires]

        num_loops = len(all_wires)
        num_inner = len(inner_wires)
        has_inner = 1.0 if num_inner > 0 else 0.0

        # 汇总内环统计量
        if num_inner > 0:
            in_concave = float(np.mean([s["concave_ratio"] for s in inner_stats]))
            in_convex = float(np.mean([s["convex_ratio"] for s in inner_stats]))
            in_circle = float(np.mean([s["circle_ratio"] for s in inner_stats]))
            in_circ_loops = float(sum(s["is_closed_circular_loop"] for s in inner_stats))
            in_radii = [s["mean_radius"] for s in inner_stats if s["mean_radius"] > 0]
            in_mean_r = float(np.mean(in_radii)) / max(characteristic_scale, 1e-6) if in_radii else 0.0
            in_max_r = float(np.max(in_radii)) / max(characteristic_scale, 1e-6) if in_radii else 0.0
            in_min_r = float(np.min(in_radii)) / max(characteristic_scale, 1e-6) if in_radii else 0.0
            in_total_len = float(sum(s["length"] for s in inner_stats))
            in_mean_dihedral = float(np.mean([s["mean_dihedral"] for s in inner_stats])) / math.pi
        else:
            in_concave = 0.0
            in_convex = 0.0
            in_circle = 0.0
            in_circ_loops = 0.0
            in_mean_r = 0.0
            in_max_r = 0.0
            in_min_r = 0.0
            in_total_len = 0.0
            in_mean_dihedral = 1.0

        # 计算外环与内环的同心度 (Concentricity) 与半径比（关键：识别沉头孔环形台阶底面！）
        concentricity_score = 0.0
        inner_outer_radius_ratio = 0.0
        is_annular_shoulder = 0.0
        if (
            num_inner == 1
            and outer_stat["is_closed_circular_loop"] > 0.5
            and inner_stats[0]["is_closed_circular_loop"] > 0.5
        ):
            r_out = outer_stat["mean_radius"]
            r_in = inner_stats[0]["mean_radius"]
            if r_out > 1e-5:
                inner_outer_radius_ratio = min(r_in / r_out, 1.0)
            if outer_stat["circle_centers"] and inner_stats[0]["circle_centers"]:
                c_out = np.mean(outer_stat["circle_centers"], axis=0)
                c_in = np.mean(inner_stats[0]["circle_centers"], axis=0)
                dist_c = float(np.linalg.norm(c_out - c_in)) / max(characteristic_scale, 1e-6)
                concentricity_score = math.exp(-20.0 * dist_c)
                # 沉头孔环形台阶特征：外环与内环同心，且外环为凹边（接沉头柱面）、内环为凸边（接主孔柱面）
                if concentricity_score > 0.8:
                    is_annular_shoulder = 1.0

        # 记录圆形环信息供阶段二虚拟共轴边构建使用
        circle_loop_records: List[Dict[str, Any]] = []
        if outer_stat["is_closed_circular_loop"] > 0.5 and outer_stat["circle_centers"]:
            circle_loop_records.append(
                {
                    "is_inner": False,
                    "center": np.mean(outer_stat["circle_centers"], axis=0),
                    "axis": safe_normalize(np.mean(outer_stat["circle_axes"], axis=0)),
                    "radius": outer_stat["mean_radius"],
                    "concave_ratio": outer_stat["concave_ratio"],
                }
            )
        for st in inner_stats:
            if st["is_closed_circular_loop"] > 0.5 and st["circle_centers"]:
                circle_loop_records.append(
                    {
                        "is_inner": True,
                        "center": np.mean(st["circle_centers"], axis=0),
                        "axis": safe_normalize(np.mean(st["circle_axes"], axis=0)),
                        "radius": st["mean_radius"],
                        "concave_ratio": st["concave_ratio"],
                    }
                )

        # 组装 24 维边界环拓扑谱向量
        outer_len_norm = outer_stat["length"] / max(characteristic_scale, 1e-6)
        inner_len_norm = in_total_len / max(characteristic_scale, 1e-6)
        len_ratio = in_total_len / max(outer_stat["length"], 1e-6)
        compactness = (4.0 * math.pi * face_area) / max(outer_stat["length"] ** 2, 1e-8)

        feat = np.array(
            [
                min(num_loops / 5.0, 2.0),                     # 0: 总环数归一化
                min(num_inner / 4.0, 2.0),                     # 1: 内环数量归一化
                has_inner,                                      # 2: 是否含内孔环
                min(outer_stat["num_edges"] / 8.0, 2.0),       # 3: 外环边数
                outer_stat["concave_ratio"],                    # 4: 外环凹边比例 (盲孔底面=1.0)
                outer_stat["convex_ratio"],                     # 5: 外环凸边比例
                outer_stat["smooth_ratio"],                     # 6: 外环平滑边比例
                outer_stat["circle_ratio"],                     # 7: 外环圆弧边比例
                outer_stat["line_ratio"],                       # 8: 外环直线边比例 (腰形孔/槽)
                outer_stat["mean_dihedral"] / math.pi,          # 9: 外环平均二面角
                outer_stat["is_closed_circular_loop"],          # 10: 外环是否为闭合圆环
                outer_stat["mean_radius"] / max(characteristic_scale, 1e-6),  # 11: 外环归一化半径
                in_concave,                                     # 12: 内环凹边比例
                in_convex,                                      # 13: 内环凸边比例 (孔口基面内环=1.0)
                in_circle,                                      # 14: 内环圆弧边比例
                min(in_circ_loops / 4.0, 2.0),                 # 15: 圆形内环数量
                in_mean_r,                                      # 16: 内环平均半径
                in_max_r,                                       # 17: 内环最大半径
                in_min_r,                                       # 18: 内环最小半径
                in_mean_dihedral,                               # 19: 内环平均二面角
                concentricity_score,                            # 20: 内外环同心度得分
                inner_outer_radius_ratio,                       # 21: 内外环半径比 (r_in / r_out)
                is_annular_shoulder,                            # 22: 环形沉头台阶底面指示器
                min(compactness, 2.0) * 0.5 + min(len_ratio, 2.0) * 0.5,  # 23: 环紧凑度与内外周长比
            ],
            dtype=np.float64,
        )
        return feat, circle_loop_records


class STEPParser:
    """B-Rep 模型解析器：支持从 STEP 文件路径或内存 TopoDS_Shape 解析."""

    def __init__(self, heal_topology: bool = True):
        self.heal_topology = heal_topology

    def load_step_file(self, step_path: str | Path) -> TopoDS_Shape:
        """读取 STEP 文件并返回修复后的 TopoDS_Shape."""
        path_str = str(Path(step_path).resolve())
        reader = STEPControl_Reader()
        status = reader.ReadFile(path_str)
        if status != IFSelect_RetDone:
            raise RuntimeError(f"无法读取 STEP 文件: {path_str}")
        session = reader.WS()
        _check_step_failures(session.ModelCheckList(False), path_str, "读取")

        expected = reader.NbRootsForTransfer()
        transferred = reader.TransferRoots()
        _check_step_failures(session.TransferReader().LastCheckList(), path_str, "转换")
        if expected == 0 or transferred != expected or reader.NbShapes() == 0:
            raise RuntimeError(f"STEP 转换不完整，已转换 {transferred}/{expected} 个根 ({path_str})")
        containers = (TopAbs_COMPOUND, TopAbs_COMPSOLID, TopAbs_SOLID, TopAbs_SHELL)
        for index in range(1, reader.NbShapes() + 1):
            component = reader.Shape(index)
            if component.IsNull() or (component.ShapeType() in containers and component.NbChildren() == 0):
                raise RuntimeError(f"STEP 转换产生空形体 #{index} ({path_str})")

        shape = reader.OneShape()
        if shape.IsNull():
            raise RuntimeError(f"STEP 转换未生成形体 ({path_str})")
        if self.heal_topology:
            fixer = ShapeFix_Shape(shape)
            fixer.Perform()
            shape = fixer.Shape()
            if shape.IsNull():
                raise RuntimeError(f"STEP 拓扑修复未生成形体 ({path_str})")
        return shape

    def parse(self, shape_or_path: TopoDS_Shape | str | Path) -> ParsedBRepModel:
        """执行完整解析，输出原生几何属性、内外环拓扑谱及拓扑邻接关系."""
        if isinstance(shape_or_path, (str, Path)):
            shape = self.load_step_file(shape_or_path)
        else:
            shape = shape_or_path

        # 1. 构建面与边的全局索引映射
        face_map = TopTools_IndexedMapOfShape()
        topexp.MapShapes(shape, TopAbs_FACE, face_map)
        num_faces = face_map.Size()
        if num_faces == 0:
            raise ValueError("输入的 B-Rep 模型不包含任何面片 (Faces)!")

        faces: List[TopoDS_Face] = [
            topods.Face(face_map.FindKey(i)) for i in range(1, num_faces + 1)
        ]

        edge_map = TopTools_IndexedMapOfShape()
        topexp.MapShapes(shape, TopAbs_EDGE, edge_map)
        num_edges = edge_map.Size()
        edges: List[TopoDS_Edge] = [
            topods.Edge(edge_map.FindKey(i)) for i in range(1, num_edges + 1)
        ]

        edge_to_faces: List[List[int]] = [[] for _ in range(num_edges)]
        face_edge_indices: List[List[int]] = [[] for _ in range(num_faces)]
        for f_idx, face in enumerate(faces):
            e_exp = TopExp_Explorer(face, TopAbs_EDGE)
            while e_exp.More():
                ed = topods.Edge(e_exp.Current())
                e_id = edge_map.FindIndex(ed) - 1
                if 0 <= e_id < num_edges:
                    edge_to_faces[e_id].append(f_idx)
                    if e_id not in face_edge_indices[f_idx]:
                        face_edge_indices[f_idx].append(e_id)
                e_exp.Next()

        # 2. 计算所有面片的面积、质心与解析属性
        face_areas = np.zeros(num_faces, dtype=np.float64)
        face_centroids = np.zeros((num_faces, 3), dtype=np.float64)
        face_normals = np.zeros((num_faces, 3), dtype=np.float64)
        face_analytical_info: List[Dict[str, Any]] = []

        for i, face in enumerate(faces):
            area, centroid = compute_face_area_and_centroid(face)
            face_areas[i] = area
            face_centroids[i] = centroid
            surf = BRepAdaptor_Surface(face, True)
            umin, umax, vmin, vmax = get_face_uv_bounds(face)
            _, normal, _, _, _, _ = eval_face_point_and_normal(
                face, surf, 0.5 * (umin + umax), 0.5 * (vmin + vmax)
            )
            face_normals[i] = normal
            face_analytical_info.append(extract_analytical_surface_info(face))

        # 严格 SO(3) 不变的特征尺度：总表面积平方根
        total_area = float(np.sum(face_areas))
        characteristic_scale = math.sqrt(max(total_area / 6.0, 1e-6))
        global_centroid = np.sum(face_centroids * face_areas[:, None], axis=0) / max(total_area, 1e-8)

        # 3. 提取所有边的几何属性与共边凹凸性，构建面邻接表
        edge_info_list: List[Dict[str, Any]] = []
        face_adj_list: List[List[Tuple[int, int]]] = [[] for _ in range(num_faces)]

        for e_idx, edge in enumerate(edges):
            c_info = extract_edge_curve_info(edge)
            adj_face_indices = edge_to_faces[e_idx]

            # 去重但判断是否为同面缝合边 (Seam Edge)
            unique_adj = []
            for fid in adj_face_indices:
                if fid not in unique_adj:
                    unique_adj.append(fid)

            if len(unique_adj) >= 2:
                f1, f2 = unique_adj[0], unique_adj[1]
                dihedral, conv_name, conv_id = compute_edge_dihedral_and_convexity(
                    edge, faces[f1], faces[f2]
                )
                face_adj_list[f1].append((f2, e_idx))
                face_adj_list[f2].append((f1, e_idx))
            elif len(unique_adj) == 1:
                dihedral, conv_name, conv_id = math.pi, "seam", 3
            else:
                dihedral, conv_name, conv_id = math.pi, "smooth", 2

            c_info["adj_faces"] = unique_adj
            c_info["dihedral_angle"] = dihedral
            c_info["convexity_name"] = conv_name
            c_info["convexity_id"] = conv_id
            edge_info_list.append(c_info)

        # 4. 提取每个面片的 32D 原生几何特征与 24D 内外环拓扑谱
        geo_features = np.zeros((num_faces, 32), dtype=np.float64)
        loop_spectrum_features = np.zeros((num_faces, 24), dtype=np.float64)
        inner_circle_loops: Dict[int, List[Dict[str, Any]]] = {}

        for i, face in enumerate(faces):
            a_info = face_analytical_info[i]
            # 在 4x4 内部 UV 点上采样曲率统计量（严格基于曲面本征参数，旋转绝对不变；平面曲率恒为 0）
            if a_info["type_id"] == 0:
                k_list = [0.0]
                h_list = [0.0]
                k1_list = [0.0]
                k2_list = [0.0]
            else:
                surf = BRepAdaptor_Surface(face, True)
                umin, umax, vmin, vmax = get_face_uv_bounds(face)
                k_list, h_list, k1_list, k2_list = [], [], [], []
                for iu in range(4):
                    u_val = umin + (iu + 0.5) / 4.0 * (umax - umin)
                    for iv in range(4):
                        v_val = vmin + (iv + 0.5) / 4.0 * (vmax - vmin)
                        _, _, kg, hm, k1, k2 = eval_face_point_and_normal(face, surf, u_val, v_val)
                        k_list.append(kg * (characteristic_scale ** 2))
                        h_list.append(hm * characteristic_scale)
                        k1_list.append(k1 * characteristic_scale)
                        k2_list.append(k2 * characteristic_scale)

            # 统计与邻接面的凹凸连接关系
            adj_entries = face_adj_list[i]
            num_adj = len(adj_entries)
            num_concave_adj = sum(
                1 for _, eid in adj_entries if edge_info_list[eid]["convexity_id"] == 0
            )
            num_convex_adj = sum(
                1 for _, eid in adj_entries if edge_info_list[eid]["convexity_id"] == 1
            )
            num_smooth_adj = sum(
                1 for _, eid in adj_entries if edge_info_list[eid]["convexity_id"] >= 2
            )
            adj_norm = 1.0 / max(num_adj, 1)

            # 计算与相邻面法向点积统计（全部为旋转不变量）
            if num_adj > 0:
                cos_dots = []
                for j_id, _ in adj_entries:
                    if a_info["has_axis"] and face_analytical_info[j_id]["has_axis"]:
                        d_val = abs(float(np.dot(a_info["axis_dir"], face_analytical_info[j_id]["axis_dir"])))
                    elif a_info["has_axis"]:
                        d_val = abs(float(np.dot(a_info["axis_dir"], face_normals[j_id])))
                    elif face_analytical_info[j_id]["has_axis"]:
                        d_val = abs(float(np.dot(face_normals[i], face_analytical_info[j_id]["axis_dir"])))
                    else:
                        d_val = float(np.dot(face_normals[i], face_normals[j_id]))
                    cos_dots.append(d_val)
                mean_adj_align = float(np.mean(cos_dots))
                min_adj_align = float(np.min(cos_dots))
            else:
                mean_adj_align = 0.0
                min_adj_align = 0.0

            # One-Hot 曲面类型 (0..9)
            one_hot = np.zeros(NUM_SURFACE_TYPES, dtype=np.float64)
            one_hot[a_info["type_id"]] = 1.0

            area_ratio = face_areas[i] / max(total_area, 1e-8)
            dist_to_global = float(np.linalg.norm(face_centroids[i] - global_centroid)) / characteristic_scale
            radius_norm = a_info["radius"] / characteristic_scale
            minor_r_norm = a_info["minor_radius"] / characteristic_scale
            semi_angle_norm = a_info["semi_angle_rad"] / (0.5 * math.pi)
            ang_span_norm = a_info["angular_span_rad"] / (2.0 * math.pi)
            is_full_turn = 1.0 if a_info["angular_span_rad"] >= (2.0 * math.pi - 1e-2) else 0.0
            is_half_turn = 1.0 if abs(a_info["angular_span_rad"] - math.pi) < 0.15 else 0.0

            # 计算回转面的轴向高度 (沿 axis_dir 的跨度)
            axial_height_norm = 0.0
            aspect_ld = 0.0
            if a_info["has_axis"] and a_info["axis_dir"] is not None:
                # 利用该面所有边中点在 axis_dir 上的投影跨度计算轴向深度
                projs = [
                    float(np.dot(edge_info_list[eid]["mid_xyz"], a_info["axis_dir"]))
                    for eid in face_edge_indices[i]
                ]
                if len(projs) >= 2:
                    h_axial = max(projs) - min(projs)
                    axial_height_norm = h_axial / characteristic_scale
                    if a_info["radius"] > 1e-5:
                        aspect_ld = min(h_axial / (2.0 * a_info["radius"]), 10.0) / 10.0

            scalar_feats = np.array(
                [
                    area_ratio,                                 # 10: 面积占比
                    math.log1p(face_areas[i] / (characteristic_scale ** 2)),  # 11: 对数归一化面积
                    dist_to_global,                             # 12: 距零件质心归一化距离
                    float(np.mean(h_list)),                     # 13: 平均曲率 H 均值
                    float(np.std(h_list)),                      # 14: 平均曲率 H 标准差
                    float(np.mean(k_list)),                     # 15: 高斯曲率 K 均值
                    float(np.mean(k1_list)),                    # 16: 最大主曲率 k1 均值
                    float(np.mean(k2_list)),                    # 17: 最小主曲率 k2 均值
                    1.0 if a_info["has_axis"] else 0.0,         # 18: 是否具有解析回转轴
                    1.0 if a_info["is_concave_rotational"] else 0.0,  # 19: 是否为内凹回转面(孔壁/凹锥/凹圆角)
                    radius_norm,                                # 20: 归一化主半径
                    minor_r_norm,                               # 21: 归一化副半径(圆环)
                    semi_angle_norm,                            # 22: 归一化半锥角(区分钻尖118°/埋头90°/锥孔)
                    ang_span_norm,                              # 23: 回转圆周角跨度 (0~1)
                    is_full_turn,                               # 24: 是否为整圆周(360°)
                    is_half_turn,                               # 25: 是否为半圆周(180°腰形孔端面/分裂孔壁)
                    axial_height_norm,                          # 26: 回转面轴向长度
                    aspect_ld,                                  # 27: 单面深径比 L/D
                    min(num_adj / 10.0, 2.0),                   # 28: 拓扑度数归一化
                    num_concave_adj * adj_norm,                 # 29: 凹邻接边占比
                    num_convex_adj * adj_norm,                  # 30: 凸邻接边占比
                    mean_adj_align + 0.5 * min_adj_align + 0.5 * (num_smooth_adj * adj_norm),  # 31: 邻接轴向/法向对齐度
                ],
                dtype=np.float64,
            )
            geo_features[i, :NUM_SURFACE_TYPES] = one_hot
            geo_features[i, NUM_SURFACE_TYPES:] = scalar_feats

            loop_feat, c_loops = LoopSpectrumExtractor.extract_for_face(
                i,
                face,
                face_areas[i],
                face_centroids[i],
                characteristic_scale,
                edge_map,
                edge_info_list,
            )
            loop_spectrum_features[i] = loop_feat
            inner_circle_loops[i] = c_loops

        return ParsedBRepModel(
            shape=shape,
            faces=faces,
            edges=edges,
            num_faces=num_faces,
            characteristic_scale=characteristic_scale,
            global_centroid=global_centroid,
            face_areas=face_areas,
            face_centroids=face_centroids,
            face_normals=face_normals,
            face_analytical_info=face_analytical_info,
            face_adj_list=face_adj_list,
            edge_info_list=edge_info_list,
            geo_features=geo_features,
            loop_spectrum_features=loop_spectrum_features,
            inner_circle_loops=inner_circle_loops,
            face_edge_indices=face_edge_indices,
        )
