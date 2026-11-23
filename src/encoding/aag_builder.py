"""共轴增强属性邻接图 (Coaxial-Enhanced AAG) 构建模块 (阶段二 & 创新点 4).

核心创新：
【前处理创新 4】虚拟共轴与同心语义边 (Virtual Coaxial & Concentric Semantic Edges)：
除了常规 B-Rep 物理共边 (Physical Shared Edges) 外，自动识别模型中：
1. 轴向共线的回转面片对（如 STEP 导出的分裂半圆柱面、多级阶梯孔/沉头孔的各级柱面与锥面、钻尖锥底面）；
2. 与回转孔壁同心的环形台阶平面及平底盲孔圆盘底面；
显式注入 16 维属性的虚拟共轴边，并计算全图最短路径距离矩阵 SPD (Floyd-Warshall) 与
成对共轴几何关系张量 Pairwise Coaxial Matrix (M, M, 6)。
"""

import math
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any
import numpy as np
import torch

from ..parsing.step_parser import ParsedBRepModel
from ..parsing.lrf_builder import FaceLRFData


@dataclass
class AAGGraphData:
    """共轴增强属性邻接图数据结构."""

    num_nodes: int
    edge_index: np.ndarray           # (2, E) int64 有向边列表
    edge_attr: np.ndarray            # (E, 16) float32 边属性特征
    physical_adj_matrix: np.ndarray  # (M, M) int32 物理共边邻接矩阵
    coaxial_adj_matrix: np.ndarray   # (M, M) int32 虚拟共轴邻接矩阵
    node_degrees: np.ndarray         # (M,) int32 物理拓扑度数
    coaxial_degrees: np.ndarray      # (M,) int32 共轴拓扑度数
    spd_matrix: np.ndarray           # (M, M) int64 最短路径距离矩阵
    pair_geo_matrix: np.ndarray      # (M, M, 6) float32 成对旋转不变几何与共轴偏置特征

    @property
    def edge_type(self) -> np.ndarray:
        """返回每条边的类型标识: 0=物理拓扑共边/自环边, 1=虚拟共轴/同心语义边."""
        return (self.edge_attr[:, 1] > 0.5).astype(np.int32)

    def to_tensor_dict(self, device: str | torch.device = "cpu") -> Dict[str, torch.Tensor]:
        """转换为 PyTorch 张量字典."""
        return {
            "edge_index": torch.tensor(self.edge_index, dtype=torch.long, device=device),
            "edge_attr": torch.tensor(self.edge_attr, dtype=torch.float32, device=device),
            "spd_matrix": torch.tensor(self.spd_matrix, dtype=torch.long, device=device),
            "pair_geo_matrix": torch.tensor(self.pair_geo_matrix, dtype=torch.float32, device=device),
            "node_degrees": torch.tensor(self.node_degrees, dtype=torch.long, device=device),
            "coaxial_adj": torch.tensor(self.coaxial_adj_matrix, dtype=torch.float32, device=device),
        }


class CoaxialEnhancedAAGBuilder:
    """【前处理创新 4】共轴增强属性邻接图构建器."""

    def __init__(
        self,
        coaxial_angle_tol_deg: float = 1.5,
        coaxial_dist_tol_ratio: float = 0.05,
        max_spd_distance: int = 16,
    ):
        self.cos_tol = math.cos(math.radians(coaxial_angle_tol_deg))
        self.dist_tol_ratio = coaxial_dist_tol_ratio
        self.max_spd = max_spd_distance

    def build(
        self,
        parsed: ParsedBRepModel,
        lrf_list: List[FaceLRFData],
        *,
        face_ids=None,
    ) -> AAGGraphData:
        """Build a complete graph or a subset in ascending canonical face order."""
        ids = np.arange(parsed.num_faces) if face_ids is None else np.asarray(face_ids)
        if (ids.ndim != 1 or not ids.size or not np.issubdtype(ids.dtype, np.integer)
                or ids[0] < 0 or ids[-1] >= parsed.num_faces or np.any(ids[1:] <= ids[:-1])):
            raise ValueError("face_ids must contain unique ascending canonical face IDs")
        local_ids = np.full(parsed.num_faces, -1, dtype=np.int64)
        local_ids[ids] = np.arange(len(ids))
        M = len(ids)
        scale = max(parsed.characteristic_scale, 1e-6)

        physical_adj = np.zeros((M, M), dtype=np.int32)
        coaxial_adj = np.zeros((M, M), dtype=np.int32)
        src_list: List[int] = []
        dst_list: List[int] = []
        edge_attr_list: List[np.ndarray] = []

        # 1. 提取每张面片的代表旋转轴与轴基点（支持圆柱/圆锥/圆环与带圆形环的平面）
        face_axis_valid = np.zeros(parsed.num_faces, dtype=bool)
        face_axis_dirs = np.zeros((parsed.num_faces, 3), dtype=np.float64)
        face_axis_locs = np.zeros((parsed.num_faces, 3), dtype=np.float64)
        face_radii = np.zeros(parsed.num_faces, dtype=np.float64)

        for i in ids:
            a_info = parsed.face_analytical_info[i]
            c_loops = parsed.inner_circle_loops.get(i, [])
            if a_info["has_axis"] and a_info["axis_dir"] is not None:
                face_axis_valid[i] = True
                face_axis_dirs[i] = lrf_list[i].axial_dir
                face_axis_locs[i] = (
                    a_info["axis_loc"] if a_info["axis_loc"] is not None else lrf_list[i].origin
                )
                face_radii[i] = max(float(a_info["radius"]), 1e-4)
            elif len(c_loops) > 0:
                face_axis_valid[i] = True
                face_axis_dirs[i] = lrf_list[i].rot_matrix[:, 2]
                face_axis_locs[i] = c_loops[0]["center"]
                face_radii[i] = max(float(c_loops[0]["radius"]), 1e-4)
            else:
                face_axis_dirs[i] = lrf_list[i].rot_matrix[:, 2]
                face_axis_locs[i] = lrf_list[i].origin

        # 2. 添加物理共边 (Physical Shared Edges)
        added_phys_pairs: Dict[Tuple[int, int], int] = {}
        for local_i, i in enumerate(ids):
            for j, e_idx in parsed.face_adj_list[i]:
                local_j = local_ids[j]
                if i == j or local_j < 0:
                    continue
                physical_adj[local_i, local_j] = 1
                pair_key = (i, j)
                if pair_key in added_phys_pairs:
                    continue
                e_info = parsed.edge_info_list[e_idx]
                attr = self._make_edge_attr(
                    i,
                    j,
                    parsed,
                    lrf_list,
                    face_axis_dirs,
                    face_radii,
                    is_physical=True,
                    is_virtual_coax=False,
                    e_info=e_info,
                )
                added_phys_pairs[pair_key] = len(edge_attr_list)
                src_list.append(local_i)
                dst_list.append(local_j)
                edge_attr_list.append(attr)

        # 3. 检测并注入虚拟共轴/同心语义边 (Virtual Coaxial & Concentric Edges)
        pair_geo_matrix = np.zeros((M, M, 6), dtype=np.float32)
        for local_i, i in enumerate(ids):
            for local_j, j in enumerate(ids):
                dist_c = float(np.linalg.norm(parsed.face_centroids[i] - parsed.face_centroids[j])) / scale
                cos_n = float(np.dot(parsed.face_normals[i], parsed.face_normals[j]))
                cos_ax = abs(float(np.dot(face_axis_dirs[i], face_axis_dirs[j])))

                # 计算两面片轴线之间的正交距离
                diff_loc = face_axis_locs[j] - face_axis_locs[i]
                perp_vec = diff_loc - np.dot(diff_loc, face_axis_dirs[i]) * face_axis_dirs[i]
                perp_dist = float(np.linalg.norm(perp_vec)) / scale

                r_i, r_j = face_radii[i], face_radii[j]
                r_ratio = min(r_i, r_j) / max(r_i, r_j, 1e-5) if (r_i > 0 and r_j > 0) else 0.0

                is_coax = False
                if i != j and face_axis_valid[i] and face_axis_valid[j]:
                    # 至少一方为回转面或带闭合圆环的面，且轴向共线、正交距离小于阈值
                    i_is_hole_part = (
                        parsed.face_analytical_info[i]["has_axis"]
                        or parsed.loop_spectrum_features[i, 10] > 0.5
                        or parsed.loop_spectrum_features[i, 22] > 0.5
                    )
                    j_is_hole_part = (
                        parsed.face_analytical_info[j]["has_axis"]
                        or parsed.loop_spectrum_features[j, 10] > 0.5
                        or parsed.loop_spectrum_features[j, 22] > 0.5
                    )
                    if (
                        i_is_hole_part
                        and j_is_hole_part
                        and cos_ax >= self.cos_tol
                        and perp_dist <= self.dist_tol_ratio
                    ):
                        is_coax = True
                        coaxial_adj[local_i, local_j] = 1

                pair_geo_matrix[local_i, local_j] = np.array(
                    [
                        np.tanh(dist_c),
                        cos_n,
                        cos_ax,
                        np.tanh(perp_dist * 5.0),
                        r_ratio,
                        1.0 if is_coax else 0.0,
                    ],
                    dtype=np.float32,
                )

                if is_coax:
                    pair_key = (i, j)
                    if pair_key in added_phys_pairs:
                        # 既是物理邻接边又是共轴边：标记其 is_virtual_coax = 1.0
                        idx_e = added_phys_pairs[pair_key]
                        edge_attr_list[idx_e][1] = 1.0
                    else:
                        attr = self._make_edge_attr(
                            i,
                            j,
                            parsed,
                            lrf_list,
                            face_axis_dirs,
                            face_radii,
                            is_physical=False,
                            is_virtual_coax=True,
                            e_info=None,
                        )
                        src_list.append(local_i)
                        dst_list.append(local_j)
                        edge_attr_list.append(attr)

        # 添加自环边保证图卷积稳定性
        for i in range(M):
            src_list.append(i)
            dst_list.append(i)
            self_attr = np.zeros(16, dtype=np.float32)
            self_attr[0] = 1.0
            self_attr[4] = 1.0  # smooth
            self_attr[10] = 1.0
            self_attr[13] = 1.0
            edge_attr_list.append(self_attr)

        edge_index = np.array([src_list, dst_list], dtype=np.int64)
        edge_attr = np.stack(edge_attr_list, axis=0).astype(np.float32)

        node_degrees = np.sum(physical_adj, axis=1).astype(np.int32)
        coaxial_degrees = np.sum(coaxial_adj, axis=1).astype(np.int32)
        spd_matrix = self._compute_spd_matrix(physical_adj, coaxial_adj, self.max_spd)

        return AAGGraphData(
            num_nodes=M,
            edge_index=edge_index,
            edge_attr=edge_attr,
            physical_adj_matrix=physical_adj,
            coaxial_adj_matrix=coaxial_adj,
            node_degrees=node_degrees,
            coaxial_degrees=coaxial_degrees,
            spd_matrix=spd_matrix,
            pair_geo_matrix=pair_geo_matrix,
        )

    def _make_edge_attr(
        self,
        i: int,
        j: int,
        parsed: ParsedBRepModel,
        lrf_list: List[FaceLRFData],
        face_axis_dirs: np.ndarray,
        face_radii: np.ndarray,
        is_physical: bool,
        is_virtual_coax: bool,
        e_info: Dict[str, Any] | None,
    ) -> np.ndarray:
        """构建 16 维严格 SO(3) 不变的边属性向量."""
        scale = max(parsed.characteristic_scale, 1e-6)
        attr = np.zeros(16, dtype=np.float32)
        attr[0] = 1.0 if is_physical else 0.0
        attr[1] = 1.0 if is_virtual_coax else 0.0

        if e_info is not None:
            conv_id = int(e_info["convexity_id"])
            if 0 <= conv_id <= 3:
                attr[2 + conv_id] = 1.0  # 2:concave, 3:convex, 4:smooth, 5:seam
            ctype_id = int(e_info["curve_type_id"])
            if 0 <= ctype_id <= 3:
                attr[6 + ctype_id] = 1.0  # 6:line, 7:circle, 8:ellipse, 9:bspline
            attr[10] = float(e_info["dihedral_angle"]) / math.pi
            attr[11] = float(np.tanh(e_info["length"] / scale))
            attr[12] = float(np.tanh(e_info["radius"] / scale))
        else:
            # 虚拟共轴边的几何过渡特征
            attr[4] = 1.0   # 视为共轴语义平滑过渡
            attr[7] = 1.0   # 共轴圆环关联
            attr[10] = 1.0
            r_avg = 0.5 * (face_radii[i] + face_radii[j])
            attr[12] = float(np.tanh(r_avg / scale))

        cos_ax = abs(float(np.dot(face_axis_dirs[i], face_axis_dirs[j])))
        c_diff = parsed.face_centroids[j] - parsed.face_centroids[i]
        c_dist = float(np.linalg.norm(c_diff)) / scale
        axial_offset = abs(float(np.dot(c_diff, face_axis_dirs[i]))) / scale

        attr[13] = cos_ax
        attr[14] = float(np.tanh(c_dist))
        attr[15] = float(np.tanh(axial_offset))
        return attr

    @staticmethod
    def _compute_spd_matrix(
        physical_adj: np.ndarray,
        coaxial_adj: np.ndarray,
        max_spd: int = 16,
    ) -> np.ndarray:
        """利用 Floyd-Warshall 计算面片间最短拓扑路径距离矩阵 (M, M)."""
        M = physical_adj.shape[0]
        spd = np.where(physical_adj > 0, 1, np.where(coaxial_adj > 0, 2, max_spd)).astype(np.int64)
        np.fill_diagonal(spd, 0)

        for k in range(M):
            spd = np.minimum(spd, spd[:, k : k + 1] + spd[k : k + 1, :])

        return np.clip(spd, 0, max_spd)
