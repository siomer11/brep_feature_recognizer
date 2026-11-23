"""确定性局部参考坐标系 (LRF) 构建与 LRF-UV 本征微分几何网格模块 (创新点 1 & 3B).

核心创新：
1. 【前处理创新 1】AxisStabilizedLRFBuilder：
   针对圆柱、圆锥、圆环等回转面因曲率轴对称导致传统主曲率/点云 PCA 局部坐标系随机旋转退化的问题，
   提出“解析回转轴凹凸定向 + 拓扑不变加权邻域质心锚定 + 本征切向量兜底”的三级防退化正交建系算法，
   严格保证对任意 R in SO(3)，LRF(R * M) == R * LRF(M) 达双精度机器极限 (< 1e-14)。
2. 【前处理创新 3B】LRFUVGridExtractor：
   在每个面片 UV 域上提取 LRF 对齐的 S x S x 7 本征微分几何网格：
   [p_local_x, p_local_y, p_local_z, n_local_x, n_local_y, mean_curv_H, trim_mask]，
   完整保留裁剪曲面几何细节与孔环内部留空拓扑。
"""

import math
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np

from OCC.Core.TopoDS import TopoDS_Face, topods
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_IN, TopAbs_ON
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.gp import gp_Pnt, gp_Vec, gp_Pnt2d

from ..utils.geo_utils import (
    eval_face_point_and_normal,
    get_face_uv_bounds,
    gp_pnt_to_np,
    gp_vec_to_np,
    safe_normalize,
)
from .step_parser import ParsedBRepModel


@dataclass
class FaceLRFData:
    """单张面片的确定性局部参考系与本征参数."""

    origin: np.ndarray        # (3,) 面片三维质心 O_i
    surf_point: np.ndarray    # (3,) 面片 UV 中心三维点 P_surf,i
    rot_matrix: np.ndarray    # (3, 3) 正交矩阵 [X_i, Y_i, Z_i] (列向量为局部坐标轴在世界系下的方向)
    axial_dir: np.ndarray     # (3,) 定向后的回转轴方向（非回转面则为外法向 Z_i）
    lrf_invariant_desc: np.ndarray  # (12,) LRF 导出的局部拓扑-几何不变标量描述子


class AxisStabilizedLRFBuilder:
    """【前处理创新 1】回转轴感知的防退化确定性 LRF 构建器."""

    def __init__(self, neighbor_anchor_threshold: float = 0.08):
        self.neighbor_anchor_threshold = neighbor_anchor_threshold

    def build_all(self, parsed: ParsedBRepModel) -> List[FaceLRFData]:
        return self.build_faces(parsed, range(parsed.num_faces))

    def build_faces(self, parsed: ParsedBRepModel, face_ids) -> List[FaceLRFData]:
        """为模型的所有面片构建确定性 SO(3) 等变局部参考坐标系."""
        lrf_list: List[FaceLRFData] = []
        scale = max(parsed.characteristic_scale, 1e-6)

        for i in face_ids:
            face = parsed.faces[i]
            origin = parsed.face_centroids[i].copy()
            a_info = parsed.face_analytical_info[i]
            surf = BRepAdaptor_Surface(face, True)
            umin, umax, vmin, vmax = get_face_uv_bounds(face)
            u_mid, v_mid = 0.5 * (umin + umax), 0.5 * (vmin + vmax)

            # 1. 计算 UV 中心处的精确三维点、外法向 Z_i 与切向量 dS/du, dS/dv
            surf_pt, z_axis, _, _, _, _ = eval_face_point_and_normal(face, surf, u_mid, v_mid)
            z_axis = safe_normalize(z_axis)

            p_tmp = gp_Pnt()
            d1u_vec = gp_Vec()
            d1v_vec = gp_Vec()
            surf.D1(u_mid, v_mid, p_tmp, d1u_vec, d1v_vec)
            du_world = safe_normalize(gp_vec_to_np(d1u_vec))
            dv_world = safe_normalize(gp_vec_to_np(d1v_vec))

            # 2. 计算拓扑不变加权的邻域面质心锚定向量 u_topo 与凹/凸边偏移向量
            adj_entries = parsed.face_adj_list[i]
            u_topo = np.zeros(3, dtype=np.float64)
            c_concave_accum = np.zeros(3, dtype=np.float64)
            w_concave = 0.0
            c_convex_accum = np.zeros(3, dtype=np.float64)
            w_convex = 0.0

            for j_id, e_idx in adj_entries:
                e_info = parsed.edge_info_list[e_idx]
                area_w = parsed.face_areas[j_id] / (scale ** 2)
                dihedral_w = 1.5 + float(e_info["dihedral_angle"]) / math.pi
                type_w = 1.0 + 0.25 * float(parsed.face_analytical_info[j_id]["type_id"])
                w_ij = area_w * dihedral_w * type_w
                u_topo += w_ij * (parsed.face_centroids[j_id] - origin)

                e_len = float(e_info["length"])
                if e_info["convexity_id"] == 0:  # concave
                    c_concave_accum += e_len * e_info["mid_xyz"]
                    w_concave += e_len
                elif e_info["convexity_id"] == 1:  # convex
                    c_convex_accum += e_len * e_info["mid_xyz"]
                    w_convex += e_len

            u_topo_norm = u_topo / scale
            u_glob_norm = (parsed.global_centroid - origin) / scale

            # 3. 定向回转轴 axial_dir 并构建切平面主轴 X_i
            if a_info["has_axis"] and a_info["axis_dir"] is not None:
                raw_axis = safe_normalize(a_info["axis_dir"])
                # 利用凹凸边环轴向位置差消除回转轴正负号歧义（始终指向凹侧/孔深侧）
                sign_score = 0.0
                if w_concave > 1e-6 and w_convex > 1e-6:
                    c_conc = c_concave_accum / w_concave
                    c_conv = c_convex_accum / w_convex
                    sign_score = float(np.dot(c_conc - c_conv, raw_axis)) / scale
                if abs(sign_score) < 1e-3 and w_concave > 1e-6:
                    c_conc = c_concave_accum / w_concave
                    sign_score = float(np.dot(c_conc - origin, raw_axis)) / scale
                if abs(sign_score) < 1e-3:
                    sign_score = float(np.dot(u_glob_norm, raw_axis))

                if sign_score < -1e-3:
                    axial_dir = -raw_axis
                else:
                    axial_dir = raw_axis

                # 将定向后的回转轴投影到 Z_i 正交切平面作为 X_i
                x_cand = axial_dir - np.dot(axial_dir, z_axis) * z_axis
                if np.linalg.norm(x_cand) > 1e-4:
                    x_axis = safe_normalize(x_cand)
                else:
                    x_axis = safe_normalize(du_world - np.dot(du_world, z_axis) * z_axis)
            else:
                axial_dir = z_axis.copy()
                # 非回转面：优先检查强非对称拓扑邻域锚定向量，若接近对称则采用严格等变的曲面切向 du_world
                x_topo = u_topo_norm - np.dot(u_topo_norm, z_axis) * z_axis
                if np.linalg.norm(x_topo) > self.neighbor_anchor_threshold:
                    x_axis = safe_normalize(x_topo)
                else:
                    x_du = du_world - np.dot(du_world, z_axis) * z_axis
                    if np.linalg.norm(x_du) > 1e-5:
                        x_axis = safe_normalize(x_du)
                    else:
                        x_dv = dv_world - np.dot(dv_world, z_axis) * z_axis
                        x_axis = safe_normalize(x_dv)

            # 4. 构建右手正交副轴 Y_i = Z_i x X_i
            y_axis = safe_normalize(np.cross(z_axis, x_axis))
            x_axis = safe_normalize(np.cross(y_axis, z_axis))
            rot_matrix = np.column_stack([x_axis, y_axis, z_axis])  # (3, 3)

            # 5. 计算 LRF 局部坐标系下的 12 维拓扑-几何不变标量描述子
            # 将 u_topo_norm, u_glob_norm, (surf_pt - origin)/scale 投影到 LRF 下，但对局部 X/Y 旋转取范数以兼具绝对稳定性
            rel_surf = rot_matrix.T @ ((surf_pt - origin) / scale)
            topo_local = rot_matrix.T @ u_topo_norm
            glob_local = rot_matrix.T @ u_glob_norm

            conc_offset_z = 0.0
            conv_offset_z = 0.0
            if w_concave > 1e-6:
                conc_offset_z = float(np.dot((c_concave_accum / w_concave - origin) / scale, axial_dir))
            if w_convex > 1e-6:
                conv_offset_z = float(np.dot((c_convex_accum / w_convex - origin) / scale, axial_dir))

            lrf_invariant_desc = np.array(
                [
                    float(np.linalg.norm(rel_surf[:2])),   # 0: 质心到曲面中心切向偏移(全圆孔壁>0, 平面=0)
                    float(rel_surf[2]),                    # 1: 质心到曲面中心法向偏移(凹柱面 = -R/scale)
                    float(np.linalg.norm(topo_local[:2])), # 2: 邻域质心锚定切向模长
                    float(topo_local[2]),                  # 3: 邻域质心锚定法向分量
                    float(np.linalg.norm(glob_local[:2])), # 4: 全局质心切向距离
                    float(glob_local[2]),                  # 5: 全局质心法向距离
                    float(np.dot(axial_dir, z_axis)),      # 6: 回转轴与法向夹角余弦(柱面=0, 锥面=sin(alpha), 平面=1)
                    conc_offset_z,                         # 7: 凹边中心轴向偏移
                    conv_offset_z,                         # 8: 凸边中心轴向偏移
                    conc_offset_z - conv_offset_z,         # 9: 凹凸边轴向跨度(孔深方向指示)
                    float(w_concave / scale),              # 10: 凹边总长归一化
                    float(w_convex / scale),               # 11: 凸边总长归一化
                ],
                dtype=np.float64,
            )

            lrf_list.append(
                FaceLRFData(
                    origin=origin,
                    surf_point=surf_pt,
                    rot_matrix=rot_matrix,
                    axial_dir=axial_dir,
                    lrf_invariant_desc=lrf_invariant_desc,
                )
            )

        return lrf_list


class LRFUVGridExtractor:
    """【前处理创新 3B】LRF 对齐的本征微分几何 UV 网格提取器 (S x S x 7)."""

    def __init__(self, grid_size: int = 8):
        self.grid_size = grid_size

    def extract_all(
        self,
        parsed: ParsedBRepModel,
        lrf_list: List[FaceLRFData],
    ) -> np.ndarray:
        """为所有面片提取 (M, 7, S, S) 的 LRF-UV 微分几何网格张量."""
        M = parsed.num_faces
        S = self.grid_size
        uv_grids = np.zeros((M, 7, S, S), dtype=np.float64)
        cell_normals = np.zeros((M, S, S, 3), dtype=np.float64)
        trim_masks = np.zeros((M, S, S), dtype=bool)
        classifiers = []
        scale = max(parsed.characteristic_scale, 1e-6)

        for i in range(M):
            face = parsed.faces[i]
            lrf = lrf_list[i]
            R_T = lrf.rot_matrix.T
            origin = lrf.origin

            surf = BRepAdaptor_Surface(face, True)
            umin, umax, vmin, vmax = get_face_uv_bounds(face)
            classifier = BRepTopAdaptor_FClass2d(face, 1e-6)
            classifiers.append(classifier)
            is_plane = parsed.face_analytical_info[i]["type_id"] == 0
            plane_n = parsed.face_normals[i]
            plane_n_loc = R_T @ plane_n

            for iu in range(S):
                u_val = umin + (iu + 0.5) / float(S) * (umax - umin)
                for iv in range(S):
                    v_val = vmin + (iv + 0.5) / float(S) * (vmax - vmin)
                    if is_plane:
                        p_gp = surf.Value(u_val, v_val)
                        pt_w = np.array([p_gp.X(), p_gp.Y(), p_gp.Z()], dtype=np.float64)
                        n_w = plane_n
                        n_loc = plane_n_loc
                        h_mean = 0.0
                    else:
                        pt_w, n_w, _, h_mean, k1, k2 = eval_face_point_and_normal(
                            face, surf, u_val, v_val
                        )
                        n_loc = R_T @ n_w
                    p_loc = (R_T @ (pt_w - origin)) / scale

                    state = classifier.Perform(gp_Pnt2d(u_val, v_val))
                    is_in = state in (TopAbs_IN, TopAbs_ON)
                    in_mask = 1.0 if is_in else 0.0
                    trim_masks[i, iu, iv] = is_in
                    cell_normals[i, iu, iv] = n_w

                    uv_grids[i, 0, iu, iv] = p_loc[0] * in_mask
                    uv_grids[i, 1, iu, iv] = p_loc[1] * in_mask
                    uv_grids[i, 2, iu, iv] = p_loc[2] * in_mask
                    uv_grids[i, 3, iu, iv] = n_loc[0] * in_mask
                    uv_grids[i, 4, iu, iv] = n_loc[1] * in_mask
                    uv_grids[i, 5, iu, iv] = float(np.clip(h_mean * scale, -10.0, 10.0)) * in_mask
                    uv_grids[i, 6, iu, iv] = in_mask

        parsed._cached_uv_cells = (cell_normals, trim_masks, S)
        parsed._face_classifiers = classifiers
        return uv_grids
