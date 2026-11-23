"""双半球 Fibonacci 视野网格与孔轴向-径向截面探针模块 (阶段一 & 创新点 2).

核心创新：
1. 确定性等变 UV 裁剪曲面求交器 (Deterministic Equivariant UV-Trimmed Ray Intersector)：
   直接在每张面片的本征 (u, v) 参数域上生成经 BRepTopAdaptor_FClass2d 修剪的确定性三角网格，
   由于所有网格顶点 V(u,v) 在 SO(3) 变换下满足严格等变 V' = R*V + t，
   因此向量化 Möller–Trumbore 射线求交在任意三维旋转下的距离与夹角误差 < 1e-13！
2. 双半球 Fibonacci 射线投射 (OV / IV Grids)：
   在每张面片的 LRF 外向半球 (+Z) 与内向半球 (-Z) 各发射 N=64 条均匀分布射线，捕获局部与全局遮挡上下文。
3. 【前处理创新 2】孔轴向-径向截面探针 (AxialRadialHoleProber, 64D)：
   专门面向 10 类细分孔特征设计的轴向两端穿透探针、径向 360° 周向壁面探针与共轴多段链几何指纹，
   在前处理输入层即实现对直通孔、平底盲孔、钻尖盲孔、柱形沉头孔、锥形埋头孔、多级阶梯孔、
   锥度孔、孔口倒角/圆角孔、腰形孔与正交/偏心相交孔的高区分度表征。
"""

import math
from typing import List, Tuple, Dict, Any
import numpy as np

from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.TopAbs import TopAbs_IN, TopAbs_ON, TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods
from OCC.Core.gp import gp_Pnt2d

from ..utils.geo_utils import (
    eval_face_point_and_normal,
    get_face_uv_bounds,
    safe_normalize,
    extract_edge_curve_info,
)
from .step_parser import ParsedBRepModel
from .lrf_builder import FaceLRFData


_BARYCENTRIC_MARGIN = 0.04
_HIT_DETERMINANT_TOLERANCE = 1e-7
_TRIANGLES_PER_BLOCK = 64


def generate_fibonacci_hemisphere_rays(num_rays: int = 64, outward: bool = True) -> np.ndarray:
    """在局部坐标系单位半球上生成确定性 Fibonacci 均匀采样射线方向 (num_rays, 3)."""
    golden_ratio = (1.0 + math.sqrt(5.0)) / 2.0
    rays = np.zeros((num_rays, 3), dtype=np.float64)
    sign_z = 1.0 if outward else -1.0

    for k in range(num_rays):
        # 严格限制 z 分量在 [0.05, 0.995] 避免切平面 grazing 数值奇异，并加入非对称相位偏移避免命中网格对称对角线
        z_abs = 0.05 + 0.945 * ((k + 0.5) / float(num_rays))
        r_xy = math.sqrt(max(1.0 - z_abs * z_abs, 0.0))
        phi = 2.0 * math.pi * k / golden_ratio + 0.13791
        rays[k, 0] = r_xy * math.cos(phi)
        rays[k, 1] = r_xy * math.sin(phi)
        rays[k, 2] = sign_z * z_abs

    return rays


class _RayBounds:
    """Conservative bounds over small groups of the original UV triangles."""

    def __init__(self, v0, e1, e2):
        # The intersection kernel accepts an expanded barycentric simplex.
        margin = _BARYCENTRIC_MARGIN
        expanded0 = v0 - margin * e1 - margin * e2
        expanded1 = v0 + (1 + 2 * margin) * e1 - margin * e2
        expanded2 = v0 - margin * e1 + (1 + 2 * margin) * e2
        minimum = np.minimum(np.minimum(expanded0, expanded1), expanded2)
        maximum = np.maximum(np.maximum(expanded0, expanded1), expanded2)
        centers = (minimum + maximum) / 2
        groups = []

        def split(indices):
            if len(indices) <= _TRIANGLES_PER_BLOCK:
                groups.append(indices)
                return
            axis = np.ptp(centers[indices], axis=0).argmax()
            ordered = indices[np.argsort(centers[indices, axis], kind='stable')]
            first, second = np.array_split(ordered, 2)
            split(first)
            split(second)

        split(np.arange(len(v0)))
        self.minimum = np.stack([minimum[rows].min(0) for rows in groups])
        self.maximum = np.stack([maximum[rows].max(0) for rows in groups])
        self.magnitude = np.asarray([np.abs(v0[rows]).max() for rows in groups])
        self.edge_product = np.asarray([np.abs(e1[rows]).max() * np.abs(e2[rows]).max() for rows in groups])
        self.block_for_triangle = np.empty(len(v0), dtype=np.int32)
        for i, rows in enumerate(groups):
            self.block_for_triangle[rows] = i

    def candidate_triangles(self, origins, directions, min_t):
        origin_magnitude = np.max(np.abs(origins))
        direction_magnitude = np.max(np.abs(directions))
        if max(origin_magnitude, direction_magnitude, abs(min_t)) >= 1e40 or not (
                np.isfinite(origins).all() and np.isfinite(directions).all() and np.isfinite(min_t)):
            return None

        # Bound rounding in the scalar triple products and the reconstruction
        # of a ray point using the minimum accepted determinant. Account for
        # cancellation in origin minus vertex and for rounding at a slab edge.
        roundoff = 512 * np.finfo(np.float64).eps / _HIT_DETERMINANT_TOLERANCE
        pad = roundoff * (1 + origin_magnitude + self.magnitude) * (1 + direction_magnitude * self.edge_product)
        lower = self.minimum - pad[:, None]
        upper = self.maximum + pad[:, None]
        enter = np.full((len(origins), len(lower)), min_t, dtype=np.float64)
        exit = np.full_like(enter, np.inf)
        with np.errstate(over='ignore'):
            for axis in range(3):
                origin = origins[:, axis, None]
                direction = directions[:, axis, None]
                parallel = direction == 0
                divisor = np.where(parallel, 1., direction)
                first = (lower[:, axis] - origin) / divisor
                second = (upper[:, axis] - origin) / divisor
                inside = (origin >= lower[:, axis]) & (origin <= upper[:, axis])
                near = np.where(parallel, np.where(inside, -np.inf, np.inf), np.minimum(first, second))
                far = np.where(parallel, np.where(inside, np.inf, -np.inf), np.maximum(first, second))
                np.maximum(enter, near, out=enter)
                np.minimum(exit, far, out=exit)
        active = np.any(enter <= exit, axis=0)
        # flatnonzero preserves original triangle order, including tied hits.
        return None if active.all() else np.flatnonzero(active[self.block_for_triangle])


class DeterministicBRepRayIntersector:
    """确定性 SO(3) 等变 B-Rep 曲面射线求交引擎."""

    def __init__(self, parsed: ParsedBRepModel, uv_res: int = 8, *, use_ray_bounds=False):
        self.parsed = parsed
        self.uv_res = uv_res
        self.v0: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self.e1: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self.e2: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self.tri_normals: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self.tri_face_ids: np.ndarray = np.zeros((0,), dtype=np.int32)
        self.tri_concavity: np.ndarray = np.zeros((0,), dtype=np.float64)
        self._build_equivariant_mesh()
        self._ray_bounds = None
        if use_ray_bounds and len(self.v0) > _TRIANGLES_PER_BLOCK:
            if all((np.abs(vertices) < 1e40).all() for vertices in (self.v0, self.e1, self.e2)):
                self._ray_bounds = _RayBounds(self.v0, self.e1, self.e2)

    def _build_equivariant_mesh(self) -> None:
        """从每张面片的本征 UV 域构建经 FClass2d 裁剪的确定性自适应分辨率三角网格 (100% SO(3) 等变)."""
        v0_list, v1_list, v2_list = [], [], []
        n_list, fid_list, conc_list = [], [], []

        cached_classifiers = getattr(self.parsed, "_face_classifiers", None)
        for f_idx, face in enumerate(self.parsed.faces):
            surf = BRepAdaptor_Surface(face, True)
            umin, umax, vmin, vmax = get_face_uv_bounds(face)
            a_info = self.parsed.face_analytical_info[f_idx]
            has_inner_loop = self.parsed.loop_spectrum_features[f_idx, 2] > 0.5
            # 简单无内环平面采用 S=2 (8三角形)，带内孔环平面或回转曲面采用 S=5 (50三角形)，严格保持 SO(3) 等变与截面探针精度
            S = 2 if (a_info["type_id"] == 0 and not has_inner_loop) else min(self.uv_res, 5)
            classifier = (
                cached_classifiers[f_idx]
                if (cached_classifiers is not None and f_idx < len(cached_classifiers))
                else BRepTopAdaptor_FClass2d(face, 1e-6)
            )
            is_conc = 1.0 if a_info["is_concave_rotational"] else (
                0.5 if self.parsed.geo_features[f_idx, 29] > 0.5 else 0.0
            )
            is_plane = a_info["type_id"] == 0
            plane_n = self.parsed.face_normals[f_idx]

            # 计算 (S+1) x (S+1) 网格顶点（仅需 0 阶三维坐标 surf.Value，无需二阶微分算子）
            pts = np.zeros((S + 1, S + 1, 3), dtype=np.float64)
            for iu in range(S + 1):
                u_val = umin + (iu / float(S)) * (umax - umin)
                for iv in range(S + 1):
                    v_val = vmin + (iv / float(S)) * (vmax - vmin)
                    p_gp = surf.Value(u_val, v_val)
                    pts[iu, iv, 0] = p_gp.X()
                    pts[iu, iv, 1] = p_gp.Y()
                    pts[iu, iv, 2] = p_gp.Z()

            for iu in range(S):
                u_c = umin + ((iu + 0.5) / float(S)) * (umax - umin)
                for iv in range(S):
                    v_c = vmin + ((iv + 0.5) / float(S)) * (vmax - vmin)
                    state = classifier.Perform(gp_Pnt2d(u_c, v_c))
                    if state not in (TopAbs_IN, TopAbs_ON):
                        continue
                    if is_plane:
                        n_cell = plane_n
                    else:
                        _, n_cell, _, _, _, _ = eval_face_point_and_normal(face, surf, u_c, v_c)

                    p00 = pts[iu, iv]
                    p10 = pts[iu + 1, iv]
                    p11 = pts[iu + 1, iv + 1]
                    p01 = pts[iu, iv + 1]

                    # 拆分为两个确定性三角形 (p00, p10, p11) 与 (p00, p11, p01)
                    if np.linalg.norm(np.cross(p10 - p00, p11 - p00)) > 1e-10:
                        v0_list.append(p00)
                        v1_list.append(p10)
                        v2_list.append(p11)
                        n_list.append(n_cell)
                        fid_list.append(f_idx)
                        conc_list.append(is_conc)

                    if np.linalg.norm(np.cross(p11 - p00, p01 - p00)) > 1e-10:
                        v0_list.append(p00)
                        v1_list.append(p11)
                        v2_list.append(p01)
                        n_list.append(n_cell)
                        fid_list.append(f_idx)
                        conc_list.append(is_conc)

        if v0_list:
            self.v0 = np.array(v0_list, dtype=np.float64)
            v1_arr = np.array(v1_list, dtype=np.float64)
            v2_arr = np.array(v2_list, dtype=np.float64)
            self.e1 = v1_arr - self.v0
            self.e2 = v2_arr - self.v0
            self.c21 = np.cross(self.e2, self.e1)
            self.c21_T = np.ascontiguousarray(self.c21.T)
            self.v0_T = np.ascontiguousarray(self.v0.T)
            self.e1_T = np.ascontiguousarray(self.e1.T)
            self.e2_T = np.ascontiguousarray(self.e2.T)
            self.tri_normals = np.array(n_list, dtype=np.float64)
            self.tri_face_ids = np.array(fid_list, dtype=np.int32)
            self.tri_concavity = np.array(conc_list, dtype=np.float64)
        else:
            self.c21 = np.zeros((0, 3), dtype=np.float64)
            self.c21_T = np.zeros((3, 0), dtype=np.float64)
            self.v0_T = np.zeros((3, 0), dtype=np.float64)
            self.e1_T = np.zeros((3, 0), dtype=np.float64)
            self.e2_T = np.zeros((3, 0), dtype=np.float64)

    def cast_rays_batch(
        self,
        origins: np.ndarray,
        directions: np.ndarray,
        ignore_face_id: int = -1,
        min_t: float = 1e-3,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """BLAS 矩阵加速 + 稀疏有效列压缩 Möller–Trumbore 射线求交."""
        triangles = None
        if self._ray_bounds is not None and len(origins):
            triangles = self._ray_bounds.candidate_triangles(origins, directions, min_t)
        return self._cast_rays_batch(origins, directions, ignore_face_id, min_t, triangles)

    def _cast_rays_batch(self, origins, directions, ignore_face_id, min_t, triangles):
        ids = slice(None) if triangles is None else triangles
        R_count = origins.shape[0]
        T_count = self.v0.shape[0] if triangles is None else len(triangles)
        if T_count == 0 or R_count == 0:
            return (
                np.zeros(R_count, dtype=np.float64),
                np.zeros(R_count, dtype=np.float64),
                np.zeros(R_count, dtype=np.float64),
                np.zeros(R_count, dtype=np.float64),
                np.full(R_count, -1, dtype=np.int32),
            )

        c21_T = self.c21_T if triangles is None else np.ascontiguousarray(self.c21_T[:, triangles])
        a = directions @ c21_T                                # (R, T)
        inv_a = np.where(np.abs(a) > 1e-10, 1.0 / np.where(np.abs(a) > 1e-10, a, 1.0), 0.0)

        if R_count == 1 or (np.array_equal(origins[0], origins[-1]) and np.all(origins == origins[0])):
            v0x, v0y, v0z = self.v0_T[:, ids]
            e1x, e1y, e1z = self.e1_T[:, ids]
            e2x, e2y, e2z = self.e2_T[:, ids]
            o = origins[0]
            sx = o[0] - v0x
            sy = o[1] - v0y
            sz = o[2] - v0z

            qu_T = np.empty((3, T_count), dtype=np.float64)
            qu_T[0] = e2y * sz - e2z * sy
            qu_T[1] = e2z * sx - e2x * sz
            qu_T[2] = e2x * sy - e2y * sx

            qv_T = np.empty((3, T_count), dtype=np.float64)
            qv_T[0] = sy * e1z - sz * e1y
            qv_T[1] = sz * e1x - sx * e1z
            qv_T[2] = sx * e1y - sy * e1x

            t_num = e2x * qv_T[0] + e2y * qv_T[1] + e2z * qv_T[2]
            t = inv_a * t_num[None, :]
            u = inv_a * (directions @ qu_T)
            v = inv_a * (directions @ qv_T)
        else:
            s = origins[:, None, :] - self.v0[ids][None, :, :]  # (R, T, 3)
            e1, e2 = self.e1[ids][None, :, :], self.e2[ids][None, :, :]
            hx = directions[:, 1:2] * e2[:, :, 2] - directions[:, 2:3] * e2[:, :, 1]
            hy = directions[:, 2:3] * e2[:, :, 0] - directions[:, 0:1] * e2[:, :, 2]
            hz = directions[:, 0:1] * e2[:, :, 1] - directions[:, 1:2] * e2[:, :, 0]
            u = inv_a * (s[:, :, 0] * hx + s[:, :, 1] * hy + s[:, :, 2] * hz)

            qx = s[:, :, 1] * e1[:, :, 2] - s[:, :, 2] * e1[:, :, 1]
            qy = s[:, :, 2] * e1[:, :, 0] - s[:, :, 0] * e1[:, :, 2]
            qz = s[:, :, 0] * e1[:, :, 1] - s[:, :, 1] * e1[:, :, 0]
            v = inv_a * (directions[:, 0:1] * qx + directions[:, 1:2] * qy + directions[:, 2:3] * qz)
            t = inv_a * (e2[:, :, 0] * qx + e2[:, :, 1] * qy + e2[:, :, 2] * qz)

        margin = _BARYCENTRIC_MARGIN
        threshold = _HIT_DETERMINANT_TOLERANCE
        cand_mask = (t > min_t) & (u > -margin) & (v > -margin) & ((u + v) < 1 + margin) & (np.abs(a) > threshold)
        if ignore_face_id >= 0:
            cand_mask[:, self.tri_face_ids[ids] == ignore_face_id] = False

        active_cols = np.flatnonzero(np.any(cand_mask, axis=0))
        if active_cols.size == 0:
            return (
                np.zeros(R_count, dtype=np.float64),
                np.zeros(R_count, dtype=np.float64),
                np.zeros(R_count, dtype=np.float64),
                np.zeros(R_count, dtype=np.float64),
                np.full(R_count, -1, dtype=np.int32),
            )

        a_c = a[:, active_cols]
        u_c = u[:, active_cols]
        v_c = v[:, active_cols]
        t_c = t[:, active_cols]
        b_min_c = np.minimum(np.minimum(u_c, v_c), 1.0 - u_c - v_c)
        scale_t = max(min_t * 500.0, 1.0)

        w_par = np.clip((np.abs(a_c) - threshold) / 1e-5, 0.0, 1.0)
        w_t = np.clip((t_c - min_t) / (1e-3 * scale_t), 0.0, 1.0)
        w_bary = np.clip((b_min_c + margin) / margin, 0.0, 1.0)
        w_valid = w_par * w_t * w_bary                        # (R, C_active)

        hit_flags = np.max(w_valid, axis=-1)                  # (R,)
        has_any = hit_flags > 1e-9

        valid_mask = w_valid > 1e-9
        t_norm = np.where(valid_mask, t_c / scale_t + 10.0 * (1.0 - w_valid), 1e6)
        t_min_norm = np.min(t_norm, axis=-1, keepdims=True)   # (R, 1)

        alpha = np.where(
            valid_mask,
            w_valid * np.exp(-np.clip(40.0 * (t_norm - t_min_norm), 0.0, 60.0)),
            0.0,
        )
        alpha_sum = np.maximum(np.sum(alpha, axis=-1, keepdims=True), 1e-12)
        alpha_bar = alpha / alpha_sum                         # (R, C_active)

        raw_dists = np.sum(alpha_bar * np.maximum(t_c, 0.0), axis=-1)
        hit_dists = np.where(has_any, hit_flags * raw_dists, 0.0)

        active_triangles = active_cols if triangles is None else triangles[active_cols]
        avg_normals = alpha_bar @ self.tri_normals[active_triangles]  # (R, 3)
        avg_norms_len = np.linalg.norm(avg_normals, axis=-1, keepdims=True)
        avg_normals = np.where(avg_norms_len > 1e-12, avg_normals / np.maximum(avg_norms_len, 1e-12), 0.0)

        cos_inc = np.abs(np.sum(directions * avg_normals, axis=-1))
        hit_cos = np.where(has_any, hit_flags * cos_inc, 0.0)
        avg_conc = np.sum(alpha_bar * self.tri_concavity[active_triangles][None, :], axis=-1)
        hit_conc = np.where(has_any, hit_flags * avg_conc, 0.0)

        best_col_idx = np.argmax(alpha, axis=-1)
        hit_fids = np.where(hit_flags > 0.5, self.tri_face_ids[active_triangles[best_col_idx]], -1)

        return hit_flags, hit_dists, hit_cos, hit_conc, hit_fids


class HybridFoVProber:
    """【前处理创新 2】双半球 Fibonacci FoV 视野 + 孔轴向-径向截面探针提取器."""

    def __init__(
        self,
        num_rays: int = 64,
        radial_angles: int = 16,
        coaxial_angle_tol_deg: float = 1.5,
        coaxial_dist_tol_ratio: float = 0.05,
        *,
        use_ray_bounds: bool = False,
    ):
        self.num_rays = num_rays
        self.radial_angles = radial_angles
        self.cos_coax_tol = math.cos(math.radians(coaxial_angle_tol_deg))
        self.coaxial_dist_tol_ratio = coaxial_dist_tol_ratio
        self.use_ray_bounds = use_ray_bounds
        self.ov_local_rays = generate_fibonacci_hemisphere_rays(num_rays, outward=True)
        self.iv_local_rays = generate_fibonacci_hemisphere_rays(num_rays, outward=False)

    def extract_all(
        self,
        parsed: ParsedBRepModel,
        lrf_list: List[FaceLRFData],
        diagnostics: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """提取所有面片的双半球 FoV 网格特征 (M, num_rays * 8) 与孔截面探针特征 (M, 64)."""
        M = parsed.num_faces
        self.trace = [] if diagnostics else None
        scale = max(parsed.characteristic_scale, 1e-6)
        intersector = DeterministicBRepRayIntersector(parsed, uv_res=8, use_ray_bounds=self.use_ray_bounds)

        fov_features = np.zeros((M, self.num_rays * 8), dtype=np.float64)
        probe_features = np.zeros((M, 64), dtype=np.float64)

        # 预先收集所有带回转轴或圆形环的面片轴线信息，用于共轴链截面探针
        face_axes_info = self._collect_face_axes(parsed, lrf_list)

        for i in range(M):
            lrf = lrf_list[i]
            R_mat = lrf.rot_matrix
            z_out = R_mat[:, 2]
            surf_pt = lrf.surf_point

            # 1. 双半球 Fibonacci FoV 射线求交 (OV: 外向 +Z, IV: 内向 -Z)
            ov_dirs = (R_mat @ self.ov_local_rays.T).T  # (N, 3)
            iv_dirs = (R_mat @ self.iv_local_rays.T).T  # (N, 3)

            ov_origs = np.broadcast_to(surf_pt + 1e-3 * scale * z_out, (self.num_rays, 3)).copy()
            iv_origs = np.broadcast_to(surf_pt - 1e-3 * scale * z_out, (self.num_rays, 3)).copy()

            # 外向视野允许检测本面片对侧孔壁（如凹圆柱面的外法向指向孔心对侧壁！）
            ov_flag, ov_dist, ov_cos, ov_conc, ov_fids = intersector.cast_rays_batch(
                ov_origs, ov_dirs, ignore_face_id=-1, min_t=2e-3 * scale
            )
            iv_flag, iv_dist, iv_cos, iv_conc, iv_fids = intersector.cast_rays_batch(
                iv_origs, iv_dirs, ignore_face_id=i, min_t=2e-3 * scale
            )

            ov_grid = np.stack(
                [ov_flag, np.tanh(ov_dist / scale), ov_cos, ov_conc], axis=-1
            )  # (N, 4)
            iv_grid = np.stack(
                [iv_flag, np.tanh(iv_dist / scale), iv_cos, iv_conc], axis=-1
            )  # (N, 4)
            fov_features[i] = np.concatenate([ov_grid.reshape(-1), iv_grid.reshape(-1)], axis=0)
            if diagnostics:
                records = []
                for hemisphere, origins, dirs, flags, distances, fids in (
                    ("outward", ov_origs, ov_dirs, ov_flag, ov_dist, ov_fids),
                    ("inward", iv_origs, iv_dirs, iv_flag, iv_dist, iv_fids),
                ):
                    for origin, direction, flag, distance, fid in zip(origins, dirs, flags, distances, fids):
                        records.append({"origin": origin.tolist(),
                            "end": (origin + direction * (float(distance) if flag else scale * 0.25)).tolist(),
                            "hit": bool(flag), "hit_face_id": int(fid), "hemisphere": hemisphere,
                            "distance": float(distance) if flag else None})
                self.trace.append({"face_id": i, "ray_segments": records})

            # 2. 【前处理创新 2】提取 64 维孔轴向-径向截面探针特征
            probe_features[i] = self._extract_hole_probe_for_face(
                i, parsed, lrf_list, face_axes_info, intersector, ov_flag, ov_dist, iv_flag, iv_dist
            )

        return fov_features, probe_features

    def _collect_face_axes(
        self,
        parsed: ParsedBRepModel,
        lrf_list: List[FaceLRFData],
    ) -> List[Dict[str, Any]]:
        """提取每张面片的代表轴线、轴基点与軸向范围，供共轴探针分析."""
        scale = max(parsed.characteristic_scale, 1e-6)
        axes_data: List[Dict[str, Any]] = []

        for i in range(parsed.num_faces):
            a_info = parsed.face_analytical_info[i]
            c_loops = parsed.inner_circle_loops.get(i, [])
            lrf = lrf_list[i]

            if a_info["has_axis"] and a_info["axis_dir"] is not None:
                ax_dir = lrf.axial_dir.copy()
                ax_loc = a_info["axis_loc"].copy() if a_info["axis_loc"] is not None else lrf.origin.copy()
                has_rot_axis = True
                ref_radius = float(a_info["radius"])
            elif len(c_loops) > 0:
                ax_dir = lrf.rot_matrix[:, 2].copy()
                ax_loc = c_loops[0]["center"].copy()
                has_rot_axis = True
                ref_radius = float(c_loops[0]["radius"])
            else:
                ax_dir = lrf.rot_matrix[:, 2].copy()
                ax_loc = lrf.origin.copy()
                has_rot_axis = False
                ref_radius = 0.0

            # 计算该面片所有边在 ax_dir 上的轴向投影范围 [z_min, z_max]
            z_projs = [float(np.dot(lrf.origin, ax_dir))]
            if parsed.face_edge_indices and i < len(parsed.face_edge_indices):
                for eid in parsed.face_edge_indices[i]:
                    z_projs.append(float(np.dot(parsed.edge_info_list[eid]["mid_xyz"], ax_dir)))
            else:
                e_exp = TopExp_Explorer(parsed.faces[i], TopAbs_EDGE)
                while e_exp.More():
                    ed = topods.Edge(e_exp.Current())
                    e_c = extract_edge_curve_info(ed)
                    z_projs.append(float(np.dot(e_c["mid_xyz"], ax_dir)))
                    e_exp.Next()

            axes_data.append(
                {
                    "has_rot_axis": has_rot_axis,
                    "axis_dir": ax_dir,
                    "axis_loc": ax_loc,
                    "radius": ref_radius,
                    "z_min": min(z_projs),
                    "z_max": max(z_projs),
                    "z_mid": 0.5 * (min(z_projs) + max(z_projs)),
                    "z_span": max(max(z_projs) - min(z_projs), 0.0),
                }
            )
        return axes_data

    def _extract_hole_probe_for_face(
        self,
        face_idx: int,
        parsed: ParsedBRepModel,
        lrf_list: List[FaceLRFData],
        face_axes_info: List[Dict[str, Any]],
        intersector: DeterministicBRepRayIntersector,
        ov_flag: np.ndarray,
        ov_dist: np.ndarray,
        iv_flag: np.ndarray,
        iv_dist: np.ndarray,
    ) -> np.ndarray:
        """计算单张面片的 64 维孔轴向-径向截面探针特征 (100% 严格 SO(3) 旋转不变)."""
        scale = max(parsed.characteristic_scale, 1e-6)
        a_info = parsed.face_analytical_info[face_idx]
        ax_data = face_axes_info[face_idx]
        lrf = lrf_list[face_idx]
        ax_dir = ax_data["axis_dir"]
        ax_loc = ax_data["axis_loc"]

        # 将轴基点移动到当前面片高度截面中心
        proj_c = ax_loc + np.dot(lrf.origin - ax_loc, ax_dir) * ax_dir

        # 构建垂直于 ax_dir 的确定性正交径向基 (u_rad, v_rad)
        u_rad = lrf.rot_matrix[:, 2] - np.dot(lrf.rot_matrix[:, 2], ax_dir) * ax_dir
        if np.linalg.norm(u_rad) < 1e-4:
            u_rad = lrf.rot_matrix[:, 0] - np.dot(lrf.rot_matrix[:, 0], ax_dir) * ax_dir
        u_rad = safe_normalize(u_rad)
        v_rad = safe_normalize(np.cross(ax_dir, u_rad))

        # --- 第一部分 (0..23): 径向 360° 周向探针 (Radial Azimuthal Profile) ---
        K = self.radial_angles
        angles = np.linspace(0.0, 2.0 * math.pi, K, endpoint=False)
        rad_dirs = (
            np.cos(angles)[:, None] * u_rad[None, :]
            + np.sin(angles)[:, None] * v_rad[None, :]
        )  # (K, 3)

        # 在当前截面中心发射 K 条径向探针
        rad_origs = np.broadcast_to(proj_c, (K, 3)).copy()
        r_flag, r_dist, r_cos, r_conc, r_fids = intersector.cast_rays_batch(
            rad_origs, rad_dirs, ignore_face_id=-1, min_t=1e-4 * scale
        )

        wall_hit_rate = float(np.mean(r_flag))
        r_w_sum = float(np.sum(r_flag))
        if r_w_sum > 1e-6:
            concave_wall_rate = float(np.sum(r_flag * r_conc) / r_w_sum)
            r_norm_arr = r_dist / scale
            r_mean = float(np.sum(r_flag * r_norm_arr) / r_w_sum)
            r_std = float(np.sqrt(max(float(np.sum(r_flag * ((r_norm_arr - r_mean) ** 2)) / r_w_sum), 0.0)))
            r_min = float(np.min(r_norm_arr + 10.0 * (1.0 - r_flag))) * min(wall_hit_rate * 2.0, 1.0)
            r_max = float(np.max(r_flag * r_norm_arr))
            elongation = float(r_max / max(r_min, 1e-4))
            # 对径对称距离和 (Diametral clearance)
            half_k = K // 2
            diam_sums = (r_dist[:half_k] + r_dist[half_k:]) / scale
            w_diam = r_flag[:half_k] * r_flag[half_k:]
            w_diam_sum = float(np.sum(w_diam))
            if w_diam_sum > 1e-6:
                diam_mean = float(np.sum(w_diam * diam_sums) / w_diam_sum)
                d_min = float(np.min(diam_sums + 10.0 * (1.0 - w_diam)))
                d_max = float(np.max(w_diam * diam_sums))
                diam_ratio = float(d_max / max(d_min, 1e-4))
            else:
                diam_mean = 2.0 * r_mean
                diam_ratio = 1.0
        else:
            concave_wall_rate = 0.0
            r_mean, r_std, r_min, r_max = 0.0, 0.0, 0.0, 0.0
            elongation, diam_mean, diam_ratio = 1.0, 0.0, 1.0

        # 径向入射角余弦标准差（整圆孔=0，腰形孔或相交孔>0，连续可微无跳变）
        r_cos_std = float(np.std(r_cos))

        # --- 第二部分 (24..39): 轴向双向穿透与孔底形态探针 (Axial End Visibility & Bottom Probe) ---
        # 从孔轴心以及偏心 0.35*R 处沿 +ax_dir 和 -ax_dir 发射轴向探针
        probe_r = max(ax_data["radius"] * 0.35, 0.02 * scale)
        ax_origins = np.array(
            [
                proj_c,
                proj_c + probe_r * u_rad,
                proj_c - probe_r * u_rad,
                proj_c + probe_r * v_rad,
                proj_c - probe_r * v_rad,
            ],
            dtype=np.float64,
        )
        pos_dirs = np.broadcast_to(ax_dir, (5, 3)).copy()
        neg_dirs = np.broadcast_to(-ax_dir, (5, 3)).copy()

        p_flag, p_dist, p_cos, _, p_fids = intersector.cast_rays_batch(
            ax_origins, pos_dirs, ignore_face_id=face_idx, min_t=1e-3 * scale
        )
        n_flag, n_dist, n_cos, _, n_fids = intersector.cast_rays_batch(
            ax_origins, neg_dirs, ignore_face_id=face_idx, min_t=1e-3 * scale
        )
        if self.trace is not None:
            probes = []
            for kind, origins, dirs, flags, distances, ids in (
                ("radial", rad_origs, rad_dirs, r_flag, r_dist, r_fids),
                ("axial_positive", ax_origins, pos_dirs, p_flag, p_dist, p_fids),
                ("axial_negative", ax_origins, neg_dirs, n_flag, n_dist, n_fids),
            ):
                for origin, direction, hit, distance, fid in zip(origins, dirs, flags, distances, ids):
                    probes.append(dict(kind=kind, origin=origin.tolist(),
                        end=(origin+direction*(float(distance) if hit else scale*.25)).tolist(),
                        hit=bool(hit), hit_face_id=int(fid)))
            self.trace[face_idx]["probe_rays"] = probes

        pos_open_ratio = 1.0 - float(np.mean(p_flag))
        neg_open_ratio = 1.0 - float(np.mean(n_flag))
        is_both_open = min(pos_open_ratio, neg_open_ratio)               # 直通孔=1.0
        is_single_blind = abs(pos_open_ratio - neg_open_ratio)          # 盲孔=1.0

        # 检查被阻挡端的孔底入射角余弦 (平面底 cos=1.0; 118°钻尖锥底 cos=sin(59°)=0.857)
        p_w_sum = float(np.sum(p_flag))
        n_w_sum = float(np.sum(n_flag))
        pos_hit_cos = float(np.sum(p_flag * p_cos) / p_w_sum) if p_w_sum > 1e-6 else 0.0
        neg_hit_cos = float(np.sum(n_flag * n_cos) / n_w_sum) if n_w_sum > 1e-6 else 0.0
        blocked_cos = max(
            pos_hit_cos * (1.0 - pos_open_ratio),
            neg_hit_cos * (1.0 - neg_open_ratio),
        )
        # 中心轴线与偏心环的轴向命中距离差 (钻尖锥底中心比边缘深: delta_d > 0; 平底 delta_d == 0)
        p_all_hit = float(np.prod(p_flag))
        n_all_hit = float(np.prod(n_flag))
        pos_tip_depth_diff = p_all_hit * float(p_dist[0] - np.mean(p_dist[1:])) / scale
        neg_tip_depth_diff = n_all_hit * float(n_dist[0] - np.mean(n_dist[1:])) / scale
        max_tip_diff = max(abs(pos_tip_depth_diff), abs(neg_tip_depth_diff))

        # --- 第三部分 (40..63): 共轴特征链与相交孔拓扑几何指纹 (Coaxial Chain & Cross-Hole Signature) ---
        coax_cyl_radii = []
        coax_cone_angles = []
        coax_cone_r_spans = []
        coax_torus_count = 0
        coax_shoulder_count = 0
        coax_flat_bottom_count = 0
        coax_drill_tip_count = 0
        intersecting_cyl_count = 0
        obround_flat_adj_count = 0
        coax_z_mins = [ax_data["z_min"]]
        coax_z_maxs = [ax_data["z_max"]]

        # 检查当前面片的直接邻接面中是否存在相交孔（轴向不平行但共凹边或正交切割）与腰形孔直壁
        for j_id, e_idx in parsed.face_adj_list[face_idx]:
            j_info = parsed.face_analytical_info[j_id]
            e_info = parsed.edge_info_list[e_idx]
            if j_info["is_concave_rotational"] and j_info["axis_dir"] is not None:
                cos_axes = abs(float(np.dot(ax_dir, j_info["axis_dir"])))
                if cos_axes < 0.90:
                    intersecting_cyl_count += 1
            if j_info["type_id"] == 0 and e_info["convexity_id"] == 2:
                # 与平面通过 Smooth 切边相接 -> 典型腰形孔 (Obround Slot Hole) 半圆柱与平行直壁相切！
                obround_flat_adj_count += 1

        # 遍历全图寻找与当前面片共轴的所有面片
        if ax_data["has_rot_axis"]:
            for j in range(parsed.num_faces):
                j_ax = face_axes_info[j]
                j_info = parsed.face_analytical_info[j]
                if not j_ax["has_rot_axis"]:
                    continue
                cos_align = abs(float(np.dot(ax_dir, j_ax["axis_dir"])))
                if cos_align < self.cos_coax_tol:
                    continue
                # 计算轴线间的垂直距离
                diff_loc = j_ax["axis_loc"] - ax_loc
                perp_vec = diff_loc - np.dot(diff_loc, ax_dir) * ax_dir
                dist_perp = float(np.linalg.norm(perp_vec)) / scale
                if dist_perp > self.coaxial_dist_tol_ratio:
                    continue

                # 记录共轴族成员属性
                if j_info["type_id"] == 1 and j_info["is_concave_rotational"]:  # 凹圆柱面
                    coax_cyl_radii.append(round(float(j_info["radius"]) / scale, 4))
                    coax_z_mins.append(float(np.dot(lrf_list[j].origin, ax_dir)) - 0.5 * j_ax["z_span"])
                    coax_z_maxs.append(float(np.dot(lrf_list[j].origin, ax_dir)) + 0.5 * j_ax["z_span"])
                elif j_info["type_id"] == 2 and j_info["is_concave_rotational"]:  # 凹圆锥面
                    semi_deg = math.degrees(float(j_info["semi_angle_rad"]))
                    coax_cone_angles.append(semi_deg)
                    r_span = abs(float(j_info.get("r_max", 0.0) - j_info.get("r_min", 0.0))) / scale
                    coax_cone_r_spans.append(r_span)
                    # 若圆锥顶点或最小半径趋近于 0 且半锥角在 [45°, 70°] 之间 -> 钻尖锥底 (118°顶角对应半锥角 59°)
                    if float(j_info.get("r_min", 1.0)) < 1e-2 * scale and 40.0 <= semi_deg <= 75.0:
                        coax_drill_tip_count += 1
                    coax_z_mins.append(float(np.dot(lrf_list[j].origin, ax_dir)) - 0.5 * j_ax["z_span"])
                    coax_z_maxs.append(float(np.dot(lrf_list[j].origin, ax_dir)) + 0.5 * j_ax["z_span"])
                elif j_info["type_id"] == 4:  # 圆环面 (孔口圆角 Fillet)
                    coax_torus_count += 1
                elif j_info["type_id"] == 0:  # 共轴平面
                    loop_f = parsed.loop_spectrum_features[j]
                    # 环形台阶底面 (外环凹、有圆形内环)
                    if loop_f[22] > 0.5 or (loop_f[2] > 0.5 and loop_f[4] > 0.7):
                        coax_shoulder_count += 1
                    # 平底盲孔底面 (无内环、外环为闭合凹圆环)
                    elif loop_f[2] < 0.5 and loop_f[10] > 0.5 and loop_f[4] > 0.8:
                        coax_flat_bottom_count += 1

        # 对共轴圆柱半径去重以计算阶梯孔级数 (Distinct Diameter Steps)
        distinct_radii = sorted(set(coax_cyl_radii))
        num_distinct_cyl_steps = len(distinct_radii)
        max_coax_r = max(distinct_radii) if distinct_radii else (ax_data["radius"] / scale)
        min_coax_r = min(distinct_radii) if distinct_radii else (ax_data["radius"] / scale)
        step_radius_ratio = min_coax_r / max(max_coax_r, 1e-6) if distinct_radii else 1.0

        total_coax_depth = (max(coax_z_maxs) - min(coax_z_mins)) / scale
        coax_ld_ratio = total_coax_depth / max(2.0 * max_coax_r, 1e-5)

        mean_cone_semi_deg = float(np.mean(coax_cone_angles)) if coax_cone_angles else 0.0
        max_cone_r_span = float(np.max(coax_cone_r_spans)) if coax_cone_r_spans else 0.0
        # 区分微倒角 (小径向跨度 r_span) 与锥形埋头孔 (大径向跨度 r_span) 与小锥度孔 (半锥角 < 20°)
        is_shallow_taper = 1.0 if (0.5 < mean_cone_semi_deg < 22.0 and num_distinct_cyl_steps == 0) else 0.0
        is_countersink_sig = 1.0 if (
            25.0 <= mean_cone_semi_deg <= 65.0
            and num_distinct_cyl_steps >= 1
            and max_cone_r_span > 0.22 * max(min_coax_r, 1e-4)
            and coax_drill_tip_count == 0
        ) else 0.0
        is_chamfer_sig = 1.0 if (
            (
                25.0 <= mean_cone_semi_deg <= 65.0
                and num_distinct_cyl_steps >= 1
                and 0.0 < max_cone_r_span <= 0.22 * max(min_coax_r, 1e-4)
            )
            or coax_torus_count > 0
        ) else 0.0

        # OV / IV 半球视野统计特征
        ov_hit_rate = float(np.mean(ov_flag))
        iv_hit_rate = float(np.mean(iv_flag))
        ov_w_sum = float(np.sum(ov_flag))
        iv_w_sum = float(np.sum(iv_flag))
        ov_mean_d = float(np.sum(ov_flag * ov_dist) / (ov_w_sum * scale)) if ov_w_sum > 1e-6 else 0.0
        iv_mean_d = float(np.sum(iv_flag * iv_dist) / (iv_w_sum * scale)) if iv_w_sum > 1e-6 else 0.0

        # 填充 64 维探针向量
        probe_vec = np.zeros(64, dtype=np.float64)
        # 0..15: 16 个周向角的归一化径向距离有序谱（采用独立递增排序 Order Statistics 消除对称面平局与相位差）
        norm_r_profile = np.tanh(r_dist / scale)
        if K > 0:
            aligned_r_profile = np.sort(norm_r_profile)
            aligned_r_flags = np.sort(r_flag)
        else:
            aligned_r_profile = np.zeros(16, dtype=np.float64)
            aligned_r_flags = np.zeros(16, dtype=np.float64)

        probe_vec[0:16] = aligned_r_profile[:16]
        probe_vec[16:32] = aligned_r_flags[:16]

        summary_scalars = np.array(
            [
                wall_hit_rate,                               # 32: 径向壁面闭合率
                concave_wall_rate,                           # 33: 径向命中凹壁比例
                r_mean,                                      # 34: 径向平均距离
                r_std,                                       # 35: 径向距离标准差
                r_min,                                       # 36: 径向最小距离
                r_max,                                       # 37: 径向最大距离
                min(elongation, 5.0) / 5.0,                  # 38: 截面长短轴伸长比 (腰形孔>0.3)
                diam_mean,                                   # 39: 对径平均孔径
                min(diam_ratio, 5.0) / 5.0,                  # 40: 对径长短比
                r_cos_std,                                   # 41: 径向入射余弦标准差 (整圆孔=0, 腰形/相交孔>0)
                pos_open_ratio,                              # 42: +轴向穿透开放率
                neg_open_ratio,                              # 43: -轴向穿透开放率
                is_both_open,                                # 44: 双向贯通指示器 (直通孔)
                is_single_blind,                             # 45: 单端盲孔指示器
                blocked_cos,                                 # 46: 盲端底面法向对齐余弦 (平底=1.0, 钻尖=0.86)
                max_tip_diff,                                # 47: 盲端中心与边缘深度差 (钻尖>0, 平底=0)
                min(len(coax_cyl_radii) / 5.0, 1.0),         # 48: 共轴凹柱面总数
                min(num_distinct_cyl_steps / 4.0, 1.0),      # 49: 共轴不同直径柱面级数 (单孔=0.25, 沉头=0.5, 多级>=0.75)
                1.0 if num_distinct_cyl_steps == 2 else 0.0, # 50: 双级阶梯/沉头孔指示器
                1.0 if num_distinct_cyl_steps >= 3 else 0.0, # 51: 多级阶梯孔(>=3级)指示器
                step_radius_ratio,                           # 52: 阶梯最小/最大半径比
                min(len(coax_cone_angles) / 3.0, 1.0),       # 53: 共轴锥面数量
                mean_cone_semi_deg / 90.0,                   # 54: 共轴锥面平均半锥角
                max_cone_r_span,                             # 55: 共轴锥面最大径向跨度
                min(coax_torus_count / 2.0, 1.0),            # 56: 共轴圆环面数量 (孔口圆角)
                min(coax_shoulder_count / 3.0, 1.0),         # 57: 共轴环形台阶面数量
                1.0 if coax_flat_bottom_count > 0 else 0.0,  # 58: 共轴平底盲孔底面存在标志
                1.0 if coax_drill_tip_count > 0 else 0.0,    # 59: 共轴钻尖锥底存在标志
                is_shallow_taper,                            # 60: 锥度孔指示器
                is_countersink_sig,                          # 61: 锥形沉头(埋头)孔指示器
                is_chamfer_sig,                              # 62: 孔口倒角/圆角复合孔指示器
                min(intersecting_cyl_count / 2.0, 1.0)
                + 0.5 * min(obround_flat_adj_count / 2.0, 1.0)
                + 0.1 * (ov_hit_rate + iv_hit_rate + ov_mean_d + iv_mean_d)
                + 0.05 * min(coax_ld_ratio, 5.0),           # 63: 相交孔/腰形孔/总体深径比综合指纹
            ],
            dtype=np.float64,
        )
        probe_vec[32:64] = summary_scalars
        return probe_vec
