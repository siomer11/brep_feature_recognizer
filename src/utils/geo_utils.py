"""底层微分几何与 B-Rep 拓扑计算工具库 (基于 pythonocc-core).

提供严格满足 SO(3) 刚体旋转等变/不变性的几何属性计算：
1. 面片面积、精确三维质心、UV 域安全采样与局部高斯/平均/主曲率计算。
2. 解析曲面 (Plane, Cylinder, Cone, Sphere, Torus) 的精确轴向、半径、锥角及弧度跨度提取。
3. 边曲线几何属性、共边二面角 (Dihedral Angle) 与凹凸性 (Concave/Convex/Smooth/Seam) 精确判定。
4. SO(3) 随机或指定旋转矩阵构造及 TopoDS_Shape 刚体变换工具。
"""

import math
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from OCC.Core.TopoDS import (
    TopoDS_Shape,
    TopoDS_Face,
    TopoDS_Edge,
    TopoDS_Wire,
    topods,
)
from OCC.Core.TopAbs import (
    TopAbs_FACE,
    TopAbs_EDGE,
    TopAbs_WIRE,
    TopAbs_VERTEX,
    TopAbs_REVERSED,
)
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopTools import (
    TopTools_IndexedMapOfShape,
    TopTools_IndexedDataMapOfShapeListOfShape,
)
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepTools import breptools
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve
from OCC.Core.BRepLProp import BRepLProp_SLProps
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GProp import GProp_GProps
from OCC.Core.GeomAbs import (
    GeomAbs_Plane,
    GeomAbs_Cylinder,
    GeomAbs_Cone,
    GeomAbs_Sphere,
    GeomAbs_Torus,
    GeomAbs_BezierSurface,
    GeomAbs_BSplineSurface,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_OffsetSurface,
    GeomAbs_Line,
    GeomAbs_Circle,
    GeomAbs_Ellipse,
    GeomAbs_BSplineCurve,
)
from OCC.Core.gp import gp_Pnt, gp_Vec, gp_Dir, gp_Trsf, gp_Ax1
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.Precision import precision
from OCC.Core.gp import gp_Pnt2d
from OCC.Core.TopAbs import TopAbs_IN, TopAbs_ON


SURFACE_TYPE_MAP: Dict[int, int] = {
    GeomAbs_Plane: 0,
    GeomAbs_Cylinder: 1,
    GeomAbs_Cone: 2,
    GeomAbs_Sphere: 3,
    GeomAbs_Torus: 4,
    GeomAbs_BSplineSurface: 5,
    GeomAbs_BezierSurface: 6,
    GeomAbs_SurfaceOfRevolution: 7,
    GeomAbs_SurfaceOfExtrusion: 8,
    GeomAbs_OffsetSurface: 9,
}
NUM_SURFACE_TYPES = 10


def gp_pnt_to_np(pt: gp_Pnt) -> np.ndarray:
    """将 gp_Pnt 转换为 float64 numpy 向量."""
    return np.array([pt.X(), pt.Y(), pt.Z()], dtype=np.float64)


def gp_vec_to_np(vec: gp_Vec) -> np.ndarray:
    """将 gp_Vec 转换为 float64 numpy 向量."""
    return np.array([vec.X(), vec.Y(), vec.Z()], dtype=np.float64)


def gp_dir_to_np(d: gp_Dir) -> np.ndarray:
    """将 gp_Dir 转换为 float64 单位 numpy 向量."""
    v = np.array([d.X(), d.Y(), d.Z()], dtype=np.float64)
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)


def safe_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """安全归一化向量."""
    norm = float(np.linalg.norm(v))
    if norm < eps:
        return np.zeros_like(v, dtype=np.float64)
    return (v / norm).astype(np.float64)


def _bounded_uv_interval(lower: float, upper: float) -> tuple[float, float]:
    lower_valid = math.isfinite(lower) and not precision.IsInfinite(lower)
    upper_valid = math.isfinite(upper) and not precision.IsInfinite(upper)
    if lower_valid and upper_valid:
        lower, upper = min(lower, upper), max(lower, upper)
        if upper - lower < 1e-9:
            upper = lower + max(1.0, math.ulp(lower))
        return lower, upper
    if lower_valid:
        return lower, max(1e4, lower + max(1.0, math.ulp(lower)))
    if upper_valid:
        return min(-1e4, upper - max(1.0, math.ulp(upper))), upper
    return -1e4, 1e4


def get_face_uv_bounds(face: TopoDS_Face) -> Tuple[float, float, float, float]:
    """获取有限的 UV 采样范围，保留有效裁剪边界的参数偏移。"""
    umin, umax, vmin, vmax = breptools.UVBounds(face)
    # Imported analytic surfaces can have large parameter offsets and short trims.
    return (*_bounded_uv_interval(umin, umax), *_bounded_uv_interval(vmin, vmax))


def eval_face_point_and_normal(
    face: TopoDS_Face,
    surf: BRepAdaptor_Surface,
    u: float,
    v: float,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """在指定 (u, v) 处计算三维坐标、朝外法向量、高斯曲率 K、平均曲率 H 及主曲率 (k1, k2).

    注意：所有曲率带符号修正，当面片方向为 TopAbs_REVERSED 时：
    外法向取反，平均曲率 H 与主曲率取反（使得凹面恒具有一致的曲率符号：凹孔壁法向指向孔轴心）。
    """
    props = BRepLProp_SLProps(surf, u, v, 2, 1e-7)
    pt = gp_pnt_to_np(props.Value())
    is_reversed = face.Orientation() == TopAbs_REVERSED
    sign = -1.0 if is_reversed else 1.0

    if props.IsNormalDefined():
        n_dir = props.Normal()
        normal = gp_dir_to_np(n_dir) * sign
    else:
        normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    surf_type = surf.GetType()
    if surf_type == GeomAbs_Plane:
        return pt, normal, 0.0, 0.0, 0.0, 0.0

    if props.IsCurvatureDefined():
        k_gauss = float(props.GaussianCurvature())
        h_mean = float(props.MeanCurvature()) * sign
        k1 = float(props.MaxCurvature()) * sign
        k2 = float(props.MinCurvature()) * sign
        if k1 < k2:
            k1, k2 = k2, k1
        # 裁剪极端奇异值 (如圆锥顶点附近)
        k_gauss = float(np.clip(k_gauss, -100.0, 100.0))
        h_mean = float(np.clip(h_mean, -100.0, 100.0))
        k1 = float(np.clip(k1, -100.0, 100.0))
        k2 = float(np.clip(k2, -100.0, 100.0))
    else:
        k_gauss, h_mean, k1, k2 = 0.0, 0.0, 0.0, 0.0

    return pt, normal, k_gauss, h_mean, k1, k2


def compute_face_area_and_centroid(face: TopoDS_Face) -> Tuple[float, np.ndarray]:
    """计算面片精确面积与三维质心（基于 BRepGProp 高精度积分）."""
    sprops = GProp_GProps()
    brepgprop.SurfaceProperties(face, sprops, 1e-6)
    area = max(float(sprops.Mass()), 1e-8)
    centre = gp_pnt_to_np(sprops.CentreOfMass())
    return area, centre


def compute_wire_length_and_centroid(wire: TopoDS_Wire) -> Tuple[float, np.ndarray]:
    """计算边界环 Wire 的精确周长与三维线质心（严格 SO(3) 等变）."""
    lprops = GProp_GProps()
    brepgprop.LinearProperties(wire, lprops)
    length = max(float(lprops.Mass()), 1e-8)
    centre = gp_pnt_to_np(lprops.CentreOfMass())
    return length, centre


def extract_analytical_surface_info(face: TopoDS_Face) -> Dict[str, Any]:
    """提取面片的解析几何参数（轴线、基点、半径、半锥角、圆周角跨度、凹凸性）."""
    surf = BRepAdaptor_Surface(face, True)
    surf_type = surf.GetType()
    type_id = SURFACE_TYPE_MAP.get(surf_type, 9)
    is_reversed = face.Orientation() == TopAbs_REVERSED
    umin, umax, vmin, vmax = get_face_uv_bounds(face)

    info: Dict[str, Any] = {
        "surf_type": surf_type,
        "type_id": type_id,
        "is_reversed": is_reversed,
        "has_axis": False,
        "axis_dir": None,       # np.ndarray (3,)
        "axis_loc": None,       # np.ndarray (3,)
        "radius": 0.0,
        "minor_radius": 0.0,
        "semi_angle_rad": 0.0,
        "u_span": float(umax - umin),
        "v_span": float(vmax - vmin),
        "angular_span_rad": 0.0,
        "is_concave_rotational": False,
    }

    if surf_type == GeomAbs_Plane:
        pln = surf.Plane()
        n = gp_dir_to_np(pln.Axis().Direction())
        if is_reversed:
            n = -n
        info["axis_dir"] = n
        info["axis_loc"] = gp_pnt_to_np(pln.Location())

    elif surf_type == GeomAbs_Cylinder:
        cyl = surf.Cylinder()
        info["has_axis"] = True
        info["axis_dir"] = gp_dir_to_np(cyl.Axis().Direction())
        info["axis_loc"] = gp_pnt_to_np(cyl.Location())
        info["radius"] = float(cyl.Radius())
        info["angular_span_rad"] = float(min(abs(umax - umin), 2.0 * math.pi))
        # 在 OpenCASCADE 中，圆柱默认法向背离轴线向外；当 Orientation == TopAbs_REVERSED 时，法向指向轴线内部（即内孔凹柱面！）
        info["is_concave_rotational"] = bool(is_reversed)

    elif surf_type == GeomAbs_Cone:
        cone = surf.Cone()
        info["has_axis"] = True
        axis_dir = gp_dir_to_np(cone.Axis().Direction())
        semi_angle = float(cone.SemiAngle())
        # 确保 axis_dir 沿圆锥张开或收缩的一致几何方向（指向顶点到开口方向）
        if semi_angle < 0:
            axis_dir = -axis_dir
            semi_angle = abs(semi_angle)
        info["axis_dir"] = axis_dir
        info["axis_loc"] = gp_pnt_to_np(cone.Apex())
        # 取 UV 中点处的截面半径作为代表半径，同时记录两端半径
        u_mid = 0.5 * (umin + umax)
        v_mid = 0.5 * (vmin + vmax)
        pt_mid = gp_pnt_to_np(surf.Value(u_mid, v_mid))
        vec_mid = pt_mid - info["axis_loc"]
        proj = np.dot(vec_mid, axis_dir) * axis_dir
        r_mid = float(np.linalg.norm(vec_mid - proj))
        pt_vmin = gp_pnt_to_np(surf.Value(u_mid, vmin))
        pt_vmax = gp_pnt_to_np(surf.Value(u_mid, vmax))
        r_vmin = float(np.linalg.norm((pt_vmin - info["axis_loc"]) - np.dot(pt_vmin - info["axis_loc"], axis_dir) * axis_dir))
        r_vmax = float(np.linalg.norm((pt_vmax - info["axis_loc"]) - np.dot(pt_vmax - info["axis_loc"], axis_dir) * axis_dir))
        info["radius"] = r_mid
        info["r_min"] = min(r_vmin, r_vmax)
        info["r_max"] = max(r_vmin, r_vmax)
        info["semi_angle_rad"] = semi_angle
        info["angular_span_rad"] = float(min(abs(umax - umin), 2.0 * math.pi))
        info["is_concave_rotational"] = bool(is_reversed)

    elif surf_type == GeomAbs_Torus:
        torus = surf.Torus()
        info["has_axis"] = True
        info["axis_dir"] = gp_dir_to_np(torus.Axis().Direction())
        info["axis_loc"] = gp_pnt_to_np(torus.Location())
        info["radius"] = float(torus.MajorRadius())
        info["minor_radius"] = float(torus.MinorRadius())
        info["angular_span_rad"] = float(min(abs(umax - umin), 2.0 * math.pi))
        info["is_concave_rotational"] = bool(is_reversed)

    elif surf_type == GeomAbs_Sphere:
        sph = surf.Sphere()
        info["axis_loc"] = gp_pnt_to_np(sph.Location())
        info["radius"] = float(sph.Radius())
        info["is_concave_rotational"] = bool(is_reversed)

    return info


def extract_edge_curve_info(edge: TopoDS_Edge) -> Dict[str, Any]:
    """提取边曲线的类型、长度、中点、切向以及圆弧半径/圆心信息."""
    lprops = GProp_GProps()
    brepgprop.LinearProperties(edge, lprops)
    length = max(float(lprops.Mass()), 1e-8)

    adaptor = BRepAdaptor_Curve(edge)
    c_type = adaptor.GetType()
    first_p = float(adaptor.FirstParameter())
    last_p = float(adaptor.LastParameter())
    mid_p = 0.5 * (first_p + last_p)

    mid_pnt = gp_Pnt()
    tangent_vec = gp_Vec()
    adaptor.D1(mid_p, mid_pnt, tangent_vec)
    mid_xyz = gp_pnt_to_np(mid_pnt)
    tan_xyz = safe_normalize(gp_vec_to_np(tangent_vec))
    if edge.Orientation() == TopAbs_REVERSED:
        tan_xyz = -tan_xyz

    curve_type_id = 3  # other/bspline
    radius = 0.0
    center = None
    circle_axis = None
    is_closed_circle = False

    if c_type == GeomAbs_Line:
        curve_type_id = 0
    elif c_type == GeomAbs_Circle:
        curve_type_id = 1
        circ = adaptor.Circle()
        radius = float(circ.Radius())
        center = gp_pnt_to_np(circ.Location())
        circle_axis = gp_dir_to_np(circ.Axis().Direction())
        span = abs(last_p - first_p)
        is_closed_circle = span >= (2.0 * math.pi - 1e-2)
    elif c_type == GeomAbs_Ellipse:
        curve_type_id = 2
        elips = adaptor.Ellipse()
        radius = float(elips.MajorRadius())
        center = gp_pnt_to_np(elips.Location())
        circle_axis = gp_dir_to_np(elips.Axis().Direction())
    elif c_type == GeomAbs_BSplineCurve:
        curve_type_id = 3

    return {
        "curve_type_id": curve_type_id,
        "length": length,
        "mid_xyz": mid_xyz,
        "tangent": tan_xyz,
        "first_p": first_p,
        "last_p": last_p,
        "radius": radius,
        "center": center,
        "circle_axis": circle_axis,
        "is_closed_circle": is_closed_circle,
    }


def compute_edge_dihedral_and_convexity(
    edge: TopoDS_Edge,
    face1: TopoDS_Face,
    face2: TopoDS_Face,
) -> Tuple[float, str, int]:
    """计算两相邻面在共边中点处的二面角与凹凸性 (Concave=0, Convex=1, Smooth=2, Seam=3).

    采用完全几何与旋转不变的判定准则：
    在共边中点 P_e 处，分别计算 face1 和 face2 的朝外单位法向量 n1, n2，
    以及各自在切平面上背离共边指向面片内部的方向向量 v_in1, v_in2。
    - 若 n1 与 n2 夹角 < 2°，则为 Smooth (或同面缝合边 Seam)。
    - 考察从面1内点向面2内点跨越共边的方向 (v_in2 - v_in1) 与 (n1 + n2) 的内积，
      或者等效地考察 (c2 - P_e) · n1 + (c1 - P_e) · n2：
      当相邻面位于彼此法向正半空间（即两面朝向相对，如盲孔底面与侧壁、槽侧壁与底面），
      满足 ((pt_in2 - P_e) · n1 + (pt_in1 - P_e) · n2) > 0，此时为【凹边 Concave】；
      反之两面背向张开（如外边界棱边、孔口外棱边），则为【凸边 Convex】。
    """
    if face1.IsSame(face2):
        return math.pi, "seam", 3

    adaptor = BRepAdaptor_Curve(edge)
    mid_s = 0.5 * (adaptor.FirstParameter() + adaptor.LastParameter())
    p_edge = gp_pnt_to_np(adaptor.Value(mid_s))

    def _get_face_normal_and_inward_probe(face: TopoDS_Face) -> Tuple[np.ndarray, np.ndarray]:
        surf = BRepAdaptor_Surface(face, True)
        curve_2d_handle, f_par, l_par = BRep_Tool.CurveOnSurface(edge, face)
        if curve_2d_handle is not None:
            s_mid = 0.5 * (f_par + l_par)
            p2d = curve_2d_handle.Value(s_mid)
            u_e, v_e = float(p2d.X()), float(p2d.Y())
        else:
            umin, umax, vmin, vmax = get_face_uv_bounds(face)
            u_e, v_e = 0.5 * (umin + umax), 0.5 * (vmin + vmax)

        _, n_vec, _, _, _, _ = eval_face_point_and_normal(face, surf, u_e, v_e)
        # 构造从共边中点指向面片内部的小步偏移方向
        umin, umax, vmin, vmax = get_face_uv_bounds(face)
        u_c, v_c = 0.5 * (umin + umax), 0.5 * (vmin + vmax)
        u_in = u_e + 0.15 * (u_c - u_e)
        v_in = v_e + 0.15 * (v_c - v_e)
        p_in = gp_pnt_to_np(surf.Value(u_in, v_in))
        if np.linalg.norm(p_in - p_edge) < 1e-5:
            _, p_in = compute_face_area_and_centroid(face)
        inward_dir = safe_normalize(p_in - p_edge)
        return n_vec, inward_dir

    n1, in1 = _get_face_normal_and_inward_probe(face1)
    n2, in2 = _get_face_normal_and_inward_probe(face2)

    cos_n = float(np.clip(np.dot(n1, n2), -1.0, 1.0))
    angle_between_normals = math.acos(cos_n)

    if angle_between_normals < math.radians(2.5):
        return math.pi, "smooth", 2

    # 精确凹凸性评分：若面2的内部点在面1的外法向正侧 (in2 · n1 > 0) 且 in1 · n2 > 0，则为凹边 (Concave)
    concavity_score = float(np.dot(in2, n1) + np.dot(in1, n2))
    if concavity_score > 1e-3:
        # 凹边：内角 < pi
        dihedral_angle = math.pi - angle_between_normals
        return dihedral_angle, "concave", 0
    elif concavity_score < -1e-3:
        # 凸边：内角 > pi
        dihedral_angle = math.pi + angle_between_normals
        return dihedral_angle, "convex", 1
    else:
        return math.pi, "smooth", 2


def random_so3_rotation_matrix(seed: Optional[int] = None) -> np.ndarray:
    """使用均匀单位四元数生成随机 SO(3) 正交旋转矩阵 (det(R) = +1)."""
    rng = np.random.default_rng(seed)
    u1, u2, u3 = rng.random(3)
    q = np.array(
        [
            math.sqrt(1.0 - u1) * math.sin(2.0 * math.pi * u2),
            math.sqrt(1.0 - u1) * math.cos(2.0 * math.pi * u2),
            math.sqrt(u1) * math.sin(2.0 * math.pi * u3),
            math.sqrt(u1) * math.cos(2.0 * math.pi * u3),
        ],
        dtype=np.float64,
    )
    x, y, z, w = q
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    return R


def apply_so3_transform_to_shape(
    shape: TopoDS_Shape,
    R: np.ndarray,
    translation: Optional[np.ndarray] = None,
) -> TopoDS_Shape:
    """对 TopoDS_Shape 施加精确的 SO(3)/SE(3) 刚体变换 (通过 gp_Trsf)."""
    if translation is None:
        translation = np.zeros(3, dtype=np.float64)
    trsf = gp_Trsf()
    trsf.SetValues(
        float(R[0, 0]), float(R[0, 1]), float(R[0, 2]), float(translation[0]),
        float(R[1, 0]), float(R[1, 1]), float(R[1, 2]), float(translation[1]),
        float(R[2, 0]), float(R[2, 1]), float(R[2, 2]), float(translation[2]),
    )
    transformer = BRepBuilderAPI_Transform(shape, trsf, True)
    return transformer.Shape()
