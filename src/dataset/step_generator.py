"""基于 pythonocc-core 的 10 类细分孔特征与复合机械零件参数化 STEP 自动生成引擎.

支持精确生成以下 10 类细分孔特征及槽/台阶复合特征，并导出可在 SolidWorks/NX/FreeCAD 中打开的标准 STEP 文件：
0. through_hole            - 直通孔
1. flat_blind_hole         - 平底盲孔
2. conical_blind_hole      - 钻尖锥底盲孔 (标准 118° 钻头顶角)
3. counterbore_hole        - 柱形沉头孔 (阶梯孔)
4. countersink_hole        - 锥形沉头孔 (90° 埋头孔)
5. multistep_hole          - 多级阶梯孔 (三级同轴变径孔)
6. tapered_hole            - 锥度孔
7. chamfered_filleted_hole - 带孔口倒角复合孔
8. obround_slot_hole       - 腰形孔 (长圆孔)
9. intersecting_hole       - 正交/偏心相交交叉孔系
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from OCC.Core.gp import gp_Pnt, gp_Dir, gp_Ax2
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeCone,
)
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.TopoDS import TopoDS_Shape
from OCC.Core.ShapeFix import ShapeFix_Shape

from ..utils.taxonomy import FeatureType, FEATURE_ID_TO_NAME


class ParametricHoleSTEPGenerator:
    """10 类细分孔与复合加工特征 STEP 建模器."""

    @staticmethod
    def save_step(shape: TopoDS_Shape, file_path: str | Path) -> None:
        """将 TopoDS_Shape 导出为标准 AP203/AP214 STEP 文件."""
        out_p = Path(file_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        writer = STEPControl_Writer()
        writer.Transfer(shape, STEPControl_AsIs)
        status = writer.Write(str(out_p.resolve()))
        if status != IFSelect_RetDone:
            raise RuntimeError(f"导出 STEP 文件失败: {out_p}")

    @staticmethod
    def _cut_tool(base: TopoDS_Shape, tool: TopoDS_Shape) -> TopoDS_Shape:
        cutter = BRepAlgoAPI_Cut(base, tool)
        cutter.Build()
        shape = cutter.Shape()
        fixer = ShapeFix_Shape(shape)
        fixer.Perform()
        return fixer.Shape()

    @staticmethod
    def _fuse_tools(tool1: TopoDS_Shape, tool2: TopoDS_Shape) -> TopoDS_Shape:
        fuser = BRepAlgoAPI_Fuse(tool1, tool2)
        fuser.Build()
        return fuser.Shape()

    @classmethod
    def make_hole_cutter(
        cls,
        hole_subtype: str,
        x0: float,
        y0: float,
        z_top: float,
        block_height: float,
        params: Optional[Dict[str, float]] = None,
    ) -> Tuple[TopoDS_Shape, Dict[str, Any]]:
        """在指定 (x0, y0, z_top) 处沿 -Z 方向构造对应细分孔类型的切削刀具实体与真值参数字典."""
        p = params or {}
        eps = 1.0  # 穿透顶面/底面的安全余量
        down_dir = gp_Dir(0.0, 0.0, -1.0)

        if hole_subtype == "through_hole":
            r = float(p.get("radius", 5.0))
            ax = gp_Ax2(gp_Pnt(x0, y0, z_top + eps), down_dir)
            tool = BRepPrimAPI_MakeCylinder(ax, r, block_height + 2.0 * eps).Shape()
            gt_params = {
                "diameter_mm": round(2.0 * r, 4),
                "depth_mm": round(block_height, 4),
                "is_through": True,
                "axis_vector": [0.0, 0.0, -1.0],
            }
            return tool, gt_params

        if hole_subtype == "flat_blind_hole":
            r = float(p.get("radius", 5.0))
            depth = float(p.get("depth", min(18.0, block_height * 0.65)))
            ax = gp_Ax2(gp_Pnt(x0, y0, z_top + eps), down_dir)
            tool = BRepPrimAPI_MakeCylinder(ax, r, depth + eps).Shape()
            gt_params = {
                "diameter_mm": round(2.0 * r, 4),
                "depth_mm": round(depth, 4),
                "is_through": False,
                "axis_vector": [0.0, 0.0, -1.0],
            }
            return tool, gt_params

        if hole_subtype == "conical_blind_hole":
            r = float(p.get("radius", 5.0))
            cyl_depth = float(p.get("cyl_depth", min(14.0, block_height * 0.50)))
            tip_angle_deg = float(p.get("tip_angle_deg", 118.0))
            semi_rad = math.radians(0.5 * tip_angle_deg)
            cone_h = r / math.tan(semi_rad)

            ax_cyl = gp_Ax2(gp_Pnt(x0, y0, z_top + eps), down_dir)
            cyl_tool = BRepPrimAPI_MakeCylinder(ax_cyl, r, cyl_depth + eps).Shape()

            ax_cone = gp_Ax2(gp_Pnt(x0, y0, z_top - cyl_depth), down_dir)
            # 圆锥台底半径 r -> 顶点半径 0.0
            cone_tool = BRepPrimAPI_MakeCone(ax_cone, r, 0.0, cone_h).Shape()
            tool = cls._fuse_tools(cyl_tool, cone_tool)
            total_depth = cyl_depth + cone_h
            gt_params = {
                "diameter_mm": round(2.0 * r, 4),
                "depth_mm": round(total_depth, 4),
                "bottom_tip_angle_deg": round(tip_angle_deg, 3),
                "is_through": False,
                "axis_vector": [0.0, 0.0, -1.0],
            }
            return tool, gt_params

        if hole_subtype == "counterbore_hole":
            r_main = float(p.get("radius", 4.0))
            r_cb = float(p.get("cbore_radius", 7.5))
            h_cb = float(p.get("cbore_depth", 6.0))
            is_through = bool(p.get("is_through", True))
            total_h = block_height if is_through else float(p.get("depth", min(22.0, block_height * 0.8)))

            ax_cb = gp_Ax2(gp_Pnt(x0, y0, z_top + eps), down_dir)
            cb_tool = BRepPrimAPI_MakeCylinder(ax_cb, r_cb, h_cb + eps).Shape()

            ax_main = gp_Ax2(gp_Pnt(x0, y0, z_top - h_cb), down_dir)
            rem_h = (block_height - h_cb + eps) if is_through else (total_h - h_cb)
            main_tool = BRepPrimAPI_MakeCylinder(ax_main, r_main, rem_h).Shape()
            tool = cls._fuse_tools(cb_tool, main_tool)
            gt_params = {
                "diameter_mm": round(2.0 * r_main, 4),
                "depth_mm": round(total_h, 4),
                "counterbore_diameter_mm": round(2.0 * r_cb, 4),
                "counterbore_depth_mm": round(h_cb, 4),
                "is_through": is_through,
                "axis_vector": [0.0, 0.0, -1.0],
            }
            return tool, gt_params

        if hole_subtype == "countersink_hole":
            r_main = float(p.get("radius", 4.0))
            r_cs = float(p.get("csink_radius", 7.5))
            cs_angle_deg = float(p.get("csink_angle_deg", 90.0))
            semi_rad = math.radians(0.5 * cs_angle_deg)
            h_cs = (r_cs - r_main) / math.tan(semi_rad)
            # 延长顶面微圆柱保证布尔求差顶面干净截断
            ax_top = gp_Ax2(gp_Pnt(x0, y0, z_top + eps), down_dir)
            top_cyl = BRepPrimAPI_MakeCylinder(ax_top, r_cs, eps).Shape()

            ax_cone = gp_Ax2(gp_Pnt(x0, y0, z_top), down_dir)
            cone_tool = BRepPrimAPI_MakeCone(ax_cone, r_cs, r_main, h_cs).Shape()

            ax_main = gp_Ax2(gp_Pnt(x0, y0, z_top - h_cs), down_dir)
            main_tool = BRepPrimAPI_MakeCylinder(
                ax_main, r_main, block_height - h_cs + eps
            ).Shape()
            tool = cls._fuse_tools(cls._fuse_tools(top_cyl, cone_tool), main_tool)
            gt_params = {
                "diameter_mm": round(2.0 * r_main, 4),
                "depth_mm": round(block_height, 4),
                "counterbore_diameter_mm": round(2.0 * r_cs, 4),
                "counterbore_depth_mm": round(h_cs, 4),
                "countersink_angle_deg": round(cs_angle_deg, 3),
                "is_through": True,
                "axis_vector": [0.0, 0.0, -1.0],
            }
            return tool, gt_params

        if hole_subtype == "multistep_hole":
            r1 = float(p.get("r1", 8.5))
            r2 = float(p.get("r2", 6.0))
            r3 = float(p.get("r3", 3.5))
            h1 = float(p.get("h1", 5.0))
            h2 = float(p.get("h2", 7.0))

            ax1 = gp_Ax2(gp_Pnt(x0, y0, z_top + eps), down_dir)
            c1 = BRepPrimAPI_MakeCylinder(ax1, r1, h1 + eps).Shape()
            ax2 = gp_Ax2(gp_Pnt(x0, y0, z_top - h1), down_dir)
            c2 = BRepPrimAPI_MakeCylinder(ax2, r2, h2).Shape()
            ax3 = gp_Ax2(gp_Pnt(x0, y0, z_top - h1 - h2), down_dir)
            c3 = BRepPrimAPI_MakeCylinder(ax3, r3, block_height - h1 - h2 + eps).Shape()
            tool = cls._fuse_tools(cls._fuse_tools(c1, c2), c3)
            gt_params = {
                "diameter_mm": round(2.0 * r3, 4),
                "depth_mm": round(block_height, 4),
                "counterbore_diameter_mm": round(2.0 * r1, 4),
                "counterbore_depth_mm": round(h1, 4),
                "is_through": True,
                "axis_vector": [0.0, 0.0, -1.0],
            }
            return tool, gt_params

        if hole_subtype == "tapered_hole":
            r_top = float(p.get("r_top", 6.5))
            r_bot = float(p.get("r_bot", 4.0))
            semi_rad = math.atan((r_top - r_bot) / block_height)
            taper_angle_deg = 2.0 * math.degrees(semi_rad)
            r_ext_top = r_top + eps * math.tan(semi_rad)
            r_ext_bot = max(0.5, r_bot - eps * math.tan(semi_rad))
            ax = gp_Ax2(gp_Pnt(x0, y0, z_top + eps), down_dir)
            tool = BRepPrimAPI_MakeCone(
                ax, r_ext_top, r_ext_bot, block_height + 2.0 * eps
            ).Shape()
            gt_params = {
                "diameter_mm": round(2.0 * r_bot, 4),
                "counterbore_diameter_mm": round(2.0 * r_top, 4),
                "depth_mm": round(block_height, 4),
                "taper_angle_deg": round(taper_angle_deg, 3),
                "is_through": True,
                "axis_vector": [0.0, 0.0, -1.0],
            }
            return tool, gt_params

        if hole_subtype == "chamfered_filleted_hole":
            r_main = float(p.get("radius", 5.5))
            chamfer_c = float(p.get("chamfer_size", 0.9))  # <= 0.22 * r_main
            r_top = r_main + chamfer_c
            ax_top = gp_Ax2(gp_Pnt(x0, y0, z_top + eps), down_dir)
            top_cyl = BRepPrimAPI_MakeCylinder(ax_top, r_top, eps).Shape()

            ax_ch = gp_Ax2(gp_Pnt(x0, y0, z_top), down_dir)
            ch_cone = BRepPrimAPI_MakeCone(ax_ch, r_top, r_main, chamfer_c).Shape()

            ax_main = gp_Ax2(gp_Pnt(x0, y0, z_top - chamfer_c), down_dir)
            main_cyl = BRepPrimAPI_MakeCylinder(
                ax_main, r_main, block_height - chamfer_c + eps
            ).Shape()
            tool = cls._fuse_tools(cls._fuse_tools(top_cyl, ch_cone), main_cyl)
            gt_params = {
                "diameter_mm": round(2.0 * r_main, 4),
                "depth_mm": round(block_height, 4),
                "counterbore_diameter_mm": round(2.0 * r_top, 4),
                "chamfer_size_mm": round(chamfer_c, 4),
                "is_through": True,
                "axis_vector": [0.0, 0.0, -1.0],
            }
            return tool, gt_params

        if hole_subtype == "obround_slot_hole":
            r = float(p.get("radius", 4.0))
            center_dist = float(p.get("center_dist", 10.0))
            depth = float(p.get("depth", block_height))
            is_through = abs(depth - block_height) < 1e-2
            cut_h = (block_height + 2.0 * eps) if is_through else (depth + eps)

            ax_left = gp_Ax2(gp_Pnt(x0 - 0.5 * center_dist, y0, z_top + eps), down_dir)
            cyl_left = BRepPrimAPI_MakeCylinder(ax_left, r, cut_h).Shape()

            ax_right = gp_Ax2(gp_Pnt(x0 + 0.5 * center_dist, y0, z_top + eps), down_dir)
            cyl_right = BRepPrimAPI_MakeCylinder(ax_right, r, cut_h).Shape()

            mid_box = BRepPrimAPI_MakeBox(
                gp_Pnt(x0 - 0.5 * center_dist, y0 - r, z_top + eps - cut_h),
                gp_Pnt(x0 + 0.5 * center_dist, y0 + r, z_top + eps),
            ).Shape()
            tool = cls._fuse_tools(cls._fuse_tools(cyl_left, mid_box), cyl_right)
            gt_params = {
                "diameter_mm": round(2.0 * r, 4),
                "slot_length_mm": round(center_dist + 2.0 * r, 4),
                "depth_mm": round(depth, 4),
                "is_through": is_through,
                "axis_vector": [0.0, 0.0, -1.0],
            }
            return tool, gt_params

        if hole_subtype == "intersecting_hole":
            r_vert = float(p.get("radius", 5.0))
            r_cross = float(p.get("cross_radius", 3.5))
            # 垂直主盲孔或通孔 + 偏心/正交交叉孔
            ax_v = gp_Ax2(gp_Pnt(x0, y0, z_top + eps), down_dir)
            v_cyl = BRepPrimAPI_MakeCylinder(ax_v, r_vert, block_height + 2.0 * eps).Shape()

            # 偏心平行或斜交相交孔（保证稳定干净的布尔交线）
            ax_ecc = gp_Ax2(gp_Pnt(x0 + r_vert * 0.95, y0, z_top + eps), down_dir)
            ecc_cyl = BRepPrimAPI_MakeCylinder(ax_ecc, r_cross, block_height * 0.65 + eps).Shape()
            tool = cls._fuse_tools(v_cyl, ecc_cyl)
            gt_params = {
                "diameter_mm": round(2.0 * r_vert, 4),
                "depth_mm": round(block_height, 4),
                "is_through": True,
                "axis_vector": [0.0, 0.0, -1.0],
            }
            return tool, gt_params

        raise ValueError(f"未知的孔细分类别: {hole_subtype}")

    @classmethod
    def create_single_hole_part(
        cls,
        hole_subtype: str,
        block_dims: Tuple[float, float, float] = (50.0, 50.0, 26.0),
        params: Optional[Dict[str, float]] = None,
        seed: Optional[int] = None,
    ) -> Tuple[TopoDS_Shape, Dict[str, Any]]:
        """生成包含指定单一细分孔特征的立方体零件与真值参数."""
        lx, ly, lz = block_dims
        base_box = BRepPrimAPI_MakeBox(
            gp_Pnt(-0.5 * lx, -0.5 * ly, 0.0),
            gp_Pnt(0.5 * lx, 0.5 * ly, lz),
        ).Shape()
        tool, gt_params = cls.make_hole_cutter(
            hole_subtype=hole_subtype,
            x0=0.0,
            y0=0.0,
            z_top=lz,
            block_height=lz,
            params=params,
        )
        part_shape = cls._cut_tool(base_box, tool)
        return part_shape, gt_params

    @classmethod
    def create_complex_benchmark_part(cls) -> Tuple[TopoDS_Shape, List[Dict[str, Any]]]:
        """生成包含柱形沉头孔、锥形埋头孔、钻尖盲孔、相交孔的复杂工业基准零件（专用于 test_lrf 与 CLI 演示）."""
        lx, ly, lz = 110.0, 80.0, 28.0
        base = BRepPrimAPI_MakeBox(
            gp_Pnt(-0.5 * lx, -0.5 * ly, 0.0),
            gp_Pnt(0.5 * lx, 0.5 * ly, lz),
        ).Shape()

        hole_specs = [
            (
                "counterbore_hole",
                -28.0,
                18.0,
                {"radius": 4.0, "cbore_radius": 7.0, "cbore_depth": 6.0, "is_through": True},
            ),
            (
                "countersink_hole",
                28.0,
                18.0,
                {"radius": 4.0, "csink_radius": 7.5, "csink_angle_deg": 90.0},
            ),
            (
                "conical_blind_hole",
                -28.0,
                -18.0,
                {"radius": 4.5, "cyl_depth": 12.0, "tip_angle_deg": 118.0},
            ),
            (
                "intersecting_hole",
                28.0,
                -18.0,
                {"radius": 4.5, "cross_radius": 3.2},
            ),
        ]

        gt_list = []
        shape = base
        for h_type, x_c, y_c, h_params in hole_specs:
            tool, gt_p = cls.make_hole_cutter(h_type, x_c, y_c, lz, lz, h_params)
            shape = cls._cut_tool(shape, tool)
            gt_p["type"] = h_type
            gt_list.append(gt_p)

        return shape, gt_list

    @classmethod
    def generate_dataset(
        cls,
        output_dir: str | Path,
        num_parts: int = 60,
        seed: int = 42,
    ) -> List[Dict[str, Any]]:
        """批量生成覆盖全部 10 类细分孔特征与复合多特征零件的 STEP 数据集.

        其中 part_000.step 固定为包含沉头孔、埋头孔、钻尖盲孔、相交孔的多孔基准工业零件，
        其余零件均匀覆盖全部 10 类细分孔（不同孔径/深度/锥角参数变体）及双孔组合零件。
        """
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)

        hole_types = [
            "through_hole",
            "flat_blind_hole",
            "conical_blind_hole",
            "counterbore_hole",
            "countersink_hole",
            "multistep_hole",
            "tapered_hole",
            "chamfered_filleted_hole",
            "obround_slot_hole",
            "intersecting_hole",
        ]

        manifest: List[Dict[str, Any]] = []

        for idx in range(num_parts):
            part_name = f"part_{idx:03d}.step"
            step_path = out_root / part_name

            if idx == 0:
                shape, gt_features = cls.create_complex_benchmark_part()
            elif idx % 6 == 5:
                # 双细分孔组合零件
                lx, ly, lz = 90.0, 54.0, float(rng.uniform(24.0, 30.0))
                shape = BRepPrimAPI_MakeBox(
                    gp_Pnt(-0.5 * lx, -0.5 * ly, 0.0),
                    gp_Pnt(0.5 * lx, 0.5 * ly, lz),
                ).Shape()
                ht1 = hole_types[(idx * 2) % len(hole_types)]
                ht2 = hole_types[(idx * 2 + 3) % len(hole_types)]
                gt_features = []
                for h_t, x_pos in [(ht1, -22.0), (ht2, 22.0)]:
                    p_rand = cls._sample_hole_params(h_t, lz, rng)
                    tool, gt_p = cls.make_hole_cutter(h_t, x_pos, 0.0, lz, lz, p_rand)
                    shape = cls._cut_tool(shape, tool)
                    gt_p["type"] = h_t
                    gt_features.append(gt_p)
            else:
                # 10 类细分孔单孔参数化变体零件
                h_t = hole_types[idx % len(hole_types)]
                lx = float(rng.uniform(46.0, 62.0))
                ly = float(rng.uniform(46.0, 62.0))
                lz = float(rng.uniform(24.0, 32.0))
                p_rand = cls._sample_hole_params(h_t, lz, rng)
                shape, gt_p = cls.create_single_hole_part(
                    hole_subtype=h_t,
                    block_dims=(lx, ly, lz),
                    params=p_rand,
                )
                gt_p["type"] = h_t
                gt_features = [gt_p]

            cls.save_step(shape, step_path)
            record = {
                "part_id": idx,
                "part_name": part_name,
                "step_path": str(step_path),
                "gt_features": gt_features,
            }
            manifest.append(record)

        manifest_path = out_root / "dataset_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

        return manifest

    @staticmethod
    def _sample_hole_params(
        hole_subtype: str,
        lz: float,
        rng: np.random.Generator,
    ) -> Dict[str, float]:
        """为每种孔细分类别随机采样合理工程尺寸参数."""
        r_base = float(rng.uniform(3.5, 6.0))
        if hole_subtype == "through_hole":
            return {"radius": r_base}
        if hole_subtype == "flat_blind_hole":
            return {"radius": r_base, "depth": float(rng.uniform(0.45 * lz, 0.72 * lz))}
        if hole_subtype == "conical_blind_hole":
            return {
                "radius": r_base,
                "cyl_depth": float(rng.uniform(0.38 * lz, 0.58 * lz)),
                "tip_angle_deg": float(rng.choice([118.0, 120.0])),
            }
        if hole_subtype == "counterbore_hole":
            return {
                "radius": r_base,
                "cbore_radius": r_base + float(rng.uniform(2.5, 4.2)),
                "cbore_depth": float(rng.uniform(4.5, 7.5)),
                "is_through": True,
            }
        if hole_subtype == "countersink_hole":
            return {
                "radius": r_base,
                "csink_radius": r_base + float(rng.uniform(2.5, 4.0)),
                "csink_angle_deg": float(rng.choice([82.0, 90.0, 100.0])),
            }
        if hole_subtype == "multistep_hole":
            return {
                "r3": r_base * 0.75,
                "r2": r_base * 1.15,
                "r1": r_base * 1.55,
                "h1": float(rng.uniform(4.0, 6.0)),
                "h2": float(rng.uniform(5.5, 7.5)),
            }
        if hole_subtype == "tapered_hole":
            return {
                "r_bot": r_base * 0.8,
                "r_top": r_base * 1.25,
            }
        if hole_subtype == "chamfered_filleted_hole":
            return {
                "radius": r_base,
                "chamfer_size": round(r_base * float(rng.uniform(0.12, 0.18)), 3),
            }
        if hole_subtype == "obround_slot_hole":
            return {
                "radius": r_base * 0.85,
                "center_dist": float(rng.uniform(8.0, 13.0)),
                "depth": lz,
            }
        if hole_subtype == "intersecting_hole":
            return {
                "radius": r_base,
                "cross_radius": r_base * 0.72,
            }
        return {"radius": r_base}
