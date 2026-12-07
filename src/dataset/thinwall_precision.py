"""Thin-wall precision parts rebuilt from documented industrial references."""

from math import cos, radians, sin, sqrt, tau

from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
from OCC.Core.GC import GC_MakeArcOfCircle
from OCC.Core.GeomAPI import GeomAPI_Interpolate
from OCC.Core.TColgp import TColgp_HArray1OfPnt
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Vec

from src.dataset.industrial_single_geometry import (
    Part, _checked_shape, box, compound, cylinder, polar, ring_cutter, rotate,
)


def _arc(first, middle, last):
    return BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(first, middle, last).Value()).Edge()


def _revolve_path(points, arc_midpoints):
    wire = BRepBuilderAPI_MakeWire()
    for i, (start, end) in enumerate(zip(points, points[1:] + points[:1])):
        first = gp_Pnt(start[0], 0, start[1])
        last = gp_Pnt(end[0], 0, end[1])
        if i in arc_midpoints:
            r, z = arc_midpoints[i]
            edge = _arc(first, gp_Pnt(r, 0, z), last)
        else:
            edge = BRepBuilderAPI_MakeEdge(first, last).Edge()
        wire.Add(edge)
    face = BRepBuilderAPI_MakeFace(wire.Wire()).Face()
    return BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(), gp_Dir(0, 0, 1))).Shape()


def _flank(samples):
    points = TColgp_HArray1OfPnt(1, len(samples))
    for i, point in enumerate(samples, 1):
        points.SetValue(i, point)
    interpolator = GeomAPI_Interpolate(points, False, 1e-8)
    interpolator.Perform()
    return BRepBuilderAPI_MakeEdge(interpolator.Curve()).Edge()


def _gear_rim(count, z, thickness):
    root, tip = 28.16, 29.16
    step = tau/count
    wire = BRepBuilderAPI_MakeWire()

    def point(radius, angle):
        angle *= step
        return gp_Pnt(radius*cos(angle), radius*sin(angle), z)

    # Independent spline flanks and circular root/tip lands keep the true
    # curved faces observable in the exported STEP.
    for i in range(count):
        rising = [point(root+(tip-root)*height, i-frac)
                  for height, frac in [(0,.33),(.22,.287),(.62,.226),(1,.168)]]
        falling = [point(root+(tip-root)*height, i+frac)
                   for height, frac in [(1,.168),(.62,.226),(.22,.287),(0,.33)]]
        wire.Add(_flank(rising))
        wire.Add(_arc(rising[-1], point(tip, i), falling[0]))
        wire.Add(_flank(falling))
        wire.Add(_arc(falling[-1], point(root, i+.5), point(root, i+.67)))
    face = BRepBuilderAPI_MakeFace(wire.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, thickness)).Shape()


def flexspline():
    outside = [(0,-4), (13.7,-4), (15.25,-2.45), (15.25,0), (24.8,0),
               (27.8,3), (27.8,27), (28.02,29), (28.02,32.7), (0,32.7)]
    part = Part(_revolve_path(outside, {4:(24.8+3/sqrt(2),3-3/sqrt(2))}), '钟形外轮廓、隔膜与输出凸缘')
    part.add(_gear_rim(74,29.3,5.2), '外缘样条齿面与圆弧齿根', 74, face_width_mm=5.2)
    inside = [(0,1.1),(24.8,1.1),(27.06,3.36),(27.06,26.8),(27.04,30),
              (27.04,33.6),(27.48,34.8),(27.48,36),(0,36)]
    cavity = _revolve_path(inside, {1:(24.8+2.26/sqrt(2),3.36-2.26/sqrt(2))})
    part.cut(cavity, '薄壁深杯、圆角杯底与齿端装配导入面')
    part.cut(cylinder(0,0,-5,4.1,8), '中心定位通孔')
    part.counterbores(polar(11.25, 8, .13), 1.41, 2.08, 1.1, 1.42, bottom=-4)
    part.cut(ring_cutter(6.5, 7.6, -5, 1.48), '背面环形退刀槽')
    return part


def _radial_hole(tilt_deg, angle_deg, bore):
    tilt, angle = radians(tilt_deg), radians(angle_deg)
    normal = (sin(tilt)*cos(angle), sin(tilt)*sin(angle), -cos(tilt))
    along = gp_Dir(*(-value for value in normal))
    stem = cylinder(*(24*value for value in normal), bore, 8, normal)
    cone_axis = gp_Ax2(gp_Pnt(*(28.07*value for value in normal)), along)
    taper = BRepPrimAPI_MakeCone(cone_axis, bore, bore+.92, 1.28).Shape()
    return _checked_shape(BRepAlgoAPI_Fuse(stem,taper))


def titanium_cup():
    outer, inner = 29, 27.55
    outside = [(0,-outer),(outer,0),(outer,1.03),(28.38,1.65),(0,1.65)]
    part = Part(_revolve_path(outside, {0:(outer/sqrt(2),-outer/sqrt(2))}), '外球面与加厚斜口缘')
    inside = [(0,-inner),(inner,0),(27.83,1.7),(27.83,3),(0,3)]
    part.cut(_revolve_path(inside, {0:(inner/sqrt(2),-inner/sqrt(2))}), '内球面深腔与浅锥过渡面')
    part.cut(_radial_hole(0,0,2.55), '顶冠极点锥口通孔')
    locations = [(32,15), (33,144), (38,265), (54,40), (54,105), (59,170), (61,236), (61,304)]
    part.cut(compound(_radial_hole(tilt, angle, 1.88 if i%2 else 1.99)
                      for i, (tilt,angle) in enumerate(locations)), '倾斜分布的球壳锥口通孔', len(locations))
    part.cut(ring_cutter(27.28, 28.09, -.66, .64), '薄口缘内侧环形定位槽')
    notches = [rotate(box(26.9,-1.62,.29,1.72,3.24,2.05), angle) for angle in (.25,2.37,4.35)]
    part.cut(compound(notches), '口缘定位缺口', len(notches))
    return part


CASES = [
    dict(
        id='TW-07', slug='alloy_steel_cup_flexspline', name='合金钢杯形谐波柔轮', build=flexspline,
        sources=[
            dict(title='Harmonic Drive LLC · Operating Principles',
                 url='https://www.harmonicdrivegearhead.com/technology/harmonic-drive',
                 evidence='Flexspline 图片及说明展示杯形合金钢柔轮、杯口外齿和径向柔顺性，并明确该品牌采用专有 S 齿形。'),
            dict(title='Harmonic Drive LLC · CSF/CSG Catalog',
                 url='https://legacy.harmonicdrive.net/media/support/catalogs/pdf/csf-csg-catalog.pdf#page=28',
                 evidence='第 28 页图 7 展示杯底隔膜、凸缘接触关系及其过渡圆角。'),
        ],
        material='原型公开材料为合金钢，牌号与热处理状态未公开。本模型保留几何，材料按照来源注记。',
        fidelity='能够对应柔轮杯口外齿、杯底圆角隔膜、输出凸缘和安装孔。杯径、齿数、壁厚、深度和样条齿廓由样件建模设定，实际原型采用专有 S 齿形。',
        inspection='薄筒身径向柔顺，装夹和量测过程中关注椭圆化。适合检查自由状态圆度、齿面轮廓、杯底圆角与薄壁厚度。',
        witnesses=[
            dict(name='筒身径向薄壁',kind='wall',start_mm=[26,0,15],end_mm=[29,0,15],expected_mm=.74),
            dict(name='杯底隔膜厚度',kind='wall',start_mm=[18,0,-1],end_mm=[18,0,2],expected_mm=1.1),
            dict(name='从杯口端面至内底',kind='depth',start_mm=[7,0,34.5],end_mm=[7,0,0],expected_mm=33.4),
        ], view=(1.18,-1.42,2.62), section=16.0,
    ),
    dict(
        id='TW-08', slug='titanium_multihole_shell', name='钛合金多孔半球薄壳', build=titanium_cup,
        sources=[
            dict(title='Stryker · Trident II Acetabular Cup System',
                 url='https://www.stryker.com/us/en/joint-replacement/products/trident-ii.html',
                 evidence='产品照片展示 Tritanium Multihole 壳体及圆形口缘，Additive Manufacturing 说明采用钛合金粉末逐层制造一体化壳体。'),
            dict(title='Stryker · 2018 Trident II Product Launch',
                 url='https://www.stryker.com/us/en/about/news/2018/stryker-launches-next-generation-trident--ii-acetabular-system.html',
                 evidence='原型厂商确认薄壳壁、整体多孔或实体区域、可选多孔壳型及口缘锁定结构。'),
        ],
        material='原型公开材料为激光逐层熔融成形的钛合金粉末，产品页未列合金牌号。模型用毫米制 B-Rep 描述致密等效基体。',
        fidelity='按可见的半球薄壳、孔口群和锁定口缘重建。直径、壁厚、孔轴和口缘细节为模型设定。外多孔晶格以光滑外基体简化，仅供几何识别展示。',
        inspection='关注球壳释放后的口部失圆、球面轮廓、孔缘毛刺及薄壁周向均匀性。可对内球面和定位槽分区检测，表面粗糙度需另行实测。',
        witnesses=[
            dict(name='离孔区球壳法向壁厚',kind='wall',start_mm=[0,-26/sqrt(2),-26/sqrt(2)],
                 end_mm=[0,-30.4/sqrt(2),-30.4/sqrt(2)],expected_mm=1.45),
            dict(name='偏心位置球腔深度',kind='depth',start_mm=[7,0,1.65],end_mm=[7,0,-27.5],
                 expected_mm=1.65+sqrt(27.55**2-7**2)),
        ], view=(1.12,-1.27,2.85), section=-9.5,
    ),
]
