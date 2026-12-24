"""Public-source Pelton bucket, stationary shroud segment and exhaust mixer."""

from math import copysign, cos, sin, tau

from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing,
)
from OCC.Core.BRepLib import breplib
from OCC.Core.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeRevol
from OCC.Core.TopAbs import TopAbs_SHELL
from OCC.Core.TopoDS import topods
from OCC.Core.gp import gp_Ax1, gp_Dir, gp_Pnt

from src.dataset.industrial_single_geometry import (
    Part, compound, cylinder, loft, polygon, prism, rotate, spline_wire,
)


def build_pelton_bucket():
    outside = []
    for z, half_width, half_length in [(0,36,21),(5,43,26),(14,51,32),(25,57.5,37),(36,60,40)]:
        points = []
        for i in range(40):
            t = i*tau/40
            x = half_width*copysign(abs(cos(t))**.81, cos(t))
            y = half_length*copysign(abs(sin(t))**.86,sin(t))
            points.append((x,y,z))
        outside.append(spline_wire(points))
    part = Part(loft(outside), '双斗一体化自由曲面外坯')
    for side in (-1, 1):
        profiles = []
        for z, center, width, length in [(3.2,26,8.0,10.5),(9,26.4,14.4,20),
                                           (18,27.7,21.5,26.0),(28,29.3,25.0,30.5),
                                           (36,30.0,27.0,33.8),(38,30.0,27.3,34.4)]:
            points = []
            for i in range(32):
                t = i*tau/32
                x = side*(center+width*cos(t)*(1+.09*sin(t)))
                points.append((x,1.3+length*sin(t),z))
            profiles.append(spline_wire(points))
        part.cut(loft(profiles), '自由曲面斗腔', side='左' if side<0 else '右')
    notch = [(-12,43),(-9,33),(-4.3,29),(4.3,29),(9,33),(12,43)]
    part.cut(prism(notch, 9.4, 29.0), '入流侧斗缘浅缺口')
    lugs = [prism([(side*x,y) for x,y in [(6,-14),(13,-14),(19,-7),(18,9),(13,14),(6,14)]],
                  15.3,-13.7) for side in (-1,1)]
    part.add(compound(lugs), '双侧装夹耳', 2)
    part.cut(compound(cylinder(-21, y, -6.8, 2.3, 42, (1,0,0)) for y in (-7.3,7.3)),
             '装夹耳共轴穿孔', 2)
    return part


def annulus_segment(points, angle_start, angle_end):
    face = BRepBuilderAPI_MakeFace(polygon((r,0,z) for r,z in points)).Face()
    body = BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(),gp_Dir(0,0,1)), angle_end-angle_start).Shape()
    return rotate(body, angle_start)


def build_stationary_shroud():
    envelope = [(110,0),(121,0),(121,3),(136,3),(137,7.5),(132,9),
                (129,12),(129,45),(132,48),(137,49.5),(136,54),(121,54),
                (121,58),(110,58)]
    part = Part(annulus_segment(envelope,-.319,.319), '叶尖包络弧面和前后挂钩')
    for low, high in [(12,27),(31,45)]:
        pocket=[(113.8,low-.8),(112.35,low+1),(112.35,high-1),
                (113.55,high+.55),(132,high+1.6),(132,low-1.6)]
        part.cut(annulus_segment(pocket,-.242,.242), '双坡口弧底背腔')
    part.cut(annulus_segment([(112,18.3),(115.0,18.3),(115,39.2),(112,39.2)],.273,.34),
             '周向接缝片密封窄槽')
    part.cut(annulus_segment([(112,19.5),(114.7,19.5),(114.7,38.0),(112,38.0)],-.34,-.279),
             '反侧接缝片密封窄槽')
    for z in (5.5,51.25):
        drills=[]
        for t in (-.165,.0,.165):
            x,y=cos(t),sin(t)
            drills.append(cylinder(139*x,139*y,z,1.25,13,(-x,-y,0)))
        part.cut(compound(drills),'挂钩定位盲孔', len(drills))
    return part


MIXER_STATIONS = [(0,62,0,3.8,0),(10,62,0,3.8,0),(24,63.4,.15,3.2,0),
                  (45,62.2,2.6,2.45,.007),(72,60.9,8.8,1.92,.012),
                  (102,59.6,14.2,1.72,.012),(119,59.1,17,1.64,.008)]


def mixer_wire(station, inner):
    z, mean, amplitude, thickness, shift = station
    points = []
    for i in range(128):
        t = i*tau/128
        phase = 16*(t-shift)
        r = mean+amplitude*(.94*cos(phase)+.06*cos(2*phase))-thickness*inner
        points.append((r*cos(t),r*sin(t),z))
    return spline_wire(points)


def mixer_skin(wires):
    maker = BRepOffsetAPI_ThruSections(False,False,1e-7)
    maker.CheckCompatibility(False)
    for wire in wires:
        maker.AddWire(wire)
    maker.Build()
    if not maker.IsDone():
        raise ValueError(f'Exhaust mixer skin loft failed ({maker.GetStatus()})')
    return maker.Shape()


def build_lobed_mixer():
    outer = [mixer_wire(station,False) for station in MIXER_STATIONS]
    inner = [mixer_wire(station,True) for station in MIXER_STATIONS]
    sewing = BRepBuilderAPI_Sewing(1e-6)
    sewing.Add(mixer_skin(outer))
    sewing.Add(mixer_skin(inner))
    for i in (0,-1):
        end = BRepBuilderAPI_MakeFace(outer[i],True)
        end.Add(topods.Wire(inner[i].Reversed()))
        sewing.Add(end.Face())
    sewing.Perform()
    shell = sewing.SewedShape()
    if shell.ShapeType()!=TopAbs_SHELL:
        raise ValueError('Exhaust mixer skin and rims did not sew to one shell')
    body = BRepBuilderAPI_MakeSolid(topods.Shell(shell)).Solid()
    if not breplib.OrientClosedSolid(body):
        raise ValueError('Exhaust mixer lacks a closed oriented solid')
    part = Part(body,'环形定位带至十六瓣波纹曲面')
    # One radial row through the thickened attachment band stays on the modeled shell.
    drills = []
    for i in range(16):
        t = (i+.35)*tau/16
        x,y = cos(t),sin(t)
        drills.append(cylinder(65*x,65*y,8.4,1.48,10,(-x,-y,0)))
    part.cut(compound(drills),'入口安装带径向通孔',len(drills))
    return part


CASES = [
    dict(id='TW-14', slug='pelton_double_bucket', name='双斗薄缘佩尔顿水斗', build=build_pelton_bucket,
         sources=[
             dict(title='Lancaster University｜Z120 水斗实物和水轮试验',
                  url='https://eprints.lancs.ac.uk/id/eprint/76836/1/2015zidonisphd.pdf#page=122',
                  evidence='§5.2 Fig. 5.2 实物照片展示 Gilkes/NTUA 实验转轮 CNC 加工的单件 Z120 水斗，双勺形腔和安装耳可见。正文给出 120 mm 斗宽及航空级铝合金。'),
             dict(title='CNC TVAR｜工业 Pelton 水轮的水力型面 CMM 与抛光',
                  url='https://www.cnctvar.cz/products/hydro_turbines/pelton_runners/',
                  evidence='厂商工艺页公开锻坯加工、按 CMM 结果抛光、激光扫描水力曲面，并给出实际交付案例。')],
         material='Z120 实物采用航空级铝合金，论文未注明牌号；生产用大型 Pelton 水轮由另一来源提供工艺参照。',
         fidelity='用 120 mm 斗宽重建双凹斗、分水脊、入流侧缺口和装夹耳。样条控制点、孔位置及余壁均为测试设计。',
         inspection='双斗深腔沿夹持方向受力不对称，薄斗底与斗缘易产生局部偏移。可在不同装夹状态检查厚度与轮廓，并对双斗水力表面粗糙度、分水脊对称度与安装孔位置作分区记录。',
         witnesses=[dict(name='右斗薄底',kind='wall',start_mm=[29,1,-1.0],end_mm=[29,1,4.0],expected_mm=3.2),
                    dict(name='右斗腔口至底深度',kind='depth',start_mm=[29,1,36],end_mm=[29,1,2.4],expected_mm=32.8)],
         view=(.69,1.55,1.8)),
    dict(id='TW-15', slug='inconel_turbine_shroud_block', name='镍基燃机二级静环护罩块', build=build_stationary_shroud,
         sources=[
             dict(title='Sulzer｜GE MS6001FA+e 二级护罩适配件',
                  url='https://www.sulzer.com/en/-/media/files/services/spare-parts/brochures/shround_blocks_equivalent_to_ge_ms6001fa.pdf#page=2',
                  evidence='第 1 页为护罩块外形，见曲面和阶梯；第 2 页 2nd stage shroud block 剖视标出二级块的位置、Inconel 738LC 熔模铸造与蜂窝密封设计。')],
         material='工业件的曲面护罩本体采用镍基高温合金 Inconel 738LC。',
         fidelity='保留静环扇段、前后挂钩、曲面封严基体和开口背腔。槽、孔、薄腹板及尺寸按测试设计；模型对应铸造基体这一单件。',
         inspection='铸造收缩及挂钩单边夹紧可能影响薄弧底。用圆弧样板或 CMM 测量封严型面，检查弧面粗糙度、弧底厚度、挂钩配合面与窄槽位置。',
         witnesses=[dict(name='第一背腔弧底径向薄壁',kind='wall',start_mm=[108,0,20],end_mm=[115,0,20],expected_mm=2.35),
                    dict(name='第一背腔外包络至弧底',kind='depth',start_mm=[129,0,20],end_mm=[111.6,0,20],expected_mm=16.65)],
         view=(2.0,-1.15,1.14)),
    dict(id='TW-16', slug='ceramic_lobed_exhaust_mixer', name='陶瓷基复合材料十六瓣薄壳混合器', build=build_lobed_mixer,
         sources=[
             dict(title='NASA／Rolls-Royce／COIC｜2014 AE3007 尺度氧化物 CMC 混合器',
                  url='https://ntrs.nasa.gov/api/citations/20150022906/downloads/20150022906.pdf#page=7',
                  evidence='§2.3 Fig. 9 是第二件全尺寸混合器钻安装孔前的实物照片；§2.1 描述 16 瓣与约 30 英寸直径，§2.2–2.4 说明铺层、烧结、轮廓修边、孔加工和检测。')],
         material='公开生产件为氧化物／氧化物陶瓷基复合材料；模型对应陶瓷壳体。',
         fidelity='依据实物图建模圆形入端、连续过渡波纹、16 个交替瓣和圆周安装带。尺寸缩小到约 152 mm，壁厚、孔阵列和瓣形为测试设计。',
         inspection='瓣峰和瓣谷的自由薄边刚度差异显著。原型报告采用白光几何检测与激光测振，记录了皱褶、表面质量、同心度和瓣形一致性。模型可对照套筒圆度、波形截线及加工孔口。',
         witnesses=[dict(name='波瓣峰部径向薄壁',kind='wall',start_mm=[66,0.792,102],end_mm=[78,0.936,102],expected_mm=1.72),
                    dict(name='安装带直段径向薄壁',kind='wall',start_mm=[56,0,10],end_mm=[65,0,10],expected_mm=3.8)],
         view=(1.03,-1.17,1.66)),
]
