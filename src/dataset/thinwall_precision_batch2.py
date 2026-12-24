"""Sourced ceramic transfer fork and thin-wall camera housing."""

from math import cos, hypot, pi, sin, sqrt

from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCC.Core.GC import GC_MakeArcOfCircle
from OCC.Core.GeomAPI import GeomAPI_Interpolate
from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCC.Core.TColgp import TColgp_HArray1OfPnt
from OCC.Core.gp import gp_Pnt, gp_Vec

from src.dataset.industrial_single_geometry import (
    Part, _checked_shape, box, compound, cylinder, loft, slot, spline_wire,
)


def _extrude(wire, vector):
    face = BRepBuilderAPI_MakeFace(wire).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(*vector)).Shape()


def _union(shapes):
    first, *rest = shapes
    for solid in rest:
        first = _checked_shape(BRepAlgoAPI_Fuse(first, solid))
    return first


def _vacuum_branch(sign, z, height):
    stations = [(-51,0),(-38,6),(-20,22),(2,36),(38,52),(78,58),(112,56)]
    points = TColgp_HArray1OfPnt(1, len(stations))
    for i, (x,y) in enumerate(stations, 1):
        points.SetValue(i, gp_Pnt(x,y,z))
    interpolation = GeomAPI_Interpolate(points, False, 1e-8)
    interpolation.Perform()
    centerline = interpolation.Curve()
    start, stop = centerline.FirstParameter(), centerline.LastParameter()
    left, right, tangent = [], [], []
    half_width = 1.77
    for i in range(53):
        position, velocity = gp_Pnt(), gp_Vec()
        centerline.D1(start+(stop-start)*i/52, position, velocity)
        x, y = position.X(), position.Y()
        dx, dy = velocity.X(), velocity.Y()
        length = hypot(dx, dy)
        ux, uy = dx/length, dy/length
        tangent.append((ux,uy))
        left.append((x-half_width*uy, sign*(y+half_width*ux), z))
        right.append((x+half_width*uy, sign*(y-half_width*ux), z))

    def cap(index, direction):
        x,y = stations[index]
        dx,dy = tangent[index]
        points = []
        for i in range(1,6):
            angle = i*pi/6
            offset_x = direction*half_width*(sin(angle)*dx-cos(angle)*dy)
            offset_y = direction*half_width*(sin(angle)*dy+cos(angle)*dx)
            points.append((x+offset_x,sign*(y+offset_y),z))
        return points

    wire = spline_wire([*left, *cap(-1,1), *reversed(right), *cap(0,-1)])
    return _extrude(wire,(0,0,height))


def wafer_fork():
    upper = [(-137,14),(-126,15.2),(-100,14.4),(-77,14.7),(-53,20),(-35,28),
             (-12,42),(14,56),(44,66),(74,68),(105,66),(125,62),(135,55),
             (132,49),(124,46),(111,46),(85,48),(57,47),(34,43),(16,35),
             (1,25),(-10,14),(-13,6)]
    outline = [(-140,0), *upper, (-14,0), *[(x,-y) for x,y in reversed(upper)]]
    fork = _extrude(spline_wire([(x,y,0.0) for x,y in outline]), (0,0,2.1))
    part = Part(fork, '自由曲线双叉薄片')
    part.add(slot(-114,0,39.0,10.2,1.77,1.48), '安装端圆角定位台')
    base = .58
    channel_height = .62
    trunk = slot(-86.2,0,90,2.04,base,channel_height)
    channel = _union([trunk, *(_vacuum_branch(sign,base,channel_height) for sign in (-1,1))])
    # The coplanar roofs and floors are one physical wall after joining.
    unifier = ShapeUpgrade_UnifySameDomain(channel, False, True, False)
    unifier.Build()
    part.cut(unifier.Shape(), '一体双支路封闭真空流道', channel_height_mm=channel_height,
             main_width_mm=4.08, branch_width_mm=3.54, branch_count=2)
    part.cut(cylinder(-126,0,-.55,1.85,1.53), '背面进气通道')
    pads = [(x,sign*y) for sign in (-1,1) for x,y in [(78,58),(110,56.15)]]
    ports = [_union([cylinder(x,y,.95,1.62,1.63), cylinder(x,y,1.73,5.08,.93)]) for x,y in pads]
    part.cut(compound(ports), '带浅型吸附座的通道出口', len(ports), seat_diameter_mm=10.16)
    part.counterbores([(-125,-6.8),(-125,6.8),(-108,-6.8),(-108,6.8)], 1.42, 2.45, 3.25, 1.0)
    return part


def _rounded_wire(rx, ry, radius, point):
    wire = BRepBuilderAPI_MakeWire()
    corners = [((rx-radius,ry-radius),1,1), ((-rx+radius,ry-radius),-1,1),
               ((-rx+radius,-ry+radius),-1,-1), ((rx-radius,-ry+radius),1,-1)]
    arcs = []
    for (x,y), sx,sy in corners:
        first = (x+sx*radius,y) if sx*sy==1 else (x,y+sy*radius)
        last = (x,y+sy*radius) if sx*sy==1 else (x+sx*radius,y)
        middle = (x+sx*radius/sqrt(2),y+sy*radius/sqrt(2))
        arcs.append((point(*first),point(*middle),point(*last)))
    for i,(first,middle,last) in enumerate(arcs):
        wire.Add(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(first,middle,last).Value()).Edge())
        wire.Add(BRepBuilderAPI_MakeEdge(last,arcs[(i+1)%4][0]).Edge())
    return wire.Wire()


def camera_housing():
    rim = 18.4
    outline = _rounded_wire(42,26.4,6.8,lambda x,y: gp_Pnt(x,y,0))
    part = Part(_extrude(outline,(0,0,rim)), '圆角铝壳毛坯')
    # The lens axis and connector lie on opposing end faces. CNC access to
    # these interfaces is independent of the primary cavity datum.
    part.add(cylinder(-45.4,1.5,9.3,8.35,6.4,(1,0,0)), '镜头端外部安装凸缘')
    main_opening = _rounded_wire(39.4,25.2,5.6,lambda x,y: gp_Pnt(x,y,2.4))
    part.cut(_extrude(main_opening,(0,0,17)), '保留薄壁的光电主深腔', nominal_depth_mm=16.0,
             nominal_internal_span_mm=78.8)
    lens_tool = _union([cylinder(-46.5,1.5,9.3,4.78,10,(1,0,0)),
                        cylinder(-46.5,1.5,9.3,6.55,2.55,(1,0,0))])
    part.cut(lens_tool, '镜头阶梯定位通孔')
    connector = _rounded_wire(6.6,2.85,1.65,lambda y,z: gp_Pnt(38,y-7.5,z+8.8))
    part.cut(_extrude(connector,(5.1,0,0)), '端壁圆角接口窗')
    part.cut(cylinder(38.2,12.5,9.8,2.25,5.6,(1,0,0)), '端壁圆形接口孔')
    ears = [(-26.5,-22.3),(-26.5,22.3),(25.5,-22.3),(25.5,22.3)]
    part.add(compound(cylinder(x,y,2.03,3.55,9.1) for x,y in ears), '与壳体相连的支承柱', len(ears))
    part.holes(ears, 1.45, -1, 13, kind='纵向安装通孔')
    pedestal = [(-20,-8),(-20,14),(21,-15),(25,12)]
    part.add(compound(cylinder(x,y,2.11,2.85,4.46) for x,y in pedestal), '底部电路板基准台', len(pedestal))
    part.holes(pedestal, .96, -1, 9.0, kind='电路板安装通孔')

    def web_section(x,z,rx,ry):
        y = -7.0
        return spline_wire([(x-rx,y,z),(x-rx/2,y-ry,z),(x+rx/2,y-ry,z),(x+rx,y,z),
                            (x+rx/2,y+ry,z),(x-rx/2,y+ry,z)])

    shoulder = loft([web_section(-36,2.02,6.0,3.6), web_section(-36.4,4.3,4.95,2.8),
                     web_section(-37.1,6.8,3.2,1.95), web_section(-38.75,8.55,2.05,1.29)])
    part.add(shoulder, '镜头侧自由曲面斜撑')
    part.cut(slot(4,-11.5,29.8,1.05,1.57,1.23,.09), '底面浅型布线槽')
    return part


CASES = [
    dict(
        id='TW-17', slug='sic_wafer_hollow_fork', name='碳化硅薄壁真空晶圆叉', build=wafer_fork,
        sources=[
            dict(title='ASUZAC · End Effector / Handling Arm', url='https://asuzac-ceramics.jp/en/products/hand.htm',
                 evidence='Vacuum End Effector 栏说明单片一体内流道。公开表列总厚度 1.5–4 mm、内流道高 0.5–0.7 mm、上下覆盖壁厚至少 0.5 mm。材料栏列出 SiC。'),
            dict(title='ASUZAC · Fine Ceramics Catalog', url='https://asuzac-ceramics.jp/en/pdf/fc.pdf#page=5',
                 evidence='第 5 页 Vacuum hands with built-in inner channel 实物图可见弧形开口双叉轮廓。'),
            dict(title='ASUZAC · Fine Ceramics Manufacturing Process', url='https://asuzac-ceramics.jp/en/process/process.htm',
                 evidence='原厂说明陶瓷烧结后采用金刚石工具磨削，并使用可溯源量具检验。'),
        ],
        material='SiC 是厂商列出的搬运叉材料选项。本模型以上述 SiC 选项描述加工语境，未将实物照片判定为某个 SiC 牌号。',
        fidelity='保留了原厂图的弧形双叉外轮廓和产品表中一体内通道特征。叉臂宽度、双支路走向、安装孔和吸附口布局由本模型设定。',
        inspection='需要控制伸长薄叉在真空吸附及搬运时的挠度、失平与叉尖相对高度。可复核薄层厚度、通道洁净和气密性。原厂公开资料给出了产品尺寸区间。',
        witnesses=[
            dict(name='主通道下覆薄壁',kind='wall',start_mm=[-88,0,-.45],end_mm=[-88,0,.81],expected_mm=.58),
            dict(name='主通道上覆薄壁',kind='wall',start_mm=[-88,0,.87],end_mm=[-88,0,2.55],expected_mm=.9),
            dict(name='吸附口平面至支路底',kind='depth',start_mm=[78,58,2.1],end_mm=[78,58,.29],expected_mm=1.52),
        ], view=(1.34,-1.7,2.7), section=.91,
    ),
    dict(
        id='TW-18', slug='al6063_industrial_camera_body', name='Al6063 工业相机薄壁壳', build=camera_housing,
        sources=[dict(title='Tenco · 1.2 mm Aluminum Camera Housing Manufacturing Case',
                      url='https://tenco-cnc.com/blog/thin-wall-cnc-machining-camera-housing/',
                      evidence='原加工方的批量案例列出 Al6063、约 1.2 mm 最薄壁、约 16 mm 深腔、78.8 mm 内部配合尺寸和 0.04 mm 安装平面度，说明了多方向安装孔及侧面特征。')],
        material='原型为 Al6063 铝合金，由五轴 CNC 加工并作喷珠和黑色哑光阳极氧化。实际薄壁精加工难点为残余应力和刚度变化。',
        fidelity='模型复现公开的厚度、腔深和内部配合跨度，以及多方向孔和接口。外廓、镜头座、接口位置、筋和腔内基准形状用可解释的几何重建，原厂公开资料未列这些尺寸。',
        inspection='原案例安装面平面度要求为 0.04 mm。建议复核释放夹具后的安装面平面度、相对定位尺寸、薄壁轮廓和阳极处理后的实际配合尺寸。',
        witnesses=[
            dict(name='主腔长边薄壁',kind='wall',start_mm=[0,24,11.8],end_mm=[0,27,11.8],expected_mm=1.2),
            dict(name='主腔开口至底面',kind='depth',start_mm=[0,0,18.4],end_mm=[0,0,1.1],expected_mm=16.0),
        ], view=(-1.27,1.52,2.28), section=9.6,
    ),
]
