"""Aerospace thin-wall CAD recreations from disclosed prototype geometry."""

from math import acos, cos, hypot, sin, tan, tau

from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCC.Core.GC import GC_MakeArcOfCircle
from OCC.Core.Geom import Geom_BezierSurface
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Elips, gp_Pnt, gp_Vec

from src.dataset.industrial_single_geometry import (
    Part, _checked_shape, box, compound, polar, profile, ring_cutter, rotate, slot,
)


def _rounded_planar_wire(points, radius, point3d):
    """Use constant-radius sketch arcs to soften each pocket or trim corner."""
    corners = []
    for i, current in enumerate(points):
        x, y = current
        vectors = []
        for px, py in (points[i-1], points[(i+1) % len(points)]):
            length = hypot(px-x, py-y)
            vectors.append(((px-x)/length, (py-y)/length))
        (ax, ay), (bx, by) = vectors
        angle = acos(max(-1., min(1., ax*bx+ay*by))) / 2
        setback = radius / tan(angle)
        distance = radius / sin(angle) - radius
        bisector = hypot(ax+bx, ay+by)
        corners.append((point3d(x+setback*ax, y+setback*ay),
                        point3d(x+distance*(ax+bx)/bisector, y+distance*(ay+by)/bisector),
                        point3d(x+setback*bx, y+setback*by)))
    wire = BRepBuilderAPI_MakeWire()
    for i, (start, mid, stop) in enumerate(corners):
        wire.Add(BRepBuilderAPI_MakeEdge(corners[i-1][2], start).Edge())
        wire.Add(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(start, mid, stop).Value()).Edge())
    return wire.Wire()


def _rounded_prism(points, z, height, radius):
    wire = _rounded_planar_wire(points, radius, lambda x, y: gp_Pnt(x, y, z))
    return _prism(wire, gp_Vec(0, 0, height))


def _prism(wire, vector):
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire).Face(), vector).Shape()


def _paired_pocket(points, z, height, radius):
    return compound(_rounded_prism([(side*x, y) for x, y in points], z, height, radius) for side in (-1, 1))


def aircraft_frame():
    """Double-sided aircraft frame reconstructed from the SAT-AM HSM demonstrator."""
    perimeter = [(-665,-365),(-575,-482),(-340,-506),(340,-506),(570,-468),(655,-347),(677,30),
                 (616,262),(475,442),(280,500),(0,506),(-280,500),(-475,442),(-616,262),(-677,30)]
    part = Part(_rounded_prism(perimeter, 0, 26.8, 24), '带弧角的整体框形板坯')
    aperture = [(-298,-89),(-281,-42),(-257,185),(-221,207),(217,207),(249,187),(281,-38),
                (302,-91),(264,-115),(-258,-115)]
    part.cut(_rounded_prism(aperture, -1, 29, 21), '中央不规则通窗')
    part.cut(slot(0,-503,115,23,-1,29), '下边缘开口')
    upper = [(-447,287),(-394,375),(-183,442),(-1,449),(-1,238),(-253,239),(-322,200)]
    flank = [(-619,-181),(-591,94),(-554,221),(-472,267),(-335,175),(-350,-104),(-381,-180)]
    lower = [(-588,-247),(-523,-423),(-336,-467),(-115,-446),(-115,-231),(-360,-220)]
    part.cut(_paired_pocket(upper, 1, 29, 2), '上部曲折深腔与中间薄筋', 2, nominal_floor_mm=1)
    part.cut(_paired_pocket(flank, 2, 28, 2), '侧部变宽盲腔', 2, nominal_floor_mm=2)
    part.cut(_paired_pocket(lower, 3, 27, 2), '下部多边形盲腔', 2, nominal_floor_mm=3)
    back = [(-84,-383),(75,-379),(94,-206),(64,-149),(-70,-146),(-94,-213)]
    part.cut(_rounded_prism(back, -1, 24.8, 6), '背面薄底腔', nominal_floor_mm=3)
    part.cut(compound(slot(side*119,475,48,8,-1,29) for side in (-1,1)), '上法缘长圆通槽', 2)
    part.counterbores([(-598,-334),(598,-334),(-519,0),(519,0),(-114,455),(114,455)],
                      5, 8, 26.8, 2.8)
    return part


def _compound_surface(z_offset=0):
    """Map a parameter-aligned panel with two independent curvatures and a local knuckle."""
    x_count, y_count = 5, 8
    poles = TColgp_Array2OfPnt(1, x_count, 1, y_count)
    across = (0, 12, 31, 39, 43, 82, 73, 35)
    along = (0, 25, 30, 11, -21)
    for i in range(x_count):
        for j in range(y_count):
            z = along[i] + across[j]*(1 + i*.12) + 2.3*i*j + z_offset
            poles.SetValue(i+1, j+1, gp_Pnt(-450+225*i, -220+440*j/(y_count-1), z))
    return geomconvert.SurfaceToBSplineSurface(Geom_BezierSurface(poles))


def _surface_stock(surface, limits, height):
    face = BRepBuilderAPI_MakeFace(surface, *limits, 1e-7).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, height)).Shape()


def fuselage_skin():
    """Compound contour skin patch with nested pockets in the same curved datum."""
    part = Part(_surface_stock(_compound_surface(), (0,1,0,1), 5.2), '双曲率蒙皮毛坯')
    bays = ((.06,.39,.09,.43),(.44,.94,.10,.46),(.065,.58,.54,.91),(.63,.935,.56,.90))
    part.cut(compound(_surface_stock(_compound_surface(3.55), lim, 10) for lim in bays),
             '顺形初级减薄台阶', 4, nominal_floor_mm=3.55)
    inner = ((.08,.365,.115,.40),(.465,.91,.125,.43),(.095,.555,.565,.88),(.655,.91,.585,.87))
    part.cut(compound(_surface_stock(_compound_surface(1.8), lim, 12) for lim in inner),
             '自由曲面减重腹板', 4, nominal_floor_mm=1.8)
    front_row = [(-396+88*i,-199) for i in range(10)]
    back_row = [(-396+88*i,201) for i in range(10)]
    part.holes(front_row+back_row, 3.3, -120, 310, '保留缘带的装配通孔')
    part.cut(compound(slot(x,0,38,4,-120,310) for x in (-282,-102,72,256)), '中间连接带的长圆开口', 4)
    part.cut(compound(box(-459,y,-120,19,17,310) for y in (-163,150)), '端缘定位缺口', 2)
    return part


def _triangular_pocket(z, up, annular_tool):
    triangle = [(-49,z-up*28),(51,z-up*28),(3,z+up*33)]
    wire = _rounded_planar_wire(triangle, 6, lambda y, zz: gp_Pnt(423, y, zz))
    radial_tool = _prism(wire, gp_Vec(23, 0, 0))
    return _checked_shape(BRepAlgoAPI_Common(radial_tool, annular_tool))


def xm12_casing():
    """A full-size double-flanged experimental casing with an exterior isogrid band."""
    stock = profile([(408,0),(448,0),(450,2),(450,18),(435,18),(432,24),(432,116),
                     (449,124),(449,139),(432,146),(432,371),(450,379),(450,398),(448,400),
                     (412,400),(412,390),(419,384),(419,24),(408,18)])
    part = Part(stock, '双法兰回转壳体与内止口')
    band = ring_cutter(427, 445, 160, 185)
    lower = _triangular_pocket(209, 1, band)
    upper = _triangular_pocket(285, -1, band)
    for row, angle, name in [(lower,0,'下排三角曲底减重腔'),(upper,.13,'上排错列三角曲底减重腔')]:
        part.cut(compound(rotate(row, i*tau/20+angle) for i in range(20)), name, 20, nominal_wall_mm=8)
    ellipse = gp_Elips(gp_Ax2(gp_Pnt(414,0,76), gp_Dir(1,0,0), gp_Dir(0,1,0)), 22, 8)
    wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(ellipse).Edge()).Wire()
    radial_opening = _prism(wire, gp_Vec(25,0,0))
    part.cut(compound(rotate(radial_opening, i*tau/16+.03) for i in range(16)), '周向椭圆径向通窗', 16)
    part.holes(polar(440, 24, .04), 4.0, -1, 23, '底法兰周向螺栓通孔')
    part.holes(polar(440, 24, .15), 4.0, 373, 30, '顶法兰周向螺栓通孔')
    part.cut(ring_cutter(421, 424.4, 397, 5), '顶部端面浅环槽')
    return part


def _radial_witness(radius, height):
    angle = .015  # avoid cylindrical STEP seam while keeping the original radial length
    return [radius*cos(angle), radius*sin(angle), height]


CASES = [
    dict(id='TW-01', slug='sat_am_aircraft_frame', name='SAT-AM 双面铣削飞机整体框', build=aircraft_frame,
         sources=[dict(title='Bałon 等，Implementation of high speed machining in thin-walled aircraft integral elements',
                       url='https://doi.org/10.1515/eng-2018-0021',
                       evidence='第 2 节、图 3、图 6 和表 3。公开展示已高速铣削的框体，原型公开外形 1012 × 1354 × 55.8 mm、额定壁厚 1–3 mm、典型筋高 20–25.8 mm。'),
                  dict(title='同一研究论文公开全文',
                       url='https://www.academia.edu/111542970/Implementation_of_high_speed_machining_in_thin_walled_aircraft_integral_elements',
                       evidence='公开全文可查实物图、测点布置、壁厚公差和光学扫描变形数据。')],
         material='来源原型使用 7075 铝合金，论文记录 7075-T6 的力学试验。建模沿用该材料背景。',
         fidelity='按实物图重画近椭圆外框、中央异形通窗、下缘开口和双面减重腔。保留论文披露的 1–3 mm 减薄级别和 25.8 mm 代表性腔深，具体腔位、孔列和局部标高由本模型定义。',
         inspection='可用双面光学扫描比较夹紧与卸夹轮廓，并测量薄筋顶部、根部及底板厚度。论文在实物上观察到的最大相对位移为 0.57 mm。',
         witnesses=[dict(name='左右上腔之间薄筋',kind='wall',start_mm=[-5,320,13],end_mm=[5,320,13],expected_mm=2),
                    dict(name='上腔薄底',kind='wall',start_mm=[-115,350,-2],end_mm=[-115,350,4],expected_mm=1),
                    dict(name='上腔深度',kind='depth',start_mm=[-115,350,26.8],end_mm=[-115,350,.5],expected_mm=25.8),
                    dict(name='背面减重腔深度',kind='depth',start_mm=[0,-214,0],end_mm=[0,-214,25],expected_mm=23.8)],
         view=(.73,-1.01,2.4)),
    dict(id='TW-02', slug='mhi_777x_compound_skin', name='777X 双曲率后机身蒙皮局部件', build=fuselage_skin,
         sources=[dict(title='三菱重工技术评论，Realizing Lighter Aircraft Parts to Reduce Environmental Impact',
                       url='https://www.mhi.com/technology/review/pdf/e624/e624060.pdf#page=2',
                       evidence='图 1(b)、第 4 节与图 3。一级供应商展示 777X 后机身双曲率拉伸成形蒙皮、局部折弯、加工袋、边界及厚度变化带。')],
         material='来源为高强度铝合金，牌号未公开。模型沿用该材料类别，仅记录工艺语义。',
         fidelity='将实物约 9 m × 2 m 蒙皮缩为 900 mm × 440 mm 的代表性连续局部件。双方向曲率、边缘连接带和四组随形变厚度腔由曲面特征构成，孔距、有限局部曲率与 1.8 mm 余壁为本模型参数。',
         inspection='实物采用真空装夹和五轴随形铣削，来源披露袋底厚度精度约数十微米、目标粗糙度为以往要求的四分之一。适合检查卸夹轮廓、顺形厚度图、刀痕和接边台阶。',
         witnesses=[dict(name='左前随形薄底垂向厚度',kind='wall',start_mm=[-225,-110,-10],end_mm=[-225,-110,150],expected_mm=1.8),
                    dict(name='右后随形薄底垂向厚度',kind='wall',start_mm=[225,110,-10],end_mm=[225,110,150],expected_mm=1.8)],
         view=(.55,-1.25,2.25)),
    dict(id='TW-03', slug='cfaa_xm12_isogrid_casing', name='CFAA XM-12 蜂窝减重薄壁机匣', build=xm12_casing,
         sources=[dict(title='Felipe Marin，Five-axis milling of rough and PBF-LB parts',
                       url='https://addi.ehu.es/bitstream/10810/69215/1/Tesis_%20Felipe_Marin.pdf#page=164',
                       evidence='第 III.4.1 节、图 III-34 至 III-36。公开原型图与制造照片。马氏体不锈钢锻坯，900 mm 外径、400 mm 高、8 mm 薄壁及局部 13 mm 加强区域。'),
                  dict(title='Marin 等，Dimensional errors of aeronautical casings caused by machining of thin walls and features',
                       url='https://doi.org/10.1016/j.rineng.2025.104719',
                       evidence='论文介绍 CFAA 已制造的全尺寸 XM-12 原型及法兰、蜂窝减重的加工变形对比。')],
         material='来源为 AISI XM-12 马氏体不锈钢锻坯。模型沿用此难加工材料背景。',
         fidelity='保留公开的外径、高度、8/13 mm 壁厚，以及环形法兰、错列三角形曲底腔和椭圆孔。网格密度、局部台阶、各孔参数和边缘圆角按公开结构重新设定。',
         inspection='公开案例以三坐标在平行基准面的多个截面比较加工后的圆度。可用径向测线检查余壁，并对比法兰、无加强区和蜂窝区卸夹前后的圆度变化。',
         witnesses=[dict(name='蜂窝曲底径向壁厚',kind='wall',start_mm=_radial_witness(408,209),
                         end_mm=_radial_witness(440,209),expected_mm=8),
                    dict(name='蜂窝曲底径向腔深',kind='depth',start_mm=_radial_witness(432,209),
                         end_mm=_radial_witness(426,209),expected_mm=5),
                    dict(name='蜂窝外的加强径向壁厚',kind='wall',start_mm=_radial_witness(408,155),
                         end_mm=_radial_witness(440,155),expected_mm=13)],
         view=(1.15,-1.48,.93),section=210),
]
