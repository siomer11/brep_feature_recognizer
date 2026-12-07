"""Beryllium mirror and seamless niobium cell based on published prototypes."""

from math import cos, sin, sqrt, tau

from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
from OCC.Core.GeomAPI import GeomAPI_Interpolate, GeomAPI_PointsToBSplineSurface
from OCC.Core.TColgp import TColgp_Array2OfPnt, TColgp_HArray1OfPnt
from OCC.Core.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Vec

from src.dataset.industrial_single_geometry import Part, _checked_shape, compound, polar, prism


MIRROR_APOTHEM = 660
MIRROR_RADIUS = 2*MIRROR_APOTHEM/sqrt(3)
MIRROR_ROWS = 4
CELL_WIDTH = MIRROR_RADIUS/MIRROR_ROWS


def optical_blank(hexagon):
    samples = TColgp_Array2OfPnt(1, 7, 1, 7)
    for i in range(1, 8):
        for j in range(1, 8):
            x, y = 270*(i-4), 270*(j-4)
            z = .000018*x*x+.000023*y*y+.000011*x*y+.011*x-.007*y
            samples.SetValue(i, j, gp_Pnt(x, y, z))
    surface = GeomAPI_PointsToBSplineSurface(samples).Surface()
    front = BRepBuilderAPI_MakeFace(surface, 1e-6).Face()
    blank = BRepPrimAPI_MakePrism(front, gp_Vec(0,0,120)).Shape()
    return _checked_shape(BRepAlgoAPI_Common(blank, prism(hexagon, 109, -25)))


def relieved_triangle(vertices, side):
    """Leave 0.5 mm per neighboring pocket edge and seats at rib junctions."""
    center = tuple(sum(p[axis] for p in vertices)/3 for axis in (0, 1))
    inradius = side*sqrt(3)/6
    inset = [tuple(c+(v-c)*(1-.5/inradius) for c,v in zip(center, point)) for point in vertices]
    outline = []
    corner = 9/side
    for i, current in enumerate(inset):
        for adjacent in (inset[i-1], inset[(i+1)%3]):
            outline.append(tuple(p+(q-p)*corner for p,q in zip(current, adjacent)))
    return outline


def mirror():
    hexagon = polar(MIRROR_RADIUS, 6)
    part = Part(optical_blank(hexagon), '六边形外廓与离轴非球面')
    triangles = []
    for sector in range(6):
        a = hexagon[sector]
        b = hexagon[(sector+1)%6]

        def grid(i, j):
            return tuple((i*x+j*y)/MIRROR_ROWS for x,y in zip(a,b))

        for i in range(MIRROR_ROWS):
            for j in range(MIRROR_ROWS-i):
                triangles.append([grid(i,j), grid(i+1,j), grid(i,j+1)])
                if i+j < MIRROR_ROWS-1:
                    triangles.append([grid(i+1,j), grid(i+1,j+1), grid(i,j+1)])
    cutters = [prism(relieved_triangle(vertices, CELL_WIDTH), 61, 26) for vertices in triangles]
    part.cut(compound(cutters), '背面三角减重深腔', len(cutters), pocket_depth_mm=58, nominal_web_mm=1)
    bosses = polar(CELL_WIDTH, 6)+[(0,0)]
    part.holes(bosses, 3.8, 69, 17, '筋交汇点安装盲孔', blind_depth_mm=15)
    return part


CELL_STATIONS = [(-67,35.6),(-58,35.6),(-50,35.8),(-44,40.5),(-36,57.5),
                 (-26,83.8),(-15,97.3),(0,102.2),(15,97.3),(26,83.8),
                 (36,57.5),(44,40.5),(50,35.8),(58,35.6),(67,35.6)]


def cavity_volume(stations, extension):
    samples = TColgp_HArray1OfPnt(1, len(stations))
    for index,(z,r) in enumerate(stations, 1):
        samples.SetValue(index, gp_Pnt(r,0,z))
    curve = GeomAPI_Interpolate(samples, False, 1e-7)
    curve.Load(gp_Vec(0,0,1), gp_Vec(0,0,1), True)
    curve.Perform()
    wire = BRepBuilderAPI_MakeWire()
    wire.Add(BRepBuilderAPI_MakeEdge(curve.Curve()).Edge())
    z1,r1 = stations[0]
    z2,r2 = stations[-1]
    points = [(r2,z2)]
    if extension:
        points.append((r2,z2+extension))
    points.extend([(0,z2+extension), (0,z1-extension), (r1,z1-extension)])
    if extension:
        points.append((r1,z1))
    for (r,z),(s,t) in zip(points,points[1:]):
        wire.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(r,0,z), gp_Pnt(s,0,t)).Edge())
    face = BRepBuilderAPI_MakeFace(wire.Wire()).Face()
    return BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(), gp_Dir(0,0,1))).Shape()


def seamless_cell():
    outer = [(z, r+2.4+.6*(z/67)**4) for z,r in CELL_STATIONS]
    part = Part(cavity_volume(outer, 0), '光顺样条母线回转外表面')
    part.cut(cavity_volume(CELL_STATIONS, 2), '双开口鼓形回转内腔', equator_wall_mm=2.4)
    return part


CASES = [
    dict(id='TW-09', slug='jwst_beryllium_mirror', name='JWST 铍制主镜轻量化基体', build=mirror,
         sources=[
             dict(title='NASA · Webb’s Mirrors', url='https://science.nasa.gov/mission/webb/webbs-mirrors/',
                  evidence='Mirror Size 和 Mirror Blanks 部分。NASA 给出单段六边形对边距 1.32 m、铍材和约 1 mm 的背筋，并展示 Axsys 制作的实际背面。'),
             dict(title='NASA / Northrop Grumman · JWST OTE Review (2019)',
                  url='https://ntrs.nasa.gov/api/citations/20190033146/downloads/20190033146.pdf#page=17',
                  evidence='第 17 页制造照片，显示三角减重腔、背筋和筋节点的安装孔。'),
         ], material='公开原型采用铍。金镀层留在工艺说明中，STEP 只建模镜坯基体。',
         fidelity='按 1320 mm 对边距和 1 mm 背筋建模，复现三角背格和节点盲孔。96 腔格距、腔深与孔位自行设定，光学面采用离轴非球面逼近。',
         inspection='几何检查聚焦薄背筋、腔底残留厚度和反光面面形。公开资料描述最终抛光和低温面形检测，本模型保留面形检测用 B-Spline 表面。',
         witnesses=[dict(name='第一圈相邻三角腔之间的背筋', kind='wall',
                         start_mm=[CELL_WIDTH/2,-5,45],end_mm=[CELL_WIDTH/2,5,45],expected_mm=1),
                    dict(name='内圈三角减重腔',kind='depth',start_mm=[CELL_WIDTH/2,CELL_WIDTH*sqrt(3)/6,84],
                         end_mm=[CELL_WIDTH/2,CELL_WIDTH*sqrt(3)/6,20],expected_mm=58)],
         view=(.9,-1.2,2.1)),
    dict(id='TW-10', slug='desy_seamless_nb_cell', name='DESY TESLA 无缝铌单胞腔', build=seamless_cell,
         sources=[
             dict(title='DESY / Jefferson Lab · Hydro Forming of TESLA Cavities at DESY',
                  url='https://proceedings.jacow.org/e00/PAPERS/WEOAF104.pdf#page=2',
                  evidence='第 2 节、图 1。展示实际制造的双开口鼓形单胞，并区分无缝成形单胞与后续焊入的束管和法兰。'),
             dict(title='Singer et al. · Hydroforming of elliptical cavities',
                  url='https://doi.org/10.1103/PhysRevSTAB.18.022001',
                  evidence='作者综述在实物单胞的无缝成形、椭圆内腔和制造过程中观察到的形状偏差。'),
         ], material='公开原型为高纯铌。文献所列 1BT1 管坯为 3 mm RRR250 铌，属于成形前数据。',
         fidelity='从公开照片和形状类型重建无缝鼓形单胞本体、双侧颈部和轴向通腔。半径、总长和成形后 2.4 mm 赤道壁厚为建模值。',
         inspection='公开试制记录含局部减薄、屈曲、直径偏差和抛光。适宜在赤道和颈部对比径向壁厚、圆度与内腔面形。',
         witnesses=[dict(name='赤道处径向薄壁',kind='wall',start_mm=[99,0,0],end_mm=[108,0,0],expected_mm=2.4),
                    dict(name='下端开口径向薄壁',kind='wall',start_mm=[34,0,-66],end_mm=[40,0,-66],expected_mm=2.998)],
         view=(1.35,-1.7,.94), section_axis='y',section=0),
]
