"""CAD recipes for the single-piece industrial STEP test cohort, in millimetres."""

from collections import defaultdict
from math import atan2, cos, hypot, pi, sin, tau

from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeWire, BRepBuilderAPI_Transform,
)
from OCC.Core.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeCone, BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol, BRepPrimAPI_MakeSphere,
)
from OCC.Core.GeomAPI import GeomAPI_Interpolate
from OCC.Core.TColgp import TColgp_HArray1OfPnt
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopoDS import TopoDS_Compound, topods
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Circ, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

from src.dataset.assembly_benchmark import (
    _box as box, _checked_shape, _cylinder as cylinder, _faces, _helical_tool, _shape_map,
)


def compound(shapes):
    result = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(result)
    for shape in shapes:
        builder.Add(result, shape)
    return result


def polygon(points):
    maker = BRepBuilderAPI_MakePolygon()
    for p in points:
        maker.Add(gp_Pnt(*p))
    maker.Close()
    return maker.Wire()


def prism(points, height, z=0):
    wire = polygon((x, y, z) for x, y in points)
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire).Face(), gp_Vec(0, 0, height)).Shape()


def rectangle(x, y, rx, ry):
    return [(x+sx*rx, y+sy*ry) for sx, sy in [(-1,-1), (1,-1), (1,1), (-1,1)]]


def polar(radius, count, phase=0):
    return [(radius*cos(phase+i*tau/count), radius*sin(phase+i*tau/count)) for i in range(count)]


def profile(points):
    face = BRepBuilderAPI_MakeFace(polygon((r, 0, z) for r, z in points)).Face()
    return BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(), gp_Dir(0, 0, 1))).Shape()


def circle_wire(x, y, z, r, normal=(0, 0, 1)):
    circle = gp_Circ(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(*normal)), r)
    return BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(circle).Edge()).Wire()


def spline_wire(points):
    array = TColgp_HArray1OfPnt(1, len(points))
    for i, p in enumerate(points, 1):
        array.SetValue(i, gp_Pnt(*p))
    curve = GeomAPI_Interpolate(array, True, 1e-7)
    curve.Perform()
    return BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(curve.Curve()).Edge()).Wire()


def loft(wires, ruled=False):
    maker = BRepOffsetAPI_ThruSections(True, ruled, 1e-7)
    for wire in wires:
        maker.AddWire(wire)
    maker.Build()
    return _checked_shape(maker)


def rotate(shape, angle, axis=(0, 0, 1), origin=(0, 0, 0)):
    transform = gp_Trsf()
    transform.SetRotation(gp_Ax1(gp_Pnt(*origin), gp_Dir(*axis)), angle)
    return BRepBuilderAPI_Transform(shape, transform, True).Shape()


def at_angle(x, y, angle):
    return (x*cos(angle)-y*sin(angle), x*sin(angle)+y*cos(angle))


def cone(r1, r2, z, height, x=0, y=0):
    return BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1)), r1, r2, height).Shape()


def slot(x, y, length, radius, z, h, angle=0):
    tip = length/2-radius
    center = box(x-tip, y-radius, z, 2*tip, 2*radius, h)
    for sign in (-1, 1):
        center = _checked_shape(BRepAlgoAPI_Fuse(center, cylinder(x+sign*tip, y, z, radius, h)))
    return rotate(center, angle, origin=(x, y, z)) if angle else center


def ring_cutter(inner, outer, z, height):
    return profile([(inner, z), (outer, z), (outer, z+height), (inner, z+height)])


def capsule_plate(width, radius, height, z=0):
    return slot(0, 0, width, radius, z, height)


class Part:
    """Keep the source operation of each surviving face through CAD Booleans."""

    def __init__(self, shape, stock):
        self.shape = shape
        self.features = [dict(kind=stock, operation='stock', repetition=1)]
        self.faces = [(face, 0) for face in _faces(shape)]

    def _apply(self, tool, kind, boolean, mode, repetition, **parameters):
        index = len(self.features)
        operation = boolean(self.shape, tool)
        shape = _checked_shape(operation)
        outputs = _shape_map(shape, TopAbs_FACE)
        sources = defaultdict(set)
        for face, owner in [*self.faces, *((face, index) for face in _faces(tool))]:
            for output in (face, *operation.Modified(face), *operation.Generated(face)):
                if output.ShapeType() == TopAbs_FACE:
                    match = outputs.FindIndex(output)
                    if match:
                        sources[match].add(owner)
        if any(len(sources[i]) != 1 for i in range(1, outputs.Extent()+1)):
            raise ValueError(f'{kind}: ambiguous Boolean face history')
        if {index} not in sources.values():
            raise ValueError(f'{kind}: tool left no feature faces')
        self.shape = shape
        self.faces = [(topods.Face(outputs.FindKey(i)), next(iter(sources[i])))
                      for i in range(1, outputs.Extent()+1)]
        self.features.append(dict(kind=kind, operation=mode, repetition=repetition, parameters=parameters))

    def cut(self, tool, kind, repetition=1, **parameters):
        self._apply(tool, kind, BRepAlgoAPI_Cut, 'cut', repetition, **parameters)

    def add(self, tool, kind, repetition=1, **parameters):
        self._apply(tool, kind, BRepAlgoAPI_Fuse, 'fuse', repetition, **parameters)

    def holes(self, points, radius, z, height, kind='通孔阵列', **parameters):
        self.cut(compound(cylinder(x, y, z, radius, height) for x, y in points), kind, len(points),
                 diameter_mm=2*radius, tool_axis=[0, 0, 1], start_z_mm=z, tool_length_mm=height, **parameters)

    def counterbores(self, points, radius, head, top, depth, bottom=0):
        tools = []
        for x, y in points:
            through = cylinder(x, y, bottom-1, radius, top-bottom+2)
            recess = cylinder(x, y, top-depth, head, depth+1)
            tools.append(_checked_shape(BRepAlgoAPI_Fuse(through, recess)))
        self.cut(compound(tools), '圆柱沉头通孔', len(points), diameter_mm=2*radius,
                 recess_diameter_mm=2*head, recess_depth_mm=depth)

    def countersinks(self, points, radius, head, top, depth, bottom=0):
        tools = []
        for x, y in points:
            stem = cylinder(x, y, bottom-1, radius, top-bottom+2)
            taper = cone(radius, head, top-depth, depth, x, y)
            tools.append(_checked_shape(BRepAlgoAPI_Fuse(stem, taper)))
        self.cut(compound(tools), '锥形沉头通孔', len(points), diameter_mm=2*radius,
                 recess_diameter_mm=2*head, recess_depth_mm=depth)


def blade_wire(span, radius, z, chord, thickness, twist, camber):
    points = []
    for i in range(16):
        t = i*tau/16
        u = cos(t)
        v = sin(t)*thickness*(1-.38*u) + camber*(1-u*u)
        x, y = at_angle(chord*u/2, v, twist)
        points.append((span+x, y+radius, z))
    return spline_wire(points)


def wheel_blade(root, span, chord, twist, lean, thickness):
    return loft(blade_wire(r, y, z, c, t, a, .65) for r, y, z, c, t, a in (
        (root, 0, 6, chord, thickness, .92),
        (root+span*.43, lean*.26, 6+span*.07, chord*.85, thickness*.77, .92+twist*.45),
        (root+span, lean, 6+span*.13, chord*.62, thickness*.52, .92+twist)))


def rotor(style, k):
    radius = 23 + k
    count, span, lean, chord, twist = {
        'blisk': (11, 28, 12, 14, -.45), 'compressor': (15, 26, 10, 10, -.25),
        'impeller': (8, 24, 15, 17, -.88), 'pump': (6, 26, 14, 21, -.72),
        'propeller': (5+k, 65+5*k, 24, 27, -.32),
    }[style]
    root = radius-5
    hub = profile([(0,0), (radius-1,0), (radius+2,3), (radius+2,8),
                   (radius-2,12), (radius-6,17), (0,17)])
    part = Part(hub, '台阶锥面轮毂')
    blade = wheel_blade(root, span, chord, twist, lean, 1.6 if style == 'compressor' else 2.45)
    part.add(compound(rotate(blade, angle*tau/count) for angle in range(count)), '扭转放样叶片', count)
    part.cut(cylinder(0, 0, -1, 6+k*.25, 20), '轴心通孔')
    if style in ('blisk', 'compressor', 'propeller'):
        part.counterbores(polar(12.5, 4 if style == 'propeller' else 6), 1.25, 2.05, 17, 2.8)
    else:
        part.cut(box(5, -1.7, -1, 3.6+k*.25, 3.4, 19.5), '轴孔键槽')
    return part


def airfoil(style, k):
    height = 37 + 9*k
    chord = 25 + k*3
    outline = [(-12,-7), (10,-7), (14,-2), (13,7), (-10,7), (-14,2)]
    part = Part(prism(outline, 7), '仿形叶根')
    if style in ('turbine', 'steam'):
        for side in (-1, 1):
            y = side*6.8-1.6
            part.add(box(-12, y, 1.05, 24, 3.2, 1.55), '叶根榫齿')
            part.add(box(-10, y, 4, 20, 3.2, 1.4), '叶根榫齿')
    part.add(prism([(-16,-9),(13,-10),(18,-4),(14,9),(-14,10),(-18,1)], 3.2, 6.4), '叶根缘板')
    sections = [blade_wire(0, 0, 8.6, chord, 3.7, .07, 1.5),
                blade_wire(1.7, 1, height*.52, chord*.87, 2.65, .35+k*.08, 1.8),
                blade_wire(4.5, 3, height, chord*.64, 1.75, .64+k*.12, 1.2)]
    part.add(loft(sections), '扭转自由曲面叶身')
    if style == 'steam':
        part.add(prism([(-7,-3), (14,0), (17,10), (-5,8)], 3, height-1), '叶顶围带')
    elif style == 'guide':
        part.add(cylinder(4.5, 3, height-1, 5, 7), '顶部定位轴颈')
        part.cut(cylinder(4.5, 3, height+1, 1.8, 6), '轴端盲孔')
    part.holes([(-12, -6.5), (11.8, 6.5)], 1.25, 6.7, 4, '缘板安装孔')
    return part


def disk(style, k):
    radius = 32 + k*3
    height = 15 + k*2
    part = Part(profile([(0,0),(radius-5,0),(radius-5,3),(radius,3),(radius,11),
                         (radius-3,13),(radius-12,13),(radius-17,height+4),(0,height+4)]), '变截面轮盘')
    part.cut(cylinder(0, 0, -1, 8+k*.3, height+6), '轮毂通孔')
    part.cut(ring_cutter(10.3, 12.4, height+2.35, 3), '环形密封槽', depth_mm=1.65)
    if style in ('turbine', 'retainer'):
        n = 16 + k*2
        slots = []
        for i in range(n):
            coords = [(radius-6,-1.25),(radius-4,-2.4),(radius-2,-1.35),(radius+2,-1.35),
                      (radius+2,1.35),(radius-2,1.35),(radius-4,2.4),(radius-6,1.25)]
            slots.append(prism([at_angle(x, y, i*tau/n) for x, y in coords], 16, -1))
        part.cut(compound(slots), '盘缘曲折榫槽', n)
        part.holes(polar(radius-11, 8+k), 1.4, -1, height+7, '轮辐通孔')
    else:
        n = 6 + k
        part.cut(compound(slot(radius*.66*cos(i*tau/n), radius*.66*sin(i*tau/n),
                               12, 2.8, -1, height+7, i*tau/n+pi/2) for i in range(n)), '弧向减重通槽', n)
        part.counterbores(polar(16, 5+k), 1.25, 2, height+4, 4)
    return part


def casing(style, k):
    radius, height = 30+k*3, 32+k*5
    inner = radius-4.1
    outside = [(0,0),(radius+5,0),(radius+5,4),(radius,5),(radius,12),
               (radius-2,16),(radius-2,height-5),(radius+4,height-4),(radius+4,height),(0,height)]
    part = Part(profile(outside), '外壁变径法兰毛坯')
    throat = inner-4.5 if style in ('bearing', 'optic') else inner-2.1
    bore = profile([(0,-1),(inner,-1),(inner,8),(throat,10),(throat,height-9),
                    (inner-2,height-6),(inner-2,height+1),(0,height+1)])
    part.cut(bore, '薄壁阶梯深腔')
    part.holes(polar(radius+1.6, 12+k*2, .06), 1.15, height-4.7, 6, '顶部法兰孔')
    part.holes(polar(radius+2.4, 8+k, .14), 1.45, -1, 6.2, '底部法兰孔')
    part.cut(ring_cutter(inner-.5, inner+.8, height-1.25, 2.25), '端面环形密封槽')
    if style in ('engine', 'vacuum', 'pump'):
        count = {'engine': 3, 'vacuum': 4, 'pump': 2}[style]
        # Grow the boss into the wall along its full circular mating face.
        boss = cylinder(radius-4.2, 0, height*.52, 4.7, 13.2, (1,0,0))
        part.add(compound(rotate(boss, i*tau/count+.18) for i in range(count)), '外壁径向凸台', count)
        port = cylinder(radius-10, 0, height*.52, 2.65, 23, (1,0,0))
        part.cut(compound(rotate(port, i*tau/count+.18) for i in range(count)), '径向孔贯入内腔', count)
    elif style == 'optic':
        part.cut(compound(ring_cutter(throat-.2, throat+1.05, z, 1.3)
                          for z in range(13, height-10, 5)), '内壁挡光环槽', len(range(13, height-10, 5)))
    else:
        part.add(compound(rotate(box(radius-3.1,-.8,6,3.8,1.6,height-9), a*tau/10)
                          for a in range(10)), '外壁轴向短筋', 10)
    return part


def frame(style, k):
    w, d = 48+3*k, 25+2*k
    height = 13+4*k
    base = [(-w,-d+8),(-w+10,-d),(w-9,-d),(w,-d+8),(w-4,d-7),
            (w-15,d),(-w+15,d),(-w+3,d-7)]
    part = Part(prism(base, height), '异形轮廓毛坯')
    centers = [-w*.58, 0, w*.58] if style != 'motion' else [-w*.48, w*.48]
    slots = []
    for j, x in enumerate(centers):
        width = w*(.22 if len(centers) == 3 else .34)
        points = [(x-width,-d*.58),(x+width,-d*.62),(x+width-2,d*.48),
                  (x+width-6,d*.63),(x-width+4,d*.61)]
        z = -1 if style in ('frame','casting') else 2.5+j*.7
        slots.append(prism(points, height+2-z, z))
    part.cut(compound(slots), '减重通腔' if style in ('frame','casting') else '分级薄底深腔', len(slots))
    points = [(x, sy*(d-4)) for x in (-w*.6, 0, w*.6) for sy in (-1,1)]
    part.counterbores(points, 1.65, 2.6, height, 3.3)
    part.cut(compound(slot(x, 0, 10, 1.7, height-6, 8, pi/2) for x in (-w+5.5,w-6)), '两端窄盲槽', 2)
    if style in ('casting','motion'):
        part.add(compound(prism([(x-3, -d+3), (x+3, -d+3), (x+1, -d+8)], 3.6, height-.3)
                          for x in (-w*.31, w*.31)), '外缘加强肋', 2)
    if style == 'beam':
        part.cut(compound(cylinder(x, -d-1, height*.60, 2.1, 15, (0,1,0)) for x in centers), '侧壁横孔', len(centers))
    return part


def fork(style, k):
    length = 40+k*4
    height = 20+k*3
    arm = 11+k
    points = [(-length,-17),(length-8,-20),(length,-11),(length,11),
              (length-8,20),(-length,17),(-length-5,10),(-length-5,-10)]
    part = Part(prism(points, height), '双耳异形锻坯')
    if style in ('clevis','yoke'):
        part.cut(box(0,-arm/2,-1,length+2,arm,height+2), '开口叉形深槽')
        for axis in (1, -1):
            start = -24*axis
            part.cut(cylinder(length*.66,start,height*.50,5.3,24-arm/2+1,(0,axis,0)), '铰接耳横向通孔')
        part.cut(cylinder(-length*.48,0,-1,6.6,height+2), '基座定位孔')
    else:
        part.cut(cylinder(length*.62,0,-1,8.5,height+2), '球铰定位通孔')
        part.cut(cylinder(length*.62,0,height-5,12,7), '球铰台阶孔口')
        part.cut(prism([(-length+10,-8),(-4,-9),(7,-4),(-4,7),(-length+7,10)], height, 3), '异形薄壁凹腔')
    part.counterbores([(-length*.74,-11),(-length*.74,11)], 2.15, 3.3, height, 3.4)
    part.cut(compound(slot(-length*.2, sy*13, 16, 1.7, height-2.6, 4) for sy in (-1,1)), '减重盲槽', 2)
    return part


def perforated(style, k):
    radius = 31+3*k
    height = {'tube': 18, 'injector_mock': 10, 'shower': 6, 'chuck': 7, 'screen': 8}[style]+k
    part = Part(profile([(0,0),(radius-2,0),(radius,2),(radius,height-1),
                         (radius-1,height),(0,height)]), '带倒角圆板')
    part.counterbores(polar(radius-3.5, 8+k*2), 1.25, 2.05, height, 2)
    part.cut(ring_cutter(radius-8.3, radius-6.7, height-1.2, 2.2), '周向密封槽')
    if style == 'injector_mock':
        points = polar(9, 6) + polar(17, 11+k, .16)
        part.holes(points, 1.15, height-3.2, 4.2, '展示用独立盲孔阵列', blind_depth_mm=3.2)
        part.cut(cone(3, 5.2, height-2.5, 3.5), '中心盲锥窝')
    elif style == 'chuck':
        r = 5.5
        for i in range(3+k):
            part.cut(ring_cutter(r+4.4*i, r+4.4*i+.85, height-.65, 1.65), '浅环形表面槽')
        part.holes(polar(6, 3), .9, -1, height+2, '三点支承通孔')
    else:
        pitch = 5.3 if style != 'tube' else 7
        count = int((radius-10)/pitch)
        points = [(i*pitch, j*pitch*.866) for i in range(-count,count+1) for j in range(-count,count+1)
                  if (i*pitch)**2+(j*pitch*.866)**2 < (radius-11)**2 and (style != 'screen' or (i+j)%3 != 0)]
        part.holes(points, 1.48 if style == 'tube' else .83, -1, height+2, '高密度贯穿孔阵列', pitch_mm=pitch)
        if style == 'shower':
            part.cut(cylinder(0, 0, -.5, radius-9.2, 3), '背面共用分配腔')
    return part


def housing(style, k):
    w, d, h = 35+3*k, 24+2*k, 21+4*k
    outline = [(-w,-d+8),(-w+7,-d),(w-9,-d),(w,-d+7),(w,d-8),(w-8,d),(-w+8,d),(-w,d-7)]
    part = Part(prism(outline, h), '多边形壳体毛坯')
    part.add(prism([(x*1.07,y*1.1) for x,y in outline], 3.8, -.6), '底部安装法兰')
    n = 3 if style in ('block','head','diesel') else 2
    ports = [((i-(n-1)/2)*w*.56, 0) for i in range(n)]
    if style in ('block','diesel'):
        part.holes(ports, 7.1+min(k,3)*.65, -1, h+2, '汽缸贯穿孔')
        part.holes(ports, 9.0+min(k,3)*.65, h-2.6, 3.6, '缸口定位沉台')
        rows = [(x, sy*13.4) for x,_ in ports for sy in (-1,1)]
        part.cut(compound(slot(x, y, 13, 1.6, h-8, 10) for x,y in rows), '缸套旁窄水套开口', len(rows))
        part.cut(compound(cylinder(x,-d-1,h*.5,2.1,d+2,(0,1,0)) for x,_ in ports), '侧孔与缸孔相贯', n)
        if style == 'diesel':
            part.cut(compound(cylinder(x,d+1,h*.64,2.35,d+2,(0,-1,0)) for x,_ in ports),
                     '反向油孔贯入缸孔', n)
    elif style == 'head':
        part.holes(ports, 9.3, h-6, 8, '燃烧室盲腔')
        pairs = [(x+dx,-1.7) for x,_ in ports for dx in (-3.4,3.4)]
        part.holes(pairs, 2.2, -1, h+2, '阀座通孔', pair_count=n)
        part.cut(compound(cylinder(x,-d-1,h-8,2.05,d+1,(0,1,0)) for x,_ in pairs), '侧向阀座连通孔', len(pairs))
    else:
        floor = 4.2 if style in ('gearbox','axlebox') else 3.1
        inner = [(x*.86,y*.77) for x,y in outline]
        part.cut(loft([polygon((.91*x,.89*y,floor) for x,y in inner),
                       polygon((x,y,h+1) for x,y in inner)], ruled=True), '带拔模斜面的薄底深腔')
        for i,(x, _) in enumerate(ports):
            part.add(cylinder(x, 0, floor-.6, 7.9-i*1.4, h*.61), '内腔轴承支承凸台')
            part.cut(cylinder(x, 0, -1, 4.35-i*.8, h*.8), '轴承座通孔')
        ribs = [box(x-1.05, 2.2, floor-.35, 2.1, d*.72-1.1, h*.37) for x,_ in ports]
        part.add(compound(ribs), '底板连接加强筋', len(ribs))
        if style in ('gearbox','axlebox'):
            part.cut(cylinder(0,-d-3,floor+5,3.6,d*.46,(0,1,0)), '侧壁润滑孔')
            if style == 'axlebox':
                part.add(compound(box(x-2,d-.55,4,4,5.2,h-7) for x,_ in ports), '两侧安装加强筋', 2)
                part.cut(cylinder(0,d+1,h-7.5,2.8,d*.5,(0,-1,0)), '背侧观察孔')
        elif style == 'electronics':
            part.cut(compound(box(x-2,-d-1,h-9,4,8,7) for x in (-12,0,12)), '矩形连接器窗口', 3)
        else:
            part.add(compound(box(x-.7,-d-3,4,1.4,3.6,h-8) for x in range(-24,25,6)), '外壁散热筋', 9)
    loc = [(x, sy*(d-3.1)) for sy in (-1,1) for x in (-w*.66,0,w*.66)]
    part.counterbores(loc, 1.15, 2.05, h, 2.6)
    return part


def volute(style, k):
    radius, height = 28+3*k, 27+3*k
    wires = []
    for z, scale in [(0,.9),(height*.18,1),(height*.79,1),(height,.84)]:
        wires.append(spline_wire([(x*scale, y*scale, z) for x,y in
                                   (at_angle(radius*(1+.11*cos(a)+.11*sin(2*a)), 0, a)
                                    for a in [i*tau/20 for i in range(20)])]))
    part = Part(loft(wires), '偏心自由曲面蜗壳')
    height_center = height*.48
    part.add(cylinder(radius-10, 4.0, height_center, 9.2, 29, (1,0,0)), '切向出流凸台')
    part.add(cylinder(0,0,height-3,radius*.65,7), '轴向入口法兰')
    part.cut(loft([circle_wire(-1,0,3,radius*.64),circle_wire(0,0,height*.44,radius*.71),
                   circle_wire(0,0,height-4,radius*.62),circle_wire(0,0,height+5,radius*.48)]), '变径曲面深腔')
    part.cut(cylinder(radius*.46,4,height_center,5.6,40,(1,0,0)), '侧向出口贯入蜗壳')
    part.holes(polar(radius*.565, 6+k, .19), 1.05, height-.4, 6, '入口法兰安装孔')
    if style == 'main':
        part.cut(ring_cutter(radius*.612, radius*.635, height+2.7, 2.3), '入口端面密封槽')
    else:
        part.cut(cylinder(radius+16,4,height_center,7.2,6,(1,0,0)), '出口沉台')
    return part


def mold(style, k):
    w, d, h = 34+3*k, 23+2*k, 18+3*k
    outline = [(-w,-d+4),(-w+4,-d),(w-4,-d),(w,-d+4),(w,d-4),(w-4,d),(-w+4,d),(-w,d-4)]
    part = Part(prism(outline, h), '倒角模座')
    if style in ('injection','diecast','stamp'):
        for side in (-1,1):
            x = side*w*.43
            width = w*(.22 if style == 'stamp' else .27)
            shape = [(x+dx*width, dy*d*.51) for dx,dy in
                     [(-1,-.8),(.53,-1),(1,-.57),(.89,.82),(-.64,1),(-1,.35)]]
            floor = 3.6+(.9 if side==1 else 0)
            cut = loft([polygon((x+(u-x)*.74,v*.82,floor) for u,v in shape),
                        polygon((u,v,h+1) for u,v in shape)], ruled=True)
            part.cut(cut, '斜壁仿形深腔', floor_z_mm=floor)
        part.cut(slot(0,0,w*.72,1.25,h-2.1,3.6), '连通浇道窄槽')
        if style == 'stamp':
            part.holes([(-w*.43,0),(w*.43,0)], 2.1, -1, h+2, '排料通孔')
        elif style == 'diecast':
            part.cut(compound(cylinder(x,-d-1,h*.45,1.65,d+3,(0,1,0)) for x in (-w*.43,w*.43)),
                     '贯入模腔横孔', 2)
    else:
        sections = [blade_wire(0,0,4,w*.97,d*.31,.07,1.4),
                    blade_wire(1.7,0,h*.53,w*1.12,d*.4,.11,1.3),
                    blade_wire(3,0,h+1,w*1.24,d*.46,.14,1.4)]
        if style == 'core':
            raised = loft([blade_wire(0,0,h-.6,w,d*.43,.08,1.4),
                           blade_wire(2,1,h+11,w*.82,d*.32,.23,1.0),
                           blade_wire(3,1.7,h+19,w*.63,d*.23,.37,.8)])
            part.add(raised, '自由曲面凸模型芯')
            part.cut(compound(slot(x,0,10,1.15,h-5,7,pi/2) for x in (-w*.64,w*.64)), '镶块让位盲槽',2)
        else:
            part.cut(loft(sections), '自由曲面模膛')
            part.cut(slot(0,-d*.75,w*.87,1.4,h-1.7,3), '飞边槽')
    part.counterbores([(x,y) for x in (-w*.82,w*.82) for y in (-d*.78,d*.78)], 1.65,3,h,3.2)
    if k % 2:
        part.holes([(0,d*.77),(0,-d*.82)], 1.3, h-6.4, 8, '表面定位盲孔')
    return part


def radial_channel(y, x0, x1, z, radius):
    return cylinder(x0,y,z,radius,x1-x0,(1,0,0))


def manifold(style, k):
    w, d, h = 30+3*k, 21+2*k, 21+3*k
    outline = [(-w,-d+5),(-w+6,-d),(w-5,-d),(w,-d+5),(w,d-6),(w-8,d),(-w+7,d),(-w,d-5)]
    part = Part(prism(outline, h), '多面倒角歧管坯')
    tracks = (-d*.42,0,d*.42) if style in ('spool','hydraulic') else (-d*.37,d*.37)
    z = h*.54
    count = len(tracks)
    part.cut(compound(radial_channel(y,-w-1,w+1,z,2.6) for y in tracks), '纵向深通孔', count)
    part.cut(compound(radial_channel(y,-w-1,-w+4.4,z,4.35) for y in tracks), '侧面沉台', count)
    part.cut(compound(cylinder(x,-d-1,z+.8,1.9,2*d+2,(0,1,0)) for x in (-w*.44,w*.44)), '正交相贯深孔', 2)
    points = [(x, y) for x in (-w*.54, 0, w*.54) for y in tracks]
    part.holes(points, 1.55, z-.7, h-z+2, '竖向连通支路孔')
    if style == 'hydraulic':
        part.holes([(0,d*.76),(0,-d*.76)], 1.5, h-8.5, 10, '独立近邻盲孔')
    elif style == 'pneumatic':
        part.cut(compound(slot(0,sy*d*.76,w*.77,1.45,h-2.2,3.5) for sy in (-1,1)), '气路表面狭槽', 2)
    elif style == 'pump':
        part.cut(cylinder(0,0,-1,6.6,z+3.1), '底部泵腔贯入支路')
        part.cut(ring_cutter(8,10.05,-1,2.9), '底面密封环槽')
    elif style == 'offset':
        y = tracks[0]+1.5
        part.cut(radial_channel(y,w-5,w+1,z,4.2), '偏轴端口沉台', offset_mm=1.5)
    else:
        part.cut(compound(cylinder(x,y,h-3.3,2.8,4.3) for x,y in points), '孔口阶梯沉台', len(points))
    part.counterbores([(x,y) for x in (-w*.75,w*.75) for y in (-d*.75,d*.75)], 1.65,2.55,h,3.1)
    return part


def gear(style, k):
    n = 17 + 3*k
    base = 19 + 2.2*k
    h = 10 + k*2
    def teeth(z, twist, taper):
        points = []
        for i in range(n):
            for f, r in [(-.5,0),(-.34,0),(-.27,.33),(-.17,1),(.17,1),(.27,.33),(.34,0)]:
                angle = (i+f)*tau/n+twist
                points.append(((base+3.3*r)*taper*cos(angle), (base+3.3*r)*taper*sin(angle), z))
        return polygon(points)
    if style == 'bevel':
        stock = loft([teeth(0,0,1), teeth(h,0,.79)], ruled=True)
    elif style == 'helical':
        stock = loft([teeth(0,0,1), teeth(h*.5,pi/n*.42,1), teeth(h,pi/n*.84,1)])
    else:
        stock = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(teeth(0,0,1)).Face(), gp_Vec(0,0,h)).Shape()
    part = Part(stock, '近似齿廓螺旋齿圈' if style == 'helical' else '近似齿廓齿圈')
    part.add(cone(11,10.25,h-.65,4.65), '轴孔锥面凸缘')
    part.cut(cylinder(0,0,-1,5.6,h+6), '齿轮轴孔')
    part.cut(box(4.5,-1.25,-1,3.0,2.5,h+6), '轴孔键槽')
    if style == 'bevel':
        part.holes(polar(base*.56, 5+k, .11), 1.2, -1, h+2, '减重通孔')
    elif style == 'spline':
        n_spline = 8
        part.cut(compound(prism([at_angle(x,y,i*tau/n_spline+.34) for x,y in
                                 [(5.2,-.55),(6.75,-.55),(6.75,.55),(5.2,.55)]],h+6,-1)
                          for i in range(n_spline)), '内花键齿槽', n_spline)
    else:
        part.cut(compound(slot(base*.73*cos(i*tau/6),base*.73*sin(i*tau/6),7.2,1.25,-1,h+2,i*tau/6+pi/2)
                          for i in range(6)), '辐板减重窄通槽', 6)
    return part


def shaft(style, k):
    radius, length = 11+k*1.5, 63+8*k
    part = Part(profile([(0,0),(radius*.52,0),(radius*.63,2),(radius*.63,length*.17),
                         (radius*.8,length*.20),(radius*.8,length*.34),
                         (radius,length*.39),(radius,length*.64),(radius*.78,length*.69),
                         (radius*.78,length*.83),(radius*.58,length*.86),(radius*.58,length-2),
                         (radius*.48,length),(0,length)]), '多轴颈回转坯')
    for z in (length*.24,length*.74):
        part.cut(ring_cutter(radius*.66,radius*.86,z,1.45+k*.23), '退刀环槽')
    part.cut(box(radius*.80,-1.65,length*.42,radius*.45,3.3,length*.19), '轴颈外键槽')
    axis_hole = 2 if style in ('axle','spindle') else 2.8
    part.cut(cylinder(0,0,-1,axis_hole,length+2), '中心深通孔')
    levels = (length*.46, length*.60) if style in ('spindle','rudder') else (length*.54,)
    part.cut(compound(cylinder(-radius-1,0,z,1.45,2*radius+2,(1,0,0)) for z in levels),
             '横孔贯入轴向油道', len(levels))
    if style in ('rudder','roll'):
        part.cut(box(-radius-1,-radius,length*.42,radius*.26,2*radius,length*.14), '轴身扁位')
    return part


def rail(style, k):
    w, half, h = 41+8*k, 9+1.5*k, 12+1.7*k
    base = [(-w,-half+2),(-w+2,-half),(w-2,-half),(w,-half+2),
            (w,half-2),(w-2,half),(-w+2,half),(-w,half-2)]
    part = Part(prism(base, h), '长条带倒角毛坯')
    for sy in (-1,1):
        yz = [(sy*(half+1), h*.31),(sy*(half-2.65), h*.46),
              (sy*(half-2.65), h*.58),(sy*(half+1),h*.76)]
        wire = polygon((-w-1,y,z) for y,z in yz)
        face = BRepBuilderAPI_MakeFace(wire).Face()
        cutter = BRepPrimAPI_MakePrism(face, gp_Vec(2*w+2,0,0)).Shape()
        part.cut(cutter, '纵向异形导向槽')
    n = 5+k
    points = [(-w*.82+1.64*w*i/(n-1),0) for i in range(n)]
    part.counterbores(points, 1.45,2.7,h,3.25)
    if style == 'dovetail':
        wire = polygon((-w-1,y,z) for y,z in [(-3.9,h-2.7),(3.9,h-2.7),(2.4,h+1),(-2.4,h+1)])
        face = BRepBuilderAPI_MakeFace(wire).Face()
        cutter = BRepPrimAPI_MakePrism(face, gp_Vec(2*w+2,0,0)).Shape()
        part.cut(cutter, '顶部燕尾长槽')
    else:
        part.cut(cylinder(-w-1,1.9,h*.31,1.05,2*w+2,(1,0,0)), '纵向贯穿长孔')
    return part


def thread(style, k):
    pitch = 1.25+.18*k
    r = 2.65+.24*k
    tip = 1.05
    neck = 2+pitch*4+.9
    top = neck+5.0
    head = r+(1.35 if style == 'dental' else 2.3)
    part = Part(profile([(0,0),(r-.6,0),(r,tip),(r,neck),(head-.45,neck+.75),
                         (head,neck+1.4),(head,top-1.05),(head-.7,top),(0,top)]), '台阶螺纹件毛坯')
    part.cut(_helical_tool(r,pitch), '实体螺旋牙槽', pitch_mm=pitch, turns=4)
    if style == 'lead':
        part.cut(cylinder(0,0,-1,1.35,top+2), '中心通孔')
        part.cut(box(1.0,-.8,top-3,2.4,1.6,4), '端面驱动键槽')
    else:
        part.cut(prism(polar(head*.49,6,.22), 4,top-2.65), '内六角盲窝')
        part.cut(compound(cylinder(x,y,neck+1, .35, 4.9) for x,y in polar(head*.71,3,.18)),
                 '头部小径盲孔', 3)
    return part


def bone_plate(style, k):
    width = 8.5+k
    steps = [(-43, 5, 6), (-33, 2, width+1.6), (-10, .45, width*.64),
             (14, 1.4, width*.74), (31, 4.65, width+2), (43, 7.6, 6.35)]
    if style == 'distal':
        steps = [(x, z, r+4 if x > 14 else r) for x,z,r in steps]
    wires = [polygon((x,y,z+v) for y,v in [(-r,0),(r,0),(r-.4,3.8),(-r+.4,3.8)]) for x,z,r in steps]
    part = Part(loft(wires), '随形弯曲薄板')
    loc = [(-34,0),(-24,0),(-12,0),(12,0),(23,0)]
    if style == 'distal':
        loc.extend([(32,-5),(32,5),(39,0)])
    else:
        loc.extend([(32,0),(39,0)] if k < 2 else [(30,-3.6),(30,3.6),(39,0)])
    holes = [cylinder(x,y,-4,1.63,23) for x,y in loc]
    part.cut(compound(holes), '锁定孔列', len(holes), diameter_mm=3.26)
    for x,y in loc[::2]:
        center = min(range(len(steps)),key=lambda i: abs(steps[i][0]-x))
        bottom = steps[center][1]+.65
        part.cut(cone(1.48,5.1,bottom,8.5,x,y), '局部锥形扩孔')
    part.cut(slot(0,0,9,1.7,-2,16), '椭圆压缩通槽')
    return part


def joint(style, k):
    if style == 'hip':
        sections = [circle_wire(-5,0,0,3.1),circle_wire(-3,0,9,4.2),
                    circle_wire(1.2,0,22,6),circle_wire(4,0,30,7.6),circle_wire(8,0,39,4.1)]
        part = Part(loft(sections), '渐弯股骨柄自由曲面')
        part.add(BRepPrimAPI_MakeSphere(gp_Pnt(9.4,0,47),10.2+k).Shape(), '球形关节端')
        part.cut(cylinder(-1.7,-8,22,1.4,16,(0,1,0)), '横向工具孔')
        part.cut(compound(slot(4.0,sy*6.2,11,1.15,25.5,5.5) for sy in (-1,1)), '双侧纹理槽', 2)
    else:
        surf = [blade_wire(0,0,0,32,8.5,0,0), blade_wire(0,0,6,40+2*k,13,0,0),
                blade_wire(0,1,15,37+2*k,11,.05,1),blade_wire(0,0,21,30,8.5,0,0)]
        part = Part(loft(surf), '关节面自由曲面毛坯')
        part.cut(slot(0,4,28,4,10,14,pi/2), '髁间曲面缺口')
        part.cut(slot(0,-2,23,3.8,-1,8), '底面定位凹窝')
        part.holes([(-12,0),(12,0)], 2.45, 13, 11, '顶部安装盲孔')
        part.cut(cylinder(0,-18,8,2.1,36,(0,1,0)), '横向定位孔')
    return part


def instrument(style, k):
    w, h = 44+4*k, 9.5+1.5*k
    points = [(-w,-7),(-w+4,-10),(-w*.26,-10),(-w*.16,-6),(w*.6,-5),
              (w,-3.6),(w,3.6),(w*.6,5),(-w*.16,6),(-w*.26,10),(-w+4,10),(-w,7)]
    part = Part(prism(points,h), '手持工具变截面毛坯')
    part.cut(slot(-w*.56,0,22,3.05,-1,h+2), '柄部穿孔长槽')
    part.holes([(-w*.82,0),(-w*.16,0)], 1.65,-1,h+2,'柄部通孔')
    if style == 'retractor':
        tip = loft([blade_wire(w-2,0,h-.6,10,2.45,0,0),
                    blade_wire(w+.2,0,h+4,8,2.15,.18,0),
                    blade_wire(w+3,0,h+9,6.5,1.6,.33,0)])
        part.add(tip, '弯曲拉钩端')
    else:
        part.cut(box(w*.68,-1.15,-1,w*.4,2.3,h+2), '叉端开口细槽')
        part.cut(compound(slot(-w*.4+i*3.2, sy*5, 4.1,.7,h-1.6,2.7,pi/2)
                          for i in range(4) for sy in (-1,1)), '握持防滑浅槽', 8)
    return part


def microfluidic(style, k):
    h = 3.8+k*.7
    width = 29+k*3
    part = Part(prism([(-width,-13),(-width+4,-17),(width-4,-17),(width,-13),
                       (width,13),(width-4,17),(-width+4,17),(-width,13)], h), '微通道芯片基片')
    part.holes([(-width+5,-6),(-width+5,6),(width-5,0)], 1.55, -1, h+2, '接口通孔')
    y = 6
    if style == 'mix':
        rows = [(-width+5,-y),(0,-y),(0,0),(width-5,0)]
        branches = [[(-width+5,y),(-7,y),(-7,-y)]]
    else:
        rows = [(-width+5,-y),(-9,-y),(-9,6),(0,6),(0,-6),(8,-6),(8,0),(width-5,0)]
        branches = [[(-width+5,y),(-9,y)]]
    tools = []
    for route in [rows,*branches]:
        for (x1,y1),(x2,y2) in zip(route,route[1:]):
            tools.append(slot((x1+x2)/2,(y1+y2)/2,hypot(x2-x1,y2-y1)+.98,.49,h-.67,1.67,
                              atan2(y2-y1,x2-x1)))
    cutter = tools[0]
    for tool in tools[1:]:
        cutter = _checked_shape(BRepAlgoAPI_Fuse(cutter,tool))
    part.cut(cutter, '连通蛇形微槽' if style == 'serpentine' else '分支混合微槽', groove_width_mm=.98)
    part.holes([(-width*.55,11),(width*.55,11),(-width*.55,-11),(width*.55,-11)], .75,-1,h+2,'基片安装孔')
    part.cut(slot(0,-12,width*.71,.65,h-.42,1.42), '独立浅槽')
    return part


def flexspline(style, k):
    radius, height, count = 18+k*2, 24+5*k, 46+k*8
    base = profile([(0,0),(radius-4,0),(radius-1,2),(radius,4),(radius,height),(0,height)])
    part = Part(base, '薄壁柔轮杯坯')
    tips = [(r*cos((i+f)*tau/count), r*sin((i+f)*tau/count)) for i in range(count) for f,r in
            [(0,radius-.42),(.18,radius+1.2),(.56,radius+1.2),(.74,radius-.42)]]
    part.add(prism(tips,6.1,height-6.5), '外缘齿圈', count)
    cavity = profile([(0,2.1),(radius-4.1,2.1),(radius-1.55,4.2),(radius-1.55,height-3),
                      (radius-1.12,height-2),(radius-1.12,height+1),(0,height+1)])
    part.cut(cavity, '薄壁杯形深腔')
    part.holes(polar(radius*.52,6+k,.16), 1.05,-1,3.6,'杯底安装孔')
    if style == 'flanged':
        part.add(cylinder(0,0,-2.8,radius*.66,3.2), '下方安装凸缘')
        part.holes(polar(radius*.36,4,.27), 1.08,-4,7,'下凸缘通孔')
    return part


def brake(style, k):
    r = 30+3*k
    part = Part(profile([(0,0),(r-2,0),(r,2),(r,5),(r-1,6),(r*.56,6),
                         (r*.59,14),(r*.51,18),(0,18)]), '带轮毂的回转盘坯')
    if style == 'vented':
        count = 12+k*2
        fins = [prism([at_angle(x,y,i*tau/count) for x,y in [(r*.55,-1.7),(r-2,-.5),
                       (r-2,1.4),(r*.56,1.25)]],6,5.65) for i in range(count)]
        part.add(compound(fins), '通风隔腔筋', count)
        part.add(ring_cutter(r*.64,r-.002,10.8,4.2), '上摩擦环面')
        part.holes(polar(r*.82,10+k,.15), 1.3, 10.3, 5.7, '摩擦环短孔')
    elif style == 'wheel':
        part.add(ring_cutter(r*.85,r-1,5.6,8.5), '踏面轮缘')
        part.cut(compound(slot(r*.68*cos(i*tau/6),r*.68*sin(i*tau/6),10,2.0,-1,8,i*tau/6+pi/2)
                          for i in range(6)), '轮辐通窗', 6)
    else:
        part.cut(compound(slot(r*.78*cos(i*tau/8),r*.78*sin(i*tau/8),10,1.45,3.5,3.5,i*tau/8+.7)
                          for i in range(8)), '斜向排屑槽',8)
    part.cut(cylinder(0,0,-1,6.5,20), '轮毂定位通孔')
    part.counterbores(polar(r*.33,5+k,.13),1.5,2.5,18,3.1)
    return part


def curved_channel(points, radius):
    wires = []
    for i, point in enumerate(points):
        u, v = points[max(0,i-1)], points[min(i+1,len(points)-1)]
        tangent = tuple(b-a for a,b in zip(u,v))
        wires.append(circle_wire(*point, radius, tangent))
    return loft(wires)


def cooling(style, k):
    w,d,h = 32+3*k, 23+2*k, 22+3*k
    part = Part(prism([(-w,-d+5),(-w+5,-d),(w-5,-d),(w,-d+5),(w,d-5),(w-5,d),
                       (-w+5,d),(-w,d-5)],h), '整体冷却块毛坯')
    part.cut(loft([blade_wire(0,0,9,w*1.04,d*.34,0,1),
                   blade_wire(1,0,h-4,w*1.19,d*.43,.08,1.1),
                   blade_wire(2,0,h+1,w*1.22,d*.48,.12,1.1)]), '曲面型腔')
    wave = [(-w-2,-8,5.7),(-w*.52,-8,6),(0,-10,5.5),(w*.48,-9,6.25),(w+2,-8,6)]
    part.cut(curved_channel(wave,1.22), '封闭曲线随形流道', diameter_mm=2.44)
    second = [(x,-y+(2 if style=='insert' else 0),z+1) for x,y,z in wave]
    part.cut(curved_channel(second,1.28), '封闭曲线随形流道', diameter_mm=2.56)
    part.counterbores([(x,y) for x in (-w*.75,w*.75) for y in (-d*.73,d*.73)], 1.35,2.45,h,2.8)
    if style == 'insert':
        part.cut(slot(0,-d*.72,w*.85,1.35,h-2.7,4), '型腔外侧排气槽')
    else:
        part.holes([(-w*.35,-12),(w*.35,-12)], 1.05,h-4,5,'止深测量孔')
    return part
