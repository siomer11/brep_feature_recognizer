"""Three thin-wall rotating workpieces modeled from public industrial references."""

from math import cos, sin, sqrt, tau

from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCC.Core.gp import gp_Vec

from src.dataset.industrial_single_geometry import (
    Part, at_angle, box, compound, cylinder, loft, polar, polygon, prism, profile,
    ring_cutter, rotate, spline_wire,
)


def meridional_airfoil(radius, phase, height, chord, thickness, pitch, camber):
    """Place a radial loft section in a plane through its swept centerline."""
    points = []
    x, y = at_angle(radius, 0, phase)
    for i in range(32):
        angle = i*tau/32
        u = cos(angle)
        chordwise = chord*u/2
        cross = camber*(1-u*u)+thickness/2*sin(angle)*(1-.28*u)
        tangent, z = at_angle(chordwise, cross, pitch)
        points.append((x, y+tangent, height+z))
    return spline_wire(points)


def meridional_loft(sections):
    # Each periodic wire starts at the same chord end and has the same orientation.
    maker = BRepOffsetAPI_ThruSections(True, False, 1e-7)
    maker.CheckCompatibility(False)
    for section in sections:
        maker.AddWire(meridional_airfoil(*section))
    maker.Build()
    if not maker.IsDone():
        raise ValueError(f'Airfoil loft failed ({maker.GetStatus()})')
    return maker.Shape()


def airfoil_witness(name, radius, phase, height, pitch, camber, thickness):
    x, y = at_angle(radius, 0, phase)
    points = [[x, y-(camber+off)*sin(pitch), height+(camber+off)*cos(pitch)] for off in (-3.5, 3.5)]
    return dict(name=name,kind='wall',start_mm=points[0],end_mm=points[1],expected_mm=thickness)


def build_nickel_blisk():
    hub = profile([(35,0),(73,0),(76,1.5),(130,1.5),(134,0),(146,0),(148,2),
                   (148,30),(146,34),(134,34),(131,32),(74,32),(72,36),
                   (40,36),(38,34),(35,34)])
    part = Part(hub, '环形锻坯和变截面盘缘')
    blade = meridional_loft([
        (142,0,20,27,3.8,.82,1.3),
        (153,.025,19,28,3.3,.74,1.6),
        (167,.073,20,26,2.55,.59,1.55),
        (185,.105,21,23,1.75,.41,1.25),
        (205,.113,23,19,1.18,.27,1.00),
    ])
    count = 36
    part.add(compound(rotate(blade, i*tau/count) for i in range(count)), '自由曲面扭转叶片阵列', count)
    part.cut(ring_cutter(81, 124, -1, 26), '盘背减重深环腔', depth_mm=23.5)
    part.cut(ring_cutter(83, 121, 27.8, 8), '盘面浅环腔与对侧薄腹板', designed_web_mm=2.8)
    part.cut(cylinder(0,0,29,39.3,8.5), '轮毂阶梯孔口')
    part.counterbores(polar(54, 18, .10), 2.05, 3.65, 36, 3.8)
    part.cut(ring_cutter(58, 60.3, 34.6, 2.4), '轮毂端面密封槽', depth_mm=1.4)
    return part


def build_triple_splitter():
    hub = profile([(0,0),(22,0),(25,1.6),(72,1.6),(74,2.2),(74,5.3),
                   (64,5.8),(49,7.8),(37,10.5),(27,14),(20,21),(15,29),
                   (12,31),(0,31)])
    part = Part(hub, '带后盖盘的回转轮毂')
    tip = (73,.57,6.5,6.7,1.28,1.45,.31)
    stages = [
        ('主叶片自由曲面', (0.,), [(14,-.65,27.2,12.0,2.55,1.30,.9),
                                  (23,-.47,23,15.2,2.30,1.36,.83),
                                  (35,-.20,18.3,18.2,2.02,1.42,.78),
                                  (49,.10,13.2,16.9,1.78,1.47,.66),
                                  (62,.37,9.3,11.3,1.46,1.51,.49), tip]),
        ('一级分流叶片自由曲面', (.50,), [(31,-.27,13.6,7.6,1.93,1.16,.52),
                                         (39,-.10,15.6,14.4,1.86,1.40,.73),
                                         (50,.12,12.5,16.4,1.68,1.47,.64),
                                         (63,.39,9.0,10.7,1.40,1.51,.44), tip]),
        ('二级分流叶片自由曲面', (.25,.75), [(44,-.01,10.9,7.0,1.65,1.21,.40),
                                            (53,.16,11.5,13.4,1.57,1.45,.54),
                                            (63,.39,8.7,10.1,1.36,1.50,.46),tip]),
    ]
    for kind, phases, sections in stages:
        blade = meridional_loft(sections)
        angles = [(i+phase)*tau/6 for i in range(6) for phase in phases]
        part.add(compound(rotate(blade, angle) for angle in angles), kind, len(angles))
    part.cut(cylinder(0,0,-1,7.1,33), '精密轴孔')
    part.cut(cylinder(0,0,-1,10.0,5), '背面定位沉台')
    part.cut(box(6.6,-1.3,-1,2.0,2.6,33), '轴孔键槽')
    part.cut(ring_cutter(39, 67, -1, 4.4), '背盘减重通道', depth_mm=1.8)
    return part


FAN_SECTIONS = [
    (15,0,0,40,12,.54,3.0),
    (39,-8,2,46,13,.39,3.8),
    (70,-14,4,54,14,.22,4.7),
    (105,-11,2,62,13,.08,4.9),
    (143,0,-3,66,10.5,-.05,4.2),
    (177,15,-9,64,8.0,-.17,3.3),
    (200,29,-15,56,6.7,-.26,2.8),
]


def fan_airfoil(section, bay=None):
    z, x, y, chord, thickness, pitch, camber = section
    points = []
    for i in range(32):
        angle = i*tau/32
        u = cos(angle)
        if bay is not None:
            u = bay*.415+.345*u
        skin = thickness/2*sqrt(max(0,1-u*u))*(1-.19*u)
        t = skin*(1 if i < 16 else -1)
        if bay is not None:
            t = (skin-1.10)*sin(angle)
        a,b = at_angle(chord*u/2, camber*(1-u*u)+t, pitch)
        points.append((x+a,y+b,z))
    return spline_wire(points)


def build_hollow_fan():
    root = [(-12,0),(12,0),(16,5.4),(13.2,7.6),(17.7,12.1),
            (16.9,15.5),(-16.9,15.5),(-17.7,12.1),(-13.2,7.6),(-16,5.4)]
    base = BRepBuilderAPI_MakeFace(polygon((x,-8.6,z) for x,z in root)).Face()
    part = Part(BRepPrimAPI_MakePrism(base,gp_Vec(0,17.2,0)).Shape(), '带对称扣位的燕尾叶根')
    platform = prism([(-23,-10),(-13,-15),(16,-14),(24,-7),(23,11),(12,15),(-17,13),(-24,4)], 4.6, 14.2)
    part.add(platform, '扇形承力缘板')
    part.add(loft(fan_airfoil(s) for s in FAN_SECTIONS), '弯掠宽弦扭转薄壳外形')
    for bay in (-1, 1):
        cutter = loft(fan_airfoil(s, bay) for s in FAN_SECTIONS[1:-1])
        part.cut(cutter, '封闭曲线内舱', chamber='前舱' if bay<0 else '后舱')
    part.cut(compound(cylinder(x,-12,10.8,1.65,24,(0,1,0)) for x in (-7.0,7.0)),
             '叶根横向定位孔', 2)
    return part


CASES = [
    dict(id='TW-04', slug='nickel_compressor_blisk', name='镍合金高压压气机整体叶盘', build=build_nickel_blisk,
         sources=[
             dict(title='MTU Aero Engines｜PW1100G-JM 镍合金整体叶盘制造',
                  url='https://www.mtu.de/newsroom/press/press-archive/press-archive-detail/mtu-aero-engines-develops-new-process-for-manufacturing-nickel-ibrs/',
                  evidence='正文明确对应 A320neo 的 PW1100G-JM 第五、六级高压压气机，公开转子约 450 mm 外径、镍合金、复杂叶型和精密电解加工。'),
             dict(title='MTU Aero Engines｜PW1000G 整体叶盘照片 F1',
                  url='https://www.mtu.de/fileadmin/EN/6_Career/Learners/Teaching_material_for_teachers_and_students/Learners_Teaching_material_Booklet.pdf#page=30',
                  evidence='第 30 页 F1 标注 PW1000G 的整体叶盘，展示环形盘体、轴孔及周向密排叶片。')],
         material='工业来源公开的材料为镍合金。模型关联的工艺为镍合金精密电解加工。',
         fidelity='参照环形一体盘和密排扭转叶片。模型叶尖外径约 412 mm，36 片、叶型站位、定位孔系和双面环腔均为测试设计。',
         inspection='狭窄叶间通道限制电极接近，薄叶片及双面去料留下的薄腹板降低局部刚度。检查扭转叶型、叶尖厚度、薄腹板厚度、安装孔和同轴装夹基准。原型资料中的微米级数值对应 PECM 的加工间隙。',
         witnesses=[airfoil_witness('密排叶片展向外段薄壁',185,.105,21,.41,1.25,1.75),
                    dict(name='双面环腔之间薄腹板',kind='wall',start_mm=[98,0,24],end_mm=[98,0,30],expected_mm=2.8),
                    dict(name='背面环腔底深',kind='depth',start_mm=[98,0,1.5],end_mm=[98,0,26],expected_mm=23.5)],
         view=(.93,-1.12,1.52)),
    dict(id='TW-05', slug='titanium_triple_splitter_impeller', name='钛合金三分流离心叶轮', build=build_triple_splitter,
         sources=[
             dict(title='Makino 原厂｜D300 五轴钛合金叶轮实切视频',
                  url='https://www.makino.com/resources/content-library/videos/archive/titanium-impeller-machining-on-a-d300-5-axis-vmc/199',
                  evidence='Makino 的 D300 五轴加工视频以钛合金离心叶轮为实际工件，展示分流间距和刀具接近。'),
             dict(title='Makino Inc. 官方视频｜成件叶片数量与材料',
                  url='https://www.youtube.com/watch?v=-Kmomz_JU1U',
                  evidence='原厂视频简介明确 Ti-6Al-4V、六片主叶片、六片分流叶片及十二片次级分流叶片。')],
         material='原厂公开实际工件材料为 Ti-6Al-4V。',
         fidelity='保留开式轮背、深窄叶间通道和 6/6/12 叶片分组。叶型曲线、轮径、键槽和轮背减重槽为测试设计。',
         inspection='薄叶顶振动和钛合金加工热影响叶型轮廓与表面质量。分别扫描三组叶片的压力侧与吸力侧，量测代表性截面厚度、轴孔圆度和叶尖跳动，并在弯曲通道内抽查表面粗糙度。',
         witnesses=[airfoil_witness('主叶片出口侧薄壁',62,.37,9.3,1.51,.49,1.46),
                    dict(name='背盘环腔顶的薄底',kind='wall',start_mm=[60,6,2.8],end_mm=[60,6,6.9],expected_mm=2.893433),
                    dict(name='叶间槽入口基准至轮背',kind='depth',start_mm=[30,0,27],end_mm=[30,0,12.5],expected_mm=14.05)],
         view=(1.03,-1.18,1.37)),
    dict(id='TW-06', slug='hollow_wide_chord_fan', name='钛合金后掠宽弦空心风扇叶片', build=build_hollow_fan,
         sources=[
             dict(title='Rolls-Royce｜空心后掠钛风扇与内加强结构',
                  url='https://www.rolls-royce.com/media/our-stories/discover/2021/our-sustainability-journey.aspx',
                  evidence='正文描述民航 Trent 家族的后掠外形、钛合金薄壳、空心加强结构和超塑成形／扩散连接。'),
             dict(title='Rolls-Royce｜Seletar 宽弦风扇叶片生产和表面扫描',
                  url='https://www.rolls-royce.com/country-sites/sea/our-stories/2017/seletar-campus-and-singapore-s-technological-vision.aspx',
                  evidence='第 1 节介绍 Seletar 实际生产的空心宽弦钛风扇叶片及以高密度采样扫描全表面的检验。'),
             dict(title='Rolls-Royce 官方视频｜Making a Fan Blade',
                  url='https://www.youtube.com/watch?v=D606YhPN7R0',
                  evidence='官方视频补充原型叶片外形、空心减重与尺寸检验。')],
         material='Rolls-Royce 公开的材料为钛合金。',
         fidelity='保留后掠、宽弦、扭转薄壳和跨展向的内支撑概念。双舱布局、根部扣位、具体剖面及壁厚为测试设计。',
         inspection='长展向的薄壳可能在加工与支撑解除后回弹。外表面扫描对照多站位叶型，用 CT 或超声核对内壁厚度、舱形和加强区，关键验收值以工程定义为准。',
         witnesses=[dict(name='中展向前舱的薄皮',kind='wall',start_mm=[-24.65,5.14,105],end_mm=[-25.45,15.12,105],expected_mm=1.105639)],
         section=105, view=(.93,-1.63,.69)),
]
