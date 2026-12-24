"""Civil aerospace workpieces built from public industrial reference geometry."""

from src.dataset.industrial_single_geometry import (
    Part, compound, cylinder, loft, polygon, slot,
)
from src.dataset.thinwall_aero import _rounded_prism


def a320_rib():
    perimeter = [(-221,-56),(-206,-76),(-119,-82),(181,-61),(216,-42),(214,29),
                 (172,59),(86,77),(-57,94),(-200,90),(-219,72)]
    part = Part(_rounded_prism(perimeter, 0, 31, 8), '弧缘梯形翼肋坯')
    aperture = [(-117,-7),(-97,-25),(-58,-31),(69,-29),(104,-18),(111,0),
                (94,18),(43,31),(-65,31),(-105,21)]
    part.cut(_rounded_prism(aperture, -1, 33, 9.5), '翼肋主长通窗')
    outer_cells = (
        [(-191,11),(-189,61),(-164,73),(-125,66),(-121,33),(-148,9)],
        [(-184,-54),(-168,-60),(-107,-57),(-114,-31),(-157,-18),(-191,-29)],
        [(128,-37),(175,-44),(192,-28),(192,16),(176,36),(132,42),(112,24),(127,6)],
    )
    part.cut(compound(_rounded_prism(cell, 2.15, 32, 4) for cell in outer_cells),
             '端部异形深腔与对角薄筋', len(outer_cells), floor_mm=2.15)
    upper = [(-91,48),(-62,38),(33,40),(81,32),(116,37),(127,54),(75,64),(-58,77),(-99,69)]
    lower = [(-98,-43),(-58,-41),(56,-38),(109,-24),(111,-45),(68,-55),(-35,-60),(-99,-63)]
    part.cut(compound(_rounded_prism(cell, 3.4, 33, 3.2) for cell in (upper, lower)),
             '主通窗两侧带弧角的阶梯腔', 2, floor_mm=3.4)
    back_cells = ([(-177,-13),(-156,-9),(-122,2),(-140,6),(-177,4)],
                  [(115,-3),(123,-8),(122,7),(114,16)])
    part.cut(compound(_rounded_prism(cell, -1, 17.4, 1.25) for cell in back_cells), '背面局部减重腔', 2)
    part.counterbores([(-204,-30),(-203,51),(201,-20),(201,18),(-113,77),(65,71)],2.3,4,31,3.8)
    part.cut(slot(-35,83,27,2.4,-1,33), '上缘定位长圆孔')
    return part


def _channel_wire(x, width, bottom, top):
    span = width*.84
    # Width and floor are machine-checkable at the section station; the loft creates continuity along X.
    yz = [(-span,bottom),(span,bottom),(width,bottom+4),(width,top),(-width,top),(-width,bottom+4)]
    return polygon((x,y,z) for y,z in yz)


def boom_air_scoop():
    stations = [(-112,11,30,35),(-83,18.3,25.5,35.9),(-52,24.7,17,37.5),(-13,35.8,5,39.6),
                (30,44.5,-1,47.5),(67,48.2,0.5,50),(93,48.8,9,54)]
    shell = loft([_channel_wire(*station) for station in stations])
    part = Part(shell, '渐扩变深的放样进气壳毛坯')
    pads = [cylinder(88,y,28,8.5,11,(1,0,0)) for y in (-52,52)]
    part.add(compound(pads), '出口一体式耳垫', 2)
    start, finish = (-114, *stations[0][1:]), (102, *stations[-1][1:])
    inner = [_channel_wire(x,width-1.4,bottom+1.4,top+14)
             for x,width,bottom,top in (start,*stations,finish)]
    part.cut(loft(inner), '曲面斜坡敞开深腔', side_wall_at_station_mm=1.4)
    vane = [polygon((x,y,z) for y,z in ((-.95,b-.8),(.95,b-.8),(.72,b+h),(-.72,b+h)))
            for x,b,h in [(-52,18.4,2.8),(-13,6.4,5.6),(30,.4,9.3),(67,1.9,7.2),(87,8.2,2.7)]]
    part.add(loft(vane), '顺坡纵向薄加强肋')
    part.cut(compound(cylinder(86,y,28,2.55,15,(1,0,0)) for y in (-54,54)), '出口轴向安装通孔', 2)
    return part


def _saddle_wire(x, width, bottom, top, y_shift=0):
    section = [(-width+1.5,bottom),(width-1.5,bottom),(width,bottom+2),
               (width,top),(1.2,top+.25),(-width,top-.4),(-width,bottom+2)]
    return polygon((x,y+y_shift,z) for y,z in section)


def a350_sensor_bracket():
    stations = [(-48,13,0,6,0),(-32,14.2,0,14,.2),(-13,12.5,1.4,21,1.4),
                (0,11.8,5,27.5,2.3),(18,13.4,14,34.8,3.5),(29,15.2,26,38,2.5),
                (40,16.3,32,38,1.2),(54,14.8,32,38,0)]
    # Level the upper stations to distinguish the mounting head from the bent support.
    part = Part(loft([_saddle_wire(*st) for st in stations], ruled=False), '偏置弯曲的整体支座坯')
    ears = [cylinder(-45,y,.5,8,4.2) for y in (-15,15)]
    part.add(compound(ears), '双侧低端安装耳', 2)
    pocket_sections = [(-30,7.1,1.35,39,.2),(-13,10.8,2.75,41,1.4),(0,10.3,6.35,45,2.3),
                       (18,11.6,15.35,47,3.5),(27,9.8,26.8,48,2.8)]
    part.cut(loft([_saddle_wire(*row) for row in pocket_sections]), '弯曲过渡段深腔', nominal_floor_mm=1.35)
    part.holes([(-45,-17),(-45,17)],3.15,-1,9,'低端耳板安装通孔')
    part.holes([(37,-7),(47,-6.5),(37,8.5),(47,7.5)],1.9,29,13,'抬高安装头多孔座')
    part.cut(slot(38,1,9,1.25,34.5,6), '高位接口开口止位槽')
    return part


CASES = [
    dict(id='TW-11', slug='lauak_a320neo_rib5', name='A320neo 5 号翼肋结构参考件', build=a320_rib,
         sources=[dict(title='LAUAK 制造能力手册，Machining，Rib 5，A320 NEO – AIRBUS',
                       url='https://www.wiprolauak.com/wp-content/uploads/2019/10/EN-PLAQUETTE-LAUAK-2019-DOUBLE-PAGE-BD.pdf#page=8',
                       evidence='第 8 页硬金属铣削实例的独立工件照片。可辨识梯形轮廓、长通窗、弧形加强区和多个小安装孔。')],
         material='来源将样件列于硬金属铣削实例，合金牌号未披露。Ti-6Al-4V 是本模型工艺背景设定。',
         fidelity='按制造商照片重画外轮廓、长通窗、横向弧角加强区和安装孔。减重腔深度、余壁、孔径和孔位均为模型尺寸。',
         inspection='宽薄底及通窗边缘可在夹紧和卸夹两种状态下量取轮廓与剩余壁厚。深腔底与筋根可用于检查振纹和表面质量。',
         witnesses=[dict(name='左端腔底厚度',kind='wall',start_mm=[-158,41,-2],end_mm=[-158,41,4],expected_mm=2.15),
                    dict(name='左端敞口腔深',kind='depth',start_mm=[-158,41,31],end_mm=[-158,41,1],expected_mm=28.85),
                    dict(name='中央通窗上侧薄底',kind='wall',start_mm=[-34,55,-2],end_mm=[-34,55,5],expected_mm=3.4)],
         view=(.58,-1.23,2.35)),
    dict(id='TW-12', slug='boom_xb1_titanium_air_scoop', name='XB-1 钛合金薄壁进气罩参考件', build=boom_air_scoop,
         sources=[dict(title='VELO3D 与 Boom Supersonic，3D Printing Flight Hardware for Supersonic Aircraft',
                       url='https://cdn.goengineer.com/velo3d_boomxb1_casestudy.pdf#page=2',
                       evidence='第 1–3 页公示实际制造的 NACA 进气部件、安装示意、Ti-6Al-4V 材料，以及在薄壁上增设加强肋的工艺。'),
                  dict(title='VELO3D，Boom Supersonic Rolls Out XB-1 Aircraft with Flight Hardware Components',
                       url='https://ir.velo3d.com/news-events/press-releases/detail/39/boom-supersonic-rolls-out-xb-1-aircraft-with-flight',
                       evidence='制造方确认已制造并装入 XB-1 试飞机的钛合金零件；外形类别与案例图对应。')],
         material='来源记录 Ti-6Al-4V、金属粉末床熔融与后处理。模型采用该材料描述。',
         fidelity='按公开示意重建单件渐扩斜坡、自由曲面薄壁、局部加强筋和耳垫。截面、下陷深度和安装孔为自定义识别样本几何。',
         inspection='长而薄的双侧壳壁容易受成形收缩或后续装夹影响。可测自由曲面的轮廓、横截面壁厚、出口安装面平面度和内表面质量。',
         witnesses=[dict(name='渐扩段侧壁厚度',kind='wall',start_mm=[30,40,24],end_mm=[30,48,24],expected_mm=1.4),
                    dict(name='坡底薄板垂向厚度',kind='wall',start_mm=[30,13,-4],end_mm=[30,13,3],expected_mm=1.4),
                    dict(name='同截面开口至坡底深度',kind='depth',start_mm=[30,13,47.5],end_mm=[30,13,-.25],expected_mm=47.1)],
         view=(-.77,-1.68,1.22),section=30,section_axis='x'),
    dict(id='TW-13', slug='liebherr_a350_titanium_sensor_bracket', name='A350XWB 钛合金锁撑感应支座参考件', build=a350_sensor_bracket,
         sources=[dict(title='EASA CM-S-008 Issue 04 附件，Airframe Example 4',
                       url='https://www.easa.europa.eu/en/downloads/142440/en#page=16',
                       evidence='第 16–17 页展示 Liebherr 的独立钛合金感应支座照片及在 A350XWB 锁撑上的位置。明确列出 Ti-6Al-4V 粉床激光熔融和无损检测。'),
                  dict(title='Liebherr Airbus A350 商用飞机案例',
                       url='https://www.liebherr.com/en-int/aerospace-and-transportation-systems/markets/commercial-aircraft/case-studies/a350-7174892',
                       evidence='供应商确认 A350 前起落架接近传感器支座已完成认证交付。')],
         material='来源明确 Ti-6Al-4V。模型沿用该牌号作为加工和检测背景。',
         fidelity='提取照片可辨的高低端错位弯曲、双低位安装耳和高位多孔座。弯曲薄底腔、壁厚、槽及孔阵列按识别目标建模，安装尺寸由模型设定。',
         inspection='把低位耳板与高位多孔座分别作为测量基准，检查变截面壁厚、孔轴相对位置与卸夹变形。EASA 案例记载实物包含目视、荧光渗透、尺寸和 X 射线检查。',
         witnesses=[dict(name='弯曲支撑段薄底垂向厚度',kind='wall',start_mm=[0,2.5,3],end_mm=[0,2.5,8],expected_mm=1.35),
                    dict(name='弯段腔深',kind='depth',start_mm=[0,2.5,27.72],end_mm=[0,2.5,5.5],expected_mm=21.37)],
         view=(-1.12,-1.55,1.8)),
]
