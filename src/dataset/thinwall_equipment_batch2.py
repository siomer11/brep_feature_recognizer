"""Industrial thin-wall tooling for a light source and a transmission cooler."""

from math import copysign, cos, pi, sin, tau

from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepClass3d import BRepClass3d_SolidClassifier
from OCC.Core.TopAbs import TopAbs_IN, TopAbs_SOLID
from OCC.Core.gp import gp_Pnt

from src.dataset.assembly_benchmark import _checked_shape, _shape_map
from src.dataset.industrial_single_geometry import (
    Part, compound, cylinder, loft, polygon, prism, rotate, slot, spline_wire,
)


def _extrusion_section(z, half_height):
    rail = half_height-.8
    outline = [(-10.8,-rail), (-8,-rail), (-7.1,-half_height), (7.1,-half_height), (8,-rail), (10.8,-rail),
               (10.8,rail), (8,rail), (7.1,half_height), (-7.1,half_height), (-8,rail), (-10.8,rail)]
    return polygon((x,y,z) for x,y in outline)


def lcls_profile():
    sections = [(-48,4.1), (-38,4.1), (-34,3), (34,3), (38,4.1), (48,4.1)]
    part = Part(loft((_extrusion_section(z,h) for z,h in sections), ruled=True), '挤压外廓与双端留厚过渡')
    part.cut(slot(0,0,11,2.5,-49,98), '长距离跑道形贯通真空腔', aperture_width_mm=11, aperture_height_mm=5)
    part.cut(compound(cylinder(x,y,-31,.49,62) for x in (-8.7,8.7) for y in (-2.23,2.23)),
             '外侧线圈纵向定位槽', 4)
    part.holes([(-9.45,0),(9.45,0)], .74,-49,98,'辅助纵向冷却孔', cooling_bore_diameter_mm=1.48)
    return part


def _runner_section(x, center_y, center_z, half_width, half_height):
    points = []
    for i in range(24):
        angle = i*tau/24
        cy, cz = cos(angle), sin(angle)
        points.append((x, center_y+half_width*copysign(abs(cy)**.70,cy),
                       center_z+half_height*copysign(abs(cz)**.70,cz)))
    return spline_wire(points)


def _oil_runner(y,z):
    # Sway between the pitch-controlled mouths leaves the adjoining runner walls intact.
    stations = [(-22,0,2.21),(-12,-.64,2.39),(0,0,2.44),(12,.64,2.39),(22,0,2.21)]
    return loft(_runner_section(x, y+offset, z, width, 1.55) for x,offset,width in stations)


def _collector_rows(levels):
    return [slot(x,0,27.8,.95,z-1.10,2.2,pi/2) for z in levels for x in (-17.3,17.3)]


def _cartridge_blank():
    return prism([(-20,-17.5),(-17.5,-20),(17.5,-20),(20,-17.5),(20,17.5),(17.5,20),
                  (-17.5,20),(-20,17.5)],30)


def cartridge():
    part = Part(_cartridge_blank(), '方形插芯毛坯与转角让位')
    oil_levels, water_levels = (4.5,12,19.5,27), (8.25,15.75,23.25)
    tracks = (-12,-6,0,6,12)
    part.cut(compound(_oil_runner(track,z) for z in oil_levels for track in tracks), '油侧四层曲面纵向深流道', 20,
             pitch_mm=6, layer_centers_mm=list(oil_levels))
    part.cut(compound(rotate(_oil_runner(track,z),pi/2) for z in water_levels for track in tracks), '水侧三层曲面横向深流道', 15,
             pitch_mm=6, layer_centers_mm=list(water_levels))
    part.cut(compound(_collector_rows(oil_levels)), '油侧层内集流深槽', 8)
    part.cut(compound(rotate(tool,pi/2) for tool in _collector_rows(water_levels)), '水侧层内集流深槽', 6)
    part.holes([(-17.3,0),(17.3,0)],1.26,3.8,27.2,'油侧分层连通端口')
    part.holes([(0,-17.3),(0,17.3)],1.24,7.5,24,'水侧分层连通端口')
    part.counterbores([(-16.9,-16.9),(16.9,16.9)],.67,1.58,30,2.15)
    return part


def check_cartridge_networks(parsed):
    removed = _checked_shape(BRepAlgoAPI_Cut(_cartridge_blank(), parsed.shape))
    voids = _shape_map(removed, TopAbs_SOLID)
    if voids.Extent() != 4:
        raise ValueError(f'Expected two networks and two isolated mounting bores, found {voids.Extent()} voids')
    classifiers = [BRepClass3d_SolidClassifier(voids.FindKey(i)) for i in range(1, voids.Extent()+1)]

    def owner(x,y,z):
        inside = []
        for i, classifier in enumerate(classifiers):
            classifier.Perform(gp_Pnt(x,y,z), 1e-6)
            if classifier.State() == TopAbs_IN:
                inside.append(i)
        if len(inside) != 1:
            raise ValueError(f'Channel center point has no unique void {(x,y,z)}')
        return inside[0]

    oil = {owner(0,y,z) for z in (4.5,12,19.5,27) for y in (-12,-6,0,6,12)}
    water = {owner(x,0,z) for z in (8.25,15.75,23.25) for x in (-12,-6,0,6,12)}
    if len(oil) != 1 or len(water) != 1 or not oil.isdisjoint(water):
        raise ValueError('The two channel networks must each be connected and mutually isolated')
    return dict(connected_voids=4, isolated_mounting_bores=2,
                connected_oil_channels=20, connected_water_channels=15, networks_mutually_isolated=True)


CASES = [
    dict(id='TW-19', slug='lcls_racetrack_vacuum_extrusion', name='LCLS 跑道形薄壁真空室剖段', build=lcls_profile,
         sources=[
             dict(title='Argonne / SLAC · Extruded Aluminum Vacuum Chambers for Insertion Devices',
                  url='https://proceedings.jacow.org/PAC2011/papers/thobs5.pdf#page=2',
                  evidence='图 2 与图 3 给出实际 LCLS 挤压截面、加工件和内表面磨粒流抛光。文中记载 0.5 mm 名义壁厚和实际完成并交付的 40 件。'),
             dict(title='LCLS-II Final Design Report · Figure 8-21',
                  url='https://epp.fnal.gov/DocDB/0016/001646/001/LCLS-II%20Design%20Report.pdf#page=323',
                  evidence='图 8-21 与第 8.5.3.1 节。LCLS-II 继承 LCLS 的内跑道形，公开 5 × 11 mm 孔口、6 mm 外高和外侧走线槽。'),
         ], material='公开资料为 6063 系挤压铝合金。LCLS-II 设计报告标注 6063-T6。',
         fidelity='按 5 × 11 mm 内跑道形、6 mm 中段外高和 0.5 mm 壁厚重建。将原型几米长的零件缩为 96 mm 的识别剖段，端部留厚过渡、槽端与冷却孔细节由本模型定义。',
         inspection='公开制造案例要求内壁沿挤压方向的粗糙度为 150–200 nm RMS，且 3.4 m 长段的外表面平整度优于 50 μm。模型可定位薄壁、外槽与端部过渡，实物可做厚度、平整度与泄漏检查。',
         witnesses=[dict(name='中段顶壁',kind='wall',start_mm=[0,2.0,0],end_mm=[0,3.6,0],expected_mm=.5),
                    dict(name='中段底壁',kind='wall',start_mm=[1.6,-2.0,12],end_mm=[1.6,-3.6,12],expected_mm=.5),
                    dict(name='端部留厚壁',kind='wall',start_mm=[0,2.0,43],end_mm=[0,4.9,43],expected_mm=1.6)],
         view=(.55,-1.7,1.08),section=0,section_view=(.31,-.34,2.6)),
    dict(id='TW-20', slug='conflux_gearbox_cooler_cartridge', name='变速箱油冷器薄壁换热插芯', build=cartridge,
         validate_extra=check_cartridge_networks,
         sources=[dict(title='Conflux Technology · Compact Cartridge 3D Printed Heat Exchanger',
                       url='https://www.confluxtechnology.com/resources/case-studies/compact-cartridge-3d-printed-heat-exchanger/',
                       evidence='原厂展示方形插芯、变速箱应用以及已制造实物的扫描、检漏和独立试验。设计包络为 40 × 40 × 30 mm，并讨论油水两侧歧管、翅片和流道。')],
         material='原厂案例公开为增材制造 AlSi10Mg。',
         fidelity='保留 40 × 40 × 30 mm 方形包络和单体插芯形式。内部用七层交替正交的样条通道及两个相互隔离的孔路网络重建。流道数量、壁厚和具体接口位置是本模型的几何设定。',
         inspection='原厂采用扫描核对加工形位并做气密性试验。模型适合对照内部曲面、薄隔壁与端口归属。实物检验可用 CT 测薄隔壁、检查残粉并对两个网络分别检漏。',
         witnesses=[dict(name='中部油水流道隔壁',kind='wall',start_mm=[0,0,12],end_mm=[0,0,15.75],expected_mm=.65),
                    dict(name='上部水油流道隔壁',kind='wall',start_mm=[0,0,23.25],end_mm=[0,0,27],expected_mm=.65),
                    dict(name='角部圆柱沉台',kind='depth',start_mm=[-16,-16.9,30],end_mm=[-16,-16.9,27.10],expected_mm=2.15)],
         view=(1.03,-1.25,1.15), section=15.75),
]
