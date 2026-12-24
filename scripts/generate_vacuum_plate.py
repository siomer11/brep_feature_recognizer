"""Single STEP demonstrator based on Pierson SV3-Top-914 and SmartVac 3 Rev F."""
from pathlib import Path
import sys
import csv
import hashlib
from collections import Counter
from math import cos, sin, tau, pi

import numpy as np
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeWire, BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepClass3d import BRepClass3d_SolidClassifier
from OCC.Core.GC import GC_MakeArcOfCircle
from OCC.Core.TopAbs import TopAbs_SOLID, TopAbs_IN
from OCC.Core.gp import gp_Pnt, gp_Vec

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.dataset.industrial_single_geometry import Part, box, cylinder, rectangle, polar
from src.dataset.assembly_benchmark import _checked_shape, _shape_map, _write_step, match_roundtrip_faces
from src.instances.data import validate_face_order
from src.parsing.step_parser import STEPParser
from scripts.generate_industrial_single_testset import solid_metrics, write_json, SURFACES
from scripts.generate_sourced_thinwall_testset import measure_witness, smoke_recognition

NAME='VP-01'
OUT=ROOT/'data'/'VP-01'
W,H,T,G,GD,PORT,FLOW=[round(v*25.4,6) for v in (14,9.5,.375,.118,.095,.157,.040)]
CENTERS=dict(A=(-108,54),B=(0,54),C=(108,54),D=(-108,-54),E=(0,-54),F=(108,-54))
FEEDS=dict(A=(28,0),B=(0,0),C=(0,0),D=(-24,-20),E=(0,24),F=(-25,0))
SOURCES=[
    dict(title='Pierson Workholding · SV3-Top-914',url='https://store.piersonworkholding.com/SmartVac-3-Top-Plate--95-x-14-x-375_p_15.html',
         evidence='9.5 × 14 × 0.375 in 可定制顶板、定位螺栓与抽气通孔。产品页给出的槽深为 0.100 in。'),
    dict(title='SmartVac 3 Manual · Rev F · II-2 A–E / Fig. 3',url='https://piersonworkholding.com/downloads/vacuum-chuck/SmartVac-3-Manual-Rev-F.pdf#page=1',
         evidence='按手册取刀径 0.118 in、槽深 0.095 in、真空孔径 0.157 in、浅槽 0.040 in。孔落入背腔，贯通加工区另设密封隔离。'),
    dict(title='SmartVac 3 · Customizable Top Plates',url='https://piersonworkholding.com/vacuum-chuck/',
         evidence='背面预铣型腔供真空接入。')]

def rounded(points,r,z,h):
    """Prismatic polygon with tangent arcs at convex and reentrant corners."""
    def unit(v):
        return v/np.linalg.norm(v)
    def p(a):
        return gp_Pnt(float(a[0]),float(a[1]),z)
    a=np.asarray(points,float)
    arcs=[]
    for i,b in enumerate(a):
        v=unit(a[i-1]-b)
        w=unit(a[(i+1)%len(a)]-b)
        angle=np.arccos(np.clip(v@w,-1,1))/2
        radius=r[i] if isinstance(r,list) else r
        t=radius/np.tan(angle)
        arcs.append((p(b+t*v),p(b+unit(v+w)*radius*(1/np.sin(angle)-1)),p(b+t*w)))
    wire=BRepBuilderAPI_MakeWire()
    for i,(start,mid,end) in enumerate(arcs):
        wire.Add(BRepBuilderAPI_MakeEdge(arcs[i-1][2],start).Edge())
        wire.Add(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(start,mid,end).Value()).Edge())
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire.Wire()).Face(),gp_Vec(0,0,h)).Shape()

def oval(a,b,r,z,h):
    a,b=np.array(a,float),np.array(b,float)
    t=(b-a)/np.linalg.norm(b-a)*r
    v=np.array([-t[1],t[0]])
    def p(q):
        return gp_Pnt(*q,z)
    wire=BRepBuilderAPI_MakeWire()
    for u,w,m,e in [(a-v,b-v,b+t,b+v),(b+v,a+v,a-t,a-v)]:
        wire.Add(BRepBuilderAPI_MakeEdge(p(u),p(w)).Edge())
        wire.Add(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(p(w),p(m),p(e)).Value()).Edge())
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire.Wire()).Face(),gp_Vec(0,0,h)).Shape()

def minus(a,b):
    return _checked_shape(BRepAlgoAPI_Cut(a,b))

def union(a,b):
    return _checked_shape(BRepAlgoAPI_Fuse(a,b))

def blank():
    return rounded(rectangle(0,0,W/2,H/2),8,0,T)

def build():
    part=Part(blank(),'圆角板坯')
    def cut(tool,kind,xy,depth,group,side='正面',**kw):
        part.cut(tool,kind,xy_mm=list(xy),zone=zone,side=side,depth_mm=depth,group=group,**kw)
    for zone,(x,y) in CENTERS.items():
        def xy(i,j):
            return (x+i,y+j)
        def seal(profile,kind,center):
            cut(minus(profile(G/2),profile(-G/2)),kind,center,GD,'密封',width_mm=G)
        def line(a,b,main=False,depth_override=None):
            depth=depth_override or (FLOW if main else .76)
            r=1.5 if main else 1.15
            a,b=xy(*a),xy(*b)
            cut(oval(a,b,r,T-depth,depth+1),'圆端盲槽',np.mean([a,b],axis=0),depth,'分流',width_mm=r*2,ends_mm=[a,b])
        def sealpoly(offset,r,kind):
            seal(lambda d: rounded([xy(*p) for p in offset(d)],[r-d if i in ({3} if zone=="D" else {3,4} if zone=="F" else {}) else r+d for i in range(len(offset(d)))],T-GD,GD+1),kind,(x,y))
        def loop(r,depth,group):
            cut(minus(cylinder(x,y,T-depth,r+G/2,depth+1),cylinder(x,y,T-depth-1,r-G/2,depth+3)),
                '圆环槽',(x,y),depth,group,pitch_radius_mm=r,width_mm=G)
        if zone=='A':
            loop(41,GD,'密封')
            loop(15,GD,'密封')
            loop(28,FLOW,'分流')
            for i in range(8):
                t=i*tau/8
                line((20*cos(t),20*sin(t)),(36*cos(t),36*sin(t)))
            cut(union(cylinder(x,y,-1,5.5,T+2),cylinder(x,y,T-3,9,4)),'柱形沉头通孔',(x,y),T,'贯穿',diameter_mm=11,head_mm=18,head_depth_mm=3)
        elif zone=='B':
            sealpoly(lambda d:rectangle(0,0,45+d,40+d),11,'圆角矩形环槽')
            for v in (-21,0,21):
                line((-36,v),(36,v),True)
            for u in (-28,-14,0,14,28):
                line((u,-31),(u,31))
        elif zone=='C':
            sealpoly(lambda d:polar(46+d/cos(pi/6),6),7,'六边形环槽')
            cut(cylinder(x,y,T-1.6,10,2.6),'圆形浅腔',(x,y),1.6,'分流',diameter_mm=20)
            for i in range(12):
                t=tau*i/12
                r=32 if i%2 else 37
                line((7*cos(t),7*sin(t)),(r*cos(t),r*sin(t)),True)
        elif zone=='D':
            sealpoly(lambda d:[(-44-d,-40-d),(44+d,-40-d),(44+d,-3+d),(-5+d,-3+d),(-5+d,40+d),(-44-d,40+d)],7,'L 形环槽')
            line((-24,-31),(-24,31),True,.90)
            line((-36,-20),(35,-20),True)
            for v in (-6,8,22):
                line((-36,v),(-14,v))
            for u in (-8,8,24):
                line((u,-32),(u,-11))
            c=xy(20,19)
            cut(union(rounded(rectangle(*c,15,10),3,-1,T+2),rounded(rectangle(*c,19,14),5,T-2,3)),
                '带止口矩形通窗',c,T,'贯穿',window_mm=[30,20],shoulder_mm=[38,28,2])
        elif zone=='E':
            for radius,dep in [(37,GD),(12,GD),(24,FLOW)]:
                def path(d):
                    return oval(xy(-9,0),xy(9,0),radius+d,T-dep,dep+1)
                cut(minus(path(G/2),path(-G/2)),'长圆环槽',(x,y),dep,'分流' if dep==FLOW else '密封',width_mm=G,end_radius_mm=radius)
            for sign in (-1,1):
                for i in (-2,-1,0,1,2):
                    t=i*pi/5
                    line((sign*(9+17*cos(t)),17*sin(t)),(sign*(9+32*cos(t)),32*sin(t)))
            cut(oval(xy(-9,0),xy(9,0),6,-1,T+2),'长圆通孔',(x,y),T,'贯穿',width_mm=12,length_mm=30)
        else:
            sealpoly(lambda d:[(-45-d,-40-d),(45+d,-40-d),(45+d,-14+d),(-5+d,-14+d),
                               (-5+d,14-d),(45+d,14-d),(45+d,40+d),(-45-d,40+d)],7,'C 形环槽')
            line((-25,-31),(-25,31),True)
            for v in (-31,-23,23,31):
                line((-35,v),(35,v))
            for v in (-11,0,11):
                line((-36,v),(-14,v))
            cut(rounded(rectangle(*xy(19,0),18,8),3,T-3.5,4.5),'圆角矩形盲腔',xy(19,0),3.5,'型腔',size_mm=[36,16])
            for u in (9,29):
                cut(cylinder(*xy(u,0),T-7,3,8),'腔底盲孔',xy(u,0),3.5,'孔系',diameter_mm=6,start_z_mm=T-3.5)
        # Custom underside plenum with uncut supporting islands. No enclosed undercuts.
        cx=x if zone not in ('D','F') else x-24
        half=36 if cx==x else 14
        recess=rounded(rectangle(cx,y,half,32),8,-1,3)
        if zone=='A':
            recess=minus(recess,cylinder(x,y,-2,14,5))
        if zone=='E':
            recess=minus(recess,oval(xy(-9,0),xy(9,0),11,-2,5))
        pads=[(cx+i,y+j) for i in (-24,24) for j in (-19,19)] if cx==x else [(cx,y+13),(cx,y-9)]
        for px,py in pads:
            recess=minus(recess,cylinder(px,py,-2,4.5,5))
        cut(recess,'留岛背腔',(cx,y),2,'背腔','背面',size_mm=[half*2,64],pads_mm=pads,pad_diameter_mm=9)
        f=xy(*FEEDS[zone])
        cut(cylinder(*f,-1,PORT/2,T+2),'直通孔',f,T,'孔系',diameter_mm=PORT,use='真空口')
        print(zone,len(part.features),flush=True)

    zone='边框'
    for k in (-1,1):
        for s in (-1,1):
            x,y=k*165,s*108
            cut(union(cylinder(x,y,-1,4.5,T+2),cylinder(x,y,T-4,8,5)),'柱形沉头通孔',(x,y),T,'孔系',diameter_mm=9,head_mm=16,head_depth_mm=4)
            x,y=k*54,s*108
            def race(r,z):
                return oval((x-8,y),(x+8,y),r,z,T+1-z)
            cut(union(race(3.2,-1),race(6,T-3.2)),'阶梯长圆通孔',(x,y),T,'贯穿',width_mm=6.4,head_width_mm=12,head_depth_mm=3.2)
            for t in (23,78,101,128,145):
                x=k*t
                cut(cylinder(x,y,T-6,3,7),'平底盲孔',(x,y),6,'孔系',diameter_mm=6)
            x=k*166
            for t in (28,83):
                y=s*t
                cut(union(cylinder(x,y,T-7,2.6,8),cylinder(x,y,T-2.5,5,3.5)),'阶梯盲孔',(x,y),7,'孔系',diameter_mm=5.2,head_mm=10,head_depth_mm=2.5)
            y=s*55
            cut(rounded([(x+i,y+j) for i,j in polar(7.5,6)],1.5,T-4,5),'六边形盲腔',(x,y),4,'型腔',circumradius_mm=7.5)
        x=k*168
        cut(oval((x,0),(k*184,0),6,-1,T+2),'圆弧通槽',(x,0),T,'边缘',width_mm=12)
        y=k*116
        cut(oval((-12,y+4*k),(12,y+4*k),6,T-3.2,4.2),'横向圆端盲槽',(0,y+4*k),3.2,'边缘',width_mm=12)
        for u in (-112,112):
            cut(box(u-8,min(k*115,k*124),T-2.6,16,9,3.6),'矩形开口盲槽',(u,y),2.6,'边缘',width_mm=16)
    zone='中梁'
    for k in (-1,1):
        for u in (20,88,128):
            x=k*u
            cut(cylinder(x,0,-1,3.25,T+2),'直通孔',(x,0),T,'孔系',diameter_mm=6.5)
        for u in (42,106):
            x=k*u
            cut(rounded([(x+i,j) for i,j in polar(7,6)],1.3,-1,T+2),'六边形通孔',(x,0),T,'贯穿',circumradius_mm=7)
        x=k*65
        cut(rounded([(x-9,-6),(x+9,-6),(x,7)],1.8,T-3.2,4.2),'三角盲腔',(x,0),3.2,'型腔',span_mm=18)
        x=k*146
        cut(rounded(rectangle(x,0,7,5),2,-1,T+2),'圆角矩形通孔',(x,0),T,'贯穿',size_mm=[14,10])
    cut(oval((-6,0),(6,0),5,T-4,5),'腰形圆端腔',(0,0),4,'型腔',length_mm=22,width_mm=10)
    return part


def check_geometry(parsed,features,owners):
    from scripts.generate_industrial_single_testset import face_components
    surfaces=Counter()
    for face in parsed.faces:
        a=BRepAdaptor_Surface(face)
        k=SURFACES[int(a.GetType())]
        surfaces[k]+=1
        if k=='plane':
            nz=abs(a.Plane().Axis().Direction().Z())
            assert min(abs(1-nz),nz)<1e-8
        else:
            assert k=='cylinder' and abs(a.Cylinder().Axis().Direction().Z())>1-1e-8
    groups=face_components([i for i,v in enumerate(owners) if v],parsed.face_adj_list)
    components=[{owners[i] for i in g} for g in groups]
    expected=[]
    for z in CENTERS:
        ids=[f['feature_id'] for f in features[1:] if f['parameters']['zone']==z and
             (f['parameters']['group'] in ('分流','背腔') or f['parameters'].get('use')=='真空口')]
        if set(ids) not in components:
            raise ValueError(f'Unexpected network for {z}: {ids} vs {[v for v in components if v.intersection(ids)]}')
        expected.append(ids)
    print('Network faces confirmed',flush=True)
    removed=minus(blank(),parsed.shape)
    voids=_shape_map(removed,TopAbs_SOLID)
    assert voids.Extent()==len(groups),(voids.Extent(),len(groups))
    classes=[BRepClass3d_SolidClassifier(voids.FindKey(i+1)) for i in range(voids.Extent())]
    def locate(point):
        ids=[]
        for i,c in enumerate(classes):
            c.Perform(gp_Pnt(*point),1e-6)
            if c.State()==TopAbs_IN:
                ids.append(i)
        assert len(ids)==1,(point,ids)
        return ids[0]
    circuits={}
    for z,(x,y) in CENTERS.items():
        u,v=FEEDS[z]
        void=locate((x+u,y+v,T/2))
        assert void==locate((x+u,y+v,1))==locate((x+u,y+v,T-.3))
        for f in features[1:]:
            p=f['parameters']
            if p['zone']==z and 'ends_mm' in p:
                for a,b in p['ends_mm']:
                    assert locate((a,b,T-.35))==void
        circuits[z]=void
    assert len(set(circuits.values()))==6
    witnesses=[]
    for name,x,y,d,back in [('A 外圈密封槽',-149,54,GD,False),('B 主流道',7,54,FLOW,False),
                             ('C 辐射流道',130,54,FLOW,False),('D 背腔',-132,-54,2,True),
                             ('E 长圆环槽',0,-91,GD,False),('F 支路',116,-23,.76,False),
                             ('边框阶梯孔台肩',166,83+4,2.5,False)]:
        witnesses.append(measure_witness(parsed,dict(name=name,kind='depth',start_mm=[x,y,0 if back else T],
                                         end_mm=[x,y,4.5],expected_mm=d)))
    return dict(surfaces=surfaces,axis='Z',setup_sides=['+Z','-Z'],removed_volume_components=voids.Extent(),
                separated_circuits=6,network_feature_ids=dict(zip(CENTERS,expected)),measurements=witnesses)

def generate():
    OUT.mkdir(exist_ok=True,parents=True)
    part=build()
    before,_=solid_metrics(part.shape)
    path=OUT/(NAME+'.step')
    _write_step(_shape_map(part.shape,TopAbs_SOLID).FindKey(1),path)
    parsed=STEPParser(heal_topology=False).parse(path)
    validate_face_order(parsed)
    volume,size=solid_metrics(parsed.shape)
    assert np.allclose(size,[W,H,T]) and abs(before-volume)<1e-6*volume
    mapping=match_roundtrip_faces([f for f,_ in part.faces],parsed.faces)
    owners=[part.faces[i][1] for i in mapping]
    features=[dict(feature_id=i,**f,face_ids=[j for j,v in enumerate(owners) if v==i]) for i,f in enumerate(part.features)]
    assert all(f['face_ids'] for f in features)
    print('STEP confirmed',len(owners),flush=True)
    checks=check_geometry(parsed,features,owners)
    kinds=Counter(f['kind'] for f in features[1:])
    data=dict(id=NAME,step=path.name,name='六工位真空夹具顶板',units='mm',sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
              solid_count=1,face_count=len(owners),edge_count=len(parsed.edges),size_mm=[W,H,T],volume_mm3=volume,
              feature_count=len(features)-1,counts_by_kind=kinds,source_links=SOURCES,
              fidelity='按厂商外形尺寸及手册加工参数建模。六区布局、背腔、孔位、支路与测试特征为自定义设计，未验证互换性或吸附性能。',
              validation=dict(valid_before_and_after=True,volume_relative_error=abs(volume-before)/volume,**checks),
              face_index_basis='STEPParser(heal_topology=False), zero-based',face_to_operation=owners,
              label_source='CAD Boolean history, not predictions. Depth from local start plane or nominal plate thickness for through cuts.',
              features=features)
    write_json(OUT/'features.json',data)
    with (OUT/'features.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['编号','区域','加工面','功能组','几何特征','参考X_mm','参考Y_mm','名义切深_mm','面数','STEP回读面ID'])
        for f in features[1:]:
            p=f['parameters']
            writer.writerow([f['feature_id'],p['zone'],p['side'],p['group'],f['kind'],*[round(x,4) for x in p['xy_mm']],
                            p['depth_mm'],len(f['face_ids']),' '.join(map(str,f['face_ids']))])
    print('CAD verified',len(kinds),kinds,flush=True)
    smoke_recognition(OUT,[data])

if __name__=='__main__':
    generate()
