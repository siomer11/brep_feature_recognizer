"""Independent mill-test coupons with Boolean-history supervision for axial cuts.

These small solids vary size, tool profile, depth, cut order and location. The data
source is the CAD kernel. There is no import of a test plate, label file or mesh.
"""
from math import cos, sin, tau
import random

import numpy as np
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeWire, BRepBuilderAPI_MakeEdge
from OCC.Core.GC import GC_MakeArcOfCircle
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.TopAbs import TopAbs_FACE

from .assembly_benchmark import _checked_shape, _shape_map
from .industrial_single_geometry import Part, box, cylinder, rectangle, polar
from .thinwall_aero import _rounded_prism, _prism
from src.parsing.step_parser import STEPParser

RECIPES=("drills","windows","pockets","ends","grid","rings","passes","radial","islands",
         "corner_loop","polygon_loop","race_loop","divided","feed")
EXTENDED=("opposed","drain","frames","interrupted_ring","hubbed","through_floor")
CONTEXT=("offset_loop","rear_exit","strip","web")


def offset_orthogonal(points, radius, offset, z, height):
    """Round an orthogonal CCW loop and offset both left and right turns."""
    arcs=[]
    v=np.asarray(points,dtype=float)
    for i,here in enumerate(v):
        a=np.sign(v[i-1]-here)
        b=np.sign(v[(i+1)%len(v)]-here)
        turn=a[1]*b[0]-a[0]*b[1]
        center=here+radius*(a+b)
        r=radius+turn*offset
        arcs.append([gp_Pnt(float(x),float(y),z) for x,y in
                     (center-r*b,center-r*(a+b)/np.sqrt(2.),center-r*a)])
    wire=BRepBuilderAPI_MakeWire()
    for i,(start,mid,end) in enumerate(arcs):
        wire.Add(BRepBuilderAPI_MakeEdge(arcs[i-1][-1],start).Edge())
        wire.Add(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(start,mid,end).Value()).Edge())
    return _prism(wire.Wire(),gp_Vec(0,0,height))


def capsule(a,b,r,z,length):
    """Prismatic, tangent cutter swept between a and b."""
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    u=(b-a)*r/np.linalg.norm(b-a)
    v=np.array([-u[1],u[0]])
    def point(q):
        return gp_Pnt(float(q[0]),float(q[1]),float(z))
    wire=BRepBuilderAPI_MakeWire()
    for x,y,tip,end in ((a-v,b-v,b+u,b+v),(b+v,a+v,a-u,a-v)):
        wire.Add(BRepBuilderAPI_MakeEdge(point(x),point(y)).Edge())
        arc=GC_MakeArcOfCircle(point(y),point(tip),point(end)).Value()
        wire.Add(BRepBuilderAPI_MakeEdge(arc).Edge())
    return _prism(wire.Wire(),gp_Vec(0,0,length))


def combine(first,second,subtract=False):
    return _checked_shape((BRepAlgoAPI_Cut if subtract else BRepAlgoAPI_Fuse)(first,second))


def coupon(recipe,seed):
    rng=random.Random(seed)
    rand=rng.uniform
    t=rand(8,21)
    ax,ay=rand(59,76),rand(45,53)
    if rng.random()<.6:
        shape=_rounded_prism(rectangle(0,0,ax,ay),0,t,rand(1,7))
    else:
        shape=box(-ax,-ay,0,2*ax,2*ay,t)
    part=Part(shape,"blank")
    def bore(x,y,r,z=-1,to=None):
        return cylinder(x,y,z,r,(t+1 if to is None else to)-z)
    def mill(a,b,r,d,kind="圆端盲槽"):
        part.cut(capsule(a,b,r,t-d,d+1),kind)
    def pocket(points,d,r):
        return _rounded_prism(points,t-d,d+1,r)
    def annulus(r,width,d):
        return combine(bore(0,0,r+width/2,t-d),bore(0,0,r-width/2,t-d-1,t+2),True)
    if recipe=="drills":
        for i,x in enumerate((-39,-12,14,39)):
            for y in (-23,4,27):
                radius=rand(1.3,4.6)
                bottom=rand(.08,.46)*t if i%2 else -1
                tool=bore(x,y,radius,bottom)
                if i>=2:
                    tool=combine(tool,bore(x,y,rand(1.3,1.95)*radius,t*rand(.52,.89)))
                part.cut(tool,("直通孔","平底盲孔","柱形沉头通孔","阶梯盲孔")[i])
    elif recipe=="windows":
        for j,y in enumerate((-24,19)):
            x=rand(-35,-28)
            a,b=(x-rand(3,10),y),(x+rand(3,10),y)
            r=rand(2,6)
            tool=capsule(a,b,r,-1,t+2)
            if j:
                tool=combine(tool,capsule(a,b,r+rand(1.2,4.5),t*.7,t*.3+1))
            part.cut(tool,"阶梯长圆通孔" if j else "长圆通孔")
            x=rand(17,34)
            l,w=rand(9,17),rand(6,12)
            corner=rand(1,4)
            tool=pocket(rectangle(x,y,l,w),t+1,corner)
            if j==0:
                q=rand(1.1,3.8)
                tool=combine(tool,pocket(rectangle(x,y,l+q,w+q),rand(.12,.49)*t,corner+q))
            part.cut(tool,"圆角矩形通孔" if j else "带止口矩形通窗")
    elif recipe=="pockets":
        for x,y,k in ((-38,-17,3),(-38,18,6),(0,21,6),(0,-18,3)):
            shape=[(x+i,y+j) for i,j in polar(rand(8,15),k,rand(0,tau))]
            through=(x==0 and k==6)
            d=t+1 if through else rand(2.2,t*.82)
            part.cut(pocket(shape,d,rand(.7,2.4)),"六边形通孔" if through else ("三角盲腔" if k==3 else "六边形盲腔"))
        d=rand(2,t*.47)
        part.cut(pocket(rectangle(34,-17,17,rand(8,13)),d,rand(1,5)),"圆角矩形盲腔")
        for x in (24,43):
            part.cut(bore(x,-17,rand(1.4,4.1),t*.12,t-d+1),"腔底盲孔")
        mill((25,19),(43,19),rand(4.5,10.5),rand(2,6),"腰形圆端腔")
    elif recipe=="ends":
        for sign in (-1,1):
            y=sign*ay
            d=rand(.14,.66)*t
            part.cut(box(-40,min(y-sign*rand(5,20),y+sign*24),t-d,rand(5,18),44,d+2)
                     if sign<0 else box(-40,y-13,t-d,rand(6,20),26,d+2),"矩形开口盲槽")
            r=rand(3,9)
            yc=y-sign*rand(.15,.83)*r
            mill((8,yc),(35,yc),r,d,"横向圆端盲槽")
            mill((sign*(ax-19),0),(sign*(ax+7),0),rand(3,9),t+1,"圆弧通槽")
    elif recipe=="grid":
        r,s=rand(1.05,2),rand(.7,1.32)
        d=rand(.85,2.6)
        for y in (-21,0,21):
            mill((-47,y),(47,y),r,d)
        for x in (-34,-17,0,17,34):
            mill((x,-36),(x,36),s,d*rand(.4,.82))
        if rng.random()<.7:
            part.cut(bore(0,0,rand(1.1,1.8)*r),"直通孔")
    elif recipe=="rings":
        d=rand(1,3)
        r=rand(20,25)
        part.cut(annulus(r,rand(2,4.8),d),"圆环槽")
        part.cut(annulus(rand(7,11),rand(1.3,3),d+rand(.4,2.3)),"圆环槽")
        for vx,vy in polar(1,rng.choice([3,5,7,9]),rand(0,tau)):
            mill((15*vx,15*vy),(36*vx,36*vy),rand(.7,1.7),d*.68)
        if rng.random()<.6:
            part.cut(bore(0,r,rand(1.2,2.9)),"直通孔")
    elif recipe=="passes":
        for y in (-23,0,24):
            r=rand(.65,2.7)
            d=rand(.8,2.2)
            for x1,x2 in ((-50,-7),(5,47)):
                mill((x1,y),(x2,y),r,d)
        for x in (-25,25):
            mill((x,-33),(x,36),rand(1.5,2.5),3.7)
    elif recipe=="radial":
        d=rand(1.4,3.2)
        r=rand(9,15)
        part.cut(bore(0,0,r,t-d),"圆形浅腔")
        for x,y in polar(1,rng.choice([4,6,8,11,13]),rand(0,tau)):
            mill((.67*r*x,.67*r*y),(36*x,36*y),rand(.7,1.7),d*.61)
        part.cut(bore(0,0,rand(1.1,3.9)),"直通孔")
    elif recipe=="islands":
        d=rand(1.3,4.5)
        for center in (-26,27):
            size=rand(12,21)
            tool=_rounded_prism(rectangle(center,0,size,32),-1,d+1,rand(2,8))
            for x,y in ((0,-18),(0,18)):
                tool=combine(tool,bore(center+x,y,rand(2.5,6),-2,d+2),True)
            if center>0:
                tool=combine(tool,bore(center,0,rand(6.6,10),-2,d+2),True)
            part.cut(tool,"留岛背腔")
            part.cut(bore(center+size*.7,6,rand(.8,2.2)),"直通孔")
    elif recipe=="corner_loop":
        a,b=rand(36,49),rand(29,35)
        c=rng.random()<.5
        w=rand(1.1,2.4)
        d=rand(1.,4.7)
        def boundary(q):
            pts=[(-a-q,-b-q),(a+q,-b-q),(a+q,-13+q),(-10+q,-13+q)]
            if c:
                pts.extend([(-10+q,13-q),(a+q,13-q),(a+q,b+q)])
            pts.extend([((-10+q if not c else -a-q),b+q)])
            if not c:
                pts.append((-a-q,b+q))
            return pocket(pts,d,rand(4.4,5.1))
        part.cut(combine(boundary(w),boundary(-w),True),"C 形环槽" if c else "L 形环槽")
    elif recipe=="polygon_loop":
        d=rand(1.,4.)
        for k,x in ((6,-29),(4,29)):
            w=rand(1.1,2.5)
            def profile(q):
                pts=(rectangle(x,0,18+q,30+q) if k==4 else
                     [(x+i,j) for i,j in polar(21+q/cos(tau/12),6,tau/12)])
                return pocket(pts,d,5+q)
            part.cut(combine(profile(w),profile(-w),True),"圆角矩形环槽" if k==4 else "六边形环槽")
    elif recipe=="race_loop":
        d=rand(.8,4.5)
        r=rand(12,23)
        a,b=(-17,0),(17,0)
        width=rand(1,2.4)
        tool=combine(capsule(a,b,r+width,t-d,d+1),capsule(a,b,r-width,t-d-1,d+3),True)
        part.cut(tool,"长圆环槽")
        for i in (-1,1):
            for j in (-1,1):
                mill((i*(17+r-7),j*3),(i*(17+r+8),j*3),rand(.7,1.6),d*.72)
        if rng.random()<.5:
            part.cut(bore(0,r,width*1.35),"直通孔")
    elif recipe=="divided":
        d=rand(.86,2)
        mill((0,-34),(0,34),rand(1.2,2),d)
        for y in (-34,-20,0,20,34):
            mill((-42,y),(41,y),rand(.7,1.6),d*.72)
        part.cut(bore(0,0,rand(2.1,3.7)),"直通孔")
    elif recipe in ("opposed","drain","hubbed"):
        # Equal-tool antipodal cuts are easily confused with one long pass.
        # Vary how the spokes terminate and whether the central port exits
        # into another cavity. Use a single tool radius for the entire array.
        d=rand(1.2,3.8)
        r=rand(9,17)
        w=rand(.85,1.9)
        depth=d*rand(.39,.84)
        if recipe=="opposed":
            part.cut(annulus(r+5,rand(1.4,4.2),d),"圆环槽")
            start=r-2.7
        else:
            part.cut(bore(0,0,r,t-d),"圆形浅腔")
            start=r*.74
        count=rng.choice([4,6,8,10,12])
        for u,v in polar(1,count,rand(0,tau)):
            mill((start*u,start*v),(36*u,36*v),w,depth)
        if recipe=="drain":
            part.cut(_rounded_prism(rectangle(0,0,19,17),-1,1+rand(1.,2.6),rand(1,5)),"圆角矩形盲腔")
        part.cut(bore(0,0,r*rand(.1,.36)),"直通孔")
    elif recipe=="frames":
        for i,x in enumerate((-28,28)):
            a,b=rand(8,15),rand(11,26)
            delta=rand(2,5)
            tool=pocket(rectangle(x,0,a,b),t+1,rand(1,5))
            opening=pocket(rectangle(x,0,a+delta,b+delta),rand(.12,.42)*t,rand(2.5,6.8))
            part.cut(combine(tool,opening),"带止口矩形通窗")
    elif recipe=="interrupted_ring":
        # A continuous pass on either side of an obround seal. An opposite
        # pass aligned on the same axis ends on the far side of the island.
        d=rand(.95,3.1)
        r=rand(13,22)
        l=rand(9,21)
        width=rand(1.1,2.4)
        a,b=(-l,0),(l,0)
        tool=combine(capsule(a,b,r+width,t-d,d+1),capsule(a,b,r-width,t-d-1,d+3),True)
        part.cut(tool,"长圆环槽")
        cut=rand(.7,1.45)
        for sign in (-1,1):
            mill((sign*(l+r-7),0),(sign*(l+r+9),0),cut,d*.66)
            mill((0,sign*(r-8)),(0,sign*(r+7)),cut,d*.66)
    elif recipe=="through_floor":
        # Wider, shallower counterbores and apertures with an exit below
        # the nominal stock surface. Also add closed cavities without ports.
        d=rand(1.2,2.4)
        for x in (-30,29):
            part.cut(_rounded_prism(rectangle(x,0,18,28),-1,d+1,rand(2,7)),"圆角矩形盲腔")
            r=rand(2.3,4.2)
            tool=bore(x,0,r)
            if x>0:
                tool=combine(tool,bore(x,0,r*rand(1.35,2.3),t*.72))
            part.cut(tool,"柱形沉头通孔" if x>0 else "直通孔")
            part.cut(bore(x,17,r,t*.55),"平底盲孔")
    elif recipe=="offset_loop":
        a,b=rand(31,50),rand(28,37)
        c=rng.random()<.5
        u=rand(-15,3)
        gap=rand(6,10)
        radius=rand(3.9,min((b-gap)*.46,8.8,gap*.94))
        w=rand(.9,2.7)
        d=rand(1.05,3.8)
        line=[(-a,-b),(a,-b),(a,-gap),(u,-gap)]
        if c:
            line.extend([(u,gap),(a,gap),(a,b)])
        else:
            line.append((u,b))
        line.append((-a,b))
        outer,inner=[offset_orthogonal(line,radius,dw,t-d,d+1) for dw in (w,-w)]
        part.cut(combine(outer,inner,True),"C 形环槽" if c else "L 形环槽")
    elif recipe=="rear_exit":
        # A bottom cavity, a top track and a port. These two contour floors
        # never form one machining pass even if the arcs are concentric.
        l,r=rand(9,18),rand(15,24)
        d,w=rand(1,2.8),rand(1.1,2.1)
        a,b=(-l,0),(l,0)
        ring=combine(capsule(a,b,r+w,t-d,d+1),capsule(a,b,r-w,t-d-1,d+3),True)
        part.cut(ring,"长圆环槽")
        reverse=rand(1.3,2.7)
        base=_rounded_prism(rectangle(0,0,49,35),-1,reverse+1,rand(1,6))
        base=combine(base,capsule(a,b,r*.44,-2,reverse+3),True)
        for i in (-1,1):
            for j in (-1,1):
                base=combine(base,bore(38*i,26*j,rand(2,5),-2,reverse+2),True)
        part.cut(base,"留岛背腔")
        part.cut(bore(0,r,w*rand(1.1,1.9)),"直通孔")
    elif recipe=="strip":
        # A few long passes across a narrow central channel.
        d=rand(1.3,3.)
        x=rand(-32,32)
        mill((x,-36),(x,36),rand(1,2.2),d)
        for j in range(-2,3):
            y=13*j
            mill((-50,y),(48,y),rand(.8,2.1),rand(.52,.84)*d)
    elif recipe=="web":
        # Separated webs opposite one another, with different thicknesses.
        h=rand(1.,2.8)
        r=rand(15,29)
        w=rand(1.1,2.6)
        part.cut(annulus(r,w*2,h),"圆环槽")
        for i in (-1,1):
            for j in (-1,1):
                mill((j*(r-8),i*3),(j*(r+8),i*3),1.25,h*.7)
        part.cut(bore(0,0,rand(2.4,6.6)),"直通孔")
    elif recipe=="feed":
        # Separate parallel slots, an elongated cavity and a drilled floor.
        for i in (-1,1):
            for j in (-1,1):
                x,y=34*i,22*j
                v=rand(0,tau)
                dx,dy=12*cos(v),12*sin(v)
                mill((x-dx,y-dy),(x+dx,y+dy),rand(1,2.1),rand(.55,1.7))
        mill((0,-14),(0,14),rand(6.5,10),rand(3.,6.),"腰形圆端腔")
        part.cut(bore(0,0,2.4,t*.08,t-2.8),"腔底盲孔")
    else:
        raise ValueError(recipe)
    return part


def parse_coupon(part):
    parsed=STEPParser(heal_topology=False).parse(part.shape)
    face_map=_shape_map(part.shape,TopAbs_FACE)
    labels={face_map.FindIndex(face):i for face,i in part.faces}
    owners=[labels[face_map.FindIndex(face)] for face in parsed.faces]
    if set(owners)!=set(range(len(part.features))):
        raise ValueError("Fully removed operation in coupon")
    return parsed,owners,[f["kind"] for f in part.features]
