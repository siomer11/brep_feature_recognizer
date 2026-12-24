"""Invariant local evidence supplied to the plate proposal networks."""
from dataclasses import dataclass
from itertools import combinations
from math import pi

import numpy as np

from .plate_graph import PlateGraph, components


def vec_length(v):
    return float(np.sqrt(v @ v))


def projected(v, axis):
    return v - (axis @ v) * axis


@dataclass
class Proposal:
    faces: frozenset
    floors: frozenset
    arcs: tuple
    sides: tuple
    neighbors: set
    center: np.ndarray
    low: float
    high: float

    @classmethod
    def from_faces(cls, g, faces):
        faces = frozenset(faces)
        floors = faces & g.floors
        walls = faces & g.walls
        ids = sorted(faces)
        mid = np.average(g.raw.face_centroids[ids], axis=0, weights=g.raw.face_areas[ids])
        return cls(faces, floors, tuple(sorted(walls & g.circles)), tuple(sorted(walls-g.circles)),
                   set().union(*(g.neighbors[i] for i in faces)) - faces, mid,
                   float(g.low[ids].min()), float(g.high[ids].max()))


def link_evidence(g, a, b, common, bridges=None):
    """Undirected association evidence, including bridges across another cut.

    A pair can be a continuation across a thin channel or a stack with a
    shoulder. A large hub with several spokes is a competing explanation.
    Use dimensionless measurements and surface relations for both.
    """
    s = g.raw.face_analytical_info
    n, xyz = g.raw.face_normals, g.raw.face_centroids
    t, eps = g.height, g.tolerance
    contact = a.neighbors & b.faces
    same_z = any(abs(g.z[i]-g.z[j]) < eps and n[i] @ n[j] > .999999
                 for i in a.floors for j in b.floors)
    via = a.neighbors & b.neighbors - g.stock
    plane_match, aligned = 0, 0
    for i in a.sides:
        for j in b.sides:
            if n[i] @ n[j] > .999999:
                aligned += 1
                plane_match += int(abs(n[i] @ (xyz[j]-xyz[i])) < eps)
    coax, ratios, same_rad = 0, [], 0
    for i in a.arcs:
        for j in b.arcs:
            r, q = s[i]["radius"], s[j]["radius"]
            same_rad += int(abs(r-q) < eps)
            if vec_length(projected(s[i]["axis_loc"]-s[j]["axis_loc"], g.axis)) < eps:
                ratios.append(min(r,q)/max(r,q))
                coax += 1
    delta = projected(b.center-a.center, g.axis)
    dist = vec_length(delta)
    lateral = abs(a.low-b.low)+abs(a.high-b.high)
    through = max(0., min(a.high,b.high)-max(a.low,b.low))
    shared_r = max((s[i]["radius"] for i in via & g.circles), default=0.)
    lengths = [abs(n[i] @ (xyz[i]-xyz[j])) for v in (a,b)
               for i,j in combinations(v.sides, 2) if n[i] @ n[j] < -.999999]
    width = min((l for l in lengths if l > eps), default=t)
    # End caps on the inside of a gap indicate terminated, independent passes.
    caps = [int(sign*(s[i]["axis_loc"]-v.center) @ delta > eps*dist)
            for sign,v in ((1,a),(-1,b)) for i in v.arcs]
    degrees = [len(v.neighbors - g.stock - other.faces) for v,other in ((a,b),(b,a))]
    feats = dict(touch=bool(contact), bridge=bool(common), coincident_level=same_z,
                 height_difference=lateral/t, overlap=through/t, same_limits=lateral < eps,
                 same_planes=plane_match, matched_pair=plane_match >= 2, parallel=aligned,
                 matched_fraction=plane_match/max(len(a.sides),len(b.sides),1),
                 both_aligned=same_z and plane_match >= 2, coax=coax,
                 coax_fraction=coax/max(1,len(a.arcs),len(b.arcs)), size_ratio=max(ratios,default=0),
                 nested=bool(contact and coax), same_radius=same_rad > 0,
                 eccentricity=dist/t, centered=dist < eps, facing=max(caps,default=0),
                 hub_ratio=shared_r/width, shared_wall=bool(via & g.walls),
                 hub_crowding=max((len(g.neighbors[i] & g.floors) for i in via & g.circles),default=0),
                 neighboring_walls=min(max(degrees),8),
                 lateral_contacts=any((v.neighbors-other.faces) & g.walls for v,other in ((a,b),(b,a))))
    for field in ("sides","arcs","floors"):
        x,y = sorted(len(getattr(v,field)) for v in (a,b))
        feats["min_"+field],feats["max_"+field] = x,y
    if bridges is not None:
        # A true crossing exposes an entrance in each floor. Measure the
        # actual missing pass, rather than the distance between centroids,
        # which is dominated by the lengths of the two remaining strips.
        opposite = any(n[i] @ n[j] < -.999999 for i in a.floors for j in b.floors)
        direction = delta/max(eps,dist)
        def contacts(p,sign):
            entries = []
            for f in p.floors:
                for wall,e in g.raw.face_adj_list[f]:
                    if wall not in bridges or wall not in g.walls:
                        continue
                    point = g.raw.edge_info_list[e]["mid_xyz"]
                    normal = n[wall]
                    if wall in g.circles:
                        c = s[wall]["axis_loc"]
                        radial = projected(point-c,g.axis)/s[wall]["radius"]
                        if s[wall]["angular_span_rad"] < 1.85*pi:
                            normal = radial*(1 if (xyz[wall]-c) @ n[wall]>0 else -1)
                        else:
                            normal = -radial if s[wall]["is_concave_rotational"] else radial
                    entries.append((point,float(normal @ direction)*sign))
            return entries
        left,right = contacts(a,1),contacts(b,-1)
        gaps = [(vec_length(projected(x-y,g.axis)), min(u,v)) for x,u in left for y,v in right]
        gap = min((d for d,_ in gaps),default=0.)
        feats.update(opposite_stock=opposite, crossed_floor=bool(gaps),
                     gap_size=min(12,gap/width), relative_gap=gap/max(dist,eps),
                     opening_cos=max((c for _,c in gaps),default=0.),
                     obstructions=bool(gaps and all(c < 0 for _,c in gaps)))
    return {k:round(float(v),6) for k,v in feats.items()}


def propose_links(g: PlateGraph, *, context=True):
    patches = [Proposal.from_faces(g, faces) for faces in g.fragments()]
    by_face = {f:i for i,p in enumerate(patches) for f in p.faces}
    adj = [{by_face[j] for j in v.neighbors if j in by_face} for v in patches]
    pairs = []
    for i,neighbors in enumerate(adj):
        nearby = neighbors.union(*(adj[k] for k in neighbors))
        for j in sorted(nearby):
            if j > i:
                common = adj[i] & adj[j]
                bridge = set().union(*(patches[k].faces for k in common)) if context else None
                pairs.append((i,j,link_evidence(g,patches[i],patches[j],common,bridge)))
    return patches, pairs


def associate(patches, pairs, probabilities, threshold):
    """Connected components of accepted neural links. Retain the indices for auditing."""
    links = [(i,j) for (i,j,_),p in zip(pairs,probabilities,strict=True) if p >= threshold]
    for ids in components(range(len(patches)),links):
        yield frozenset().union(*(patches[i].faces for i in ids)), sorted(ids)


def describe(g, faces):
    """Describe the outline, entrances, exits, islands and intercepted floors.

    The class head sees dimensionless, rotation-independent descriptors. Metric
    values are exported separately for checking, never used as an answer key.
    """
    p = Proposal.from_faces(g,faces)
    s = g.raw.face_analytical_info
    n, xyz = g.raw.face_normals, g.raw.face_centroids
    eps,t = g.tolerance,g.height
    walls = p.faces & g.walls
    levels = [[],[]]
    for f in p.floors:
        levels[int(n[f] @ g.axis > 0)].append(g.z[f])
    def count_unique(values):
        values = sorted(values)
        return int(bool(values))+sum(b-a > eps for a,b in zip(values,values[1:]))
    floor_count = sum(count_unique(v) for v in levels)
    closed = set()
    for f in p.floors:
        end = g.low if n[f] @ g.axis > 0 else g.high
        closed.update(w for w in walls & g.neighbors[f] if abs(end[w]-g.z[f]) < eps)
    exits = len(walls-closed)
    arcs = p.arcs
    spans = np.array([s[i]["angular_span_rad"]/pi for i in arcs])
    radii = [float(s[i]["radius"]) for i in arcs]
    largest,smallest = max(radii,default=0.),min(radii,default=0.)
    # For arcs, use the actual outward normal, not the orientation of a
    # particular parameterization of the trimmed surface. Full circles have
    # no well-defined radial centroid and are deliberately excluded here.
    outer = sum(int(span < 1.85 and (xyz[i]-s[i]["axis_loc"]) @ n[i] > eps)
                for i,span in zip(arcs,spans))
    arc_delta = [vec_length(projected(s[i]["axis_loc"]-s[j]["axis_loc"],g.axis))
                 for i,j in combinations(arcs,2)]
    run = max(arc_delta,default=0.)
    dirs = []
    for i in p.sides:
        if all(n[i] @ n[j] < .999999 for j in dirs):
            dirs.append(i)
    angles = [float(n[i] @ n[j]) for i,j in combinations(dirs,2)]
    separations = sorted({round(abs(float(n[i] @ (xyz[j]-xyz[i]))),6)
                          for i,j in combinations(p.sides,2) if n[i] @ n[j] < -.999999})
    positive = [d for d in separations if d > eps]
    width = min(positive,default=2*smallest)
    area = sum(float(g.raw.face_areas[i]) for i in p.floors)
    external = p.neighbors & g.stock
    internal = p.neighbors & g.floors
    lateral = p.neighbors & g.walls
    openings = external-g.horizontal
    depth = p.high-p.low
    # The limits of the member walls, not the part thickness, also cover a
    # blind drill entering another floor, or a port ending in a back pocket.
    desc = dict(
        floors=len(p.floors), levels=floor_count, blind=bool(p.floors), multi=floor_count>1,
        exits=bool(exits), shoulder=bool(p.floors and exits), stepped=floor_count>1 or bool(p.floors and exits),
        through=bool(exits and not p.floors), internal_start=not (external & g.horizontal),
        full_span=abs(depth-t)<eps, depth=depth/t, lateral_open=bool(openings),
        width=width/t, area=np.log1p(area/t**2), span=run/t, tool_run=np.log1p(run/max(2*largest,eps)),
        circles=len(arcs), sides=len(p.sides), flat_only=not arcs, curved_only=not p.sides,
        normals=len(dirs), opposed=sum(c<-.999999 for c in angles),
        orthogonal=sum(abs(c)<1e-6 for c in angles), angled=any(1e-6<abs(c)<.999999 for c in angles),
        spacings=len(positive), varied_spacing=len(positive)>1,
        convex_arcs=outer, inward_and_outward=0<outer<len(arcs),
        concentric=sum(d < eps for d in arc_delta), radius_count=count_unique(radii),
        radius_ratio=smallest/max(largest,eps), radius=largest/t,
        angular_sum=spans.sum(), arc_mean=spans.mean() if len(spans) else 0.,
        long_arc=sum(spans>1.8), semi_arc=sum(abs(spans-1)<.01),
        short_arc=sum(spans<.42), quarter_arc=sum(abs(spans-.5)<.01),
        round_ends=any(abs(spans-1)<.01), lateral_cut=bool(lateral), attached_floor=bool(internal),
        branches=min(6,len(lateral)), crosses=min(6,len(internal)),
    )
    measures = dict(axial_span_mm=round(depth,6), radial_sizes_mm=sorted({round(r,6) for r in radii}),
                    opposed_offsets_mm=positive, floor_area_mm2=round(area,6),
                    tool_center_span_mm=round(run,6), plate_thickness_mm=round(t,6))
    return {k:round(float(v),6) for k,v in desc.items()},measures


def class_evidence(g, groups, prior):
    if len(groups) != len(prior):
        raise ValueError("Mismatched groups and contour evidence")
    for faces,prob in zip(groups,prior):
        record,measures = describe(g,faces)
        record.update({f"prior_{j}":float(p) for j,p in enumerate(prob)})
        yield record,measures

