"""Join coaxial bore sections across a protruding inner sleeve, using the solid itself."""
from collections import Counter, defaultdict
from itertools import product

import numpy as np
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCC.Core.gp import gp_Dir, gp_Lin, gp_Pnt

from .recognizer import AXIS_COS, _inner_edge_map


def _circle(part, edge, origin, axis, tol):
    ring = part.edge_info_list[edge]
    if (ring['curve_type_id'] == 1 and ring['circle_axis'] is not None
            and abs(ring['circle_axis'] @ axis) >= AXIS_COS
            and np.linalg.norm(np.cross(ring['center'] - origin, axis)) <= tol):
        return ring
    return None


def _same_axis(info, origin, axis, tol):
    return (info['has_axis'] and abs(info['axis_dir'] @ axis) >= AXIS_COS
            and np.linalg.norm(np.cross(info['axis_loc'] - origin, axis)) <= tol)


def _sleeve_connections(part, owner, members, inner, tol):
    info = part.face_analytical_info
    by_pair = defaultdict(set)
    for face, lower in owner.items():
        wall = info[face]
        if wall['type_id'] != 1 or not wall['is_concave_rotational']:
            continue
        axis, origin = wall['axis_dir'], wall['axis_loc']
        for lip, edge in part.face_adj_list[face]:
            if (lip not in members or lip in owner or info[lip]['type_id'] != 0
                    or abs(part.face_normals[lip] @ axis) < AXIS_COS or edge not in inner.get(lip, ())):
                continue
            inlet = _circle(part, edge, origin, axis, tol)
            if inlet is None or not inlet['is_closed_circle']:
                continue
            for skin, outer_edge in part.face_adj_list[lip]:
                outside = info[skin]
                if (skin not in members or skin in owner or outer_edge in inner[lip]
                        or outside['type_id'] != 1 or outside['is_concave_rotational']
                        or outside['radius'] <= inlet['radius'] + tol
                        or not _same_axis(outside, origin, axis, tol)
                        or _circle(part, outer_edge, origin, axis, tol) is None):
                    continue
                for larger, join in part.face_adj_list[skin]:
                    upper = owner.get(larger)
                    if upper is None or upper == lower or info[larger]['type_id'] != 2:
                        continue
                    base = _circle(part, join, origin, axis, tol)
                    if (base is not None and info[larger]['is_concave_rotational']
                            and _same_axis(info[larger], origin, axis, tol)
                            and (base['center'] - inlet['center']) @ part.face_normals[lip] < -tol):
                        by_pair[(lower, upper, face, lip)].add(skin)
    return by_pair


def _profile(part, selected, members, owner, lip, origin, axis, inner, tol):
    info = part.face_analytical_info
    rotational = {i for i in selected if info[i]['type_id'] in (1, 2, 4)
                  and _same_axis(info[i], origin, axis, tol)}
    if rotational != {i for i in selected if info[i]['type_id'] != 0}:
        return None
    # A fillet can lead to a second conical lip, with the opening on its far edge.
    extra = set()
    for i in rotational:
        if info[i]['type_id'] != 4:
            continue
        for j, edge in part.face_adj_list[i]:
            if (j in members and j not in owner and info[j]['type_id'] == 2
                    and info[j]['is_concave_rotational'] and _same_axis(info[j], origin, axis, tol)
                    and _circle(part, edge, origin, axis, tol) is not None
                    and any(k not in selected and e in inner.get(k, ())
                            and _circle(part, e, origin, axis, tol) is not None
                            for k, e in part.face_adj_list[j])):
                extra.add(j)
    rotational |= extra
    levels, mouths = [], []
    for i in rotational:
        for j, edge in part.face_adj_list[i]:
            ring = _circle(part, edge, origin, axis, tol)
            if ring is None:
                continue
            level = float((ring['center'] - origin) @ axis)
            levels.append((level, float(ring['radius'])))
            if (j not in selected and j != lip and ring['is_closed_circle']
                    and j in members and edge in inner.get(j, ())):
                mouths.append((level, j, edge))
    if not levels:
        return None
    low, high = min(t for t, _ in levels), max(t for t, _ in levels)
    ends = [[(f, e) for t, f, e in mouths if abs(t - end) <= tol] for end in (low, high)]
    if high <= low + tol or not all(ends):
        return None
    radii = [radius for _, radius in levels]
    return extra, ends, high - low, min(radii), max(radii)


def _clear_bore(solid, origin, axis, radius, tol):
    """Trace the center and four offset lines through the complete solid bounds."""
    box = Bnd_Box()
    brepbndlib.Add(solid.shape, box, False)
    if box.IsVoid() or box.IsOpen():
        return False
    limits = box.Get()
    corners = np.array(list(product(*zip(limits[:3], limits[3:]))))
    levels = (corners - origin) @ axis
    if not np.isfinite(levels).all() or radius <= 10 * tol:
        return False
    rays = IntCurvesFace_ShapeIntersector()
    rays.Load(solid.shape, tol)
    side = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    side /= np.linalg.norm(side)
    across = np.cross(axis, side)
    for offset in (np.zeros(3), side, -side, across, -across):
        start = origin + .2 * radius * offset
        rays.Perform(gp_Lin(gp_Pnt(*start), gp_Dir(*axis)), float(levels.min() - tol), float(levels.max() + tol))
        if not rays.IsDone() or rays.NbPnt() != 0:
            return False
    return True


def nested_bore_profiles(part, solid, candidates, owned_faces):
    """Return supported pairs of axis candidates belonging to a continuous sleeved through bore.

    Input indices refer to the caller's list for this solid. Ambiguous chains,
    masks shared by candidates, capped channels and incomplete mouths abstain.
    """
    if len(candidates) < 2:
        return []
    sets = [set(row['face_ids']) for row in candidates]
    members = set(owned_faces)
    owner = {}
    for index, ids in enumerate(sets):
        if not ids <= members:
            return []
        for i in ids:
            if i in owner:
                return []
            owner[i] = index
    if not any(part.face_analytical_info[i]['type_id'] == 2 for i in owner):
        return []
    tol = max(1e-7, float(np.sqrt(part.face_areas[list(members)].sum())) * 1e-6)
    inner = _inner_edge_map(part)
    connections = _sleeve_connections(part, owner, members, inner, tol)
    proposals = []
    for (lower, upper, face, lip), skins in connections.items():
        if any(candidates[i].get('thread') or candidates[i].get('fastener_relation') for i in (lower, upper)):
            continue
        axis = part.face_analytical_info[face]['axis_dir']
        origin = part.face_analytical_info[face]['axis_loc']
        selected = sets[lower] | sets[upper]
        profile = _profile(part, selected, members, owner, lip, origin, axis, inner, tol)
        if profile is None:
            continue
        rim, ends, depth, small, large = profile
        if not _clear_bore(solid, origin, axis, small, tol):
            continue
        ids = sorted(selected | rim | {lip})
        info = part.face_analytical_info
        roles = {i: 'main_bore_wall' if info[i]['type_id'] in (1, 2) else
                 'counterbore_shoulder' if info[i]['type_id'] == 0 else 'entry_chamfer_fillet' for i in ids}
        roles.update({i: 'entry_chamfer_fillet' for i in rim})
        proposals.append(dict(member_indices=[lower, upper], face_ids=ids, face_roles=roles,
            class_id=None, subtype_label='同轴复合通孔（子类待确认）',
            parameters=dict(axis_vector=axis.tolist(), depth_mm=round(depth, 6), diameter_mm=round(2 * small, 6),
                            min_diameter_mm=round(2 * small, 6), max_diameter_mm=round(2 * large, 6), is_through=True),
            evidence=dict(shoulder_face_ids=[lip], convex_sleeve_face_ids=sorted(skins), rim_face_ids=sorted(rim),
                          opening_face_ids=sorted({f for end in ends for f, _ in end}),
                          aperture_edge_ids=sorted({e for end in ends for _, e in end}), opening_count=2,
                          unobstructed_axial_rays=5, radial_offset_fraction=.2,
                          notes=['coaxial_inner_aperture_and_outer_cone_joined_by_protruding_sleeve'])))
    memberships = Counter(i for row in proposals for i in row['member_indices'])
    face_uses = Counter(i for row in proposals for i in row['face_ids'])
    return [row for row in proposals if all(memberships[i] == 1 for i in row['member_indices'])
            and all(face_uses[i] == 1 for i in row['face_ids'])]
