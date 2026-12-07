"""Validate eccentric bore passages at a shared planar shoulder."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math

import numpy as np
from OCC.Core.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCC.Core.gp import gp_Dir, gp_Lin, gp_Pnt

from .recognizer import AXIS_COS, _aperture_edge_components, _inner_edge_map


@dataclass(frozen=True)
class Ring:
    center: np.ndarray
    radius: float
    edge_ids: tuple[int, ...]


def _face_edges(part, face_id):
    result = defaultdict(list)
    for neighbor, edge_id in part.face_adj_list[face_id]:
        result[neighbor].append(edge_id)
    return result


def _whole_ring(part, edge_ids, normal, tolerance):
    if not edge_ids:
        return None
    edge_ids = tuple(sorted(set(edge_ids)))
    edges = [part.edge_info_list[i] for i in edge_ids]
    first = edges[0]
    if first['curve_type_id'] != 1 or first['radius'] <= 10 * tolerance:
        return None
    center, radius = first['center'], first['radius']
    if not all(edge['curve_type_id'] == 1 and edge['circle_axis'] is not None
               and abs(edge['circle_axis'] @ normal) >= AXIS_COS
               and np.linalg.norm(edge['center'] - center) <= tolerance
               and abs(edge['radius'] - radius) <= tolerance for edge in edges):
        return None
    if not math.isclose(sum(edge['length'] for edge in edges), math.tau * radius,
                        abs_tol=math.tau * tolerance):
        return None
    if len(edge_ids) > 1 and len(_aperture_edge_components(part, edge_ids)) != 1:
        return None
    return Ring(center, radius, edge_ids)


def _aligned_inner_wall(part, wall_id, normal):
    wall = part.face_analytical_info[wall_id]
    return (wall['type_id'] == 1 and wall['is_concave_rotational']
            and abs(wall['axis_dir'] @ normal) >= AXIS_COS)


def _aperture_distance(candidate, center, direction, tolerance):
    distances = []
    for probe in candidate['evidence'].get('axial_probe', []):
        if probe.get('outside_clear') and probe.get('aperture_supported'):
            distance = (np.asarray(probe['point']) - center) @ direction
            if distance > tolerance:
                distances.append(float(distance))
    return max(distances, default=None)


def _unobstructed_segments(solid, starts, direction, distance, tolerance):
    intersector = IntCurvesFace_ShapeIntersector()
    intersector.Load(solid.shape, tolerance)
    for start in starts:
        if (solid.contains(start, tolerance)
                or solid.contains(start + direction * distance, tolerance)):
            return False
        intersector.Perform(gp_Lin(gp_Pnt(*start), gp_Dir(*direction)), 0., distance)
        if not intersector.IsDone() or intersector.NbPnt():
            return False
    return True


def _verify_offset(solid, aperture, normal, direction, gap, inward, outward, tolerance):
    cross = np.cross(normal, direction)
    radial_directions = (direction, -direction, cross, -cross)
    exterior = min(.15 * aperture.radius, .25 * gap)
    axial = min(.1 * aperture.radius, .2 * inward, .2 * outward)
    if min(axial, exterior) <= 10 * tolerance:
        return False
    # The eccentric aperture must perforate a real shoulder into the outer
    # cavity. Its rim is backed by material on one side and air on the other.
    for radial in radial_directions:
        rim = aperture.center + (aperture.radius + exterior) * radial
        if not solid.contains(rim - axial * normal, tolerance) or solid.contains(rim + axial * normal, tolerance):
            return False
    origin = aperture.center - inward * normal
    starts = [origin] + [origin + .2 * aperture.radius * radial for radial in radial_directions]
    return _unobstructed_segments(solid, starts, normal, inward + outward, tolerance)


def _connected_blind_branch(part, solid, floor_id, floor_neighbors, inner_edges, owner, candidates, free_faces,
                            outer_ring, normal, tolerance):
    """Return a coaxial continuation and its independently masked blind branch."""
    branches = []
    for wall_id, edge_ids in sorted(floor_neighbors.items()):
        if wall_id not in free_faces or not _aligned_inner_wall(part, wall_id, normal):
            continue
        if not set(edge_ids) <= inner_edges[floor_id]:
            continue
        near = _whole_ring(part, edge_ids, normal, tolerance)
        if (near is None or np.linalg.norm(near.center - outer_ring.center) > tolerance
                or near.radius >= outer_ring.radius - tolerance):
            continue
        for landing_id, edge_ids in sorted(_face_edges(part, wall_id).items()):
            if (landing_id == floor_id or landing_id not in free_faces or landing_id not in inner_edges
                    or part.face_analytical_info[landing_id]['type_id'] != 0
                    or part.face_normals[landing_id] @ normal < AXIS_COS):
                continue
            far = _whole_ring(part, edge_ids, normal, tolerance)
            if far is None or abs(far.radius - near.radius) > tolerance:
                continue
            delta = near.center - far.center
            distance = float(delta @ normal)
            if distance <= 20 * tolerance or np.linalg.norm(delta - distance * normal) > tolerance:
                continue
            for target, branch_edges in sorted(_face_edges(part, landing_id).items()):
                if target == wall_id or target not in owner or not set(branch_edges) <= inner_edges[landing_id]:
                    continue
                row = candidates[owner[target]]
                if (row['parameters'].get('is_through') is not False
                        or row.get('thread') or row.get('fastener_relation')
                        or row['evidence'].get('opening_face_ids') != [landing_id]):
                    continue
                if not any(p.get('outside_clear') and p.get('aperture_supported')
                           for p in row['evidence'].get('axial_probe', [])):
                    continue
                pad = min(distance / 8, near.radius / 8)
                if _unobstructed_segments(solid, [far.center + pad * normal], normal, distance, tolerance):
                    connection = dict(relation='connected_blind_branch', target_face_ids=row['face_ids'],
                                      opening_face_ids=[landing_id], transition_face_ids=[floor_id, landing_id],
                                      aperture_edge_ids=sorted(set(branch_edges)))
                    branches.append((wall_id, landing_id, connection))
    return branches[0] if len(branches) == 1 else None


def offset_bore_profiles(part, solid, candidates, owned_faces):
    """Propose nonoverlapping compounds while preserving source masks and branch ownership."""
    owned = set(owned_faces)
    occurrences = Counter(i for row in candidates for i in row['face_ids'])
    owner = {i: index for index, row in enumerate(candidates) for i in row['face_ids']
             if occurrences[i] == 1 and i in owned}
    usable = {index for index, row in enumerate(candidates)
              if all(owner.get(i) == index for i in row['face_ids'])
              and not row.get('thread') and not row.get('fastener_relation')}
    if len(usable) < 2 or not any(candidates[i]['parameters'].get('is_through') is True for i in usable):
        return []
    tolerance = max(1e-7, float(np.sqrt(part.face_areas[list(owned)].sum())) * 1e-6)
    inner_edges = _inner_edge_map(part)
    free_faces = owned - occurrences.keys()
    proposals = []
    for floor_id in sorted(free_faces & inner_edges.keys()):
        if part.face_analytical_info[floor_id]['type_id'] != 0:
            continue
        normal = part.face_normals[floor_id]
        neighbors = {i: edges for i, edges in _face_edges(part, floor_id).items() if i in owned}
        for outer_wall, rim_edges in sorted(neighbors.items()):
            outer_index = owner.get(outer_wall)
            if (outer_index not in usable or set(rim_edges) & inner_edges[floor_id]
                    or not _aligned_inner_wall(part, outer_wall, normal)):
                continue
            outer = candidates[outer_index]
            outer_ring = _whole_ring(part, rim_edges, normal, tolerance)
            if outer_ring is None:
                continue
            outward = _aperture_distance(outer, outer_ring.center, normal, tolerance)
            if outward is None:
                continue
            for offset_wall, offset_edges in sorted(neighbors.items()):
                offset_index = owner.get(offset_wall)
                if (offset_index not in usable or offset_index == outer_index
                        or not set(offset_edges) <= inner_edges[floor_id]
                        or not _aligned_inner_wall(part, offset_wall, normal)):
                    continue
                offset = candidates[offset_index]
                opening_faces = offset['evidence'].get('opening_face_ids', [])
                targets = sorted(set(opening_faces) - {floor_id})
                if (offset['parameters'].get('is_through') is not True or floor_id not in opening_faces
                        or len(targets) != 1 or targets[0] not in owned):
                    continue
                aperture = _whole_ring(part, offset_edges, normal, tolerance)
                if aperture is None:
                    continue
                delta = aperture.center - outer_ring.center
                radial = delta - (delta @ normal) * normal
                eccentricity = float(np.linalg.norm(radial))
                gap = outer_ring.radius - eccentricity - aperture.radius
                if min(eccentricity, gap) <= 10 * tolerance:
                    continue
                inward = _aperture_distance(offset, aperture.center, -normal, tolerance)
                if inward is None or not _verify_offset(solid, aperture, normal, radial / eccentricity, gap,
                                                       inward, outward, tolerance):
                    continue
                transitions = [floor_id]
                roles = {**outer['face_roles'], **offset['face_roles'], floor_id: 'eccentric_shoulder'}
                connections = [dict(relation='opens_into', target_face_ids=targets,
                                    opening_face_ids=targets, transition_face_ids=[floor_id],
                                    aperture_edge_ids=sorted(set(offset['evidence']['aperture_edge_ids'])
                                                             - set(aperture.edge_ids)))]
                branch = _connected_blind_branch(part, solid, floor_id, neighbors, inner_edges, owner,
                                                 candidates, free_faces, outer_ring, normal, tolerance)
                if branch is not None:
                    branch_wall, landing, evidence = branch
                    roles.update({branch_wall: 'branch_approach_wall', landing: 'branch_opening_shoulder'})
                    transitions.append(landing)
                    connections.append(evidence)
                proposals.append(dict(
                    member_indices=[outer_index, offset_index], face_ids=sorted(roles), face_roles=roles,
                    class_id=None, subtype_label='偏置连通孔道（子类待确认）',
                    parameters=dict(is_through=None, axis_offset_mm=round(eccentricity, 6),
                                    min_diameter_mm=round(2 * aperture.radius, 6),
                                    max_diameter_mm=round(max(2 * outer_ring.radius,
                                                              outer['parameters'].get('counterbore_diameter_mm') or 0.), 6),
                                    axes=[dict(row['parameters'], face_ids=row['face_ids'],
                                               axis_point=ring.center.tolist())
                                          for row, ring in ((outer, outer_ring), (offset, aperture))]),
                    evidence=dict(opening_face_ids=sorted(set(targets) | set(outer['evidence']['opening_face_ids'])),
                                  transition_face_ids=sorted(transitions),
                                  aperture_edge_ids=sorted(set(outer['evidence']['aperture_edge_ids'])
                                                           | set(offset['evidence']['aperture_edge_ids'])),
                                  unobstructed_offset_rays=5, connection_evidence=connections,
                                  clearance_trace=dict(start_xyz=(aperture.center - inward * normal).tolist(),
                                                       end_xyz=(aperture.center + outward * normal).tolist(),
                                                       radial_offset_fraction=.2),
                                  notes=['eccentric_opening_in_a_material_supported_shoulder',
                                         'finite_clearance_rays_connect_the_apertures'])))
    membership = Counter(i for row in proposals for i in row['member_indices'])
    faces = Counter(i for row in proposals for i in row['face_ids'])
    return [row for row in proposals if all(membership[i] == 1 for i in row['member_indices'])
            and all(faces[i] == 1 for i in row['face_ids'])]
