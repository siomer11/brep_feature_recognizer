"""Recognize hole subtypes from CAD faces, rings and exact solid probes."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepTools import breptools
from OCC.Core.GeomAbs import GeomAbs_BSplineSurface, GeomAbs_SurfaceOfRevolution
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_VERTEX, TopAbs_WIRE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopTools import TopTools_IndexedMapOfShape
from OCC.Core.TopoDS import topods

from src.utils.geo_utils import get_face_uv_bounds, gp_pnt_to_np
from src.utils.taxonomy import FeatureType as Kind
from .solids import partition_solids
from .taxonomy import STEPPED_BOTTOM_BLIND_HOLE_ID

AXIS_COS = math.cos(math.radians(1.0))
CHAMFER_RADIAL_RATIO = 0.22
CHAMFER_AXIAL_RATIO = 0.24
BLEND_WALL = int(GeomAbs_SurfaceOfRevolution)


@dataclass
class Wall:
    face_id: int
    kind: int
    axis: np.ndarray
    origin: np.ndarray
    radius: float
    radii: tuple[float, float]
    ends: np.ndarray
    sweep: float
    angle: float

    def extent(self, axis, origin):
        values = (self.ends - origin) @ axis
        return float(values.min()), float(values.max())


def _collect_walls(part, tolerance, face_ids):
    walls, rounds = {}, {}
    for face_id in sorted(face_ids):
        info = part.face_analytical_info[face_id]
        kind = info['type_id']
        if kind not in (1, 2, 4) or not info['has_axis'] or info['radius'] <= tolerance:
            continue
        face = part.faces[face_id]
        surface = BRepAdaptor_Surface(face, True)
        u0, u1, v0, v1 = get_face_uv_bounds(face)
        u = (u0 + u1) / 2
        v_samples = np.linspace(v0, v1, 17) if kind == 4 else (v0, v1)
        ends = np.stack([gp_pnt_to_np(surface.Value(u, float(v))) for v in v_samples])
        axis = np.asarray(info['axis_dir'])
        location = np.asarray(info['axis_loc'])
        center = part.face_centroids[face_id]
        origin = location + np.dot(center - location, axis) * axis
        sample = gp_pnt_to_np(surface.Value(u, (v0 + v1) / 2)) - origin
        radial = sample - np.dot(sample, axis) * axis
        # A round mouth can be on a FORWARD torus. Use its local outward normal.
        inward = info['is_concave_rotational'] if kind != 4 else np.dot(part.face_normals[face_id], radial) < 0
        if not inward:
            continue
        radial_vectors = (ends - origin) - ((ends - origin) @ axis)[:, None] * axis
        radii = np.linalg.norm(radial_vectors, axis=1)
        wall = Wall(face_id, kind, axis, origin, float(info['radius']),
                    (float(radii.min()), float(radii.max())), ends, float(info['angular_span_rad']),
                    2 * math.degrees(float(info['semi_angle_rad'])))
        (rounds if kind == 4 else walls)[face_id] = wall
    return walls, rounds


def _coaxial(first, second, tolerance):
    return (abs(np.dot(first.axis, second.axis)) >= AXIS_COS
            and np.linalg.norm(np.cross(second.origin - first.origin, first.axis)) <= tolerance)


def _inner_edge_map(part):
    edge_index = TopTools_IndexedMapOfShape()
    for edge in part.edges:
        edge_index.Add(edge)
    result = {}
    for face_id, face in enumerate(part.faces):
        if part.loop_spectrum_features[face_id, 2] < .5:
            continue
        outer = breptools.OuterWire(face)
        wires = TopExp_Explorer(face, TopAbs_WIRE)
        inner_edges = set()
        while wires.More():
            wire = topods.Wire(wires.Current())
            wires.Next()
            if outer.IsNull() or wire.IsSame(outer):
                continue
            edges = TopExp_Explorer(wire, TopAbs_EDGE)
            while edges.More():
                edge_id = edge_index.FindIndex(edges.Current()) - 1
                if edge_id >= 0:
                    inner_edges.add(edge_id)
                edges.Next()
        if inner_edges:
            result[face_id] = inner_edges
    return result


class _Components:
    def __init__(self, nodes):
        self.parent = {node: node for node in nodes}

    def find(self, node):
        while self.parent[node] != node:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node

    def merge(self, first, second):
        a, b = self.find(first), self.find(second)
        self.parent[max(a, b)] = min(a, b)

    def groups(self):
        groups = defaultdict(set)
        for node in self.parent:
            groups[self.find(node)].add(node)
        return list(groups.values())


def _annular_bridges(part, walls, tolerance):
    result = []
    for face_id, rings in part.inner_circle_loops.items():
        if part.face_analytical_info[face_id]['type_id'] != 0 or len(rings) != 2:
            continue
        outer, inner = sorted(rings, key=lambda ring: ring['is_inner'])
        if outer['is_inner'] or not inner['is_inner']:
            continue
        if np.linalg.norm(inner['center'] - outer['center']) > tolerance:
            continue
        if outer['radius'] - inner['radius'] < tolerance:
            continue
        outer_walls, inner_walls = set(), set()
        for neighbor, edge in part.face_adj_list[face_id]:
            if neighbor not in walls:
                continue
            info = part.edge_info_list[edge]
            if info['curve_type_id'] != 1:
                continue
            w = walls[neighbor]
            if info['circle_axis'] is None or abs(np.dot(info['circle_axis'], w.axis)) < AXIS_COS:
                continue
            if np.linalg.norm(np.cross(outer['center'] - w.origin, w.axis)) > tolerance:
                continue
            if abs(info['radius'] - outer['radius']) <= tolerance:
                outer_walls.add(neighbor)
            if abs(info['radius'] - inner['radius']) <= tolerance:
                inner_walls.add(neighbor)
        if outer_walls and inner_walls:
            result.append((face_id, outer_walls | inner_walls))
    return result


def _revolved_profile(surface, bounds, axis, origin, tolerance):
    """Find a full revolution of a common radial/axial profile in the trim."""
    u0, u1, v0, v1 = bounds
    points = np.array([[gp_pnt_to_np(surface.Value(float(u), float(v)))
                        for v in np.linspace(v0, v1, 17)] for u in np.linspace(u0, u1, 17)])
    offset = points - origin
    axial = offset @ axis
    radial = offset - axial[..., None] * axis
    radii = np.linalg.norm(radial, axis=2)
    if not np.isfinite(points).all() or np.any(radii <= tolerance):
        return None
    for along_azimuth in (0, 1):
        if (np.any(np.ptp(axial, axis=along_azimuth) > tolerance)
                or np.any(np.ptp(radii, axis=along_azimuth) > tolerance)):
            continue
        meridians = np.moveaxis(radial, along_azimuth, 1)
        previous, following = meridians[:, :-1], meridians[:, 1:]
        steps = np.arctan2(np.cross(previous, following) @ axis, (previous * following).sum(axis=2))
        if (np.any(np.abs(np.abs(steps.sum(axis=1)) - 2 * math.pi) > .02)
                or np.any(np.abs(steps).sum(axis=1) > 2 * math.pi + .02)):
            continue
        return np.take(points, 0, axis=along_azimuth)
    return None


def _revolved_bridges(part, walls, face_ids, tolerance, inside):
    """Bridge two inward analytic walls only across a supported revolved blend."""
    for face_id in sorted(face_ids):
        if part.face_analytical_info[face_id]['surf_type'] not in (GeomAbs_BSplineSurface, GeomAbs_SurfaceOfRevolution):
            continue
        attached = part.face_adj_list[face_id]
        if len(attached) != 2 or any(i not in walls for i, _ in attached):
            continue
        (i, edge_i), (j, edge_j) = attached
        first, second = walls[i], walls[j]
        if i == j or not _coaxial(first, second, tolerance):
            continue
        axis, origin = first.axis, first.origin
        rings = [part.edge_info_list[e] for e in (edge_i, edge_j)]
        if any(not ring['is_closed_circle'] or ring['radius'] <= tolerance
               or abs(np.dot(ring['circle_axis'], axis)) < AXIS_COS
               or np.linalg.norm(np.cross(ring['center'] - origin, axis)) > tolerance for ring in rings):
            continue
        start, stop = [(ring['center'] - origin) @ axis for ring in rings]
        if abs(start - stop) <= tolerance * 4:
            continue
        low, high = sorted((start, stop))
        left, right = (first, second) if start < stop else (second, first)
        if (abs(left.extent(axis, origin)[1] - low) > tolerance * 4
                or abs(right.extent(axis, origin)[0] - high) > tolerance * 4):
            continue
        face = part.faces[face_id]
        surface = BRepAdaptor_Surface(face, True)
        profile = _revolved_profile(surface, get_face_uv_bounds(face), axis, origin, tolerance * 4)
        if profile is None:
            continue
        axial = (profile - origin) @ axis
        if axial[0] > axial[-1]:
            profile, axial = profile[::-1], axial[::-1]
        if (abs(axial[0] - low) > tolerance * 4 or abs(axial[-1] - high) > tolerance * 4
                or np.any(np.diff(axial) < -tolerance)):
            continue
        centers = origin + axial[:, None] * axis
        radial = profile - centers
        radii = np.linalg.norm(radial, axis=1)
        supported = True
        for k in (4, 8, 12):
            center, radius = centers[k], radii[k]
            direction = radial[k] / radius
            transverse = np.cross(axis, direction)
            offset = max(tolerance * 4, radius * .005)
            directions = [math.cos(a) * direction + math.sin(a) * transverse
                          for a in np.linspace(.13, 2 * math.pi + .13, 8, endpoint=False)]
            if (inside(center) or any(inside(center + (radius - offset) * d)
                                      or not inside(center + (radius + offset) * d) for d in directions)):
                supported = False
                break
        if supported:
            wall = Wall(face_id, BLEND_WALL, axis, origin, float(radii.min()),
                        (float(radii.min()), float(radii.max())), profile, 2 * math.pi, 0.)
            yield wall, i, j


def _radial_support(wall, inside, tolerance):
    """Check material just outside trimmed cylindrical/conical sections."""
    axis = wall.axis
    direction = wall.ends[0] - wall.origin
    radial = direction - np.dot(direction, axis) * axis
    if np.linalg.norm(radial) <= tolerance:
        direction = wall.ends[-1] - wall.origin
        radial = direction - np.dot(direction, axis) * axis
    if np.linalg.norm(radial) <= tolerance:
        return 0.0
    radial /= np.linalg.norm(radial)
    transverse = np.cross(axis, radial)
    directions = [math.cos(t) * radial + math.sin(t) * transverse
                  for t in np.linspace(0.13, 2 * math.pi + 0.13, 12, endpoint=False)]
    support = []
    for fraction in (.2, .5, .8):
        side = wall.ends[0] + fraction * (wall.ends[-1] - wall.ends[0])
        center = wall.origin + np.dot(side - wall.origin, axis) * axis
        radius = np.linalg.norm(side - center)
        if inside(center) or radius <= tolerance:
            continue
        sample_radius = radius + max(.01 * radius, tolerance * 2)
        fraction_supported = sum(inside(center + sample_radius * d) for d in directions) / len(directions)
        if fraction_supported == 1.:
            return 1.
        support.append(fraction_supported)
    return max(support, default=0.0)


def _obround_pair(part, left, right, walls, tolerance):
    first = walls[min(left)]
    second = walls[min(right)]
    if any(walls[i].kind != 1 for i in left | right):
        return None
    if abs(np.dot(first.axis, second.axis)) < AXIS_COS or abs(first.radius - second.radius) > tolerance:
        return None
    if any(abs(walls[i].radius - first.radius) > tolerance for i in left | right):
        return None
    for group in (left, right):
        if abs(sum(walls[i].sweep for i in group) - math.pi) > .25:
            return None
    sa = np.array(list(zip(*(walls[i].extent(first.axis, first.origin) for i in left))))
    sb = np.array(list(zip(*(walls[i].extent(first.axis, first.origin) for i in right))))
    if max(abs(sa[0].min() - sb[0].min()), abs(sa[1].max() - sb[1].max())) > tolerance * 4:
        return None
    def tangent_planes(group):
        return {j for i in group for j, edge in part.face_adj_list[i]
                if part.face_analytical_info[j]['type_id'] == 0
                and part.edge_info_list[edge]['curve_type_id'] == 0
                and abs(np.dot(first.axis, part.edge_info_list[edge]['tangent'])) >= AXIS_COS}

    guides = []
    center = (first.origin + second.origin) / 2
    for j in tangent_planes(left) & tangent_planes(right):
        normal, point = part.face_normals[j], part.face_centroids[j]
        distances = (np.dot(first.origin - point, normal), np.dot(second.origin - point, normal))
        if abs(np.dot(normal, first.axis)) <= .02 and all(abs(d - first.radius) <= tolerance * 4 for d in distances):
            if np.dot(center - point, normal) > 0:
                guides.append(j)
    if len(guides) == 2 and np.dot(part.face_normals[guides[0]], part.face_normals[guides[1]]) < -AXIS_COS:
        return set(guides)
    return None


def _number(value):
    return round(float(value), 6)


def recognize_holes(prep, solid_partition=None):
    """Return disjoint hole instances, face roles, dimensions and geometric evidence.

    ``prep`` can be the existing preprocessing result or its parsed B-Rep.
    Associations are supported by physical edges or concentric shoulder rings.
    """
    part = getattr(prep, 'parsed', prep)
    regions, owners = solid_partition if solid_partition is not None else partition_solids(part)
    inner_edges = _inner_edge_map(part)
    results = []
    for region in regions:
        face_ids = {i for i in region.face_ids if owners[i] == region.solid_id}
        if not face_ids:
            continue
        results.extend(_recognize_region(part, region, face_ids, inner_edges))
    results.sort(key=lambda item: item['face_ids'][0])
    for i, instance in enumerate(results):
        instance['instance_id'] = i
    return results


def _recognize_region(part, solid, face_ids, inner_edges):
    scale = math.sqrt(sum(float(part.face_areas[i]) for i in face_ids))
    tolerance = max(1e-7, scale * 1e-6)
    walls, rounds = _collect_walls(part, tolerance, face_ids)
    if not walls:
        return []

    def inside(xyz):
        return solid.contains(xyz, tolerance * .1)

    groups = _Components(walls)
    for i, wall in walls.items():
        for j, _ in part.face_adj_list[i]:
            if j in walls and _coaxial(wall, walls[j], tolerance):
                groups.merge(i, j)
    bridges = [(face_id, neighbors) for face_id, neighbors in _annular_bridges(part, walls, tolerance)
               if face_id in face_ids]
    for _, neighbors in bridges:
        first = min(neighbors)
        for neighbor in neighbors:
            if _coaxial(walls[first], walls[neighbor], tolerance):
                groups.merge(first, neighbor)
    transitions = list(_revolved_bridges(part, walls, face_ids, tolerance, inside))
    for _, first, second in transitions:
        groups.merge(first, second)
    axis_groups = groups.groups()
    axis_ids = {face_id: i for i, group in enumerate(axis_groups) for face_id in group}
    assemblies = _Components(range(len(axis_groups)))
    intersections = set()
    for i, wall in walls.items():
        for j, _ in part.face_adj_list[i]:
            if j not in walls or i >= j:
                continue
            first, second = axis_ids[i], axis_ids[j]
            if first != second and not _coaxial(wall, walls[j], tolerance):
                intersections.add(tuple(sorted((first, second))))
                assemblies.merge(first, second)
    obround_guides = {}
    for first, left in enumerate(axis_groups):
        if any(first in edge for edge in intersections):
            continue
        # Only groups sharing a planar neighbor can be the ends of a slot.
        candidate_indices = set()
        for i in left:
            for j, _ in part.face_adj_list[i]:
                if part.face_analytical_info[j]['type_id'] == 0:
                    candidate_indices.update(axis_ids[k] for k, _ in part.face_adj_list[j] if k in axis_ids)
        for second in sorted(i for i in candidate_indices if i > first):
            if any(second in edge for edge in intersections):
                continue
            guides = _obround_pair(part, left, axis_groups[second], walls, tolerance)
            if guides and guides <= face_ids:
                obround_guides[first, second] = guides
                assemblies.merge(first, second)

    result = []
    for assembly in assemblies.groups():
        group = set().union(*(axis_groups[i] for i in assembly))
        crossing = any(a in assembly and b in assembly for a, b in intersections)
        guides = set().union(*(s for (a, b), s in obround_guides.items() if a in assembly and b in assembly))
        if guides and len(assembly) != 2:
            continue
        shoulder_faces = {i for i, neighbors in bridges if neighbors <= group}
        blend_walls = [wall for wall, first, second in transitions if first in group and second in group]
        rim_faces = {j for i in group for j, _ in part.face_adj_list[i]
                     if j in rounds and _coaxial(walls[i], rounds[j], tolerance)}
        region = group | guides | shoulder_faces | rim_faces | {wall.face_id for wall in blend_walls}
        openings = defaultdict(set)
        caps = set()
        for i in sorted(region):
            for j, edge in part.face_adj_list[i]:
                if j not in face_ids or j in region or j in walls or j in rounds:
                    continue
                if edge in inner_edges.get(j, set()):
                    openings[j].add(edge)
                elif (part.face_analytical_info[j]['type_id'] == 0 and j not in inner_edges
                      and all(k in region for k, _ in part.face_adj_list[j])):
                    caps.add(j)
        if not openings:
            continue
        main = max((walls[i] for i in group), key=lambda w: (w.kind == 1, np.ptp(w.extent(w.axis, w.origin)), -w.face_id))
        minimum_support = .42 if crossing or guides else .82
        support = 0.
        for i in sorted(group):
            support = max(support, _radial_support(walls[i], inside, tolerance))
            if support == 1.:
                break
        if support < minimum_support:
            continue
        stepped_cap = []
        if (not caps and not crossing and not guides and not shoulder_faces and not rim_faces and not blend_walls
                and all(walls[i].kind == 1 and abs(walls[i].radius - main.radius) <= tolerance for i in group)):
            stepped_cap = _stepped_bottom(part, group, face_ids, main, openings, inner_edges, inside, tolerance)
            caps.update(stepped_cap)
        recognition = _classify(part, walls, rounds, region, group, main, openings, caps, shoulder_faces,
                                rim_faces, guides, crossing, tolerance, inside, support, stepped_cap, blend_walls)
        if recognition is not None:
            recognition['solid_id'] = solid.solid_id
            recognition['evidence']['probe_solid_id'] = solid.solid_id
            if crossing:
                recognition['axis_candidates'] = _crossing_axis_candidates(
                    part, [axis_groups[i] for i in sorted(assembly)], walls, rounds, bridges,
                    blend_walls, rim_faces, inner_edges, face_ids, inside, tolerance, solid.solid_id)
            elif guides and _obround_has_raised_island(part, region, group, walls, inner_edges, tolerance):
                recognition['axis_candidates'] = []
                recognition['evidence']['axis_candidate_exclusion_reason'] = 'annular_slot_floor_with_raised_island'
            result.append(recognition)
    return result


def _obround_has_raised_island(part, region, group, walls, inner_edges, tolerance):
    """An obround recess with a matching material island has an annular floor."""
    axes = _distinct_axes(group, walls, tolerance)
    for floor in {j for i in region for j, _ in part.face_adj_list[i]} & inner_edges.keys():
        info = part.face_analytical_info[floor]
        if info['type_id'] != 0 or abs(np.dot(part.face_normals[floor], axes[0][0].axis)) < AXIS_COS:
            continue
        inner = inner_edges[floor]
        outer_neighbors = {j for j, e in part.face_adj_list[floor] if e not in inner}
        if outer_neighbors != region:
            continue
        inward = part.face_normals[floor]
        def height(i):
            return np.dot(part.face_centroids[i] - part.face_centroids[floor], inward)

        if any(height(i) <= tolerance for i in group):
            continue
        island = [part.face_analytical_info[j] for j, e in part.face_adj_list[floor]
                  if e in inner and height(j) > tolerance and part.face_analytical_info[j]['type_id'] == 1
                  and not part.face_analytical_info[j]['is_concave_rotational']]
        if all(any(0 < item['radius'] < wall.radius - tolerance
                   and abs(np.dot(item['axis_dir'], wall.axis)) >= AXIS_COS
                   and np.linalg.norm(np.cross(item['axis_loc'] - wall.origin, wall.axis)) <= tolerance
                   for item in island) for wall, _ in axes):
            return True
    return False


def _circumferential_sections(group, walls, tolerance):
    """Retain closed cylindrical/conical sections, including complementary seam patches."""
    complete = {i for i in group if walls[i].sweep >= 2 * math.pi - .02}
    pending = group - complete
    while pending:
        first = walls[min(pending)]
        axis, origin = first.axis, first.origin
        limits = (*first.extent(axis, origin), *first.radii)
        layer = {i for i in pending if walls[i].kind == first.kind and np.allclose(
            (*walls[i].extent(axis, origin), *walls[i].radii), limits, rtol=0, atol=4 * tolerance)}
        pending -= layer
        if sum(walls[i].sweep for i in layer) < 2 * math.pi - .02:
            continue
        # Compute the actual angular union; overlapping patches do not fill a gap.
        basis = None
        arcs = []
        for i in sorted(layer):
            w = walls[i]
            ends = w.ends - origin
            radial = ends - (ends @ axis)[:, None] * axis
            direction = radial[np.argmax(np.linalg.norm(radial, axis=1))]
            direction = direction / np.linalg.norm(direction)
            if basis is None:
                basis = direction
            angle = math.atan2(np.dot(direction, np.cross(axis, basis)), np.dot(direction, basis))
            start = (angle - w.sweep / 2) % (2 * math.pi)
            stop = start + w.sweep
            arcs.append((start, min(stop, 2 * math.pi)))
            if stop > 2 * math.pi:
                arcs.append((0., stop - 2 * math.pi))
        end = covered = 0.
        for left, right in sorted(arcs):
            covered += max(0., right - max(end, left))
            end = max(end, right)
        if covered >= 2 * math.pi - .02:
            complete |= layer
    return complete


def _join_bore_across_lumen(part, groups, walls, inside, tolerance):
    """Reconnect equal-diameter drill segments on opposite sides of the same crossing bore."""
    owner = {i: index for index, group in enumerate(groups) for i in group}
    components = _Components(range(len(groups)))
    branches = defaultdict(set)
    for i, index in owner.items():
        wall = walls[i]
        if wall.kind != 1:
            continue
        for j, _ in part.face_adj_list[i]:
            if j in owner and owner[j] != index and abs(np.dot(wall.axis, walls[j].axis)) < AXIS_COS:
                branches[owner[j]].add(i)
    for host_index, members in branches.items():
        host = walls[min(groups[host_index])]
        ordered = sorted(members)
        for k, i in enumerate(ordered):
            left = walls[i]
            axis, origin = left.axis, left.origin
            cosine = np.dot(axis, host.axis)
            if abs(cosine) >= AXIS_COS:
                continue
            delta = host.origin - origin
            middle = (np.dot(delta, axis) - cosine * np.dot(delta, host.axis)) / (1 - cosine * cosine)
            for j in ordered[k + 1:]:
                right = walls[j]
                if (owner[j] == owner[i] or abs(left.radius - right.radius) > tolerance
                        or not _coaxial(left, right, tolerance)):
                    continue
                (_, gap_start), (gap_end, _) = sorted((left.extent(axis, origin), right.extent(axis, origin)))
                if gap_start + tolerance >= gap_end or not gap_start <= middle <= gap_end:
                    continue
                if all(not inside(origin + t * axis) for t in np.linspace(gap_start, gap_end, 11)):
                    components.merge(owner[i], owner[j])
    return [set().union(*(groups[i] for i in members)) for members in components.groups()]


def _crossing_axis_candidates(part, groups, walls, rounds, bridges, blends, rims, inner_edges,
                              solid_faces, inside, tolerance, solid_id):
    """Measure independent bore axes without inheriting support from a crossing branch."""
    candidates = []
    for group in _join_bore_across_lumen(part, groups, walls, inside, tolerance):
        group = _circumferential_sections(group, walls, tolerance)
        if not group:
            continue
        main = max((walls[i] for i in group), key=lambda w: (
            w.kind == 1, np.ptp(w.extent(w.axis, w.origin)), -w.face_id))
        shoulders = {i for i, neighbors in bridges if neighbors <= group}
        fillets = {i for i in rims if _coaxial(main, rounds[i], tolerance)
                   and any(j in group for j, _ in part.face_adj_list[i])}
        transitions = [w for w in blends if all(j in group for j, _ in part.face_adj_list[w.face_id])]
        region = group | shoulders | fillets | {w.face_id for w in transitions}
        openings = defaultdict(set)
        caps, junctions, mouth_continuation = set(), set(), set()
        for i in sorted(region):
            for j, edge in part.face_adj_list[i]:
                if j not in solid_faces or j in region:
                    continue
                if edge in inner_edges.get(j, set()):
                    openings[j].add(edge)
                elif (part.face_analytical_info[j]['type_id'] == 0 and j not in inner_edges
                      and all(k in region for k, _ in part.face_adj_list[j])):
                    caps.add(j)
                if j in walls and abs(np.dot(main.axis, walls[j].axis)) < AXIS_COS:
                    junctions.add(j)
                if (i in fillets and j in walls and _coaxial(main, walls[j], tolerance)
                        and any(e in inner_edges.get(k, set()) for k, e in part.face_adj_list[j] if k not in region)):
                    # An analytic continuation across a mouth fillet can lead to the actual aperture.
                    mouth_continuation.add(j)
        if not openings and not mouth_continuation:
            continue
        support = 0.
        for i in sorted(group):
            support = max(support, _radial_support(walls[i], inside, tolerance))
            if support == 1.:
                break
        if support < .82:
            continue
        axis, origin = main.axis, main.origin
        sections = [walls[i] for i in sorted(group)] + [rounds[i] for i in sorted(fillets)] + transitions
        bounds = [w.extent(axis, origin) for w in sections]
        low, high = min(lo for lo, _ in bounds), max(hi for _, hi in bounds)
        if high - low <= tolerance:
            continue
        candidate = _classify(part, walls, rounds, region, group, main, openings, caps, shoulders,
                              fillets, set(), False, tolerance, inside, support, [], transitions)
        if candidate is None:
            diameter = 2 * min((walls[i].radius for i in group if walls[i].kind == 1),
                               default=min(w.radii[0] for w in sections))
            roles = {i: 'main_bore_wall' for i in group}
            roles.update({i: 'counterbore_shoulder' for i in shoulders})
            roles.update({i: 'entry_chamfer_fillet' for i in fillets})
            roles.update({i: 'flat_bottom' for i in caps})
            roles.update({w.face_id: 'bore_transition_wall' for w in transitions})
            candidate = dict(class_id=None, face_ids=sorted(region | caps), face_roles=roles,
                             parameters=dict(diameter_mm=_number(diameter), depth_mm=_number(high - low),
                                             axis_vector=axis.tolist(), is_through=None,
                                             segments=_dimension_segments(sections, axis, origin, low, tolerance)),
                             evidence=dict(opening_face_ids=sorted(openings), notes=['hole_subtype_unconfirmed']))
        if not candidate['parameters'].get('is_through') and not caps and not any(
                walls[i].kind == 2 and min(walls[i].radii) <= tolerance * 4 for i in group):
            candidate['parameters']['is_through'] = None
        candidate['solid_id'] = solid_id
        candidate['evidence'].update(
            probe_solid_id=solid_id, probe_method='occt_solid_classification', radial_material_support=_number(support),
            circumferential_wall_face_ids=sorted(group), intersection_wall_face_ids=sorted(junctions),
            mouth_continuation_face_ids=sorted(mouth_continuation))
        candidates.append(candidate)
    return candidates


def _stepped_bottom(part, walls, face_ids, main, openings, inner_edges, inside, tolerance):
    # Unlike a single cap, the faces here meet each other inside the hole envelope.
    pending = {j for i in walls for j, _ in part.face_adj_list[i] if j not in walls and j not in openings}
    patch = set()
    while pending:
        j = pending.pop()
        if j in patch:
            continue
        if (j not in face_ids or j in openings or j in inner_edges
                or part.face_analytical_info[j]['type_id'] != 0):
            return []
        for edge in part.face_edge_indices[j]:
            offset = part.edge_info_list[edge]['mid_xyz'] - main.origin
            if np.linalg.norm(np.cross(offset, main.axis)) > main.radius + tolerance * 4:
                return []
        patch.add(j)
        pending.update(k for k, _ in part.face_adj_list[j] if k not in patch and k not in walls)
    transverse = [j for j in patch if abs(np.dot(part.face_normals[j], main.axis)) >= AXIS_COS]
    levels = [(part.face_centroids[j] - main.origin) @ main.axis for j in transverse]
    if len(levels) < 2 or np.ptp(levels) <= tolerance * 4 or len(patch) == len(transverse):
        return []
    lo, hi = main.extent(main.axis, main.origin)
    eps = max(tolerance * 10, main.radius * .001)
    low_open, high_open, _ = _axial_apertures(part, openings, main.axis, main.origin, lo, hi, eps * 3)
    if low_open == high_open:
        return []
    far = main.origin + ((hi + eps) if low_open else (lo - eps)) * main.axis
    return sorted(patch) if inside(far) else []


def _axial_apertures(part, openings, axis, origin, low, high, tolerance):
    coordinates = []
    for edge in sorted(set().union(*openings.values())):
        curve = BRepAdaptor_Curve(part.edges[edge])
        for t in np.linspace(curve.FirstParameter(), curve.LastParameter(), 33):
            point = gp_pnt_to_np(curve.Value(float(t)))
            coordinates.append(float(np.dot(point - origin, axis)))
    # Include the trim interval of elliptical openings on angled entry faces.
    # Sample spacing may miss a projected ellipse extremum by a small fraction.
    slack = max(tolerance, .005 * (high - low))
    entrance_low = any(abs(t - low) <= slack for t in coordinates)
    entrance_high = any(abs(t - high) <= slack for t in coordinates)
    return entrance_low, entrance_high, coordinates


def _aperture_edge_components(part, edge_ids):
    """Count connected aperture contours using shared topological vertices."""
    groups = _Components(edge_ids)
    vertices = TopTools_IndexedMapOfShape()
    first_at_vertex = {}
    for edge_id in sorted(edge_ids):
        explorer = TopExp_Explorer(part.edges[edge_id], TopAbs_VERTEX)
        while explorer.More():
            vertex_id = vertices.Add(explorer.Current())
            previous = first_at_vertex.setdefault(vertex_id, edge_id)
            groups.merge(previous, edge_id)
            explorer.Next()
    return [sorted(edges) for edges in groups.groups()]


def _internal_conical_transitions(part, walls, group, tolerance):
    """Find internal tapered connectors using the shared end circles of two cylinders."""
    transitions = set()
    for face_id in sorted(group):
        cone = walls[face_id]
        if cone.kind != 2 or cone.radii[0] <= tolerance * 4:
            continue
        low, high = cone.extent(cone.axis, cone.origin)
        joined_ends = set()
        for neighbor, edge_id in part.face_adj_list[face_id]:
            cylinder = walls.get(neighbor)
            if (neighbor not in group or cylinder.kind != 1
                    or not _coaxial(cone, cylinder, tolerance)):
                continue
            ring = part.edge_info_list[edge_id]
            if (ring['curve_type_id'] != 1 or ring['circle_axis'] is None
                    or abs(np.dot(ring['circle_axis'], cone.axis)) < AXIS_COS
                    or abs(ring['radius'] - cylinder.radius) > tolerance * 4):
                continue
            level = float((ring['center'] - cone.origin) @ cone.axis)
            start, stop = cylinder.extent(cone.axis, cone.origin)
            if abs(level - low) <= tolerance * 4 and abs(stop - low) <= tolerance * 4 and start < low - tolerance:
                joined_ends.add('low')
            if abs(level - high) <= tolerance * 4 and abs(start - high) <= tolerance * 4 and stop > high + tolerance:
                joined_ends.add('high')
        if len(joined_ends) == 2:
            transitions.add(face_id)
    return transitions


def _classify(part, walls, rounds, region, group, main, openings, caps, shoulders, rims,
              guides, crossing, tolerance, inside, support, stepped_cap, blend_walls):
    axis, origin = main.axis, main.origin
    # Dimensional spans are measured along the selected cylinder axis, not world Z.
    coaxial_walls = [walls[i] for i in sorted(group) if _coaxial(main, walls[i], tolerance)]
    sections = coaxial_walls + [rounds[i] for i in sorted(rims) if _coaxial(main, rounds[i], tolerance)]
    sections += [w for w in blend_walls if _coaxial(main, w, tolerance)]
    low = min(w.extent(axis, origin)[0] for w in sections)
    high = max(w.extent(axis, origin)[1] for w in sections)
    if high - low <= tolerance:
        return None
    eps = max(10 * tolerance, main.radius * .001)
    end_probes = []
    entrance_low, entrance_high, opening_levels = _axial_apertures(part, openings, axis, origin, low, high, eps * 3)
    for end, sign, aperture in ((low, -1, entrance_low), (high, 1, entrance_high)):
        end_point = origin + end * axis
        end_probes.append(dict(point=(end_point + sign * eps * axis).tolist(),
                               outside_clear=not inside(end_point + sign * eps * axis), aperture_supported=aperture))
    through = entrance_low and entrance_high and all(p['outside_clear'] for p in end_probes)
    # An opening at only one end gives a stable entrance direction; two-ended
    # geometry can be symmetric, so retain the kernel direction in that case.
    if entrance_high and not entrance_low:
        axis, low, high = -axis, -high, -low
    conn = sorted(coaxial_walls, key=lambda w: w.extent(axis, origin))
    cylinders = [w for w in conn if w.kind == 1]
    cones = [w for w in conn if w.kind == 2]
    radii = []
    for w in cylinders:
        if not any(abs(w.radius - r) <= tolerance for r in radii):
            radii.append(w.radius)
    tip_faces = {w.face_id for w in cones if w.radii[0] <= tolerance * 4}
    internal_cones = _internal_conical_transitions(part, walls, group, tolerance)
    roles = {i: 'main_bore_wall' for i in group}
    roles.update({i: 'counterbore_shoulder' for i in shoulders})
    roles.update({i: 'entry_chamfer_fillet' for i in rims})
    roles.update({i: 'conical_drill_tip' for i in tip_faces})
    roles.update({w.face_id: 'bore_transition_wall' for w in blend_walls})
    roles.update({i: 'conical_transition_wall' for i in internal_cones})
    depth = high - low
    diameter = 2 * min(radii, default=min(w.radii[0] for w in conn))
    parameters = {'diameter_mm': _number(diameter), 'depth_mm': _number(depth),
                  'axis_vector': axis.tolist(), 'is_through': through}
    notes = []
    if crossing:
        kind = Kind.INTERSECTING_HOLE
        parameters['reference_bore_face_id'] = main.face_id
        parameters['scope'] = 'reference_bore_only'
        axes = []
        for wall, ids in _distinct_axes(group, walls, tolerance):
            branch_walls = [walls[i] for i in ids]
            branch_sections = branch_walls + [rounds[i] for i in sorted(rims) if _coaxial(wall, rounds[i], tolerance)]
            branch_sections += [w for w in blend_walls if _coaxial(wall, w, tolerance)]
            intervals = [w.extent(wall.axis, wall.origin) for w in branch_sections]
            start = min(lo for lo, _ in intervals)
            stop = max(hi for _, hi in intervals)
            adjacent = {edge for i in ids for _, edge in part.face_adj_list[i]}
            branch_openings = {face: edges & adjacent for face, edges in openings.items() if edges & adjacent}
            low_open, high_open, _ = _axial_apertures(part, branch_openings, wall.axis, wall.origin, start, stop, eps * 3)
            branch_diameter = 2 * min((w.radius for w in branch_walls if w.kind == 1),
                                      default=min(w.radii[0] for w in branch_walls))
            axes.append(dict(face_ids=ids, axis_vector=wall.axis.tolist(),
                             diameter_mm=_number(branch_diameter), depth_mm=_number(stop - start),
                             min_diameter_mm=_number(2 * min(w.radii[0] for w in branch_sections)),
                             max_diameter_mm=_number(2 * max(w.radii[1] for w in branch_sections)),
                             segments=_dimension_segments(branch_sections, wall.axis, wall.origin, start, tolerance),
                             is_through=low_open and high_open and not inside(wall.origin + (start - eps) * wall.axis)
                             and not inside(wall.origin + (stop + eps) * wall.axis)))
        parameters['axes'] = axes
        if any(walls[i].kind == 2 for i in group):
            notes.append('noncoaxial_conical_walls_share_intersection_edges')
        else:
            notes.append('noncoaxial_cylinder_walls_share_intersection_edges')
    elif guides:
        kind = Kind.OBROUND_SLOT_HOLE
        axes = _distinct_axes(group, walls, tolerance)
        center_spacing = np.linalg.norm(np.cross(axes[0][0].origin - axes[1][0].origin, axis))
        parameters['slot_length_mm'] = _number(diameter + center_spacing)
        roles.update({i: 'obround_wall' for i in group | guides})
        notes.append('two_equal_radius_semicircular_ends_and_two_tangent_planar_walls')
    elif len(radii) >= 2 and (shoulders or (internal_cones and (through or caps))):
        kind = Kind.MULTISTEP_HOLE if internal_cones or len(radii) >= 3 else Kind.COUNTERBORE_HOLE
        largest = max(cylinders, key=lambda w: w.radius)
        spans = sorted(w.extent(axis, origin) for w in cylinders if abs(w.radius - largest.radius) <= tolerance)
        contiguous = []
        for start, stop in spans:
            if contiguous and start <= contiguous[-1][1] + tolerance:
                previous_start, previous_stop = contiguous[-1]
                contiguous[-1] = (previous_start, max(previous_stop, stop))
            else:
                contiguous.append((start, stop))
        outer_diameter = _number(2 * largest.radius)
        parameters['counterbore_diameter_mm'] = outer_diameter
        parameters['counterbore_sections'] = [
            dict(start_mm=_number(start - low), end_mm=_number(stop - low),
                 depth_mm=_number(stop - start), diameter_mm=outer_diameter)
            for start, stop in contiguous
        ]
        if len(contiguous) == 1:
            start, stop = contiguous[0]
            parameters['counterbore_depth_mm'] = _number(stop - start)
        for w in cylinders:
            if abs(w.radius - largest.radius) <= tolerance:
                roles[w.face_id] = 'counterbore_wall'
            elif w.radius > diameter * .5 + tolerance:
                roles[w.face_id] = 'intermediate_step_wall'
        if shoulders:
            notes.append('coaxial_diameter_changes_connected_by_concentric_annular_shoulders')
        if internal_cones:
            notes.append('coaxial_cylinders_connected_by_internal_conical_transition')
    elif cylinders and tip_faces and not through:
        kind = Kind.CONICAL_BLIND_HOLE
        parameters['bottom_tip_angle_deg'] = _number(walls[min(tip_faces)].angle)
        notes.append('cylindrical_bore_ends_at_a_measured_conical_apex')
    elif cylinders and cones:
        mouth_cones = [w for w in cones if w.face_id not in tip_faces and any(
            abs(t - e) <= eps * 3 for t in opening_levels for e in w.extent(axis, origin))]
        if not mouth_cones:
            return None
        mouth = max(mouth_cones, key=lambda w: w.radii[1])
        delta = mouth.radii[1] - mouth.radii[0]
        mouth_depth = np.ptp(mouth.extent(axis, origin))
        if delta <= CHAMFER_RADIAL_RATIO * (diameter * .5) and mouth_depth <= CHAMFER_AXIAL_RATIO * (diameter * .5):
            kind = Kind.CHAMFERED_FILLETED_HOLE
            parameters['chamfer_size_mm'] = _number(delta)
            roles.update({w.face_id: 'entry_chamfer_fillet' for w in mouth_cones})
            notes.append('small_conical_mouth_under_radial_and_axial_chamfer_thresholds')
        else:
            kind = Kind.COUNTERSINK_HOLE
            parameters['countersink_angle_deg'] = _number(mouth.angle)
            roles.update({w.face_id: 'countersink_cone' for w in mouth_cones})
            notes.append('entry_cone_expands_the_cylindrical_bore')
        parameters.update(counterbore_diameter_mm=_number(2 * mouth.radii[1]),
                          counterbore_depth_mm=_number(mouth_depth))
    elif not cylinders and through and not tip_faces:
        kind = Kind.TAPERED_HOLE
        parameters.update(diameter_mm=_number(2 * min(w.radii[0] for w in cones)),
                          counterbore_diameter_mm=_number(2 * max(w.radii[1] for w in cones)),
                          taper_angle_deg=_number(cones[0].angle))
        roles.update({w.face_id: 'tapered_wall' for w in cones})
        notes.append('conical_main_wall_with_two_axial_openings')
    elif cylinders and rims and (through or caps):
        kind = Kind.CHAMFERED_FILLETED_HOLE
        parameters['fillet_radius_mm'] = _number(part.face_analytical_info[min(rims)]['minor_radius'])
        notes.append('toroidal_mouth_is_coaxial_with_the_bore')
    elif stepped_cap and not through:
        kind = STEPPED_BOTTOM_BLIND_HOLE_ID
        cap_levels = [(part.face_centroids[i] - origin) @ axis - low for i in stepped_cap
                      if abs(np.dot(part.face_normals[i], axis)) >= AXIS_COS]
        parameters['bottom_depth_min_mm'] = _number(min(cap_levels))
        parameters['bottom_depth_max_mm'] = _number(max(cap_levels))
        notes.append('closed_planar_bottom_with_multiple_axial_levels')
    elif cylinders and caps and not through:
        kind = Kind.FLAT_BLIND_HOLE
        notes.append('cylindrical_bore_ends_at_a_planar_bottom')
    elif cylinders and through:
        kind = Kind.THROUGH_HOLE
        notes.append('two_axial_openings_match_the_trimmed_cylindrical_wall')
    else:
        return None
    if blend_walls:
        notes.append('axisymmetric_blend_bounded_by_two_coaxial_circular_edges')
    for face_id in caps:
        roles[face_id] = 'flat_bottom'
    parameters['segments'] = _dimension_segments(sections, axis, origin, low, tolerance)
    opening_edges = set().union(*openings.values())
    contours = _aperture_edge_components(part, opening_edges)
    return {'class_id': int(kind), 'face_ids': sorted(region | caps), 'face_roles': roles, 'parameters': parameters,
            'evidence': {'opening_face_ids': sorted(openings), 'opening_count': len(contours),
                         'aperture_edge_ids': sorted(opening_edges), 'opening_edge_components': contours,
                         'axial_probe': end_probes,
                         'connected_wall_face_ids': sorted(group), 'annular_shoulder_face_ids': sorted(shoulders),
                         'blend_transition_face_ids': sorted(w.face_id for w in blend_walls),
                         'internal_conical_transition_face_ids': sorted(internal_cones),
                         'radial_material_support': _number(support), 'probe_method': 'occt_solid_classification',
                         'notes': notes}}


def _distinct_axes(group, walls, tolerance):
    axes = []
    # Prefer cylindrical sections as diameter references on mixed-profile axes.
    for i in sorted(group, key=lambda i: (walls[i].kind != 1, i)):
        wall = walls[i]
        geom = next((item for item in axes if _coaxial(item[0], wall, tolerance)), None)
        if geom:
            geom[1].append(i)
        else:
            axes.append((wall, [i]))
    return axes


def _dimension_segments(sections, axis, origin, entrance, tolerance):
    rows = []
    for wall in sorted(sections, key=lambda w: (w.extent(axis, origin), w.face_id)):
        low, high = wall.extent(axis, origin)
        min_d, max_d = (_number(2 * r) for r in wall.radii)
        surface = {1: 'cylinder', 2: 'cone', 4: 'torus', BLEND_WALL: 'axisymmetric_blend'}[wall.kind]
        # Half-cylinder and axial seam faces are one segment when their interval
        # and diameter agree. Keep their face IDs for phase diagnostics.
        if rows and rows[-1]['surface'] == surface and all(abs(a - b) <= tolerance for a, b in (
                (rows[-1]['start_mm'], low - entrance), (rows[-1]['end_mm'], high - entrance),
                (rows[-1]['min_diameter_mm'], min_d), (rows[-1]['max_diameter_mm'], max_d))):
            rows[-1]['face_ids'].append(wall.face_id)
        else:
            rows.append(dict(surface=surface, start_mm=_number(low - entrance), end_mm=_number(high - entrance),
                             min_diameter_mm=min_d, max_diameter_mm=max_d, face_ids=[wall.face_id]))
            if wall.kind == 2:
                rows[-1]['included_angle_deg'] = _number(wall.angle)
    return rows
