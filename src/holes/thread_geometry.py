"""Thread evidence from the B-Rep, separate from smooth-hole geometry labels."""

from dataclasses import dataclass
import math

import numpy as np
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface

from src.utils.geo_utils import get_face_uv_bounds, gp_pnt_to_np

from .taxonomy import THREADED_HOLE_ID


_AXIS_COS = math.cos(math.radians(1.0))


@dataclass
class _AxialFace:
    face_id: int
    kind: int
    inward: bool
    axis: np.ndarray
    origin: np.ndarray
    radius: float
    ends: np.ndarray
    sweep: float

    def bounds(self, axis, origin):
        coordinates = (self.ends - origin) @ axis
        return float(coordinates.min()), float(coordinates.max())

    def endpoint_radii(self, axis, origin):
        vectors = self.ends - origin
        return np.linalg.norm(vectors - (vectors @ axis)[:, None] * axis, axis=1)


def _axial_faces(part, face_ids, min_sweep=0.0):
    result = []
    for face_id in face_ids:
        info = part.face_analytical_info[face_id]
        if info['type_id'] not in (1, 2) or info['angular_span_rad'] < min_sweep:
            continue
        face = part.faces[face_id]
        u0, u1, v0, v1 = get_face_uv_bounds(face)
        surface = BRepAdaptor_Surface(face, True)
        u = (u0 + u1) / 2
        endpoints = np.array([gp_pnt_to_np(surface.Value(u, v)) for v in (v0, v1)])
        result.append(_AxialFace(face_id, info['type_id'], info['is_concave_rotational'],
            np.asarray(info['axis_dir']), np.asarray(info['axis_loc']), float(info['radius']),
            endpoints, float(info['angular_span_rad'])))
    return result


def _coaxial(axis, origin, other_axis, other_origin, tolerance):
    return (abs(np.dot(axis, other_axis)) >= _AXIS_COS
            and np.linalg.norm(np.cross(other_origin - origin, axis)) <= tolerance)


def _axis_groups(faces, tolerance):
    groups = []
    for face in faces:
        for group in groups:
            other = group[0]
            if _coaxial(face.axis, face.origin, other.axis, other.origin, tolerance):
                group.append(face)
                break
        else:
            groups.append([face])
    return groups


def _bore_sections(cylinders, tolerance):
    for coaxial in _axis_groups(cylinders, tolerance):
        reference = coaxial[0]
        intervals = sorted(
            ((face.bounds(reference.axis, reference.origin), face) for face in coaxial),
            key=lambda interval: interval[0],
        )
        section = []
        high = -math.inf
        for (start, stop), face in intervals:
            if start > high + tolerance and section:
                yield section
                section = []
            section.append(face)
            high = max(high, stop)
        yield section


def _profile_runs(crests, axis, origin, tolerance):
    intervals = []
    for crest in sorted(crests, key=lambda face: face.bounds(axis, origin)):
        lo, hi = crest.bounds(axis, origin)
        if intervals and abs(lo - intervals[-1][0]) <= tolerance and abs(hi - intervals[-1][1]) <= tolerance:
            intervals[-1][2].add(crest.face_id)
        else:
            intervals.append((lo, hi, {crest.face_id}))
    if len(intervals) < 4:
        return
    centers = np.array([(lo + hi) / 2 for lo, hi, _ in intervals])
    pitch = float(np.median(np.diff(centers)))
    if pitch < 5 * tolerance:
        return
    run = [intervals[0]]
    for index, (previous, current) in enumerate(zip(centers, centers[1:]), 1):
        if abs((current - previous) - pitch) > .08 * pitch:
            if len(run) >= 4:
                yield run, pitch
            run = []
        run.append(intervals[index])
    if len(run) >= 4:
        yield run, pitch


def _profile_components(part, allowed):
    remaining = set(allowed)
    while remaining:
        stack = [remaining.pop()]
        group = set(stack)
        while stack:
            face = stack.pop()
            for neighbor, _ in part.face_adj_list[face]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    group.add(neighbor)
                    stack.append(neighbor)
        yield group


def _estimate_external_profile(part, group, tolerance):
    cylinders = [face for face in group if face.kind == 1]
    cones = [face for face in group if face.kind == 2]
    if len(cylinders) < 4 or len(cones) < 6:
        return None
    axis = cylinders[0].axis
    # Use a point near the component so projected distances remain easy to interpret.
    ref = cylinders[0].origin
    origin = ref + float((part.face_centroids[cylinders[0].face_id] - ref) @ axis) * axis
    best = None
    for radius in sorted({round(f.radius, 4) for f in cylinders}):
        if radius <= tolerance:
            continue
        radius_tol = max(tolerance, .008 * radius)
        crests = [face for face in cylinders if abs(face.radius - radius) <= radius_tol]
        for run, pitch in _profile_runs(crests, axis, origin, tolerance):
            if any(hi - lo > .75 * pitch for lo, hi, _ in run):
                continue
            lo, hi = run[0][0], run[-1][1]
            flank_faces = {}
            for cone in cones:
                start, stop = cone.bounds(axis, origin)
                if start < lo - tolerance or stop > hi + tolerance or stop - start > .85 * pitch:
                    continue
                low_radius, high_radius = sorted(cone.endpoint_radii(axis, origin))
                if abs(high_radius - radius) <= radius_tol and low_radius < radius - max(.04 * radius, tolerance):
                    flank_faces[cone.face_id] = float(low_radius)
            crests_ids = set().union(*(faces for _, _, faces in run))
            allowed = crests_ids | flank_faces.keys()
            for component in _profile_components(part, allowed):
                if not all(component & faces for _, _, faces in run):
                    continue
                connected_flanks = component & flank_faces.keys()
                if len(connected_flanks) < 2 * (len(run) - 1):
                    continue
                # Full repeated crests and matching conical flanks describe an
                # annular thread approximation. They do not establish helicity.
                result = dict(face_ids=sorted(component), axis_origin=origin.tolist(), axis_vector=axis.tolist(),
                    axial_range_mm=[lo, hi], major_diameter_mm=2 * radius,
                    minor_diameter_mm=2 * float(np.median([flank_faces[i] for i in connected_flanks])),
                    pitch_mm=pitch, repetitions=len(run), evidence='periodic_coaxial_external_profile')
                if best is None or result['repetitions'] > best['repetitions']:
                    best = result
    return best


def detect_external_threads(part, regions):
    """Report periodic and modeled external profiles without assigning hole IDs."""
    tolerance = max(1e-6, part.characteristic_scale * 1e-5)
    results = []
    for region in regions:
        faces = _axial_faces(part, region.face_ids, min_sweep=1.9 * math.pi)
        candidates = [f for f in faces if not f.inward]
        for group in _axis_groups(candidates, tolerance):
            profile = _estimate_external_profile(part, group, tolerance)
            if profile is not None:
                results.append(dict(profile, solid_id=region.solid_id))
        results.extend(_modeled_external_profiles(part, region, candidates, tolerance))
    return results


def annotate_mating_threads(part, instances, external_threads):
    """Record coaxial fastener evidence without treating clearance holes as threads."""
    fasteners = [record for record in external_threads if record['evidence'] == 'periodic_coaxial_external_profile']
    for hole in instances:
        parameters = hole['parameters']
        if 'thread' in hole or 'axis_vector' not in parameters:
            continue
        faces = _axial_faces(part, hole['face_ids'])
        best = None
        for face in faces:
            if face.kind != 1 or not face.inward:
                continue
            for fastener in fasteners:
                if hole.get('solid_id') == fastener['solid_id']:
                    continue
                axis = np.asarray(fastener['axis_vector'])
                origin = np.asarray(fastener['axis_origin'])
                major = fastener['major_diameter_mm']
                minor = fastener['minor_diameter_mm']
                if not _coaxial(axis, origin, face.axis, face.origin, max(.02, .02 * major)):
                    continue
                start, stop = fastener['axial_range_mm']
                lo, hi = face.bounds(axis, origin)
                overlap = min(hi, stop) - max(lo, start)
                diameter = 2 * face.radius
                if overlap < max(.5 * fastener['pitch_mm'], .2 * min(hi - lo, stop - start)):
                    continue
                if diameter < .97 * minor or diameter > 1.5 * major:
                    continue
                status = 'possible_mating_thread' if diameter <= 1.03 * major else 'coaxial_fastener_clearance'
                relation = dict(status=status, fastener_solid_id=fastener['solid_id'], hole_face_id=face.face_id,
                                fastener_major_diameter_mm=round(major, 6), fastener_minor_diameter_mm=round(minor, 6),
                                fastener_pitch_mm=round(fastener['pitch_mm'], 6),
                                overlap_mm=round(overlap, 6), bore_diameter_mm=round(diameter, 6))
                if best is None or overlap > best['overlap_mm']:
                    best = relation
        if best is not None:
            hole['fastener_relation'] = best
            if best['status'] == 'possible_mating_thread':
                hole['thread'] = best.copy()
    return instances


@dataclass
class _Helix:
    radius: float
    lead: float
    revolutions: float
    low: float
    high: float


def _fit_helix(points, axis, origin, tolerance):
    offsets = points - origin
    z = offsets @ axis
    radial = offsets - z[:, None] * axis
    radii = np.linalg.norm(radial, axis=1)
    radius = float(np.median(radii))
    if radius <= 5 * tolerance or np.max(abs(radii - radius)) > max(5 * tolerance, .01 * radius):
        return None
    reference = radial[0] / radii[0]
    angle = np.unwrap(np.arctan2(radial @ np.cross(axis, reference), radial @ reference))
    revolutions = abs(angle[-1] - angle[0]) / (2 * math.pi)
    if revolutions < .85 or revolutions < .95 * np.ptp(angle) / (2 * math.pi):
        return None
    slope, intercept = np.linalg.lstsq(np.c_[angle, np.ones_like(angle)], z, rcond=None)[0]
    lead = 2 * math.pi * float(slope)
    if not max(8 * tolerance, .015 * radius) <= abs(lead) <= 2 * radius:
        return None
    if np.max(abs(z - (slope * angle + intercept))) > max(8 * tolerance, .025 * abs(lead)):
        return None
    return _Helix(radius, lead, revolutions, float(z.min()), float(z.max()))


def _spline_edges(part, allowed_faces):
    """Ignore circular seams and require the spline edge to join two faces."""
    owners = {}
    for i in allowed_faces:
        for j, edge in part.face_adj_list[i]:
            if i != j and j in allowed_faces and part.edge_info_list[edge]['curve_type_id'] == 3:
                owners.setdefault(edge, set()).update((i, j))
    return owners


def _sample_edges(part, edges):
    points = {}
    for edge in edges:
        adaptor = BRepAdaptor_Curve(part.edges[edge])
        steps = np.linspace(adaptor.FirstParameter(), adaptor.LastParameter(), 129)
        if np.isfinite(steps).all():
            points[edge] = np.array([gp_pnt_to_np(adaptor.Value(t)) for t in steps])
    return points


def _same_thread(first, second, tolerance):
    overlap = min(first.high, second.high) - max(first.low, second.low)
    return (abs(first.lead - second.lead) < max(5 * tolerance, .04 * abs(first.lead))
            and overlap >= .55 * abs(first.lead))


def _radial_basis(anchor):
    ref = anchor.ends[0] - anchor.origin
    radial = ref - (ref @ anchor.axis) * anchor.axis
    u = radial / np.linalg.norm(radial)
    return u, np.cross(anchor.axis, u)


def _outside_thread_material(region, anchor, crest, root, tolerance):
    low, high = max(crest.low, root.low), min(crest.high, root.high)
    inside = root.radius - max(2 * tolerance, .015 * root.radius)
    outside = crest.radius + max(2 * tolerance, .015 * crest.radius)
    u, v = _radial_basis(anchor)
    angles = np.linspace(0, math.tau, 12, endpoint=False)
    directions = np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v
    for weight in (.25, .5, .75):
        center = anchor.origin + (low + weight * (high-low)) * anchor.axis
        supports = sum(region.contains(center + inside * ray, tolerance / 10)
                       and not region.contains(center + outside * ray, tolerance / 10)
                       for ray in directions)
        if supports >= 10:
            return True
    return False


def _modeled_external_profile(part, region, anchor, spline_owners, point_cache, tolerance):
    neighbors = {anchor.face_id} | {j for j, _ in part.face_adj_list[anchor.face_id]}
    helices = {}
    for edge, owners in spline_owners.items():
        if not owners & neighbors:
            continue
        if edge not in point_cache:
            point_cache.update(_sample_edges(part, (edge,)))
        if edge in point_cache and (helix := _fit_helix(point_cache[edge], anchor.axis, anchor.origin, tolerance)):
            helices[edge] = helix

    radius_tolerance = max(5 * tolerance, .012 * anchor.radius)
    for crest_edge, crest in helices.items():
        if anchor.face_id not in spline_owners[crest_edge] or abs(anchor.radius - crest.radius) > radius_tolerance:
            continue
        for root_edge, root in helices.items():
            if crest.radius - root.radius <= radius_tolerance:
                continue
            if not (spline_owners[crest_edge] & spline_owners[root_edge]) or not _same_thread(crest, root, tolerance):
                continue
            if not _outside_thread_material(region, anchor, crest, root, tolerance):
                continue
            flank_owners = spline_owners[crest_edge] | spline_owners[root_edge]
            supporting = [edge for edge, helix in helices.items() if spline_owners[edge] & flank_owners
                          and _same_thread(crest, helix, tolerance)
                          and min(abs(helix.radius - crest.radius), abs(helix.radius - root.radius)) <= radius_tolerance]
            faces = set().union(*(spline_owners[edge] for edge in supporting))
            return dict(solid_id=region.solid_id, face_ids=sorted(faces), axis_origin=anchor.origin.tolist(),
                        axis_vector=anchor.axis.tolist(), evidence='modeled_external_thread',
                        axial_range_mm=[min(root.low, crest.low), max(root.high, crest.high)],
                        major_diameter_mm=round(2 * crest.radius, 6), minor_diameter_mm=round(2 * root.radius, 6),
                        lead_mm=round(abs((crest.lead + root.lead) / 2), 6),
                        turns=round(root.revolutions, 4), helical_edge_ids=sorted(supporting))
    return None


def _modeled_external_profiles(part, region, candidates, tolerance):
    owners = _spline_edges(part, set(region.face_ids))
    if len(owners) < 2:
        return []
    profiles, occupied, point_cache = [], set(), {}
    for anchor in candidates:
        if anchor.kind != 1 or anchor.face_id in occupied:
            continue
        profile = _modeled_external_profile(part, region, anchor, owners, point_cache, tolerance)
        if profile and not occupied.intersection(profile['face_ids']):
            profiles.append(profile)
            occupied.update(profile['face_ids'])
    return profiles


def _surrounded_bore(region, anchor, radius, low, high, tolerance):
    axial = anchor.axis
    ref = anchor.ends[0] - anchor.origin
    radical = ref - (ref @ axial) * axial
    norm = np.linalg.norm(radical)
    if norm <= tolerance:
        return False
    u = radical / norm
    v = np.cross(axial, u)
    for weight in (.25, .5, .75):
        center = anchor.origin + (low + weight * (high - low)) * axial
        if region.contains(center, tolerance / 10):
            continue
        supporting = sum(region.contains(center + (radius + max(2 * tolerance, .015 * radius)) *
                         (math.cos(theta) * u + math.sin(theta) * v), tolerance / 10)
                         for theta in np.linspace(0, math.tau, 12, endpoint=False))
        if supporting >= 10:
            return True
    return False


def _internal_thread(part, region, group, spline_owners, point_cache, tolerance):
    anchor = group[0]
    group_faces = {f.face_id for f in group}
    # Relevant helices touch the bore wall or cross a single adjacent flank.
    neighborhood = group_faces | {j for i in group_faces for j, _ in part.face_adj_list[i]}
    helices = {}
    for edge, owners in spline_owners.items():
        if not owners & neighborhood:
            continue
        if edge not in point_cache:
            point_cache.update(_sample_edges(part, (edge,)))
        points = point_cache.get(edge)
        if points is None:
            continue
        helix = _fit_helix(points, anchor.axis, anchor.origin, tolerance)
        if helix and abs(anchor.radius - helix.radius) <= .35 * anchor.radius:
            helices[edge] = helix

    split = max(5 * tolerance, .012 * anchor.radius)
    for edge, first in helices.items():
        for other, second in helices.items():
            if other <= edge or abs(first.radius - second.radius) <= split:
                continue
            if not (spline_owners[edge] & spline_owners[other]) or not _same_thread(first, second, tolerance):
                continue
            low = max(first.low, second.low)
            high = min(first.high, second.high)
            major = max(first.radius, second.radius)
            if not _surrounded_bore(region, anchor, major, low, high, tolerance):
                continue
            supporting = [candidate for candidate, helix in helices.items() if
                          _same_thread(first, helix, tolerance) and
                          (spline_owners[candidate] & (spline_owners[edge] | spline_owners[other]))]
            flank_faces = set().union(*(spline_owners[candidate] for candidate in supporting))
            roles = {i: 'thread_flank' for i in flank_faces}
            roles.update({i: 'thread_bore_wall' for i in flank_faces & group_faces})
            thread = dict(status='modeled_internal_thread',
                          major_diameter_mm=round(2 * major, 6),
                          minor_diameter_mm=round(2 * min(first.radius, second.radius), 6),
                          lead_mm=round(abs((first.lead + second.lead) / 2), 6),
                          length_mm=round(max(first.high, second.high) - min(first.low, second.low), 6))
            return dict(class_id=THREADED_HOLE_ID, solid_id=region.solid_id, face_ids=sorted(flank_faces),
                        face_roles=roles, thread=thread,
                        parameters=dict(axis_vector=anchor.axis.tolist(), axis_origin=anchor.origin.tolist(),
                                        diameter_mm=thread['minor_diameter_mm']),
                        evidence=dict(helical_edge_ids=sorted(supporting),
                                      notes=['helical_bore_boundaries_match_on_two_radii',
                                             'surrounding_material_confirms_internal_thread']))
    return None


def recognize_modeled_internal_threads(part, region):
    """Confirm helices of equal lead at distinct radii inside a solid bore.

    Representative geometry must have an inward cylindrical anchor and may
    abstain on suppressed or heavily fragmented thread geometry. An annular
    approximation and fastener alignment never establish an internal helix.
    ``lead_mm`` measures displacement per revolution; pitch requires start count.
    """
    tolerance = max(1e-6, part.characteristic_scale * 1e-5)
    face_ids = set(region.face_ids)
    spline_owners = _spline_edges(part, face_ids)
    if len(spline_owners) < 2:
        return []
    cylinders = [f for f in _axial_faces(part, face_ids) if f.kind == 1 and f.inward]
    results, occupied, point_cache = [], set(), {}
    # Coaxial blind holes can open in opposite directions on one workpiece.
    for section in _bore_sections(cylinders, tolerance):
        thread = _internal_thread(part, region, section, spline_owners, point_cache, tolerance)
        if thread and not occupied.intersection(thread['face_ids']):
            results.append(thread)
            occupied.update(thread['face_ids'])
    return results
