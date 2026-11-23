"""Local B-Rep measurements for the unified neural recognizer.

Each tensor packs measurements followed by validity bits in the same order.
All measurements are made on the input geometry before instance decoding.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.GeomAbs import GeomAbs_BSplineSurface, GeomAbs_SurfaceOfRevolution

from src.utils.geo_utils import get_face_uv_bounds, gp_pnt_to_np

from .recognizer import (
    AXIS_COS, _annular_bridges, _axial_apertures, _collect_walls, _inner_edge_map,
    _internal_conical_transitions, _radial_support, _revolved_bridges,
)
from .solids import bounded_material_probe, partition_solids
from .thread_geometry import _fit_helix, _same_thread, _sample_edges, _spline_edges


HOLE_EVIDENCE_VERSION = 1
FACE_EVIDENCE_FIELDS = (
    "cylinder", "cone", "torus", "plane", "inward_radial_cosine", "has_inner_wire",
    "adjacent_inner_wire", "axial_clear_end_fraction", "axial_aperture_end_fraction",
    "radial_material_support", "annular_step", "internal_conical_transition",
    "revolved_transition", "planar_bottom", "helical_spline_edge", "compatible_helical_flank",
)
EDGE_EVIDENCE_FIELDS = (
    "same_solid", "coaxial", "radius_ratio", "shared_inner_wire",
    "touches_transition", "helical_boundary",
)
FACE_EVIDENCE_DIM = 2 * len(FACE_EVIDENCE_FIELDS)
EDGE_EVIDENCE_DIM = 2 * len(EDGE_EVIDENCE_FIELDS)
_FACE_COLUMNS = {field: i for i, field in enumerate(FACE_EVIDENCE_FIELDS)}
_EDGE_COLUMNS = {field: i for i, field in enumerate(EDGE_EVIDENCE_FIELDS)}
_BLEND_SURFACES = (GeomAbs_BSplineSurface, GeomAbs_SurfaceOfRevolution)


def _record(tensor, columns, field, rows, value):
    column = columns[field]
    tensor[rows, column] = value
    tensor[rows, column + len(columns)] = 1.


def _radial_cosine(part, i, info):
    face = part.faces[i]
    u0, u1, v0, v1 = get_face_uv_bounds(face)
    sample = gp_pnt_to_np(BRepAdaptor_Surface(face, True).Value((u0 + u1) / 2, (v0 + v1) / 2))
    axis = info['axis_dir']
    offset = sample - info['axis_loc']
    radial = offset - (offset @ axis) * axis
    radius = np.linalg.norm(radial)
    if radius > 1e-9:
        return float(np.clip(-(part.face_normals[i] @ radial) / radius, -1., 1.))
    return None


def _planar_bottom(part, face_id, walls, inner_edges, inside, tolerance):
    if face_id in inner_edges:
        return False
    normal = part.face_normals[face_id]
    for neighbor, edge_id in part.face_adj_list[face_id]:
        if neighbor not in walls:
            continue
        ring = part.edge_info_list[edge_id]
        axis = ring['circle_axis']
        if not ring['is_closed_circle'] or axis is None or abs(normal @ axis) < AXIS_COS:
            continue
        wall = walls[neighbor]
        center = ring['center']
        if abs(wall.axis @ axis) < AXIS_COS or np.linalg.norm(np.cross(center - wall.origin, wall.axis)) > tolerance:
            continue
        eps = max(10 * tolerance, .001 * ring['radius'])
        if inside(center - eps * normal) and not inside(center + eps * normal):
            return True
    return False


def _measure_helices(part, face_ids, axes, tolerance):
    """Fit adjoining helical edges and record equal-lead boundaries on a flank."""
    owners = _spline_edges(part, face_ids)
    edges_by_face = defaultdict(set)
    for edge, adjacent in owners.items():
        for i in adjacent:
            edges_by_face[i].add(edge)
    points = _sample_edges(part, owners)
    measured, found, paired = set(), set(), set()
    for i in sorted(axes.keys() & face_ids):
        axis, origin, radius = axes[i]
        neighbors = {i} | {j for j, _ in part.face_adj_list[i] if j in face_ids}
        candidates = set().union(*(edges_by_face[j] for j in neighbors))
        fits = {}
        for edge in sorted(candidates & points.keys()):
            measured.add(edge)
            helix = _fit_helix(points[edge], axis, origin, tolerance)
            if helix and abs(radius - helix.radius) <= .35 * radius:
                fits[edge] = helix
        found.update(fits)
        for edge, first in fits.items():
            for other, second in fits.items():
                if (other > edge and abs(first.radius - second.radius) > max(5 * tolerance, .012 * radius)
                        and _same_thread(first, second, tolerance)):
                    paired.update(owners[edge] & owners[other])
    return edges_by_face, measured, found, paired


def _solid_measurements(part, region, face_ids, inner_edges, face_tensor, axes):
    tolerance = max(1e-7, np.sqrt(part.face_areas[list(face_ids)].sum()) * 1e-6)
    walls, rounds = _collect_walls(part, tolerance, face_ids)

    inside = bounded_material_probe(region, tolerance * .1)

    def record(field, ids, value=1.):
        _record(face_tensor, _FACE_COLUMNS, field, ids, value)

    for i, wall in (walls | rounds).items():
        low, high = wall.extent(wall.axis, wall.origin)
        if high - low <= tolerance:
            continue
        eps = max(10 * tolerance, .001 * wall.radius)
        mouth = defaultdict(set)
        for j, edge in part.face_adj_list[i]:
            if j in face_ids and edge in inner_edges.get(j, ()):
                mouth[j].add(edge)
        low_open, high_open, _ = _axial_apertures(part, mouth, wall.axis, wall.origin, low, high, 3 * eps)
        clear_low = not inside(wall.origin + (low - eps) * wall.axis)
        clear_high = not inside(wall.origin + (high + eps) * wall.axis)
        record("axial_clear_end_fraction", i, (int(clear_low) + int(clear_high)) / 2)
        record("axial_aperture_end_fraction", i, (int(low_open) + int(high_open)) / 2)
        if wall.radii[1] > tolerance:
            record("radial_material_support", i, _radial_support(wall, inside, tolerance))

    shoulders = {i for i, _ in _annular_bridges(part, walls, tolerance)}
    conical = _internal_conical_transitions(part, walls, walls.keys(), tolerance)
    revolved = {wall.face_id for wall, _, _ in _revolved_bridges(part, walls, face_ids, tolerance, inside)}
    for i in sorted(face_ids):
        info = part.face_analytical_info[i]
        if info['type_id'] == 0:
            record("annular_step", i, i in shoulders)
            record("planar_bottom", i, _planar_bottom(part, i, walls, inner_edges, inside, tolerance))
        if i in walls and info['type_id'] == 2:
            record("internal_conical_transition", i, i in conical)
        if info['surf_type'] in _BLEND_SURFACES:
            record("revolved_transition", i, i in revolved)

    edges_by_face, measured, found, paired = _measure_helices(part, face_ids, axes, tolerance)
    for i in sorted(face_ids):
        edges = edges_by_face.get(i, set())
        if not edges or edges <= measured or edges & found:
            record("helical_spline_edge", i, bool(edges & found))
        if len(edges) < 2 or edges <= measured or i in paired:
            record("compatible_helical_flank", i, i in paired)
    return measured, found


def extract_hole_evidence(parsed, edge_index, solid_partition=None):
    """Return feature arrays in parsed face order and the supplied AAG edge order."""
    edge_index = np.asarray(edge_index)
    if (edge_index.ndim != 2 or edge_index.shape[0] != 2
            or not np.issubdtype(edge_index.dtype, np.integer)
            or np.any(edge_index < 0) or np.any(edge_index >= parsed.num_faces)):
        raise ValueError("edge_index must contain valid directed face indices with shape (2, E)")
    regions, owners = solid_partition if solid_partition is not None else partition_solids(parsed)
    inner_edges = _inner_edge_map(parsed)
    adjacency = {}
    axes = {}
    face = np.zeros((parsed.num_faces, FACE_EVIDENCE_DIM), dtype=np.float32)
    surface_fields = {1: "cylinder", 2: "cone", 4: "torus", 0: "plane"}
    face[:, len(_FACE_COLUMNS):len(_FACE_COLUMNS) + 4] = 1.
    for i, info in enumerate(parsed.face_analytical_info):
        if info['type_id'] in surface_fields:
            face[i, _FACE_COLUMNS[surface_fields[info['type_id']]]] = 1.
        _record(face, _FACE_COLUMNS, "has_inner_wire", i, i in inner_edges)
        for j, edge in parsed.face_adj_list[i]:
            adjacency.setdefault((i, j), []).append(edge)
        _record(face, _FACE_COLUMNS, "adjacent_inner_wire", i,
                any(edge in inner_edges.get(j, ()) for j, edge in parsed.face_adj_list[i]))
        if info["has_axis"] and info["radius"] > 0:
            axes[i] = (info["axis_dir"], info["axis_loc"], info["radius"])
            cosine = _radial_cosine(parsed, i, info)
            if cosine is not None:
                _record(face, _FACE_COLUMNS, "inward_radial_cosine", i, cosine)

    measured, found = set(), set()
    for region in regions:
        face_ids = {i for i in region.face_ids if owners[i] == region.solid_id}
        if not face_ids:
            continue
        checked, helices = _solid_measurements(parsed, region, face_ids, inner_edges, face, axes)
        measured.update(checked)
        found.update(helices)

    edge_tensor = np.zeros((edge_index.shape[1], EDGE_EVIDENCE_DIM), dtype=np.float32)
    transition_columns = np.array([_FACE_COLUMNS[k] for k in
                                   ("annular_step", "internal_conical_transition", "revolved_transition")])
    transition_values = np.any(face[:, transition_columns], axis=1)
    transition_valid = np.any(face[:, transition_columns + len(_FACE_COLUMNS)], axis=1)
    tolerance = max(1e-7, parsed.characteristic_scale * 1e-6)
    for row, (i, j) in enumerate(edge_index.T):
        if i == j:
            continue
        if owners[i] is not None and owners[j] is not None:
            _record(edge_tensor, _EDGE_COLUMNS, "same_solid", row, owners[i] == owners[j])
        if i in axes and j in axes:
            axis_i, origin_i, radius_i = axes[i]
            axis_j, origin_j, radius_j = axes[j]
            delta = origin_j - origin_i
            coaxial = (abs(axis_i @ axis_j) >= AXIS_COS
                       and max(np.linalg.norm(np.cross(delta, axis_i)),
                               np.linalg.norm(np.cross(delta, axis_j))) <= tolerance)
            _record(edge_tensor, _EDGE_COLUMNS, "coaxial", row, coaxial)
            _record(edge_tensor, _EDGE_COLUMNS, "radius_ratio", row, min(radius_i, radius_j) / max(radius_i, radius_j))
        shared = adjacency.get((i, j), ())
        _record(edge_tensor, _EDGE_COLUMNS, "shared_inner_wire", row,
                any(e in inner_edges.get(i, ()) or e in inner_edges.get(j, ()) for e in shared))
        if shared and (transition_valid[i] or transition_valid[j]):
            _record(edge_tensor, _EDGE_COLUMNS, "touches_transition", row, transition_values[i] or transition_values[j])
        splines = {e for e in shared if parsed.edge_info_list[e]['curve_type_id'] == 3}
        if not splines or splines <= measured or splines & found:
            _record(edge_tensor, _EDGE_COLUMNS, "helical_boundary", row, bool(splines & found))

    return {"hole_face_evidence": face, "hole_edge_evidence": edge_tensor}
