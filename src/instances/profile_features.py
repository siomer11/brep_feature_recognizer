"""Rotation- and scale-invariant evidence about a proposed machining contour.

The only supervision for this descriptor is downstream. All position tests
are relative to observed planes and edges, including the stock estimate.
"""
import numpy as np


VERSION = "solid-profile-v1"
EPS = 2.e-6
ANG = 2.e-5


def _edge_samples(e):
    mid, tangent = e[:, 7:10], e[:, 10:13]
    line = e[:, 2] == 0
    reach = np.where(line, .5 * e[:, 4], 0.)[:, None] * tangent
    base = mid.copy()
    arc = (e[:, 2] == 1) & (e[:, 5] > 0)
    if arc.any():
        radius = e[arc, 5:6]
        theta = (.5 * e[arc, 4:5]) / radius
        center = e[arc, 13:16]
        base[arc] = center + np.cos(theta) * (mid[arc] - center)
        reach[arc] = radius * np.sin(theta) * tangent[arc]
    return np.stack((base - reach, mid, base + reach), axis=1)


def _stock(n, plane, support, area):
    # Prefer orthogonal groups of large support planes with opposite mates.
    # A missing third side can still be estimated from the first two.
    ids = np.flatnonzero(plane)
    if len(ids) < 2:
        return np.zeros((3, 3))
    directions = n[ids]
    dot = np.abs(directions @ directions.T)
    mass = area[ids] * (1. + 2. * support[ids])
    weight = (dot > 1 - ANG**2) @ mass
    normal = dot < ANG
    score = weight * (normal @ mass)
    if not score.any():
        return np.zeros((3, 3))
    # No axis index/sign is retained in the descriptor.
    first = score.argmax()
    second = (weight * normal[first]).argmax()
    a, b = directions[[first, second]]
    c = np.cross(a, b)
    c /= max(np.linalg.norm(c), 1.e-12)
    return np.stack((a, np.cross(c, a), c))


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-12)


def profile_features(faces, edges, masks):
    """Describe K nonempty face sets of a single solid, without absolute axes."""
    members = np.asarray(masks, dtype=bool)
    if members.ndim != 2 or members.shape[1] != len(faces) or not len(members):
        raise ValueError("Expected K x N profile masks")
    if not members.any(1).all():
        raise ValueError("Empty profile mask")
    if not np.isfinite(faces).all() or not np.isfinite(edges).all():
        raise ValueError("Nonfinite geometry")
    a, b = edges[:, :2].astype(int).T
    if np.any((a >= len(faces)) | (b >= len(faces)) | (a < -1) | (b < -1)):
        raise ValueError("Nonlocal profile edge")
    inc = np.zeros((len(faces), len(edges)), dtype=bool)
    for indices in (a, b):
        valid = indices >= 0
        inc[indices[valid], valid] = True
    is_a = members[:, a] & (a >= 0)
    is_b = members[:, b] & (b >= 0)
    all_edges = is_a | is_b
    boundary = is_a ^ is_b
    inside = is_a & is_b & (a != b)
    line = edges[:, 2] == 0
    circle = edges[:, 2] == 1
    concave, convex, tangent = (edges[:, 3] == i for i in range(3))
    points = faces[:, 5:8]
    origin = points.mean(0)
    arc_samples = _edge_samples(edges)
    samples = np.vstack((points, arc_samples.reshape(-1, 3))) - origin
    size = max(np.sqrt(faces[:, 8].sum()), np.linalg.norm(samples, axis=1).max(), 1.e-12)
    samples /= size
    centers = samples[:len(faces)]
    pts = samples[len(faces):].reshape(-1, 3, 3)
    areas = faces[:, 8] / (size * size)
    length = edges[:, 4] / size
    normal = _unit(faces[:, 2:5])
    plane = faces[:, 1] == 0
    cylinder = faces[:, 1] == 1
    cone = faces[:, 1] == 2
    rot = cylinder | cone
    axis = _unit(faces[:, 9:12])
    base = (faces[:, 12:15] - origin) / size
    radii = faces[:, 15] / size
    span = faces[:, 16] / np.pi
    offset = (centers * normal).sum(1)
    gap = centers @ normal.T - offset
    height = samples @ normal.T - offset
    support = (height.max(0) < EPS) & plane
    stock = _stock(normal, plane, support, areas)
    frame_valid = float(bool(stock.any()))
    orient = normal @ stock.T
    axial = plane & (np.abs(orient).max(1) > 1 - ANG**2)
    outer = axial & support
    inclined = plane & ~axial
    dots = normal @ normal.T
    pp = plane[:, None] & plane
    same = pp & (dots > 1 - ANG**2)
    opposite = pp & (dots < -1 + ANG**2)
    orth = pp & (np.abs(dots) < ANG)
    oblique = pp & ~(same | opposite | orth)
    coplanar = (same | opposite) & (np.abs(gap) < EPS)
    rr = rot[:, None] & rot
    parallel = rr & (np.abs(axis @ axis.T) > 1 - ANG**2)
    delta = base[:, None, :] - base[None]
    radial = delta - (axis * delta).sum(2, keepdims=True) * axis
    coaxial = parallel & (np.linalg.norm(radial, axis=2) < EPS)
    equal_r = np.abs(radii[:, None] - radii) < EPS

    x = members.astype(float)
    outside = 1. - x
    wall = members & plane
    turns = members & rot
    unique = wall / np.maximum(x @ same, 1)
    distinct = wall / np.maximum(x @ (same & coplanar), 1)
    curved = turns / np.maximum(x @ (coaxial & equal_r), 1)
    counts = []

    def pool(mask, values):
        val = mask * values
        # A zero-clipped extremum only makes sense for the nonnegative
        # magnitudes used here. Return a finite sentinel for empty sets.
        low = np.where(mask, values, np.inf).min(1, initial=np.inf)
        counts.extend((val.sum(1), val.max(1, initial=0), np.where(np.isfinite(low), low, 0)))

    def tally(m, *attrs):
        counts.extend(m @ attr for attr in attrs)

    counts.extend([x.sum(1), unique.sum(1), distinct.sum(1), curved.sum(1),
                   x.sum(1)*0 + frame_valid])
    tally(x, plane, cylinder, cone, faces[:, 1] > 2, support, axial, inclined, outer)
    tally(unique, axial, inclined, support)
    tally(curved, cylinder, cone, faces[:, 17], 1 - faces[:, 17])
    for mask, vals in ((members, areas), (wall, areas), (turns, areas),
                       (turns, radii), (turns, span), (members, inc @ length)):
        pool(mask, vals)
    tally(curved, *(np.abs(span - angle) < ANG for angle in (.5, 1., 2.)))
    tally(curved, (np.abs(axis @ stock.T).max(1) > 1 - ANG**2))
    for rel in (same, coplanar, opposite, orth, oblique):
        counts.append((unique * (unique @ rel)).sum(1))
    for rel in (parallel, coaxial, parallel & equal_r, coaxial & equal_r):
        counts.append((curved * (curved @ rel)).sum(1))
    counts.append((curved * (unique @ (np.abs(normal @ axis.T) > 1 - ANG**2))).sum(1))
    # Exact reflection of two walls about an existing plane or corner.
    # Works for local frames on other cuts as well as an axis-aligned blank.
    first, last = np.triu_indices(len(faces), 1)
    ok = oblique[first, last]
    i, j = first[ok], last[ok]
    pair = members[:, i] & members[:, j]
    bisector = _unit(normal[i] + normal[j])
    cross = _unit(normal[i] - normal[j])
    for mat in (bisector, cross):
        align = np.abs(mat @ normal.T) > 1 - ANG**2
        for match in ((np.abs(mat @ stock.T).max(1) > 1 - ANG**2),
                      (align & plane).any(1), x @ (align & plane).T > 0):
            counts.append((pair & match).any(1))
    for metric in (dots[i, j]+1, np.abs(dots[i, j]), np.abs(dots[i, j]+.5)):
        pool(pair, metric)
    for angle in (.5, np.sqrt(.5)):
        counts.append((pair & (np.abs(np.abs(dots[i, j])-angle) < ANG)).sum(1))

    for group in (inside, boundary):
        weight = group.astype(float)
        tally(weight, line, circle, concave, convex, tangent, ~(line | circle))
        pool(group, length)
        pool(group & circle, edges[:, 4] / np.maximum(edges[:, 5] * np.pi, 1.e-12))
        for rel in (oblique, orth, same | opposite):
            tally(weight, rel[a, b] & (a >= 0) & (b >= 0))
        for attr in (concave, convex, tangent):
            tally(weight, length * attr)
    # Collect repeated exits, exterior supports, and non-adjacent traces of
    # a wall that is still aligned with a portion of the surrounding contour.
    contacts = (boundary.astype(float) @ inc.T > 0) & ~members
    known = contacts & plane
    near = known / np.maximum(known.astype(float) @ same, 1)
    tally(contacts.astype(float), plane, cylinder, outer, inclined, support)
    tally(near, axial, inclined, outer, plane)
    for rel in (same, opposite, orth, oblique, coplanar):
        counts.extend(((near * (near @ rel)).sum(1), (near * (unique @ rel)).sum(1)))
    for rel in (same, same | opposite, opposite, oblique, coplanar):
        match = outside @ rel
        counts.append((unique * (match > 0)).sum(1))
        pool(wall, match)
    for rel in (same | opposite, same, coplanar, oblique):
        counts.append((unique * ((contacts.astype(float) @ rel) > 0)).sum(1))
    counts.extend(((unique * ((outside @ (same & coplanar)) > 0)).sum(1),
                   (unique * ((outside @ (opposite & coplanar)) > 0)).sum(1)))
    edge_heights = height[len(faces):].reshape(len(edges), 3, len(faces))
    on = (np.abs(edge_heights) < EPS) & plane
    off_mask = (~all_edges).astype(float)
    for touched in (on.all(1), on[:, (0, 2), :].any(1)):
        trace = off_mask @ touched
        counts.append((unique * (trace > 0)).sum(1))
        pool(wall, trace)
    for sel in (convex, concave):
        pool(members, (boundary * length * sel) @ inc.T)
    for gate in (outer, inclined, ~plane, plane & ~outer):
        touch = ((gate.astype(float) @ inc) > 0)
        # One face on the inside and the other satisfying the gate.
        leave = boundary & touch & ((is_a & gate[b] & (b >= 0)) | (is_b & gate[a] & (a >= 0)))
        counts.extend((leave.sum(1), leave @ length))
        pool(members, (leave * length) @ inc.T)

    # A full edge on the blank has stronger support than a single endpoint.
    # Pool extrema per axis so frame signs or permutations convey no information.
    projected = samples @ stock.T
    lo, hi = projected.min(0), projected.max(0)
    width = np.maximum(hi - lo, EPS)
    edge_proj = projected[len(faces):].reshape(-1, 3, 3)
    face_proj = projected[:len(faces)]
    low = np.where(members[:, :, None], face_proj, np.inf).min(1)
    high = np.where(members[:, :, None], face_proj, -np.inf).max(1)
    if len(edges):
        low = np.minimum(low, np.where(all_edges[:, :, None], edge_proj.min(1), np.inf).min(1))
        high = np.maximum(high, np.where(all_edges[:, :, None], edge_proj.max(1), -np.inf).max(1))
    ratio = (high - low) / width
    for v in (ratio, high-low, np.minimum(low - lo, hi - high) / width,
              np.maximum(low - lo, hi - high) / width):
        counts.extend(np.sort(v, axis=1).T)
    for ends in (((low - lo) < EPS, (hi - high) < EPS),
                 (boundary.astype(float) @ (np.abs(edge_proj - lo) < EPS).all(1) > 0,
                  boundary.astype(float) @ (np.abs(edge_proj - hi) < EPS).all(1) > 0)):
        left, right = ends
        counts.extend(((left & right).sum(1), (left ^ right).sum(1), (left | right).sum(1)))
        for axis_type in (normal, axis):
            matched = (np.abs(axis_type @ stock.T) > 1 - ANG**2)
            along = (unique if axis_type is normal else curved) @ matched
            counts.extend([(along * test).sum(1) for test in (left & right, left ^ right)])
    # Plane envelopes distinguish diagonal cuts from corner cuts.
    corners = lo + np.array([(i, j, k) for i in (0, 1) for j in (0, 1)
                             for k in (0, 1)]) * (hi-lo)
    cuts = corners @ orient.T - offset
    fraction = (cuts > EPS).mean(0)
    depth = np.clip(cuts.max(0) / np.maximum(np.ptp(cuts, axis=0), EPS), 0, 1)
    slope = np.sort(np.abs(orient), axis=1)[:, 1]
    for gate in (wall & inclined, wall & axial):
        for value in (fraction, depth, slope):
            pool(gate, value)
        for q in (0., .25, .5, .75):
            counts.append((gate & (fraction == q)).sum(1))
    # Radial centers may lie anywhere along their axis. Only compare with
    # directions perpendicular to that axis, including nearby planar cuts.
    radial_gap = np.abs(base @ normal.T - offset)
    transverse = (np.abs(axis @ normal.T) < ANG) & plane
    for value in (radial_gap < EPS, np.abs(radial_gap - radii[:, None]) < EPS):
        counts.extend(((curved * (outside @ (value & transverse).T > 0)).sum(1),
                       (curved * (x @ (value & transverse).T > 0)).sum(1)))
    counts.extend([(curved * (x @ rel)).sum(1)
                   for rel in (coaxial & ~equal_r, parallel & ~coaxial & equal_r)])
    # Identical areas and lengths of paired walls are strong clues after
    # clipping and fragmentation. Work at relative tolerances.
    area_diff = np.abs(areas[:, None] - areas)
    eq = area_diff < np.maximum(1.e-10, np.minimum(areas[:, None], areas)*1.e-5)
    for rel in (opposite, oblique, orth, parallel & equal_r):
        counts.append((x * (x @ (eq & rel & ~np.eye(len(areas), dtype=bool)))).sum(1))
    counts.append((x * (x @ (opposite * area_diff))).sum(1))
    result = np.stack(counts, axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite profile descriptor")
    return result.astype(np.float32)
