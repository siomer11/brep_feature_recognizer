"""Solid-local observations for recognizing membership across interrupted cuts.

Local plane coordinates and the reference direction of an analytic axis are
arbitrary. Only relative distances, unsigned axis tests, and projected intervals
are used. No class, query, label, face order, or world position is an input.
"""
import numpy as np

from .profile_features import ANG, EPS, _unit, _edge_samples, _stock


LINK_VERSION = "profile-links-v1"


def link_features(f, e):
    """Return one vector per face and one relation vector per directed pair."""
    count = len(f)
    if not count:
        raise ValueError("Missing faces")
    root = f[:, 5:8].mean(0)
    center = f[:, 5:8] - root
    samples = _edge_samples(e) - root
    size = max(np.sqrt(f[:, 8].sum()), np.linalg.norm(center, axis=1).max(), 1.e-10)
    center /= size
    samples /= size
    area = f[:, 8] / size**2
    length = e[:, 4] / size
    radius = f[:, 15] / size
    normal = _unit(f[:, 2:5])
    axis = _unit(f[:, 9:12])
    base = (f[:, 12:15] - root) / size
    plane, cyl, cone = (f[:, 1] == i for i in range(3))
    rot = cyl | cone
    span = f[:, 16] / np.pi
    a, b = e[:, :2].astype(int).T
    if np.any((a >= count) | (b >= count) | (a < -1) | (b < -1)):
        raise ValueError("Non-local adjacency")
    valid = (a >= 0) & (b >= 0) & (a != b)
    inc = np.zeros((count, len(e)), dtype=bool)
    for indices in (a, b):
        inc[indices[indices >= 0], indices >= 0] = True
    concave, convex, tangent = (e[:, 3] == i for i in range(3))
    line, arc = e[:, 2] == 0, e[:, 2] == 1
    perimeter = inc @ length
    offset = np.sum(center * normal, axis=1)
    heights = samples @ normal.T - offset
    gap = center @ normal.T - offset
    top = np.maximum(heights.max(axis=(0, 1), initial=-np.inf), gap.max(0))
    bottom = np.minimum(heights.min(axis=(0, 1), initial=np.inf), gap.min(0))
    support = (top < EPS) & plane
    stock = _stock(normal, plane, support, area)
    align = np.abs(normal @ stock.T)
    axial = plane & (align.max(1) > 1 - ANG**2)
    slope = np.sort(align, axis=1)[:, 1]
    frame = support & axial
    dot = normal @ normal.T
    pp = plane[:, None] & plane
    same = pp & (dot > 1 - ANG**2)
    opp = pp & (dot < -1 + ANG**2)
    ortho = pp & (np.abs(dot) < ANG)
    slant = pp & ~(same | opp | ortho)
    cp = (same | opp) & (np.abs(gap) < EPS)
    pair_rot = rot[:, None] & rot
    axis_dot = np.abs(axis @ axis.T)
    parallel = pair_rot & (axis_dot > 1 - ANG**2)
    delta = base[:, None] - base[None]
    radial = np.linalg.norm(delta - (delta * axis).sum(2, keepdims=True)*axis, axis=2)
    coaxial = parallel & (radial < EPS)
    equal_r = pair_rot & (np.abs(radius[:, None] - radius) < EPS)
    cap = np.abs(normal @ axis.T)
    normal_axis = plane[:, None] & rot
    radial_gap = np.abs(base @ normal.T - offset).T
    touch_axis = (radial_gap < EPS) & normal_axis & (cap < ANG)
    touch_curve = (np.abs(radial_gap - radius) < EPS) & normal_axis & (cap < ANG)
    # A shared edge by itself need not imply common ownership. Keep both
    # convexity and the length contributed by each contact type.
    adj = np.zeros((count, count, 10), dtype=np.float64)
    attr = np.stack((length, concave, convex, tangent, line, arc,
                     length*concave, length*convex, length*tangent,
                     np.abs(e[:, 6]/np.pi - 1)), axis=1)
    np.add.at(adj, (a[valid], b[valid]), attr[valid])
    adj += adj.transpose(1, 0, 2).copy()
    total, c, v, t, lines, circles, lc, lv, lt, angle = adj.transpose(2, 0, 1)
    near = total > 0
    conc = (c > 0).astype(float)
    smooth = (t > 0).astype(float)
    sides = (v > 0).astype(float)
    # Relative extents measured along the two faces and along the inferred
    # stock axes. Shared endpoints may survive even when a wall disappears.
    def bounds(p, values):
        low, high = p.copy(), p.copy()
        for ids in (a, b):
            keep = ids >= 0
            np.minimum.at(low, ids[keep], values[keep].min(1))
            np.maximum.at(high, ids[keep], values[keep].max(1))
        return low, high
    low, high = bounds(gap, heights)
    start, end = bounds(center @ stock.T, samples @ stock.T)
    ext = end - start
    width = np.maximum(end.max(0)-start.min(0), EPS)
    touches = (start - start.min(0) < EPS).astype(int) + (end.max(0) - end < EPS)
    overlap = np.minimum(end[:, None], end[None]) - np.maximum(start[:, None], start[None])
    border = np.abs(end[:, None] - end[None]) < EPS
    border2 = np.abs(start[:, None] - start[None]) < EPS
    close = (np.abs(overlap) < EPS)
    # Number of other, geometrically independent boundary edges which
    # still lie in the same supporting plane as this face.
    continuation = ((np.abs(heights) < EPS).all(1) & ~inc.T & plane).sum(0)
    along = np.abs(axis @ stock.T).max(1) > 1-ANG**2
    degree = inc.astype(float)
    nodes = [
        plane, cyl, cone, ~(plane | rot), f[:, 17], radius*8, span, f[:, 18],
        (np.abs(span-.5)<ANG) & rot, (np.abs(span-1)<ANG) & rot,
        (np.abs(span-2)<ANG) & rot, rot & along, np.sqrt(area)*4, perimeter,
        np.sqrt(area) / np.maximum(perimeter, EPS)*4, support, axial, frame,
        slope*plane, (plane & (np.abs(slope - np.sqrt(.5)) < ANG)),
        plane*np.maximum(top, 0)*4, -bottom*plane*4,
        plane*np.clip(top/np.maximum(top-bottom, EPS), 0, 1),
        np.log1p(continuation), np.log1p((cp & same).sum(1)-plane.astype(int)),
        np.log1p((cp & opp).sum(1)), np.log1p((coaxial & equal_r).sum(1)),
        (touches == 1).sum(1), (touches == 2).sum(1), *np.sort(ext/width, axis=1).T,
    ]
    for kind in (line, arc, concave, convex, tangent):
        nodes.extend((np.log1p(degree @ kind), degree @ (kind*length) / np.maximum(perimeter, EPS)))
    for relation in (same, opp, ortho, slant, cp, parallel):
        nodes.append(np.log1p(relation.sum(1)))
    for relation in (near, conc, sides, smooth):
        nodes.extend(np.log1p(relation.astype(float) @ labels)
                     for labels in (plane, cyl, frame, plane & ~axial))

    distance = np.linalg.norm(center[:, None] - center[None], axis=-1)
    diag = np.eye(count, dtype=bool)
    near_f = near.astype(float)
    contacts = np.maximum(conc, smooth)
    center_angle = np.where(plane, gap / np.maximum(distance, EPS), 0.)
    # For rotational faces compare distances to the true axis, not its
    # arbitrary reference point along the generatrix.
    d = center[:, None] - base[None]
    rr = np.linalg.norm(d - (d*axis).sum(2, keepdims=True)*axis, axis=2)
    radius_ratio = np.minimum(radius[:, None], radius) / np.maximum(np.maximum(radius[:, None], radius), EPS)
    pairs = [
        diag, near, total*4, total/np.maximum(perimeter, EPS),
        c>0, v>0, t>0, lines>0, circles>0, lc*4, lv*4, lt*4, angle,
        pp*dot, same, opp, ortho, slant, cp, parallel, coaxial, equal_r,
        normal_axis & (cap > 1 - ANG**2), normal_axis & (cap < ANG),
        touch_axis, touch_curve, radius_ratio, axis_dot * pair_rot,
        radial*parallel*4, distance*3, gap*plane*4, center_angle, rr*rot*4,
        (np.abs(rr-radius) < EPS) & rot, (low >= -EPS) & plane, (high <= EPS) & plane,
        (np.abs(low) < EPS) & plane, (np.abs(high) < EPS) & plane,
        np.log1p(near_f @ near_f), np.log1p(contacts @ contacts), np.log1p(smooth @ smooth),
        np.log1p((near_f*frame) @ near_f), np.log1p((near_f*cyl) @ near_f),
        (border | border2).sum(2), (border & border2).sum(2), close.sum(2),
        (overlap < -EPS).sum(2), np.linalg.norm(np.minimum(overlap, 0), axis=2)*4,
        np.abs(area[:, None]-area)<np.maximum(1.e-11, np.minimum(area[:,None],area)*1.e-5),
        np.sqrt(np.minimum(area[:, None], area)/np.maximum(np.maximum(area[:, None], area), EPS**2)),
    ]
    outputs = []
    for channels in (nodes, pairs):
        values = np.stack(channels, axis=-1)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite link evidence")
        # Round once for identical archive and inference precision.
        outputs.append(np.clip(values, -10., 10.).astype(np.float16))
    return tuple(outputs)
