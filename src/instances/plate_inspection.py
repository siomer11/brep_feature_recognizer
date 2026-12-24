"""Auditable post-inference measurements of axial plate instances.

Only the returned mesh, B-Rep measurements and physical patch supports are
used here. No drawing, file name, dimension table or machining order is read.
All face IDs and neural decisions are preserved.
"""
from collections import defaultdict
from itertools import combinations

import numpy as np

from .plate_graph import components

THROUGH = frozenset({"through_bore", "counterbore", "obround_window", "stepped_obround_window",
                     "hex_window", "rounded_window", "rabbeted_window", "open_through_slot"})
STEPPED = frozenset({"counterbore", "blind_stepped_bore", "stepped_obround_window", "rabbeted_window"})
LENGTH_LABELS = {
    "nominal_depth_mm": "名义切深（推算）", "cutaway_mm": "相交处缩短", "diameter_mm": "直径",
    "head_mm": "沉头直径", "width_mm": "宽度", "head_width_mm": "沉台宽度",
    "head_depth_mm": "肩部深度", "size_mm": "外轮廓尺寸", "length_mm": "总长",
    "window_mm": "通窗尺寸", "shoulder_mm": "止口尺寸及深度", "span_mm": "还原三角长边",
    "circumradius_mm": "外接圆半径", "pitch_radius_mm": "中心线半径", "end_radius_mm": "端部中心线半径",
    "pad_diameter_mm": "等径支撑岛直径",
}


def mm(value):
    return round(float(value), 6)


def dimensions_text(d):
    return [{"name": label, "value": " × ".join(f"{n:g}" for n in np.atleast_1d(d[key])) + " mm"}
            for key, label in LENGTH_LABELS.items() if key in d]


class PlateFrame:
    """Resolve the common slab frame without assuming world Z or a front side."""
    def __init__(self, result, floors, thickness):
        self.vertices = {m["face_id"]: np.asarray(m["vertices"], dtype=float)
                         for m in result.get("mesh", []) if m.get("vertices")}
        self.surfaces = {f["face_id"]: f["surface_type"] for f in result["per_face"]}
        self.floors = floors
        self.tol = max(2e-5, thickness * 1e-6)
        self.ready = False
        if not self.vertices or len(self.vertices) != len(self.surfaces):
            return
        slab = set(result["provenance"]["stock_faces"])
        stock_planes = {i for i in slab if self.surfaces[i] == 0}
        # A patch floor is always horizontal. With through features only,
        # test the stock planes against the analytic plate thickness.
        all_points = np.concatenate(list(self.vertices.values()))
        self.origin = all_points.mean(axis=0)
        for f in sorted(floors or stock_planes, key=lambda i: (-len(self.vertices[i]), i)):
            v = self.vertices[f]
            if len(v) < 3:
                continue
            _, sigma, basis = np.linalg.svd(v - v.mean(axis=0), full_matrices=False)
            if sigma[1] < self.tol or sigma[2] > self.tol:
                continue
            axis = basis[2]
            if axis[np.argmax(np.abs(axis))] < 0:
                axis *= -1
            z = (all_points - self.origin) @ axis
            if abs(np.ptp(z) - thickness) < self.tol:
                self.axis, self.xy = axis, basis[:2]
                self.lower, self.upper = z.min(), z.max()
                self.ready = True
                break

    def project(self, f):
        return (self.vertices[f] - self.origin) @ self.xy.T

    def limits(self, faces):
        v = (np.concatenate([self.vertices[i] for i in faces]) - self.origin) @ self.axis
        return float(v.min()), float(v.max())

    def contacts(self, faces, support, owner):
        """Other floors coincident with an actual wall limit, excluding side cuts."""
        a, b = self.limits(faces)
        contacts = []
        for end, outer in ((a, self.lower), (b, self.upper)):
            if abs(end - outer) <= self.tol:
                continue
            levels = sorted(i for i in self.floors & support
                            if abs(self.limits([i])[0] - end) <= self.tol)
            if levels:
                contacts.append(dict(floor_faces=levels, instance_ids=sorted({owner[i] for i in levels}),
                                     offset_mm=mm(abs(outer - end))))
        return contacts

    def lines(self, faces):
        for f in faces:
            if self.surfaces[f] or f in self.floors:
                continue
            points = self.project(f)
            center = points.mean(axis=0)
            _, s, axes = np.linalg.svd(points - center, full_matrices=False)
            if len(s) == 2 and s[0] > self.tol and s[1] < self.tol:
                yield axes[-1], center

    def rectangle(self, faces, *, outer=False):
        lines = list(self.lines(faces))
        if len(lines) < 4 or (not outer and len(lines) != 4):
            return None
        # A long central island can contribute additional parallel walls.
        # Only the two extreme supporting planes delimit the outer rectangle.
        x = lines[0][0]
        y = np.array([-x[1], x[0]])
        spans = []
        for axis in (x, y):
            offsets = [axis @ p for n, p in lines if abs(axis @ n) > 1 - 1e-7]
            if len(offsets) < 2 or np.ptp(offsets) <= self.tol:
                return None
            if outer:
                u = np.concatenate([self.project(f) for f in faces]) @ axis
                if max(abs(min(offsets) - u.min()), abs(max(offsets) - u.max())) > self.tol:
                    return None
            spans.append(mm(np.ptp(offsets)))
        return sorted(spans, reverse=True)

    def polygon_measure(self, faces, number):
        lines = list(self.lines(faces))
        if len(lines) != number:
            return None
        # Intersect extended straight wall lines, avoiding the fillet tangencies.
        if number == 3:
            corners = []
            for (n, p), (m, q) in combinations(lines, 2):
                if abs(n @ m) >= 1 - 1e-7:
                    return None
                corners.append(np.linalg.solve([n, m], [n @ p, m @ q]))
            return mm(max(np.linalg.norm(p - q) for p, q in combinations(corners, 2)))
        # Require a regular hexagon before using its across-flats distance.
        c = np.mean([p for _, p in lines], axis=0)
        normals = [n if n @ (p - c) > 0 else -n for n, p in lines]
        offsets = [n @ (p - c) for n, (_, p) in zip(normals, lines)]
        angles = np.sort(np.arctan2(*np.asarray(normals).T))
        if np.ptp(offsets) < self.tol and np.allclose(
                np.diff(np.r_[angles, angles[0] + 2 * np.pi]), np.pi / 3, atol=1e-6):
            return mm(2 * np.mean(offsets) / np.sqrt(3))

    def arc_centers(self, faces, radii, full_only=False):
        """Fit sampled circular edges, checking each against the analytic radius."""
        centers = []
        for f in faces:
            if self.surfaces[f] != 1:
                continue
            v = self.project(f)
            base = v.mean(axis=0)
            u = v - base
            a, _, rank, _ = np.linalg.lstsq(np.c_[2 * u, np.ones(len(v))], (u * u).sum(axis=1), rcond=None)
            if rank != 3:
                continue
            center = base + a[:2]
            delta = v - center
            lengths = np.linalg.norm(delta, axis=1)
            if np.ptp(lengths) > self.tol:
                continue
            r = min(radii, key=lambda x: abs(x - lengths.mean()), default=None)
            if r is None or abs(lengths.mean() - r) > self.tol:
                continue
            if full_only:
                angles = np.sort(np.arctan2(*delta.T))
                if np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max() >= np.pi / 2:
                    continue
            if all(np.linalg.norm(center - c) > self.tol for c, _ in centers):
                centers.append((center, r))
        return centers

    def xyz(self, center, z):
        return list(map(mm, self.origin + self.xy.T @ center + z * self.axis))


def measure(row, patches, frame, stock, owner):
    kind = row["class_en"]
    faces = set(row["face_ids"])
    m = row["plate_evidence"]["measures"]
    t, span = m["plate_thickness_mm"], m["axial_span_mm"]
    radii, offsets = m["radial_sizes_mm"], m["opposed_offsets_mm"]
    d = {"axial_span_mm": span}
    support = {f for patch in patches for f in patch["evidence"]["support_faces"]} - faces
    ends = frame.contacts(faces, support, owner) if frame.ready else []
    heads = [p for p in patches if p["evidence"]["floor_faces"] and stock.intersection(p["evidence"]["support_faces"])]
    free = [p for p in patches if not p["evidence"]["floor_faces"]]
    depth_source = "unresolved"
    if kind in THROUGH and free:
        # A through cut may end at a cavity on each side. Its surviving wall
        # can be shorter than the cut referred to the two stock planes.
        if abs(span + sum(end["offset_mm"] for end in ends) - t) <= frame.tol:
            d["nominal_depth_mm"] = t
            depth_source = "slab_extent"
            if t - span > frame.tol:
                d["cutaway_mm"] = mm(t - span)
    elif kind not in THROUGH and faces.intersection(frame.floors) and span > 0:
        d["nominal_depth_mm"] = span
        depth_source = "local_axial_span"
    if kind in STEPPED and len(heads) == 1:
        head = heads[0]["parameters"]["axial_span_mm"]
        if 0 < head < span:
            d["head_depth_mm"] = head
    if kind in {"through_bore", "flat_blind_bore", "pocket_floor_bore", "shallow_round_pocket"} and len(radii) == 1:
        d["diameter_mm"] = mm(2 * radii[0])
    elif kind in {"counterbore", "blind_stepped_bore", "stepped_obround_window"} and len(radii) == 2:
        first, second = (("width_mm", "head_width_mm") if kind == "stepped_obround_window"
                         else ("diameter_mm", "head_mm"))
        d[first], d[second] = (mm(r * 2) for r in radii)
    elif kind.endswith("_groove") and len(radii) == 2:
        width = mm(radii[1] - radii[0])
        if not offsets or min(abs(width - x) for x in offsets) < frame.tol:
            d["width_mm"] = width
            if kind in {"annular_groove", "obround_groove"}:
                key = "pitch_radius_mm" if kind == "annular_groove" else "end_radius_mm"
                d[key] = mm(sum(radii) / 2)
    elif kind == "open_square_slot" and len(offsets) == 1:
        d["width_mm"] = offsets[0]
    elif kind in {"obround_window", "obround_pocket", "blind_round_end_slot", "side_round_slot",
                  "open_through_slot"} and len(radii) == 1:
        d["width_mm"] = mm(2 * radii[0])
        if kind in {"obround_window", "obround_pocket"} and m["tool_center_span_mm"] > 0:
            d["length_mm"] = mm(m["tool_center_span_mm"] + d["width_mm"])
    if frame.ready:
        if kind in {"rounded_window", "rounded_pocket", "island_pocket"}:
            size = frame.rectangle(faces, outer=kind == "island_pocket")
            if size:
                d["size_mm"] = size
        if kind == "rabbeted_window" and "head_depth_mm" in d:
            window = frame.rectangle([i for p in free for i in p["face_ids"]])
            head = frame.rectangle(heads[0]["face_ids"])
            if window and head and all(a < b for a, b in zip(window, head)):
                d.update(window_mm=window, shoulder_mm=[*head, d["head_depth_mm"]])
        if kind in {"triangular_pocket", "hex_window", "hexagonal_pocket"}:
            triangle = kind == "triangular_pocket"
            value = frame.polygon_measure(faces, 3 if triangle else 6)
            if value:
                d["span_mm" if triangle else "circumradius_mm"] = value
        if kind in {"island_pocket", "blind_round_end_slot", "pocket_floor_bore"}:
            centers = frame.arc_centers(sorted(faces), radii, full_only=kind != "blind_round_end_slot")
            if kind == "island_pocket":
                by_radius = defaultdict(list)
                for center, r in centers:
                    by_radius[r].append(center)
                pads = [(r, pts) for r, pts in by_radius.items() if len(pts) >= 2]
                if len(pads) == 1:
                    r, pts = pads[0]
                    d["pad_diameter_mm"] = mm(2 * r)
                    d["pad_centers_xyz_mm"] = [frame.xyz(p, frame.limits(faces & frame.floors)[0]) for p in pts]
            elif kind == "blind_round_end_slot" and len(centers) in (1, 2):
                d["end_centers_xyz_mm"] = [frame.xyz(p, frame.limits(faces & frame.floors)[0]) for p, _ in centers]
            elif kind == "pocket_floor_bore" and len(centers) == len(ends) == 1:
                d["entry_center_xyz_mm"] = frame.xyz(centers[0][0], frame.limits(ends[0]["floor_faces"])[0])
    notes = []
    if depth_source == "unresolved":
        notes.append("端面证据不足，未推算切深")
    if kind == "blind_round_end_slot" and len(d.get("end_centers_xyz_mm", [])) < 2:
        notes.append("未保留完整两端圆弧，原始槽长待核对")
    return dict(dimensions=d, dimension_labels=dimensions_text(d), depth_source=depth_source,
                limiting_floors=ends, measurement_notes=notes)


def attach_plate_inspection(result):
    """Add evidence to both workbench projections, leaving the model outputs intact."""
    if result.get("model_variant") != "plate" or not result.get("instances") or "plate_inspection" in result:
        return result
    rows = {r["instance_id"]: r for r in result["instances"]}
    owner = {f: i for i, row in rows.items() for f in row["face_ids"]}
    stock = set(result["provenance"]["stock_faces"])
    patches = defaultdict(list)
    contacts = defaultdict(set)
    floors = set()
    for patch in result["feature_candidates"]:
        ev = patch["evidence"]
        i = ev["final"][0]["instance_id"]
        patches[i].append(patch)
        floors.update(ev["floor_faces"])
        for f in ev["support_faces"]:
            j = owner.get(f)
            if j is not None and j != i:
                contacts[tuple(sorted((i, j)))].add(f)
    t = next(iter(rows.values()))["plate_evidence"]["measures"]["plate_thickness_mm"]
    frame = PlateFrame(result, floors, t)
    groups = []
    details = {}
    for number, group in enumerate(components(rows, contacts), 1):
        ids = sorted(group)
        families = sorted({rows[i]["family"] for i in ids})
        groups.append(dict(group_id=number, instance_ids=ids, families=families))
        for i in ids:
            row = rows[i]
            extra = measure(row, patches[i], frame, stock, owner)
            extra.update(group_id=number, connected_instance_ids=ids)
            details[i] = extra
            row["plate_evidence"].update(extra)
            for patch in patches[i]:
                patch["evidence"]["plate_review"].update(extra)
    inspection = dict(source="axial_patch_supports_v1", groups=groups,
                      axis=frame.axis.tolist() if frame.ready else None,
                      contacts=[dict(instance_ids=list(pair), support_faces=sorted(faces))
                                for pair, faces in sorted(contacts.items())])
    result["plate_inspection"] = inspection
    graph = result["semantic_graph"]
    graph["plate_inspection"] = inspection
    for node in graph["features"]:
        ev = node["evidence"]
        if "plate_review" not in ev:
            continue
        if node["source"] == "query":
            i = owner[node["face_ids"][0]]
            node["parameters"].update(details[i]["dimensions"])
        else:
            i = ev["final"][0]["instance_id"]
        ev["plate_review"].update(details[i])
    return result
