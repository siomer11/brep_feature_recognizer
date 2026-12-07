"""Generate split-isolated housing examples from independent CAD tool history."""

from collections import Counter
from pathlib import Path

import numpy as np
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.TopoDS import TopoDS_Compound

from src.dataset.assembly_benchmark import (
    Feature, _box, _checked_shape, _cut, _cylinder, _faces, _pose, _roundtrip_labels,
)
from src.holes.solids import partition_solids
from src.holes.taxonomy import STEPPED_BOTTOM_BLIND_HOLE_ID
from src.instances.data import file_sha256
from src.utils.geo_utils import gp_pnt_to_np
from src.utils.taxonomy import FeatureType as Kind


VERSION = 'industrial-housing-v1'
FAMILY_SPLITS = ('train',) * 6 + ('val',) * 3 + ('test',) * 3
STOCK_STYLES = ('bottom_flange', 'double_flange', 'saddle')


def _fuse(first, second):
    return _checked_shape(BRepAlgoAPI_Fuse(first, second))


def _stock(family, half_x, half_y, height):
    style = STOCK_STYLES[family % len(STOCK_STYLES)]
    stock = _box(-half_x, -half_y, 0, 2 * half_x, 2 * half_y, height)
    stock = _fuse(stock, _box(-half_x - 4, -half_y - 3, 0, 2 * half_x + 8, 2 * half_y + 6, 3.))
    if style == 'double_flange':
        stock = _fuse(stock, _box(-half_x - 2, -half_y - 3, height - 3, 2 * half_x + 4, 2 * half_y + 6, 3.))
    elif style == 'saddle':
        for side in (-1, 1):
            stock = _fuse(stock, _box(-half_x - 1.5, side * (half_y - .4) - 2, 5,
                                      2 * half_x + 3, 4, 3.5))
    # Uncut cylindrical bosses of comparable scale to counterbores provide
    # known exterior negatives. Keep them near the machining field.
    for d, x_fraction in enumerate((-.78, -.43, .41, .76)):
        for side in (-1, 1):
            stock = _fuse(stock, _cylinder(half_x * x_fraction, side * (half_y - 5.),
                                          height - .65, 2.45 + .25 * ((family + d) % 3), 3.3))
    for side in (-1, 1):
        for i, x in enumerate(np.linspace(-.83 * half_x, .83 * half_x, 7 + family % 4)):
            y = -half_y - 1.9 if side < 0 else half_y - .5
            stock = _fuse(stock, _box(x - .7, y, 4.0 + i % 2, 1.4, 2.4, height - 8.))
    if family % 4 in (1, 3):
        feet = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(feet)
        for side in (-1, 1):
            y = -half_y - 2.0 if side < 0 else half_y - .2
            for x in np.linspace(-.89 * half_x, .89 * half_x, 16 if family % 4 == 3 else 9):
                builder.Add(feet, _box(x - .35, y, 3.35, .7, 2.2, .53))
        stock = _fuse(stock, feet)
    return stock


def _stepped_bottom(x, y, floor, radius, depth):
    shallow = _cylinder(x, y, floor + 1.4, radius, depth - .4)
    lower = _cylinder(x, y, floor, radius, 2.0)
    flat = _box(x + .15, y - 2 * radius, floor - .5, 2 * radius, 4 * radius, 3.)
    deep_side = _checked_shape(BRepAlgoAPI_Common(lower, flat))
    return _fuse(shallow, deep_side)


def _construct(family, rng):
    half_x = 48. + 2.1 * (family % 4) + rng.uniform(0., .65)
    half_y = 35. + 1.3 * (family // 3) + rng.uniform(0., .65)
    height = 23. + .8 * (family % 5) + rng.uniform(0., .45)
    stock = _stock(family, half_x, half_y, height)
    labels = [(face, None) for face in _faces(stock)]
    features = []

    def subtract(tool, role, cutters, *, kind=None, through=False, class_id=None, parameters=None):
        nonlocal stock, labels
        stock, labels = _cut(stock, labels, tool, len(features))
        status = None if class_id is not None else 'smooth_hole'
        features.append(Feature(kind, through, status, cutters, class_id, role, parameters))

    shell_radius = 12.2 + .8 * (family % 4) + rng.uniform(0., .2)
    neck_radius = shell_radius - 3.8
    chamber_depth = 8.7 + .35 * (family % 4)
    chamber = _cylinder(0, 0, height - chamber_depth, shell_radius, chamber_depth + 1.)
    neck = _cylinder(0, 0, -1, neck_radius, height + 2.)
    subtract(_fuse(chamber, neck), 'main_bore', ('chamber', 'axial_neck'), kind=int(Kind.COUNTERBORE_HOLE),
             through=True, parameters=dict(diameter_mm=2 * neck_radius, counterbore_diameter_mm=2 * shell_radius,
                                           depth_mm=height))
    inner, outer = shell_radius + 1.2, shell_radius + 2.5
    groove = _checked_shape(BRepAlgoAPI_Cut(_cylinder(0, 0, height - 1.8, outer, 3.),
                                          _cylinder(0, 0, height - 2.1, inner, 3.6)))
    subtract(groove, 'seal_groove', ('annular_cutter',), class_id=11,
             parameters=dict(inner_diameter_mm=2 * inner, outer_diameter_mm=2 * outer, depth_mm=1.8))

    for track, side in enumerate((-1, 1)):
        for pair, center_x in enumerate(np.linspace(-.81 * half_x, .81 * half_x, 6)):
            y = side * (half_y - 12.5 - .4 * (pair % 2)) + rng.uniform(-.25, .25)
            bore = 1.25 + rng.uniform(0., .38)
            neighbor = 1.45 + rng.uniform(0., .45)
            counterbore = (pair + track + family) % 3 == 0
            mouth = bore + .65 if counterbore else bore
            web = .58 + rng.uniform(0., .55)
            spacing = mouth + neighbor + web
            handedness = -1 if (pair + family) % 2 else 1
            through_x = center_x - handedness * spacing / 2
            blind_x = center_x + handedness * spacing / 2
            tool = _cylinder(through_x, y, -1, bore, height + 2.)
            subtype = Kind.THROUGH_HOLE
            cutters = ('axial_cylinder',)
            if counterbore:
                tool = _fuse(tool, _cylinder(through_x, y, height - 2.3, mouth, 3.3))
                subtype = Kind.COUNTERBORE_HOLE
                cutters = ('axial_cylinder', 'counterbore')
            pair_id = f'{track}_{pair}'
            subtract(tool, f'paired_through_{pair_id}', cutters, kind=int(subtype), through=True,
                     parameters=dict(diameter_mm=2 * bore, depth_mm=height, designed_web_mm=web))

            depth = 3.8 + .85 * ((pair + family + 2 * track) % 8)
            blind_style = (pair + family + track) % 4
            if blind_style == 0:
                tool = _stepped_bottom(blind_x, y, height - depth, neighbor, depth)
                kind, cutters = STEPPED_BOTTOM_BLIND_HOLE_ID, ('axial_cylinder', 'partial_deep_floor')
            elif blind_style == 1:
                tool = _cylinder(blind_x, y, -1, neighbor, depth + 1.)
                kind, cutters = int(Kind.FLAT_BLIND_HOLE), ('reverse_axial_cylinder',)
            else:
                tool = _cylinder(blind_x, y, height - depth, neighbor, depth + 1.)
                kind, cutters = int(Kind.FLAT_BLIND_HOLE), ('axial_cylinder',)
            subtract(tool, f'paired_blind_{pair_id}', cutters, kind=kind,
                     parameters=dict(diameter_mm=2 * neighbor, depth_mm=depth, designed_web_mm=web))

    side = -1 if family % 2 else 1
    axis = (-float(side), 0., 0.)
    port_z = 9.4 + .22 * (family % 4)
    offset = 2.2 + .2 * (family % 4)
    recess_depth = 5.8 + .4 * (family % 3)
    recess = _cylinder(side * (half_x + 1), offset, port_z, 4.9, recess_depth + 1, axis)
    pilot = _cylinder(side * (half_x - recess_depth + .6), 0, port_z, 1.35, half_x - recess_depth + 2., axis)
    subtract(_fuse(recess, pilot), 'eccentric_feed_port', ('side_counterbore', 'offset_pilot'),
             through=True, parameters=dict(axis_offset_mm=offset, diameter_mm=2.7))
    bridge = .72 + .16 * (family % 4)
    drill_depth = half_x - neck_radius - bridge
    opposite = _cylinder(-side * (half_x + 1), 0, port_z, 1.35, drill_depth + 1, tuple(-i for i in axis))
    subtract(opposite, 'isolated_side_blind', ('stopped_side_drill',), kind=int(Kind.FLAT_BLIND_HOLE),
             parameters=dict(diameter_mm=2.7, depth_mm=drill_depth, designed_web_mm=bridge))

    # A cross-port in each case terminates in the axial chamber. Its height
    # lies below the smallest blind floor and above the bottom flange.
    cross_height = 13.2 + .35 * (family % 4)
    cross_radius = 1.05 + .12 * (family % 3)
    cross = _cylinder(1.9, -half_y - 4, cross_height, cross_radius, half_y + 4., (0., 1., 0.))
    subtract(cross, 'orthogonal_feed_port', ('cross_drill',), kind=int(Kind.THROUGH_HOLE), through=True,
             parameters=dict(diameter_mm=2 * cross_radius))
    return stock, labels, features


def _adjacent_faces(part, first, second):
    targets = set(second['face_ids'])
    return sorted({j for i in first['face_ids'] for j, _ in part.face_adj_list[i] if j in targets})


def _material_web(part, solid, first, second):
    if _adjacent_faces(part, first, second):
        raise ValueError('An isolated bore touched another feature after STEP readback')
    for i in first['face_ids']:
        for j in second['face_ids']:
            gap = BRepExtrema_DistShapeShape(part.faces[i], part.faces[j])
            if not gap.IsDone() or gap.Value() <= .2:
                continue
            left = gp_pnt_to_np(gap.PointOnShape1(1))
            right = gp_pnt_to_np(gap.PointOnShape2(1))
            if solid.contains((left + right) / 2, 1e-6):
                return gap.Value()
    raise ValueError('No supporting material witness for the isolated bore')


def _verify_truth(part, document, _):
    evidence = document['assembly_benchmark']
    rows = {row['role']: row for row in evidence['feature_truth']}
    (solid,), _ = partition_solids(part)
    main = rows['main_bore']
    evidence['connection_truth'] = []
    for role in ('eccentric_feed_port', 'orthogonal_feed_port'):
        port = rows[role]
        apertures = _adjacent_faces(part, port, main)
        if not apertures:
            raise ValueError('Connected port lost its open intersection to the axial bore')
        evidence['connection_truth'].append(dict(relation='opens_into', source_id=port['feature_id'],
                                                 target_id=main['feature_id'],
                                                 face_ids=sorted(set(port['face_ids']) | set(apertures))))
    isolated = rows['isolated_side_blind']
    pairs = [(isolated, main), *((row, rows[role.replace('paired_through_', 'paired_blind_')])
                                 for role, row in rows.items() if role.startswith('paired_through_'))]
    evidence['separation_truth'] = [
        dict(relation='separated_by_material', first_id=a['feature_id'], second_id=b['feature_id'],
             witness_length_mm=round(_material_web(part, solid, a, b), 6)) for a, b in pairs]
    exterior = [i for i in evidence['verified_exterior_face_ids']
                if part.face_analytical_info[i]['type_id'] == 1
                and not part.face_analytical_info[i]['is_concave_rotational']]
    if len(exterior) < 8:
        raise ValueError('Uncut outward cylindrical distractors did not survive STEP export')
    evidence['verified_outward_cylindrical_face_ids'] = exterior


def generate_industrial_case(root, family, sample, seed):
    from scripts.prepare_visual_drafts import write_json

    root = Path(root)
    family_id = f'{VERSION}-family-{family:02d}'
    part_id = f'{family_id}-{sample:03d}'
    geometry_id = f'{family_id}-source-{sample // 2:03d}'
    step = root / 'steps' / f'{part_id}.step'
    label = root / 'labels' / f'{part_id}.json'
    if step.exists() or label.exists():
        raise ValueError(f'Already generated {part_id}')
    step.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(np.random.SeedSequence((seed, family, sample // 2)))
    shape, labels, features = _construct(family, rng)
    if sample % 2:
        shape, labels = _pose(shape, labels, int(rng.integers(2**32)))
    try:
        truth, solid_count = _roundtrip_labels(shape, labels, features, None, step, VERSION, family_id,
                                               verify=_verify_truth)
        face_count = len(truth['seg'])
        if not 100 <= face_count <= 600 or not 25 <= len(features) <= 40:
            raise ValueError(f'Complexity outside bounds: {face_count} faces, {len(features)} features')
        write_json(label, truth)
    except (OSError, RuntimeError, ValueError):
        step.unlink(missing_ok=True)
        label.unlink(missing_ok=True)
        raise
    return dict(part_id=part_id, family_id=family_id, geometry_id=geometry_id, scenario=VERSION,
                family_style=STOCK_STYLES[family % len(STOCK_STYLES)],
                pose='rotated' if sample % 2 else 'original',
                step_path=step.relative_to(root).as_posix(), label_path=label.relative_to(root).as_posix(),
                step_sha256=file_sha256(step), label_sha256=file_sha256(label), num_faces=face_count,
                num_instances=len(features), num_solids=solid_count, class_ids=sorted(set(truth['seg'])),
                subtype_ids=sorted({row['subtype_id'] for row in truth['hole_subtypes']}), face_order_verified=True)


def _generate_entry(job):
    root, split, family, sample, seed = job
    try:
        return split, generate_industrial_case(root, family, sample, seed)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f'{split} family {family:02d}, sample {sample:03d}: {error}') from error


def generate_industrial_benchmark(root, *, samples_per_family=6, seed=42, workers=1):
    from concurrent.futures import ProcessPoolExecutor
    from scripts.prepare_visual_drafts import write_json

    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError('Choose a new or empty output directory for industrial housing')
    if samples_per_family < 2 or samples_per_family % 2 or seed < 0 or workers < 1:
        raise ValueError('Use a nonnegative seed, positive worker count and positive even samples per family')
    splits = {split: [] for split in ('train', 'val', 'test')}
    jobs = [(root, split, family, sample, seed) for family, split in enumerate(FAMILY_SPLITS)
            for sample in range(samples_per_family)]
    try:
        if workers == 1:
            for split, row in map(_generate_entry, jobs):
                splits[split].append(row)
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                for split, row in executor.map(_generate_entry, jobs, chunksize=2):
                    splits[split].append(row)
        for key in ('part_id', 'step_sha256', 'geometry_id', 'family_id'):
            memberships = Counter(value for rows in splits.values() for value in {row[key] for row in rows})
            if max(memberships.values()) != 1:
                raise ValueError(f'{key} intersects frozen splits')
    except (OSError, RuntimeError, ValueError) as error:
        write_json(root / 'audit.json', dict(seed=seed, status='failed', error=str(error)))
        raise
    generator = Path(__file__)
    audit = dict(status='passed', seed=seed, samples_per_family=samples_per_family,
                 counts={split: len(rows) for split, rows in splits.items()},
                 family_counts=dict(Counter(FAMILY_SPLITS)),
                 generator_files_sha256={path.name: file_sha256(path)
                                         for path in (generator, generator.with_name('assembly_benchmark.py'))},
                 label_basis='CAD Boolean history, canonical STEP readback, junction topology and solid material witnesses')
    write_json(root / 'audit.json', audit)
    write_json(root / 'manifest.json', dict(source='parametric_complex_assembly_benchmark',
        data_version=VERSION, seed=seed, splits=splits, generation_audit='audit.json'))
    return audit
