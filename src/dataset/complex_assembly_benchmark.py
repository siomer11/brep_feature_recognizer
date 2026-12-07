"""Family-separated complex housings with labels from CAD operation history."""
from collections import Counter
import math
from pathlib import Path

import numpy as np
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.gp import gp_Trsf, gp_Vec

from src.dataset.assembly_benchmark import (
    FASTENER, Feature, _box, _checked_shape, _cut, _cylinder, _faces,
    _helical_tool, _pose, _roundtrip_labels,
)
from src.holes.taxonomy import THREADED_HOLE_ID
from src.instances.data import file_sha256
from src.utils.taxonomy import FeatureType

VERSION = 'assembly-complex-housing-v2'
FAMILY_SPLITS = ('train',) * 9 + ('val',) * 3 + ('test',) * 3


def _moved(shape, x, y):
    transform = gp_Trsf()
    transform.SetTranslation(gp_Vec(x, y, 0))
    return _checked_shape(BRepBuilderAPI_Transform(shape, transform, True))


def _rib_banks(stock, half_x, half_y, style):
    """Vary the number of exterior distractor faces without changing the supervised cuts."""
    if style == 0:
        return stock
    banks = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(banks)
    for side in (-1, 1):
        x = -half_x - 2.1 if side < 0 else half_x - .4
        for y in np.linspace(-half_y + 4, half_y - 4, 18 if style == 2 else 14):
            if abs(y) < 5:
                continue
            for z in ((5., 14.5) if style == 2 else (8.,)):
                builder.Add(banks, _box(x, y-.42, z, 2.5, .84, 2.6))
    return _checked_shape(BRepAlgoAPI_Fuse(stock, banks))


def _construct(family, rng):
    style = family % 3
    half_x = 49. + style * 4 + rng.uniform(0, 1)
    half_y = 33. + style * 2 + rng.uniform(0, 1)
    height = 20. + .17 * family + rng.uniform(0, .4)
    stock = _box(-half_x, -half_y, 0, 2 * half_x, 2 * half_y, height)
    flange = _box(-half_x-3, -half_y-4, 0, 2 * half_x+6, 2 * half_y+8, 3 + .2 * style)
    stock = _checked_shape(BRepAlgoAPI_Fuse(stock, flange))

    columns = [factor * half_x for factor in (-.84, -.55, -.25, .25, .55, .84)]
    rows = [factor * half_y for factor in (-.73, -.34, .34, .73)]
    for row_index in (0, 3):
        for column_index, x in enumerate(columns):
            boss_height = 2.8 + .3 * ((column_index + style) % 3)
            boss = _cylinder(x, rows[row_index], height-1, 4.8, 1+boss_height)
            stock = _checked_shape(BRepAlgoAPI_Fuse(stock, boss))
    for index, x in enumerate(columns):
        for side in (-1, 1):
            width = 1.5 + .3 * ((index + style) % 3)
            start = side * (half_y + 1.1)
            rib = _box(x-width/2, min(start, side*(half_y-3.0)), 1.0,
                       width, 4.1, height + 3.7 + .4 * ((index + family) % 4))
            stock = _checked_shape(BRepAlgoAPI_Fuse(stock, rib))
    stock = _rib_banks(stock, half_x, half_y, style)

    labels = [(face, None) for face in _faces(stock)]
    features = []
    leads = {}

    def cut(tool, role, name, class_id, *, kind=None, through=False, thread_status=None, parameters=None):
        nonlocal stock, labels
        stock, labels = _cut(stock, labels, tool, len(features))
        features.append(Feature(kind, through, thread_status, (name,), class_id, role, parameters))

    main_radius = 6.6 + .2 * style + rng.uniform(0, .18)
    cut(_cylinder(0, 0, -1, main_radius, height+2), 'main_bore', 'axial_cylinder', 1, through=True,
        thread_status='smooth_hole', parameters=dict(diameter_mm=2*main_radius, depth_mm=height))
    inner = main_radius + 1.5
    outer = inner + 1.55 + .15 * style
    groove = _checked_shape(BRepAlgoAPI_Cut(_cylinder(0, 0, height-2.2, outer, 4.2),
                                          _cylinder(0, 0, height-2.7, inner, 5.2)))
    cut(groove, 'seal_groove', 'annular_cutter', 11,
        parameters=dict(inner_diameter_mm=2*inner, outer_diameter_mm=2*outer, depth_mm=2.2))

    fastener = None
    for row_index, y in enumerate(rows):
        for col_index, x in enumerate(columns):
            radius = 1.55 + .16 * ((row_index + col_index + style) % 4) + rng.uniform(0, .1)
            top = height + (2.8 + .3 * ((col_index + style) % 3) if row_index in (0, 3) else 0.)
            role = f'array_hole_{row_index}_{col_index}'
            through = (row_index + col_index + style) % 3 == 0
            depth = top if through else 4.6 + .8 * ((row_index + 2*col_index + family) % 5)
            z = -1. if through else top-depth
            status = 'smooth_hole'
            kind = int(FeatureType.THROUGH_HOLE if through else FeatureType.FLAT_BLIND_HOLE)
            tool = _cylinder(x, y, z, radius, top-z+1)
            if (row_index, col_index) == (1, 0) and style != 0:
                through, depth, kind = True, top, THREADED_HOLE_ID
                status = 'modeled_internal_thread'
                leads['internal'] = .89 + .04 * style
                tool = _checked_shape(BRepAlgoAPI_Fuse(_cylinder(x, y, -1, radius, top+2),
                    _moved(_helical_tool(radius, leads['internal']), x, y)))
            elif (row_index, col_index) == (2, 5) and style != 1:
                through, depth, kind = True, top, int(FeatureType.THROUGH_HOLE)
                status = 'coaxial_fastener_clearance'
                leads['external'] = .86 + .06 * style
                screw_radius = radius + .18
                radius = screw_radius + .55 + .1 * style
                tool = _cylinder(x, y, -1, radius, top+2)
                # Extend the shank past both opening planes.
                fastener = _moved(_checked_shape(BRepAlgoAPI_Cut(
                    _cylinder(0, 0, -1, screw_radius, top+2),
                    _helical_tool(screw_radius-.18, leads['external']))), x, y)
            parameters = dict(diameter_mm=2*radius, depth_mm=depth)
            if status == 'modeled_internal_thread':
                parameters['lead_mm'] = leads['internal']
            cut(tool, role, 'helical_and_axial_cutter' if status == 'modeled_internal_thread' else 'axial_cylinder',
                1 if through else 12, kind=kind, through=through, thread_status=status, parameters=parameters)

    ports = (
        (-half_x-1, 0., 7.5, (1., 0., 0.), half_x+1, 1.3 + .12 * style),
        (half_x+1, 1.8, 12.6, (-1., 0., 0.), half_x+1, 1.45),
        (0., -half_y-1, 8.5 + .3 * style, (0., 1., 0.), half_y+1, 1.25),
    )
    for index, (x, y, z, direction, length, radius) in enumerate(ports):
        cut(_cylinder(x, y, z, radius, length, direction), f'feed_port_{index}', 'radial_cylinder', 1,
            through=True, thread_status='smooth_hole', parameters=dict(diameter_mm=2*radius))

    if fastener is not None:
        compound = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(compound)
        builder.Add(compound, stock)
        builder.Add(compound, fastener)
        stock = compound
        labels.extend((face, FASTENER) for face in _faces(fastener))
    return stock, labels, features, leads


def generate_complex_case(root, family, sample, seed):
    from scripts.prepare_visual_drafts import write_json

    root = Path(root)
    family_id = f'complex-housing-family-{family:02d}'
    part_id = f'{family_id}-{sample:03d}'
    geometry_id = f'{family_id}-source-{sample//2:03d}'
    rng = np.random.default_rng(np.random.SeedSequence((seed, family, sample//2)))
    shape, labels, features, leads = _construct(family, rng)
    rotated = bool(sample % 2)
    if rotated:
        shape, labels = _pose(shape, labels, int(rng.integers(2**32)))
    step = root / 'steps' / f'{part_id}.step'
    label = root / 'labels' / f'{part_id}.json'
    step.parent.mkdir(parents=True, exist_ok=True)
    try:
        truth, solid_count = _roundtrip_labels(shape, labels, features, leads, step, VERSION, family_id,
                                               verify=_verify_complex_truth)
        face_count = len(truth['seg'])
        if not 100 <= face_count <= 600 or not 25 <= len(features) <= 40:
            raise ValueError(f'Complexity outside bounds: {face_count} faces, {len(features)} features')
        write_json(label, truth)
    except (RuntimeError, ValueError):
        step.unlink(missing_ok=True)
        label.unlink(missing_ok=True)
        raise
    return dict(part_id=part_id, family_id=family_id, geometry_id=geometry_id, scenario=VERSION,
                pose='rotated' if rotated else 'original', step_path=step.relative_to(root).as_posix(),
                label_path=label.relative_to(root).as_posix(), step_sha256=file_sha256(step),
                label_sha256=file_sha256(label), num_faces=face_count, num_instances=len(features),
                num_solids=solid_count, class_ids=sorted(set(truth['seg'])),
                subtype_ids=sorted({item['subtype_id'] for item in truth['hole_subtypes']}),
                face_order_verified=True)


def _verify_complex_truth(part, document, thread_profiles):
    details = document['assembly_benchmark']
    features = details['feature_truth']
    main = next(row for row in features if row['role'] == 'main_bore')
    main_faces = set(main['face_ids'])
    links = []
    for port in (row for row in features if row['role'].startswith('feed_port_')):
        interface = sorted({j for i in port['face_ids'] for j, _ in part.face_adj_list[i] if j in main_faces})
        if not interface:
            raise ValueError('Side port did not survive as an open interface to the main bore')
        links.append(dict(relation='opens_into', source_id=port['feature_id'], target_id=main['feature_id'],
                          face_ids=sorted(set(port['face_ids']) | set(interface))))
    details['connection_truth'] = links
    clearances = [row for row in features if row['thread_status'] == 'coaxial_fastener_clearance']
    if not clearances:
        return
    clearance, = clearances
    wall_face = next(i for i in clearance['face_ids'] if part.face_analytical_info[i]['type_id'] == 1)
    wall = part.face_analytical_info[wall_face]
    for profile in thread_profiles.get('external', []):
        axis = np.asarray(profile['axis_vector'])
        origin = np.asarray(profile['axis_origin'])
        wall_levels = [float((part.edge_info_list[e]['mid_xyz'] - origin) @ axis)
                       for e in part.face_edge_indices[wall_face]]
        low, high = profile['axial_range_mm']
        axial_overlap = min(max(wall_levels), high) - max(min(wall_levels), low)
        if (math.isclose(abs(float(axis @ wall['axis_dir'])), 1., abs_tol=1e-6)
                and np.linalg.norm(np.cross(origin-wall['axis_loc'], axis)) < 1e-4
                and axial_overlap > profile['lead_mm']
                and wall['radius'] > profile['major_diameter_mm']/2):
            details['clearance_truth'] = dict(hole_id=clearance['feature_id'],
                                              fastener_face_ids=profile['face_ids'], axial_overlap_mm=axial_overlap)
            return
    raise ValueError('The modeled screw does not have positive coaxial clearance after STEP readback')


def _generate_entry(job):
    root, split, family, sample, seed = job
    try:
        return split, generate_complex_case(root, family, sample, seed)
    except (RuntimeError, ValueError) as error:
        raise ValueError(f'{split} family {family:02d}, sample {sample:03d}: {error}') from error


def generate_complex_benchmark(root, *, samples_per_family=10, seed=42, workers=1):
    from scripts.prepare_visual_drafts import write_json

    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError('Choose a new or empty directory for the complex housing benchmark')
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
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=workers) as executor:
                for split, row in executor.map(_generate_entry, jobs, chunksize=2):
                    splits[split].append(row)
    except (RuntimeError, ValueError) as error:
        write_json(root / 'audit.json', dict(seed=seed, status='failed', error=str(error)))
        raise
    audit = dict(status='passed', seed=seed, samples_per_family=samples_per_family,
                 counts={split: len(rows) for split, rows in splits.items()},
                 family_counts=dict(Counter(FAMILY_SPLITS)),
                 label_basis='CAD Boolean history, canonical STEP readback and geometric interface checks')
    write_json(root / 'audit.json', audit)
    write_json(root / 'manifest.json', dict(source='parametric_complex_assembly_benchmark',
        data_version=VERSION, seed=seed, splits=splits, generation_audit='audit.json'))
    return audit
