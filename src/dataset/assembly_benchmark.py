"""Independent parametric labels for drilled holes and industrial assembly confounders."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
from shutil import copyfile

import numpy as np
from OCC.Core.APIHeaderSection import APIHeaderSection_MakeHeader
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeWire, BRepBuilderAPI_Transform
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepLib import breplib
from OCC.Core.BRepOffsetAPI import BRepOffsetAPI_MakePipeShell
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.Geom import Geom_CylindricalSurface
from OCC.Core.Geom2d import Geom2d_Line
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCC.Core.StepBasic import StepBasic_Product
from OCC.Core.StepRepr import StepRepr_NextAssemblyUsageOccurrence
from OCC.Core.TCollection import TCollection_HAsciiString
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_WIRE
from OCC.Core.TopExp import topexp
from OCC.Core.TopTools import TopTools_IndexedMapOfShape
from OCC.Core.TopoDS import TopoDS_Compound, topods
from OCC.Core.gp import gp_Ax2, gp_Ax3, gp_Dir, gp_Dir2d, gp_Pnt, gp_Pnt2d, gp_Trsf

from src.holes.solids import partition_solids
from src.holes.taxonomy import STEPPED_BOTTOM_BLIND_HOLE_ID, THREADED_HOLE_ID
from src.instances.data import STOCK_ID, file_sha256, validate_face_order, validate_labels
from src.instances.unified_data import attach_hole_subtype_labels
from src.parsing.step_parser import STEPParser
from src.utils.geo_utils import compute_face_area_and_centroid, random_so3_rotation_matrix
from src.utils.taxonomy import FeatureType


SCENARIOS = ('adjacent_independent', 'intersecting', 'stepped_bottom', 'coaxial_fastener', 'modeled_internal_thread')
FAMILY_SPLITS = ('train', 'train', 'train', 'val', 'test')
FASTENER = -1


@dataclass(frozen=True)
class Feature:
    kind: int | None
    through: bool
    thread_status: str | None
    cutters: tuple[str, ...]
    class_id: int | None = None
    role: str | None = None
    parameters: dict | None = None


@dataclass(frozen=True)
class FaceIdentity:
    surface_type: int
    area: float
    centroid: np.ndarray
    edges: int
    wires: int


def _shape_map(shape, kind):
    result = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, kind, result)
    return result


def _faces(shape):
    index = _shape_map(shape, TopAbs_FACE)
    return [topods.Face(index.FindKey(i)) for i in range(1, index.Extent() + 1)]


def _cylinder(x, y, z, radius, length, direction=(0., 0., 1.)):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(*direction)), radius, length).Shape()


def _box(x, y, z, dx, dy, dz):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), dx, dy, dz).Shape()


def _checked_shape(operation):
    shape = operation.Shape()
    if not operation.IsDone() or shape.IsNull():
        raise ValueError('CAD operation did not finish')
    return shape


def _cut(shape, labels, tool, feature_id):
    operation = BRepAlgoAPI_Cut(shape, tool)
    result = _checked_shape(operation)
    result_faces = _shape_map(result, TopAbs_FACE)
    ancestors = [set() for _ in range(result_faces.Extent())]
    sources = [*labels, *((face, feature_id) for face in _faces(tool))]
    for face, label in sources:
        successors = [face, *operation.Modified(face), *operation.Generated(face)]
        for output in successors:
            if output.ShapeType() != TopAbs_FACE:
                continue
            index = result_faces.FindIndex(output)
            if index:
                ancestors[index - 1].add(label)
    if any(len(owners) != 1 for owners in ancestors):
        raise ValueError('Boolean history does not uniquely identify every face')
    return result, [(result_faces.FindKey(i), next(iter(ancestors[i-1])))
                    for i in range(1, result_faces.Extent()+1)]


def _helical_tool(radius, lead):
    start = 2.
    axis = gp_Dir(0, 0, 1)
    surface = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 0, 0), axis), radius)
    slope = lead / math.tau
    curve = Geom2d_Line(gp_Pnt2d(0, start), gp_Dir2d(1, slope))
    edge = BRepBuilderAPI_MakeEdge(curve, surface, 0, 4 * math.tau * math.hypot(1, slope)).Edge()
    breplib.BuildCurves3d(edge)
    sweep = BRepOffsetAPI_MakePipeShell(BRepBuilderAPI_MakeWire(edge).Wire())
    sweep.SetMode(axis)
    profile = BRepBuilderAPI_MakePolygon()
    for radial, axial in ((-.15, -.26), (.35, -.06), (.35, .06), (-.15, .26)):
        profile.Add(gp_Pnt(radius + radial, 0, start + axial))
    profile.Close()
    sweep.Add(profile.Wire())
    sweep.Build()
    if not sweep.IsDone() or not sweep.MakeSolid():
        raise ValueError('Unable to sweep a solid helical tool')
    return sweep.Shape()


def _construct(scenario, family, rng):
    """Describe machining from source solids and tool groups, before writing STEP."""
    half_x = 10. + family * 1.4 + rng.uniform(0., .8)
    half_y = 10. + (family % 3) * 1.3 + rng.uniform(0., .8)
    threaded = scenario in ('modeled_internal_thread', 'coaxial_fastener')
    height = (8. if threaded else 14.) + family * .4 + rng.uniform(0., .45)
    stock = _box(-half_x, -half_y, 0, 2 * half_x, 2 * half_y, height)
    labels = [(face, None) for face in _faces(stock)]
    features = []

    def cut(tool, kind, through, cutters, *, thread_status='smooth_hole'):
        nonlocal stock, labels
        stock, labels = _cut(stock, labels, tool, len(features))
        features.append(Feature(kind, through, thread_status, cutters))

    lead = None
    radius = 2. + family * .04 + rng.uniform(0., .10)
    if scenario == 'adjacent_independent':
        gap = .5 + family * .36 + rng.uniform(0., .25)
        for side in (-1, 1):
            x = side * (radius + gap / 2)
            tool = _cylinder(x, rng.uniform(-.32, .32), -1, radius, height+2)
            cut(tool, int(FeatureType.THROUGH_HOLE), True, ('axial_cylinder',))
    elif scenario == 'intersecting':
        axial = _cylinder(0, 0, -1, radius, height+2)
        radial = _cylinder(-half_x-1, rng.uniform(-.65, .65), height*(.33+.065*family),
                           radius*.72, 2*half_x+2, (1., 0., 0.))
        tool = _checked_shape(BRepAlgoAPI_Fuse(axial, radial))
        cut(tool, int(FeatureType.INTERSECTING_HOLE), True, ('axial_cylinder', 'cross_cylinder'))
    elif scenario == 'stepped_bottom':
        lower_floor = 2.5 + family * .14
        upper_floor = lower_floor + 2.5 + family * .3
        lower = _cylinder(0, 0, lower_floor, radius, upper_floor-lower_floor+1)
        half = _box(-.35 + .12 * family, -5, lower_floor-1, 6, 10, upper_floor-lower_floor+3)
        lower_half = _checked_shape(BRepAlgoAPI_Common(lower, half))
        upper = _cylinder(0, 0, upper_floor, radius, height-upper_floor+1)
        tool = _checked_shape(BRepAlgoAPI_Fuse(upper, lower_half))
        cut(tool, STEPPED_BOTTOM_BLIND_HOLE_ID, False, ('axial_cylinder', 'half_cylinder_end_step'))
    elif scenario == 'coaxial_fastener':
        lead = .82 + .06 * family
        fastener_radius = radius + .18
        clearance_radius = fastener_radius + .45 + .04 * family
        cut(_cylinder(0, 0, -1, clearance_radius, height+2), int(FeatureType.THROUGH_HOLE), True,
            ('smooth_axial_cylinder',), thread_status='coaxial_fastener_clearance')
        screw_blank = _cylinder(0, 0, -1., fastener_radius, height+2.)
        fastener = _checked_shape(BRepAlgoAPI_Cut(screw_blank, _helical_tool(radius, lead)))
        combined = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(combined)
        builder.Add(combined, stock)
        builder.Add(combined, fastener)
        stock = combined
        labels.extend((face, FASTENER) for face in _faces(fastener))
    elif scenario == 'modeled_internal_thread':
        lead = .82 + .06 * family
        bore = _cylinder(0, 0, -1, radius, height+2)
        tool = _checked_shape(BRepAlgoAPI_Fuse(bore, _helical_tool(radius, lead)))
        cut(tool, THREADED_HOLE_ID, True, ('axial_pilot_bore', 'helical_groove'),
            thread_status='modeled_internal_thread')
    else:
        raise ValueError(f'Unknown scenario: {scenario}')
    return stock, labels, features, lead


def _pose(shape, labels, seed):
    rotation = random_so3_rotation_matrix(seed=seed)
    translation = np.random.default_rng(seed).uniform(-25, 25, 3)
    transform = gp_Trsf()
    transform.SetValues(*(float(value) for value in np.column_stack((rotation, translation)).flat))
    moved = BRepBuilderAPI_Transform(shape, transform, True)
    return _checked_shape(moved), [(topods.Face(moved.ModifiedShape(face)), label) for face, label in labels]


def _write_step(shape, path):
    writer = STEPControl_Writer()
    if writer.Transfer(shape, STEPControl_AsIs) != IFSelect_RetDone:
        raise ValueError('STEP transfer failed')
    model = writer.Model()
    header = APIHeaderSection_MakeHeader(model)
    header.SetTimeStamp(TCollection_HAsciiString('2000-01-01T00:00:00'))
    header.Apply(model)
    # Open CASCADE inserts process-wide counters in generated STEP identities.
    for i in range(1, model.NbEntities() + 1):
        entity = model.Value(i)
        entity_type = entity.DynamicType().Name()
        if entity_type == 'StepBasic_Product':
            product = StepBasic_Product.DownCast(entity)
            identifier = TCollection_HAsciiString(f'generated-product-{i}')
            product.SetId(identifier)
            product.SetName(identifier)
        elif entity_type == 'StepRepr_NextAssemblyUsageOccurrence':
            occurrence = StepRepr_NextAssemblyUsageOccurrence.DownCast(entity)
            occurrence.SetId(TCollection_HAsciiString(f'generated-occurrence-{i}'))
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise ValueError('STEP export failed')


def _identity(face):
    area, centroid = compute_face_area_and_centroid(face)
    return FaceIdentity(int(BRepAdaptor_Surface(face).GetType()), area, centroid,
                        _shape_map(face, TopAbs_EDGE).Extent(), _shape_map(face, TopAbs_WIRE).Extent())


def match_roundtrip_faces(original, imported):
    """Find a unique strict one-to-one correspondence without using face or STEP entity order."""
    if len(original) != len(imported):
        raise ValueError('Face count changes after STEP round trip')
    source = [_identity(face) for face in original]
    correspondence = []
    for face in imported:
        wanted = _identity(face)
        compatible = [i for i, known in enumerate(source)
                      if wanted.surface_type == known.surface_type and wanted.wires == known.wires
                      and wanted.edges == known.edges and math.isclose(wanted.area, known.area, rel_tol=2e-5, abs_tol=2e-6)
                      and np.linalg.norm(wanted.centroid-known.centroid) <= 2e-4]
        if len(compatible) != 1:
            raise ValueError('No unique geometry match for a round-trip face')
        correspondence.append(compatible[0])
    if len(set(correspondence)) != len(correspondence):
        raise ValueError('Round-trip face mapping is not one-to-one')
    return correspondence


def _roundtrip_labels(shape, labels, features, lead, path, scenario, family_id, *, verify=None):
    if not BRepCheck_Analyzer(shape).IsValid():
        raise ValueError('Invalid geometry before STEP export')
    _write_step(shape, path)
    parsed = STEPParser(heal_topology=False).parse(path)
    validate_face_order(parsed)
    if not BRepCheck_Analyzer(parsed.shape).IsValid():
        raise ValueError('Invalid geometry after STEP round trip')
    mapping = match_roundtrip_faces([face for face, _ in labels], parsed.faces)
    sources = [labels[i][1] for i in mapping]
    regions, owners = partition_solids(parsed)
    fastener_ids = [i for i, value in enumerate(sources) if value == FASTENER]
    if any(owner is None for owner in owners) or len(regions) != (2 if fastener_ids else 1):
        raise ValueError('Ambiguous STEP solid ownership')
    annotations, threads, feature_truth = [], [], []
    semantic = [STOCK_ID] * len(sources)
    relation = np.zeros((len(sources), len(sources)), dtype=np.uint8)
    for i, feature in enumerate(features):
        ids = [j for j, label in enumerate(sources) if label == i]
        owner_set = {owners[j] for j in ids}
        if len(owner_set) != 1:
            raise ValueError('A generated machining feature lost single-solid ownership')
        owner = owner_set.pop()
        class_id = feature.class_id if feature.class_id is not None else (1 if feature.through else 12)
        for j in ids:
            semantic[j] = class_id
        relation[np.ix_(ids, ids)] = 1
        if feature.kind is not None:
            annotations.append({'subtype_id': feature.kind, 'face_ids': ids, 'source': 'parametric_generator',
                                'solid_id': owner, 'cutters': list(feature.cutters)})
        if feature.thread_status is not None:
            threads.append({'scope': 'instance', 'status': feature.thread_status, 'face_ids': ids, 'solid_id': owner,
                            'source': 'parametric_generator'})
        if feature.role is not None:
            feature_truth.append(dict(feature_id=i, role=feature.role, solid_id=owner, class_id=class_id,
                                      face_ids=ids, parameters=feature.parameters or {},
                                      cutters=list(feature.cutters), thread_status=feature.thread_status))
    if fastener_ids:
        owner = owners[fastener_ids[0]]
        if fastener_ids != list(regions[owner].face_ids) or any(item['solid_id'] == owner for item in annotations):
            raise ValueError('Fastener faces overlap a workpiece feature')
    thread_profiles = {}
    if lead is not None:
        leads = lead if isinstance(lead, dict) else {('external' if fastener_ids else 'internal'): lead}
        thread_profiles = _verify_thread_leads(parsed, regions, owners, fastener_ids, leads)
    result = {'seg': semantic, 'inst': relation.tolist(), 'hole_subtypes': annotations,
              'label_source': 'parametric_generator', 'thread_truth': threads,
              'assembly_benchmark': {'scenario': scenario, 'family_id': family_id,
                                     'verified_external_fastener_face_ids': fastener_ids,
                                     'designed_helical_lead_mm': lead}}
    if feature_truth:
        result['assembly_benchmark'].update(
            feature_truth=feature_truth,
            verified_exterior_face_ids=[i for i, source in enumerate(sources) if source is None])
    checked = validate_labels(result)
    attach_hole_subtype_labels(checked['instances'], annotations)
    if verify is not None:
        verify(parsed, result, thread_profiles)
    return result, len(regions)


def _verify_thread_leads(parsed, regions, owners, fastener_ids, leads):
    from src.holes.thread_geometry import detect_external_threads, recognize_modeled_internal_threads

    fastener = owners[fastener_ids[0]] if fastener_ids else None
    verified = {}
    for scope, lead in leads.items():
        if scope == 'external':
            observations = [p for p in detect_external_threads(parsed, regions)
                            if p['solid_id'] == fastener and p['evidence'] == 'modeled_external_thread']
        else:
            observations = [item['thread'] for region in regions if region.solid_id != fastener
                            for item in recognize_modeled_internal_threads(parsed, region)]
        verified[scope] = [item for item in observations if math.isclose(item['lead_mm'], lead, abs_tol=1e-3)]
        if not verified[scope]:
            raise ValueError(f'Modeled {scope} helix lead did not survive independent round-trip verification')
    return verified


def generate_case(root: Path, scenario: str, family: int, sample: int, seed: int):
    """Generate one audited pair. A failed audit cannot leave a training record."""
    from scripts.prepare_visual_drafts import write_json

    root = Path(root)
    family_id = f'parametric-{scenario}-family-{family:02d}'
    part_id = f'{family_id}-{sample:03d}'
    geometry_id = f'{family_id}-source-{sample // 2:03d}'
    step_path = root / 'steps' / f'{part_id}.step'
    label_path = root / 'labels' / f'{part_id}.json'
    step_path.parent.mkdir(parents=True, exist_ok=True)
    # An even sample and its rotated counterpart share all source dimensions and tools.
    sample_seed = np.random.SeedSequence([seed, SCENARIOS.index(scenario), family, sample // 2])
    rng = np.random.default_rng(sample_seed)
    shape, labels, features, lead = _construct(scenario, family, rng)
    if sample % 2:
        shape, labels = _pose(shape, labels, int(rng.integers(2**32)))
    try:
        label, solid_count = _roundtrip_labels(shape, labels, features, lead, step_path, scenario, family_id)
        write_json(label_path, label)
    except (RuntimeError, ValueError):
        step_path.unlink(missing_ok=True)
        label_path.unlink(missing_ok=True)
        raise
    return {'part_id': part_id, 'family_id': family_id, 'geometry_id': geometry_id, 'scenario': scenario,
            'pose': 'rotated' if sample % 2 else 'original',
            'step_path': step_path.relative_to(root).as_posix(), 'label_path': label_path.relative_to(root).as_posix(),
            'step_sha256': file_sha256(step_path), 'label_sha256': file_sha256(label_path),
            'num_faces': len(label['seg']), 'num_solids': solid_count, 'num_instances': len(features),
            'class_ids': sorted(set(label['seg'])), 'subtype_ids': [feature.kind for feature in features],
            'face_order_verified': True}


def _copy_train_validation(manifest_path, root, splits, test_family, samples_per_family, seed):
    from scripts.prepare_visual_drafts import read_json

    manifest_path = Path(manifest_path).resolve()
    manifest = read_json(manifest_path)
    if manifest.get('source') != 'parametric_assembly_benchmark' or manifest.get('seed') != seed:
        raise ValueError('Reused training/validation must come from this generator with the same seed')
    source_audit_path = manifest_path.parent / 'audit.json'
    if read_json(source_audit_path).get('samples_per_family') != samples_per_family:
        raise ValueError('Use the same samples-per-family as the source benchmark')
    existing_families = {row['family_id'] for records in manifest['splits'].values() for row in records}
    if {f'parametric-{scenario}-family-{test_family:02d}' for scenario in SCENARIOS} & existing_families:
        raise ValueError('Choose a fresh test family absent from every source split')
    for split in ('train', 'val'):
        for row in manifest['splits'][split]:
            for kind in ('step', 'label'):
                relative = Path(row[f'{kind}_path'])
                path = (manifest_path.parent / relative).resolve()
                if not path.is_relative_to(manifest_path.parent) or relative.is_absolute():
                    raise ValueError('Reused benchmark paths must stay under the source manifest directory')
                if file_sha256(path) != row[f'{kind}_sha256']:
                    raise ValueError(f'Reused {kind} SHA-256 differs: {row["part_id"]}')
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                copyfile(path, target)
            splits[split].append(row)
    return file_sha256(manifest_path)


def generate_benchmark(root: Path, samples_per_family=6, seed=42, *, reuse_train_val=None, test_family=None):
    from scripts.prepare_visual_drafts import write_json

    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError('Choose a new or empty output directory to preserve existing manifests and labels')
    if samples_per_family < 1 or seed < 0:
        raise ValueError('samples_per_family must be positive and seed must be nonnegative')
    if (reuse_train_val is None) != (test_family is None) or (test_family is not None and test_family < 0):
        raise ValueError('Reuse requires a source manifest and a nonnegative fresh test family')
    splits = {split: [] for split in ('train', 'val', 'test')}
    inherited = None
    families = list(enumerate(FAMILY_SPLITS))
    if reuse_train_val is not None:
        inherited = _copy_train_validation(reuse_train_val, root, splits, test_family, samples_per_family, seed)
        families = [(test_family, 'test')]
    rejected = []
    for scenario in SCENARIOS:
        for family, split in families:
            for sample in range(samples_per_family):
                try:
                    splits[split].append(generate_case(root, scenario, family, sample, seed))
                except (RuntimeError, ValueError) as error:
                    rejected.append({'scenario': scenario, 'family': family, 'sample': sample,
                                     'split': split, 'reason': str(error)})
    counts = {split: dict(Counter(row['scenario'] for row in rows)) for split, rows in splits.items()}
    covered = all(set(counts[split]) == set(SCENARIOS) for split in splits)
    audit = {'seed': seed, 'samples_per_family': samples_per_family, 'counts_by_scenario': counts,
             'excluded': rejected, 'all_scenarios_present_in_each_split': covered,
             'label_basis': 'Boolean operation face lineage with unique geometric STEP reimport verification'}
    if inherited is not None:
        audit.update(reused_train_val_manifest_sha256=inherited, held_out_family_number=test_family)
    write_json(root / 'audit.json', audit)
    if not covered:
        raise ValueError(f'One or more cases lack audited train/val/test support. Review {root / "audit.json"}')
    manifest = {'source': 'parametric_assembly_benchmark', 'data_version': 'assembly-benchmark-v1',
                'seed': seed, 'splits': splits, 'generation_audit': 'audit.json'}
    write_json(root / 'manifest.json', manifest)
    return audit
