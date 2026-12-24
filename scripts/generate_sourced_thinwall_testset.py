"""Model, measure, and package ten single-solid industrial thin-wall workpieces."""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from math import dist
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_industrial_single_testset import SURFACES, face_components, solid_metrics, write_json

BATCHES = {
    1: ('industrial-thinwall-prototypes-10-v1',
        {'aero': (1, 3), 'rotating': (4, 6), 'precision': (7, 8), 'optics': (9, 10)}),
    2: ('industrial-thinwall-prototypes-batch02-v1',
        {'aero_batch2': (11, 13), 'rotating_batch2': (14, 16), 'precision_batch2': (17, 18), 'equipment_batch2': (19, 20)}),
}


def load_catalog(ids, batch=1):
    cases = {}
    for module, (first, last) in BATCHES[batch][1].items():
        covered = {f'TW-{i:02d}' for i in range(first, last+1)}
        if ids and covered.isdisjoint(ids):
            continue
        module_cases = import_module(f'src.dataset.thinwall_{module}').CASES
        if len(module_cases) != len(covered) or {case['id'] for case in module_cases} != covered:
            raise ValueError(f'Unexpected IDs in {module}')
        cases.update((case['id'], case) for case in module_cases)
    return {key: cases[key] for key in sorted(ids or cases)}


def measure_witness(parsed, witness):
    """Intersect a gauge line with the solid and resolve its boundary hits to STEP face IDs."""
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCC.Core.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCC.Core.TopoDS import topods
    from OCC.Core.gp import gp_Dir, gp_Lin, gp_Pnt, gp_Vec
    from src.dataset.assembly_benchmark import _shape_map

    start, stop = witness['start_mm'], witness['end_mm']
    origin, target = gp_Pnt(*start), gp_Pnt(*stop)
    length = dist(start, stop)
    direction = gp_Dir(gp_Vec(origin, target))
    line = gp_Lin(origin, direction)
    segment = BRepBuilderAPI_MakeEdge(origin, target).Edge()
    intersection = BRepAlgoAPI_Common(segment, parsed.shape)
    if not intersection.IsDone():
        raise ValueError('Gauge line intersection failed')
    hit_edges = _shape_map(intersection.Shape(), TopAbs_EDGE)
    runs = []
    for i in range(1, hit_edges.Extent()+1):
        hit = BRepAdaptor_Curve(topods.Edge(hit_edges.FindKey(i)))
        ends = [gp_Vec(origin, hit.Value(t)).Dot(gp_Vec(direction))
                for t in (hit.FirstParameter(), hit.LastParameter())]
        runs.append(sorted(ends))
    spans = []
    for low, high in sorted(runs):
        if spans and low-spans[-1][1] <= 1e-5:
            spans[-1][1] = max(spans[-1][1], high)
        else:
            spans.append([low, high])
    if len(spans) != 1 or spans[0][0] <= 1e-5:
        raise ValueError(f'Expected an air-to-material crossing for {witness["name"]}: {spans}')
    entry, exit_ = spans[0]
    if witness['kind'] == 'wall' and exit_ < length-1e-5:
        actual = exit_-entry
        boundary_distances = [entry, exit_]
    elif witness['kind'] == 'depth' and abs(exit_-length) <= 1e-5:
        actual = entry
        boundary_distances = [entry]
    else:
        raise ValueError(f'Invalid witness endpoints for {witness["name"]}: {spans}')
    expected = witness['expected_mm']
    if abs(actual-expected) > max(.025,min(expected*.015,.12)):
        raise ValueError(f'{witness["name"]}: expected {expected:.5f} mm, measured {actual:.5f} mm')
    hits = IntCurvesFace_ShapeIntersector()
    hits.Load(parsed.shape, 1e-6)
    hits.Perform(line, 0, length)
    if not hits.IsDone():
        raise ValueError('Failed to resolve gauge intersection faces')
    face_map = _shape_map(parsed.shape, TopAbs_FACE)
    boundaries = []
    for parameter in boundary_distances:
        face_ids = sorted({face_map.FindIndex(hits.Face(i))-1 for i in range(1, hits.NbPnt()+1)
                           if abs(parameter-hits.WParameter(i)) <= 2e-5})
        if not face_ids or min(face_ids)<0:
            raise ValueError(f'Gauge face ID is missing for {witness["name"]} at {parameter:.5f}')
        boundaries.append(dict(distance_mm=round(parameter, 6), face_ids=face_ids))
    return dict(**witness, measured_mm=round(actual, 6), boundary_faces=boundaries)


def render_section(parsed, owners, features, size, axis, offset, path, direction=None):
    from src.dataset.industrial_single_geometry import Part, box
    from src.dataset.industrial_single_preview import render, tessellate

    section = Part(parsed.shape, features[0]['kind'])
    section.features = list(features)
    section.faces = list(zip(parsed.faces, owners))
    bounds = [-3*size]*3
    bounds['xyz'.index(axis)] = offset
    section.cut(box(*bounds, *([6*size]*3)), '预览剖切面')
    faces, labels = zip(*section.faces)
    detail = SimpleNamespace(shape=section.shape, faces=faces)
    view = direction or {'x': (2.1,-.8,1.05), 'y': (.9,2.1,1.05), 'z': (1.05,-1.2,2.4)}[axis]
    render(tessellate(detail, labels, size), section.features, path, view)


def generate_case(root, case):
    from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
    from OCC.Core.TopAbs import TopAbs_SOLID
    from src.dataset.assembly_benchmark import _shape_map, _write_step, match_roundtrip_faces
    from src.dataset.industrial_single_preview import render, tessellate
    from src.instances.data import validate_face_order
    from src.parsing.step_parser import STEPParser

    stem = f'{case["id"]}_{case["slug"]}'
    paths = dict(step=f'steps/{stem}.step', reference=f'references/{stem}.json', preview=f'previews/{stem}.png',
                 alternate_preview=f'previews/{stem}_alternate.png')
    model = case['build']()
    volume_before, _ = solid_metrics(model.shape)
    step = root/paths['step']
    _write_step(_shape_map(model.shape, TopAbs_SOLID).FindKey(1), step)
    parsed = STEPParser(heal_topology=False).parse(step)
    validate_face_order(parsed)
    volume, size = solid_metrics(parsed.shape)
    volume_error = abs(volume-volume_before)/volume_before
    if volume_error > 2e-5:
        raise ValueError(f'STEP changed solid volume by {volume_error:.4%}')
    mapping = match_roundtrip_faces([face for face,_ in model.faces], parsed.faces)
    owners = [model.faces[i][1] for i in mapping]
    features = []
    for i,feature in enumerate(model.features):
        ids = [idx for idx,owner in enumerate(owners) if owner==i]
        if not ids:
            raise ValueError(f'Empty face group for {feature["kind"]}')
        features.append(dict(feature_id=i, **feature, face_ids=ids,
                             face_components=face_components(ids, parsed.face_adj_list)))
    surfaces = Counter(SURFACES[int(BRepAdaptor_Surface(face).GetType())] for face in parsed.faces)
    measurements = [measure_witness(parsed, w) for w in case['witnesses']]
    walls = [w['measured_mm'] for w in measurements if w['kind']=='wall']
    if not walls:
        raise ValueError('Every model requires a thin-wall dimension from the imported STEP')
    geometry = tessellate(parsed, owners, max(size))
    view = case.get('view', (1.25,-1.6,1.48))
    render(geometry, features, root/paths['preview'], view)
    render(geometry, features, root/paths['alternate_preview'], tuple(-v for v in view))
    if 'section' in case:
        paths['section_preview'] = f'previews/{stem}_section.png'
        render_section(parsed, owners, features, max(size), case.get('section_axis','z'),
                       case['section'], root/paths['section_preview'], case.get('section_view'))
    row = {key:case[key] for key in ('id','name','material','fidelity','inspection','sources')}
    row.update(paths, sha256=hashlib.sha256(step.read_bytes()).hexdigest(), units='mm', split='test',
               solid_count=1, face_count=parsed.num_faces, edge_count=len(parsed.edges),
               surface_counts=dict(sorted(surfaces.items())), size_mm=[round(d,6) for d in size],
               volume_mm3=round(volume,6), measured_minimum_of_sampled_walls_mm=min(walls),
               measurements=measurements, feature_kinds=list(dict.fromkeys(f['kind'] for f in features)),
               validation=dict(valid_source_solid=True, valid_imported_solid=True, face_roundtrip_bijection=True,
                               volume_roundtrip_relative_error=volume_error))
    if 'validate_extra' in case:
        row['validation'].update(case['validate_extra'](parsed))
    write_json(root/paths['reference'],dict(**row, label_source='cad_boolean_history',
               face_index_basis='STEPParser(heal_topology=False), zero-based', features=features,
               face_to_operation=owners))
    print(f'{case["id"]} OK {parsed.num_faces} faces · {min(walls):.3f} mm', flush=True)
    return row


def write_index(root, rows, batch=1):
    from src.dataset.thinwall_reporting import write_gallery, write_readme

    write_json(root/'manifest.json', dict(dataset=BATCHES[batch][0], provenance='geometry reconstructed from public industrial prototypes',
               part_count=len(rows), parts=rows))
    fields = ['id','name','step','reference','face_count','measured_minimum_of_sampled_walls_mm','material','fidelity','inspection','sources']
    with (root/'manifest.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            value = {key:row[key] for key in fields}
            value['sources'] = '\n'.join(source['url'] for source in row['sources'])
            writer.writerow(value)
    write_gallery(root, rows)
    write_readme(root, rows, batch)


def smoke_recognition(root, rows):
    from threading import Lock

    import torch
    from src.inference import create_inference_engine
    from web_25class import run_upload

    torch.set_num_threads(2)
    engine = create_inference_engine(None, 'cpu', 'hole')
    results = []
    for row in rows:
        file = root/row['step']
        result = run_upload(engine, Lock(), file.name, file.read_bytes())
        if (result['part_sha256'] != row['sha256'] or result['num_faces'] != row['face_count'] or
                len(result['per_face']) != row['face_count'] or not result.get('semantic_graph')):
            raise ValueError(f'Web recognition payload mismatch: {row["id"]}')
        mesh = result['mesh']
        if [f['face_id'] for f in mesh] != list(range(row['face_count'])):
            raise ValueError(f'Web mesh face order mismatch: {row["id"]}')
        missing = [face['face_id'] for face in mesh if not face['triangles']]
        results.append(dict(id=row['id'], sha256=row['sha256'], recognized_faces=len(result['per_face']),
                            faces_without_triangles=missing, predicted_hole_instances=len(result['instances']),
                            web_processing_ms=round(result['server_processing_ms'], 2)))
        print(f'{row["id"]} application OK · missing mesh faces {len(missing)}', flush=True)
    write_json(root/'recognition_smoke.json',dict(mode='hole', uploaded=len(results), results=results))


def write_zip(root, target, version, part_count):
    target = target.resolve()
    if target.is_relative_to(root):
        raise ValueError('Place the ZIP outside the dataset directory')
    target.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(target,'x',compression=ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(root.rglob('*')):
            if path.is_file():
                archive.write(path, version+'/'+path.relative_to(root).as_posix())
    with ZipFile(target) as archive:
        if archive.testzip() is not None or sum(name.endswith('.step') for name in archive.namelist()) != part_count:
            raise ValueError('ZIP checksum or STEP count is invalid')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, choices=sorted(BATCHES), default=1)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--only', nargs='+', metavar='TW-ID')
    parser.add_argument('--recognition-smoke', action='store_true')
    parser.add_argument('--zip', type=Path)
    args = parser.parse_args()
    version, modules = BATCHES[args.batch]
    root = (args.output or ROOT/'data'/version).resolve()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.zip and (args.zip.resolve().is_relative_to(root) or args.zip.exists()):
        parser.error('Choose an unused ZIP path outside the dataset directory')
    if root.exists() and any(root.iterdir()):
        parser.error('Choose an empty output directory')
    valid_ids = {f'TW-{i:02d}' for first,last in modules.values() for i in range(first,last+1)}
    if args.only and set(args.only)-valid_ids:
        parser.error(f'IDs for batch {args.batch} are {min(valid_ids)} through {max(valid_ids)}')
    cases = load_catalog(args.only, args.batch)
    for folder in ('steps','references','previews'):
        (root/folder).mkdir(parents=True,exist_ok=True)
    if args.workers == 1:
        rows = [generate_case(root, case) for case in cases.values()]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {key:pool.submit(generate_case, root, case) for key,case in cases.items()}
            rows = []
            for key, future in futures.items():
                try:
                    rows.append(future.result())
                except Exception as error:
                    raise ValueError(f'{key}: {error}') from error
    if len({r['sha256'] for r in rows}) != len(rows):
        raise ValueError('Duplicate STEP files in the roster')
    write_index(root,rows,args.batch)
    if args.recognition_smoke:
        smoke_recognition(root,rows)
    if args.zip:
        write_zip(root,args.zip,version,len(rows))


if __name__ == '__main__':
    main()
