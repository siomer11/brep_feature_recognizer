"""Generate and validate the fixed 100-piece industrial single-solid STEP test cohort."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import math
from pathlib import Path
from shutil import copyfile
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VERSION = 'industrial-single-100-v1'
SURFACES = ('plane', 'cylinder', 'cone', 'sphere', 'torus', 'bezier', 'bspline',
            'revolution', 'extrusion', 'offset', 'other')


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def face_components(face_ids, neighbors):
    remaining = set(face_ids)
    components = []
    for seed in face_ids:
        if seed not in remaining:
            continue
        remaining.remove(seed)
        component, pending = [], [seed]
        while pending:
            face = pending.pop()
            component.append(face)
            for other, _ in neighbors[face]:
                if other in remaining:
                    remaining.remove(other)
                    pending.append(other)
        components.append(sorted(component))
    return components


def solid_metrics(shape):
    from OCC.Core.Bnd import Bnd_Box
    from OCC.Core.BRepBndLib import brepbndlib
    from OCC.Core.BRepCheck import BRepCheck_Analyzer
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.GProp import GProp_GProps
    from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_SOLID
    from src.dataset.assembly_benchmark import _shape_map

    solids = _shape_map(shape, TopAbs_SOLID)
    if solids.Extent() != 1:
        raise ValueError(f'Expected one solid, found {solids.Extent()}')
    solid = solids.FindKey(1)
    if _shape_map(solid, TopAbs_FACE).Extent() != _shape_map(shape, TopAbs_FACE).Extent():
        raise ValueError('Found off-solid faces')
    if not BRepCheck_Analyzer(shape).IsValid():
        raise ValueError('Invalid solid topology or geometry')
    properties = GProp_GProps()
    brepgprop.VolumeProperties(solid, properties, 1e-6)
    volume = properties.Mass()
    box = Bnd_Box()
    brepbndlib.AddOptimal(solid, box, False, False)
    low_x, low_y, low_z, high_x, high_y, high_z = box.Get()
    size = [high_x-low_x, high_y-low_y, high_z-low_z]
    if not all(math.isfinite(x) and x > 0 for x in [*size, volume]):
        raise ValueError('Nonpositive volume or bounding dimensions')
    return volume, size


def generate_case(root, code, index):
    from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
    from OCC.Core.TopAbs import TopAbs_SOLID
    from src.dataset.assembly_benchmark import _shape_map, _write_step, match_roundtrip_faces
    from src.dataset.industrial_single_catalog import DOMAINS, SHOWCASE
    from src.dataset.industrial_single_preview import SECTIONS, render, render_section, tessellate
    from src.instances.data import validate_face_order
    from src.parsing.step_parser import STEPParser

    domain, roster = DOMAINS[code]
    slug, title, builder, style, variant = roster[index]
    part_id = f'{code}-{index+1:02d}'
    stem = f'{part_id}_{slug}'
    paths = dict(step=f'steps/{code}/{stem}.step', reference=f'references/{stem}.json', preview=f'previews/{stem}.png')
    part = builder(style, variant)
    initial_volume, _ = solid_metrics(part.shape)
    step = root/paths['step']
    # Export a single solid root even when a Boolean API wraps it in a compound.
    _write_step(_shape_map(part.shape, TopAbs_SOLID).FindKey(1), step)
    parsed = STEPParser(heal_topology=False).parse(step)
    validate_face_order(parsed)
    volume, size = solid_metrics(parsed.shape)
    if not math.isclose(volume, initial_volume, rel_tol=2e-5, abs_tol=1e-5):
        raise ValueError(f'Volume changed during STEP transfer ({initial_volume} → {volume})')
    if parsed.num_faces < 20:
        raise ValueError('Model has too few B-Rep faces for this cohort')
    mapping = match_roundtrip_faces([face for face, _ in part.faces], parsed.faces)
    owners = [part.faces[i][1] for i in mapping]
    features = []
    for i, feature in enumerate(part.features):
        face_ids = [face_id for face_id, owner in enumerate(owners) if owner == i]
        if not face_ids:
            raise ValueError(f'CAD operation has no surviving faces: {feature["kind"]}')
        features.append(dict(feature_id=i, **feature, face_ids=face_ids,
                             face_components=face_components(face_ids, parsed.face_adj_list)))
    surf = [SURFACES[int(BRepAdaptor_Surface(face).GetType())] for face in parsed.faces]
    surface_counts = dict(sorted(Counter(surf).items()))
    area = float(sum(parsed.face_areas))
    if not math.isfinite(area) or area <= 0:
        raise ValueError('No valid surface area')
    signature = dict(dimensions=sorted(round(d/max(size), 6) for d in size),
                     volume=round(volume/max(size)**3, 7),
                     face_areas=sorted((surface,round(float(a)/area, 7)) for surface, a in zip(surf, parsed.face_areas)))
    signature_sha = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    checksum = hashlib.sha256(step.read_bytes()).hexdigest()
    geometry = tessellate(parsed, owners, max(size))
    render(geometry, features, root/paths['preview'])
    if part_id in SHOWCASE:
        paths['alternate_preview'] = f'previews/{stem}_alternate.png'
        render(geometry, features, root/paths['alternate_preview'], (-1.55, .8, -1.02))
    if part_id in SECTIONS:
        paths['section_preview'] = f'previews/{stem}_section.png'
        render_section(parsed, owners, features, root/paths['section_preview'], SECTIONS[part_id], max(size))
    row = dict(id=part_id, name=title, domain=domain, domain_code=code, split='test',
               recipe=builder.__name__, configuration=style, variant=variant, **paths,
               sha256=checksum, geometry_signature_sha256=signature_sha, units='mm',
               solid_count=1, face_count=parsed.num_faces, edge_count=len(parsed.edges),
               operation_count=len(features)-1, surface_counts=surface_counts,
               size_mm=[round(d, 6) for d in size], volume_mm3=round(volume, 6), area_mm2=round(area, 6),
               feature_kinds=list(dict.fromkeys(f['kind'] for f in features[1:])))
    detail = dict(dataset=VERSION, **row, label_source='cad_boolean_history',
                  face_index_basis='STEPParser(heal_topology=False), zero-based',
                  validation=dict(valid_source_solid=True, valid_imported_solid=True,
                                  face_roundtrip_bijection=True, all_faces_owned_by_single_solid=True,
                                  volume_roundtrip_relative_error=abs(volume-initial_volume)/initial_volume),
                  features=features, face_to_operation=owners)
    write_json(root/paths['reference'], detail)
    return row


def run(root, workers):
    from OCC import VERSION as occ_version
    from src.dataset.industrial_single_catalog import DOMAINS, SHOWCASE
    from src.dataset.industrial_single_preview import write_gallery

    if root.exists() and any(root.iterdir()):
        raise ValueError(f'Choose a new empty output directory: {root}')
    for sub in ['references', 'previews', *(f'steps/{code}' for code in DOMAINS)]:
        (root/sub).mkdir(parents=True, exist_ok=True)
    inputs = [(code,i) for code,(_,cases) in DOMAINS.items() for i in range(len(cases))]
    if len(inputs) != 100:
        raise ValueError('Expected exactly 100 catalog entries')
    rows_by_id, failures = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(generate_case, root, code, i): f'{code}-{i+1:02d}' for code,i in inputs}
        for future in as_completed(futures):
            key = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                failures[key] = str(exc)
                print(f'{key} ERROR {exc}', flush=True)
            else:
                rows_by_id[key] = row
                print(f'{key} OK {row["face_count"]} faces', flush=True)
    if failures:
        write_json(root/'generation_failures.json', failures)
        raise ValueError(f'{len(failures)} parts failed validation')
    rows = [rows_by_id[f'{code}-{i+1:02d}'] for code,i in inputs]
    for fingerprint in ('sha256', 'geometry_signature_sha256'):
        seen = {}
        for row in rows:
            digest = row[fingerprint]
            if digest in seen:
                raise ValueError(f'Duplicate {fingerprint}: {seen[digest]} and {row["id"]}')
            seen[digest] = row['id']
    counts = dict(Counter(row['domain'] for row in rows))
    write_json(root/'manifest.json', dict(dataset=VERSION, split='test', source='original_parametric_cad',
               pythonocc_version=occ_version, units='mm', part_count=len(rows), domain_counts=counts,
               showcase_ids=list(SHOWCASE), parts=rows))
    fields = ['id','name','domain','split','recipe','configuration','variant','step','reference','preview',
              'sha256','solid_count','face_count','edge_count','operation_count','size_mm','volume_mm3','feature_kinds']
    with (root/'manifest.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            record = {key:row[key] for key in fields}
            record['size_mm'] = ' × '.join(f'{dim:.3f}' for dim in row['size_mm'])
            record['feature_kinds'] = '、'.join(row['feature_kinds'])
            writer.writerow(record)
    write_gallery(root, rows, SHOWCASE)
    copyfile(ROOT/'docs'/'工业单体100件测试集.md', root/'README.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'data'/VERSION)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    run(args.output.resolve(), args.workers)


if __name__ == '__main__':
    main()
