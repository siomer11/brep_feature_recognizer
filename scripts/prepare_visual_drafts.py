"""Create review-only industrial hole drafts from STEP meshes and axial sections."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from html import escape
import json
import os
from pathlib import Path
import sys
from urllib.parse import quote

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def triangles_by_face(parsed):
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.TopLoc import TopLoc_Location

    tolerance = np.clip(parsed.characteristic_scale * .0007, .04, .18)
    BRepMesh_IncrementalMesh(parsed.shape, float(tolerance), False, .27, False).Perform()
    for face in parsed.faces:
        location = TopLoc_Location()
        mesh = BRep_Tool.Triangulation(face, location)
        if mesh is None or not mesh.NbTriangles():
            yield np.empty((0, 3, 3))
            continue
        transform = location.Transformation()
        points = [mesh.Node(i).Transformed(transform).Coord() for i in range(1, mesh.NbNodes()+1)]
        indices = [mesh.Triangle(i).Get() for i in range(1, mesh.NbTriangles()+1)]
        yield np.asarray(points)[np.asarray(indices)-1]


def section(triangles, origin, axis, angle):
    radial = np.cross(axis, np.eye(3)[np.abs(axis).argmin()])
    radial /= np.linalg.norm(radial)
    radial = radial*np.cos(angle) + np.cross(axis, radial)*np.sin(angle)
    xyz = triangles - origin
    d = xyz @ np.cross(axis, radial) + 1e-8
    kept = (d > 0).any(axis=1) & (d <= 0).any(axis=1)
    xyz, d = xyz[kept], d[kept]
    points = np.empty_like(xyz)
    hits = np.zeros(d.shape, dtype=bool)
    for i, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
        crossing = (d[:, a] > 0) != (d[:, b] > 0)
        hits[crossing, i] = True
        alpha = d[crossing, a]/(d[crossing, a]-d[crossing, b])
        points[crossing, i] = xyz[crossing, a] + alpha[:, None]*(xyz[crossing, b]-xyz[crossing, a])
    valid = hits.sum(axis=1) == 2
    return points[valid][hits[valid]].reshape(-1, 2, 3) @ np.stack((axis, radial), axis=1)


def near_axis(segments, depth, radius):
    if not len(segments):
        return False
    lo = segments.min(axis=1)
    hi = segments.max(axis=1)
    return bool(((lo[:, 1] < radius*.12) & (hi[:, 1] > -radius*.12) &
                 (hi[:, 0] > depth*.65) & (lo[:, 0] < depth*1.12)).any())


def check_hole(hole, mesh, solids_mesh, valid_shape):
    from src.holes.crosswalk import compatible_subtypes

    ids = hole['face_ids']
    kind = hole['class_id']
    owner = hole['solid_id']
    p = hole['parameters']
    probes = hole.get('evidence', {}).get('axial_probe', [])
    axis = np.asarray(p.get('axis_vector', ()), dtype=float)
    depth = p.get('depth_mm')
    radius = p.get('diameter_mm', 0)/2
    candidate = dict(face_ids=ids, solid_id=owner, subtype_id=kind, class_id=None)
    if len(probes) != 2 or axis.shape != (3,) or not np.linalg.norm(axis) or not depth or radius <= 0:
        return dict(candidate, reason='missing_axial_geometry'), []
    opening = [bool(x.get('outside_clear') and x.get('aperture_supported')) for x in probes]
    through = p.get('is_through')
    if through is False and opening == [False, True]:
        probes = probes[::-1]
        opening.reverse()
    start = np.asarray(probes[0]['point'])
    axis = axis/np.linalg.norm(axis)
    if (np.asarray(probes[1]['point'])-start) @ axis < 0:
        axis = -axis
    if not all(len(mesh[i]) for i in ids):
        return dict(candidate, reason='missing_face_mesh'), []
    mask = np.concatenate([mesh[i] for i in ids])
    views = [(section(solids_mesh[owner], start, axis, angle), section(mask, start, axis, angle))
             for angle in (.37, 1.56)]
    opposite_walls = all(len(v) and v[:,:,1].min() < -.3*radius and v[:,:,1].max() > .3*radius for _, v in views)
    cap = [near_axis(v, depth, radius) for _, v in views]
    basic = valid_shape and opposite_walls and p.get('scope') != 'reference_bore_only'
    if basic and kind in (0,3,4,5,6,7,10) and through is True and all(opening) and not any(cap):
        candidate['class_id'] = 1
    elif (basic and kind in (1,2,3,4,5,7,10,11) and through is False and sum(opening)==1 and
          any(cap) and any(not x.get('outside_clear') for x in probes)):
        candidate['class_id'] = 12
    if candidate['class_id'] is None:
        candidate['reason'] = 'manual_check' if valid_shape else 'invalid_solid'
    elif kind not in compatible_subtypes(candidate['class_id']):
        candidate['subtype_id'] = None
    extent = max(radius*1.5, float(p.get('counterbore_diameter_mm') or 0)*.62)
    return dict(candidate, openings=opening, section_floor=cap, opposite_walls=opposite_walls), [(a,b,depth,extent) for a,b in views]


def draw_visuals(directory, name, mesh, checked):
    from PIL import Image, ImageDraw

    directory.mkdir(parents=True, exist_ok=True)
    accept = {i for c, _ in checked if c['class_id'] is not None for i in c['face_ids']}
    review = {i for c, _ in checked if c['class_id'] is None for i in c['face_ids']}
    tris = np.concatenate(mesh)
    ids = np.repeat(np.arange(len(mesh)), [len(t) for t in mesh])
    preview = Image.new('RGB', (520,320), '#f0f4f6')
    draw = ImageDraw.Draw(preview)
    if len(tris):
        side = np.array([.8,0.,-.6]); up = np.array([-.24,.9165,-.32]); front = np.cross(side,up)
        xy = tris @ np.stack((side,up),axis=1)
        low = xy.min(axis=(0,1)); high = xy.max(axis=(0,1))
        scale = min(485/max(high[0]-low[0],1e-6),245/max(high[1]-low[1],1e-6))
        xy = (xy - (low+high)/2)*[scale,-scale]+[260,153]
        points = xy.round().astype(np.int32).tolist()
        order = np.argsort((tris @ front).mean(axis=1))
        normals = np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0]); norms=np.linalg.norm(normals,axis=1)
        shade = .72+.27*np.abs(normals@front)/np.maximum(norms,1e-8)
        for i in order:
            rgb = (34,170,144) if ids[i] in accept else (208,111,49) if ids[i] in review else (152,170,181)
            draw.polygon([tuple(p) for p in points[i]], fill=tuple(int(c*shade[i]) for c in rgb))
    draw.text((12,10), name[:80], fill='#102835')
    draw.text((12,293), f'{len(accept)} proposed faces | {len(review)} candidate faces for review', fill='#102835')
    preview.save(directory/'overview.jpg',quality=85)

    size = 16
    for start in range(0,len(checked),size):
        rows=checked[start:start+size]
        sheet = Image.new('RGB',(840,32+108*len(rows)),'white')
        d=ImageDraw.Draw(sheet)
        d.text((12,9),f'{name[:70]} | two axial mesh sections per candidate',fill='#102835')
        for row,(hole, views) in enumerate(rows):
            top=32+108*row
            ids_string=','.join(map(str,hole['face_ids']))
            d.text((10,top),f'{start+row+1}  solid {hole["solid_id"]}  faces {ids_string[:72]}',fill='#204352')
            color='#147660' if hole['class_id'] is not None else '#a84918'
            for i,(context,mask,depth,extent) in enumerate(views):
                x=10+i*415; pad=max(.7,depth*.12); sx=392/(depth+2*pad); sy=34/max(extent,.1)
                d.line((x,top+62,x+400,top+62),fill='#b9c8d1')
                for lines,ink,width in ((context,'#728591',1),(mask,color,2)):
                    for a,b in lines:
                        if min(a[0],b[0])<-pad or max(a[0],b[0])>depth+pad or max(abs(a[1]),abs(b[1]))>extent:
                            continue
                        d.line((x+(a[0]+pad)*sx,top+62-a[1]*sy,x+(b[0]+pad)*sx,top+62-b[1]*sy),fill=ink,width=width)
            if not views:
                d.text((12,top+37),'No usable axial cut for this candidate',fill=color)
        sheet.save(directory/f'sections_{start//size+1:02}.png')


def process(record, output, known):
    from src.holes.assembly import recognize_hole_assembly
    from src.parsing.step_parser import STEPParser

    sha=record['part_sha256']; path=Path(record['path'])
    evidence=output/'evidence'/sha
    result_path=output/'cases'/f'{sha}.json'
    if result_path.exists():
        return read_json(result_path)
    if known is not None:
        draft = read_json(known)
        if draft['part_sha256'] != sha:
            raise ValueError('Prior draft STEP hash differs')
        detail=dict(draft=draft, origin='prior_visual_review', candidates=[], source_draft=str(known))
        write_json(result_path,detail)
        return detail
    parsed=STEPParser(heal_topology=False).parse(path)
    if parsed.num_faces != record['num_faces']:
        raise ValueError('Canonical face count differs from inventory')
    mesh=list(triangles_by_face(parsed))
    holes,solids,owners=recognize_hole_assembly(parsed)
    by_solid={row['solid_id']:np.concatenate([mesh[i] for i in row['face_ids']])
              for row in solids if row['face_ids']}
    checked=[]; visited=set()
    for hole in holes:
        ids=hole['face_ids']; sid=hole['solid_id']
        if not ids or sid not in by_solid or set(ids)&visited or any(owners[i]!=sid for i in ids):
            continue
        visited.update(ids)
        checked.append(check_hole(hole,mesh,by_solid,record['shape_valid']))
    draw_visuals(evidence,record['filename'],mesh,checked)
    labels=[None]*parsed.num_faces; instances=[]; subtypes=[]; thread=[]
    for item,_ in checked:
        parent=item['class_id']; ids=item['face_ids']; sid=item['solid_id']
        if parent is None:
            continue
        for i in ids:
            labels[i]=parent
        instances.append(dict(instance_id=len(instances),class_id=parent,face_ids=ids,solid_id=sid))
        if item['subtype_id'] is not None:
            subtypes.append(dict(face_ids=ids,subtype_id=item['subtype_id'],solid_id=sid))
        if item['subtype_id']==10:
            thread.append(dict(face_ids=ids,solid_id=sid,scope='instance',status='modeled_internal_thread'))
    draft=dict(schema_version='brep-instance-annotation-v1',part_sha256=sha,part=record['filename'],num_faces=len(labels),
               semantic_labels=labels,instances=instances,hole_subtypes=subtypes,thread_truth=thread,
               ignored_face_ids=[],unlabeled_face_ids=[i for i,y in enumerate(labels) if y is None],
               annotation_complete=False,review_confirmed=False,annotation_status='human_draft_requires_review',
               assistant_visual_review=dict(label_source='rule_proposals_verified_by_automated_mesh_section_checks',
                                            evidence=str(evidence.resolve())))
    detail=dict(draft=draft,origin='automated_mesh_sections',candidates=[item for item,_ in checked],
                evidence=str(evidence.resolve()))
    write_json(result_path,detail)
    return detail


def write_index(output, report):
    """Link every inventory row to its existing visual evidence and draft."""
    rows = []
    for entry in report['files']:
        path = Path(entry['annotation_path'])
        evidence = Path(entry['evidence'])
        draft_url = quote(Path(os.path.relpath(path, output)).as_posix())
        links = [f'<a href="{draft_url}">草稿</a>']
        preview = ''
        if evidence.is_dir():
            relative = Path(os.path.relpath(evidence, output))
            url = quote((relative/'overview.jpg').as_posix())
            preview = f'<img loading="lazy" alt="STEP 三维概览" src="{url}">'
            links += [f'<a href="{quote((relative/p.name).as_posix())}">剖切 {i}</a>'
                      for i, p in enumerate(sorted(evidence.glob('sections_*.png')), 1)]
        else:
            relative = quote(Path(os.path.relpath(evidence, output)).as_posix())
            links.append(f'<a href="{relative}">原视觉草稿</a>')
            for name in read_json(path).get('assistant_visual_review', {}).get('evidence', []):
                candidate = ROOT/'outputs'/'visual_review'/name
                if candidate.is_file():
                    url = quote(Path(os.path.relpath(candidate, output)).as_posix())
                    links.append(f'<a href="{url}">{escape(candidate.name)}</a>')
        if entry.get('visual_spot_check'):
            spot = Path(entry['visual_spot_check'])/'sections_01.png'
            url = quote(Path(os.path.relpath(spot, output)).as_posix())
            links.append(f'<a href="{url}">补标剖切</a>')
        for directory in entry.get('reviewed_visual_evidence', []):
            for sheet in sorted(Path(directory).glob('sections_*.png')):
                url = quote(Path(os.path.relpath(sheet, output)).as_posix())
                links.append(f'<a href="{url}">视觉复核 {escape(sheet.stem[-2:])}</a>')
        status = '剖切校验草稿' if entry['instances'] else '待人工查看'
        if entry['origin'] == 'prior_visual_review':
            status = '已有视觉复核草稿'
        if not entry['shape_valid']:
            status = '拓扑异常待复核'
        if entry.get('provisional_faces'):
            status += f' · 试标 {entry["provisional_faces"]} 面'
        duplicate = ' · 完全重复' if entry['byte_duplicate'] else ''
        title = escape(entry['part'])
        search = escape(str(entry['path']).lower(), quote=True)
        rows.append(f'<article data-search="{search}"><h2>{title}</h2>{preview}'
                    f'<p>{status}{duplicate} · {entry["instances"]} 个实例 · 待标 {entry["pending_faces"]} 面</p>'
                    f'<div>{" ".join(links)}</div></article>')
    for row in report['failures']:
        name = escape(row['part'])
        rows.append(f'<article data-search="{name.lower()}"><h2>{name}</h2><p>{escape(row["reason"])}</p></article>')
    content = ''.join(rows)
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>实际零件标注草稿</title>
<style>body{{font:15px system-ui,sans-serif;background:#f1f5f6;color:#152e3a;margin:30px auto;max-width:1360px;padding:0 18px}}
h1{{font-size:26px}}h2{{font-size:15px;overflow-wrap:anywhere}}input{{padding:8px;min-width:220px}}
main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px;margin-top:16px}}
article{{min-width:0;background:white;border:1px solid #cedce3;border-radius:7px;padding:14px}}
img{{width:100%;height:160px;object-fit:contain}}a{{color:#096759;display:inline-block;margin:0 8px 4px 0}}[hidden]{{display:none}}</style>
<h1>实际零件标注草稿</h1><p>{report['processed_files']} / {report['inventoried_files']} 个 STEP 已处理，
{report['unique_files']} 份独立草稿。剖切校验草稿需人工复核。</p>
<label>搜索文件名或目录 <input id="query" type="search"></label><main>{content}</main>
<script>document.getElementById('query').addEventListener('input',event=>{{
const query=event.target.value.trim().toLowerCase();
for(const row of document.querySelectorAll('article'))row.hidden=!row.dataset.search.includes(query);
}});</script></html>'''
    (output/'index.html').write_text(page, encoding='utf-8')


def complete_box_stock(output, report, records):
    """Fill six remaining outer planes only when they support an orthogonal box."""
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.TopAbs import TopAbs_VERTEX
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopoDS import topods
    from src.parsing.step_parser import STEPParser

    by_sha = {row['part_sha256']: row for row in records}
    completed = set()
    for entry in report['files']:
        sha = entry['part_sha256']
        record = by_sha[sha]
        if (sha in completed or entry['pending_faces'] != 6 or record['num_solids'] != 1 or
                not record['shape_valid'] or entry['origin'] != 'automated_mesh_sections'):
            continue
        path = Path(entry['annotation_path'])
        draft = read_json(path)
        ids = draft['unlabeled_face_ids']
        if draft['review_confirmed'] or len(ids) != 6 or draft['ignored_face_ids']:
            continue
        part = STEPParser(heal_topology=False).parse(record['path'])
        if any(part.face_analytical_info[i]['type_id'] != 0 for i in ids):
            continue
        normals = part.face_normals[ids]
        gram = normals @ normals.T
        if not (np.all((abs(gram)<1e-6) | (abs(abs(gram)-1)<1e-6)) and
                np.all(np.sum(gram < -1+1e-6, axis=1) == 1) and
                not np.any((gram > 1-1e-6) & ~np.eye(6,dtype=bool))):
            continue
        vertices = []
        explorer = TopExp_Explorer(part.shape, TopAbs_VERTEX)
        while explorer.More():
            vertices.append(BRep_Tool.Pnt(topods.Vertex(explorer.Current())).Coord())
            explorer.Next()
        if not vertices:
            continue
        projected = np.asarray(vertices) @ normals.T
        planes = np.sum(part.face_centroids[ids]*normals, axis=1)
        tolerance = max(1e-6,part.characteristic_scale*1e-6)
        if not np.allclose(projected.max(axis=0), planes, atol=tolerance, rtol=0):
            continue
        triangles = np.concatenate(list(triangles_by_face(part)))
        if len(triangles) == 0 or np.any((triangles @ normals.T).max(axis=(0,1)) > planes+tolerance):
            continue
        for i in ids:
            draft['semantic_labels'][i] = 24
        draft.update(annotation_complete=True,unlabeled_face_ids=[])
        draft['assistant_visual_review']['stock_face_ids'] = ids
        draft['assistant_visual_review']['stock_basis'] = 'Six outward orthogonal global support planes'
        write_json(path,draft)
        completed.add(sha)
    for entry in report['files']:
        if entry['part_sha256'] in completed:
            entry['pending_faces'] = 0
    report['completed_box_stock'] = report.get('completed_box_stock', 0) + len(completed)
    return report


def main():
    from scripts.prepare_industrial import file_hash

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, default=ROOT/'outputs/industrial/manifest.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--limit',type=int,help='Process a small subset for validation')
    parser.add_argument('--index-only',action='store_true',help='Rebuild the visual index from an existing summary')
    parser.add_argument('--complete-box-stock',action='store_true',help='Check six remaining stock planes per single-solid draft')
    args=parser.parse_args()
    output=args.output.resolve()
    if args.index_only:
        write_index(output, read_json(output/'summary.json'))
        return
    inventory=read_json(args.inventory)
    sources=[Path(p) for p in inventory['sources']]
    records=inventory['records']; paths={str(Path(r['path']).resolve()):r for r in records}
    observed={str(path.resolve()) for source in sources for path in source.rglob('*') if path.suffix.lower() in ('.step','.stp') and path.is_file()}
    if observed != paths.keys() or any(file_hash(path)!=paths[path]['part_sha256'] for path in observed):
        raise ValueError('Source STEP set changed. Refresh the industrial inventory before labeling.')
    if args.complete_box_stock and (output/'summary.json').is_file():
        report=complete_box_stock(output,read_json(output/'summary.json'),records)
        write_json(output/'summary.json',report)
        write_index(output,report)
        return
    by_hash=defaultdict(list)
    for item in records:
        by_hash[item['part_sha256']].append(item)
    known={}
    for folder in ('industrial','industrial_difficult','industrial_confirmed'):
        for p in sorted((ROOT/'outputs'/folder/'annotations').glob('*.json')):
            draft=read_json(p)
            if draft.get('instances') and (draft['part_sha256'] not in known or draft.get('review_confirmed')):
                known[draft['part_sha256']]=p
    groups=list(by_hash.values())
    if args.limit is not None:
        groups=groups[:args.limit]
    else:
        groups.sort(key=lambda items: items[0]['num_faces'],reverse=True)
    failures=[]; results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(process,items[0],output,known.get(items[0]['part_sha256'])):items for items in groups}
        for i,future in enumerate(as_completed(futures),1):
            items=futures[future]
            try:
                result=future.result()
            except Exception as error:
                failures.extend(dict(part=item['filename'],path=item['path'],reason=str(error)) for item in items)
                print(f'{items[0]["filename"]}: {error}',flush=True)
                continue
            results.append((items,result))
            if i%10==0 or i==len(groups):
                print(f'{i}/{len(groups)} unique STEP files processed',flush=True)
    selected=[]; files=[]
    for items,result in sorted(results,key=lambda pair:pair[0][0]['path']):
        primary=items[0]
        draft=result['draft']; sha=primary['part_sha256']
        target=output/'annotations'/f'{sha}.json'
        if not target.exists():
            write_json(target,draft)
        else:
            draft=read_json(target)
        selected.append(dict(primary,annotation_split='dev',annotation_path=str(target),
                             original_reserved_split=primary.get('family_reserved_split'),
                             selection_reason='visual_draft_review_only'))
        for index,item in enumerate(items):
            files.append(dict(part=item['filename'],path=item['path'],part_sha256=sha,origin=result['origin'],
                byte_duplicate=bool(index),instances=len(draft['instances']),pending_faces=len(draft['unlabeled_face_ids']),
                unresolved_candidates=sum(row['class_id'] is None for row in result['candidates']),
                shape_valid=item['shape_valid'],annotation_path=str(target),evidence=result.get('evidence',result.get('source_draft'))))
    write_json(output/'manifest.json',dict(schema_version=1,sources=[str(s) for s in sources],selected=selected,
                                          source='assistant_visual_drafts',formal_evaluation_eligible=False))
    report=dict(files=files,failures=failures,unique_files=len(results),
                inventoried_files=len(records),processed_files=len(files))
    if args.complete_box_stock:
        report=complete_box_stock(output,report,records)
    write_json(output/'summary.json',report)
    write_index(output,report)
    if failures:
        raise SystemExit(2)


if __name__=='__main__':
    main()
