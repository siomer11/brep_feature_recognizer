"""Find polygonal apertures and render their canonical face sets for visual review."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_industrial import file_hash
from scripts.prepare_visual_drafts import draw_visuals, read_json, section, triangles_by_face, write_json

THROUGH_CLASS = {3: 2, 4: 3, 6: 4}
BLIND_CLASS = {3: 13, 4: 14, 6: 15}


def polygon_openings(part, owners, available):
    from OCC.Core.BRepTools import breptools
    from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_WIRE
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopTools import TopTools_IndexedMapOfShape

    edges = TopTools_IndexedMapOfShape()
    for edge in part.edges:
        edges.Add(edge)
    cuts = defaultdict(list)
    for i, face in enumerate(part.faces):
        if (owners[i] is None or part.face_analytical_info[i]['type_id'] != 0
                or part.loop_spectrum_features[i,2] < .5):
            continue
        normal = part.face_normals[i]
        adjacent = {edge: other for other, edge in part.face_adj_list[i]
                    if owners[other]==owners[i] and other in available}
        wires = TopExp_Explorer(face, TopAbs_WIRE)
        outer = breptools.OuterWire(face)
        if outer.IsNull():
            continue
        while wires.More():
            wire = wires.Current()
            wires.Next()
            if wire.IsSame(outer):
                continue
            edge_ids = []
            loop = TopExp_Explorer(wire, TopAbs_EDGE)
            while loop.More():
                edge_ids.append(edges.FindIndex(loop.Current())-1)
                loop.Next()
            if len(edge_ids) not in THROUGH_CLASS or not all(e in adjacent for e in edge_ids):
                continue
            if any(part.edge_info_list[e]['curve_type_id'] != 0 for e in edge_ids):
                continue
            sides = tuple(sorted(adjacent[e] for e in edge_ids))
            if len(set(sides)) != len(sides) or any(part.face_analytical_info[j]['type_id']!=0 for j in sides):
                continue
            walls = part.face_normals[list(sides)]
            if np.any(np.abs(walls@normal) > .002):
                continue
            if len(sides)==4:
                angles=np.abs(walls@walls.T)
                if not np.all((angles<.002) | (angles>.998)):
                    continue
            center = np.mean([part.edge_info_list[e]['mid_xyz'] for e in edge_ids],axis=0)
            cuts[sides].append((i, center))
    return cuts


def inspect_part(record, output):
    from src.holes.solids import partition_solids
    from src.parsing.step_parser import STEPParser

    sha=record['part_sha256']
    target=Path(record['annotation_path'])
    draft=read_json(target)
    available=set(draft.get('provisional_face_sources',{}).get('background_placeholder',[]))
    if len(available)<3 or draft['review_confirmed']:
        return []
    if draft['part_sha256']!=sha or file_hash(record['path'])!=sha:
        raise ValueError(f'{record["filename"]}: source SHA changed')
    parsed=STEPParser(heal_topology=False).parse(record['path'])
    if parsed.num_faces != draft['num_faces']:
        raise ValueError('Face count changed')
    regions,owners=partition_solids(parsed)
    cuts=polygon_openings(parsed,owners,available)
    solids={region.solid_id:region for region in regions}
    if not cuts:
        return []
    mesh=list(triangles_by_face(parsed))
    proposals=[]
    occupied=set()
    for sides, rims in cuts.items():
        if occupied.intersection(sides) or len(rims) not in (1,2):
            continue
        i,center=rims[0]; axis=-parsed.face_normals[i]
        sid=owners[i]
        mask=list(sides)
        if len(rims)==2:
            j,end=rims[1]
            category=THROUGH_CLASS[len(sides)]
            if parsed.face_normals[i]@parsed.face_normals[j]>-.999:
                continue
        else:
            floors=set.intersection(*[{n for n,_ in parsed.face_adj_list[wall]
                                       if n in available and owners[n]==sid and parsed.face_analytical_info[n]['type_id']==0}
                                      for wall in sides])
            floors=[f for f in floors if parsed.face_normals[f]@parsed.face_normals[i]>.998 and
                    {n for n,_ in parsed.face_adj_list[f]}==set(sides)]
            if len(floors)!=1 or floors[0] in occupied:
                continue
            j=floors[0]; end=parsed.face_centroids[j]
            category=BLIND_CLASS[len(sides)]
            mask.append(j)
        delta=end-center
        depth=float(delta@axis)
        epsilon=max(parsed.characteristic_scale*1e-6, 1e-5)
        if depth<=4*epsilon or np.linalg.norm(delta-depth*axis)>max(10*epsilon,depth*.003):
            continue
        region=solids[sid]
        if any(region.contains(center+t*axis,epsilon*.1) for t in np.linspace(-epsilon,depth-epsilon,7)):
            continue
        if region.contains(center+(depth+epsilon)*axis,epsilon*.1)!=(len(rims)==1):
            continue
        if any(not len(mesh[k]) for k in mask):
            continue
        selected=np.concatenate([mesh[k] for k in mask])
        context=np.concatenate([mesh[k] for k in region.face_ids])
        offsets=selected-center
        extent=float(np.linalg.norm(offsets-(offsets@axis)[...,None]*axis,axis=-1).max())*1.25
        views=[(section(context,center,axis,a),section(selected,center,axis,a),depth,extent) for a in (.42,1.41)]
        if not all(len(cut) and cut[:,:,1].min()<0<cut[:,:,1].max() for _,cut,_,_ in views):
            continue
        proposal=dict(face_ids=sorted(mask),solid_id=sid,class_id=category,support_faces=[i,j],depth_mm=depth)
        proposals.append((proposal,views))
        occupied.update(mask)
    if proposals:
        path=output/sha[:16]
        draw_visuals(path,record['filename'],mesh,proposals)
        return [dict(proposal,part=record['filename'],part_sha256=sha,evidence=str(path)) for proposal,_ in proposals]
    return []


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--parts',nargs='+')
    args=parser.parse_args()
    records=[record for record in read_json(args.library/'manifest.json')['selected']
             if record['shape_valid'] and record['surface_types'].get('0',0)>=5 and
             (not args.parts or record['filename'] in args.parts)]
    records.sort(key=lambda row: row['num_faces'],reverse=True)
    proposals=[]
    errors=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(inspect_part,record,args.output.resolve()):record for record in records}
        for count,future in enumerate(as_completed(futures),1):
            try:
                proposals.extend(future.result())
            except Exception as error:
                errors.append(dict(part=futures[future]['filename'],reason=str(error)))
            if count%50==0 or count==len(futures):
                print(f'{count}/{len(futures)} STEP files assessed, {len(proposals)} polygon candidates',flush=True)
    write_json(args.output/'polygon_proposals.json',dict(proposals=proposals,errors=errors,inspected=len(records)))


if __name__=='__main__':
    main()
