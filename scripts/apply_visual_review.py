"""Apply visually checked face groups over background placeholders only."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.prepare_industrial import file_hash
from scripts.prepare_visual_drafts import read_json, write_index, write_json


def apply_groups(library, decisions):
    from src.inference import normalize_ground_truth
    from src.instances.annotation_review import step_face_owners

    manifest=read_json(library/'manifest.json')
    library_rows={row['part_sha256']:row for row in manifest['selected']}
    summary=read_json(library/'summary.json')
    by_part=defaultdict(list)
    for item in decisions:
        by_part[item['part_sha256']].append(item)
    changes={}
    report=[]
    for sha,groups in by_part.items():
        selected=library_rows[sha]
        path=Path(selected['annotation_path']).resolve()
        if not path.is_relative_to(library/'annotations') or file_hash(selected['path'])!=sha:
            raise ValueError('Review data no longer matches the selected STEP')
        original=file_hash(path)
        data=read_json(path)
        if data['part_sha256']!=sha or data['review_confirmed']:
            raise ValueError('Review target has changed or is already confirmed')
        owners=step_face_owners(selected['path'],data['num_faces'])
        sources=data['provisional_face_sources']
        remaining=set(sources.get('background_placeholder',[]))
        corrected=[]
        next_id=max((i['instance_id'] for i in data['instances']),default=-1)+1
        evidence=set()
        for group in groups:
            ids=sorted(group['face_ids'])
            if not ids or len(set(ids))!=len(ids) or not set(ids)<=remaining:
                raise ValueError(f'{selected["filename"]}: proposed faces overlap a prior annotation')
            owner=group['solid_id']
            if owner is None or any(owners[i]!=owner or data['semantic_labels'][i]!=24 for i in ids):
                raise ValueError(f'{selected["filename"]}: face ownership or original class changed')
            category=group['class_id']
            data['instances'].append(dict(instance_id=next_id,class_id=category,face_ids=ids,solid_id=owner))
            if group.get('subtype_id') is not None:
                data.setdefault('hole_subtypes',[]).append(dict(subtype_id=group['subtype_id'],face_ids=ids,solid_id=owner))
            for i in ids:
                data['semantic_labels'][i]=category
            remaining.difference_update(ids)
            corrected.extend(ids)
            evidence.add(str(Path(group['evidence']).resolve()))
            next_id+=1
        if remaining:
            sources['background_placeholder']=sorted(remaining)
        else:
            sources.pop('background_placeholder',None)
        sources['visual_mesh_review']=sorted(set(sources.get('visual_mesh_review',[]))|set(corrected))
        checked=normalize_ground_truth(data,data['num_faces'],sha,owners)
        assert checked['complete'] and not checked['review_confirmed']
        changes[path]=(original,data)
        report.append(dict(part=selected['filename'],part_sha256=sha,added_instances=len(groups),
                           corrected_faces=len(corrected),instances=len(checked['instances']),evidence=sorted(evidence),
                           groups=groups))
    if any(file_hash(p)!=original for p,(original,_) in changes.items()):
        raise ValueError('A draft changed during review; no files were replaced')
    archive=library/'completion_history'/f'visual-{datetime.now():%Y%m%d-%H%M%S}.zip'
    archive.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(archive,'x',compression=ZIP_DEFLATED) as backup:
        backup.write(library/'summary.json','summary.json')
        for path in changes:
            backup.write(path,path.relative_to(library).as_posix())
    for path,(original,draft) in changes.items():
        if file_hash(path)!=original:
            raise ValueError(f'Draft changed during write: {path.name}; originals are in {archive}')
        write_json(path,draft)
    reviewed={item['part_sha256']:item for item in report}
    for row in summary['files']:
        result=reviewed.get(row['part_sha256'])
        if result:
            row['instances']=result['instances']
            row['reviewed_visual_evidence']=sorted(set(row.get('reviewed_visual_evidence',[]))|set(result['evidence']))
    stats=dict(parts=len(report),instances_added=sum(row['added_instances'] for row in report),
               corrected_faces=sum(row['corrected_faces'] for row in report),backup=str(archive),reviewed=report)
    write_json(library/'summary.json',summary)
    write_json(library/'visual_review_results.json',stats)
    write_index(library,summary)
    return stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--decisions',type=Path,required=True,help='Explicitly selected, visually checked face groups')
    args=parser.parse_args()
    result=apply_groups(args.library.resolve(),read_json(args.decisions))
    print({key:value for key,value in result.items() if key!='reviewed'})


if __name__=='__main__':
    main()
