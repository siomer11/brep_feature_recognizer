"""Compare the rule-based hole proposals to individual CAD operations."""
import csv
import json
from scripts.generate_vacuum_plate import OUT, NAME, write_json
from src.inference import create_inference_engine

def compare():
    data=json.loads((OUT/'features.json').read_text('utf8'))
    result=create_inference_engine(None,'cpu','hole').infer_part(OUT/data['step'])
    assert data['sha256']==result['part_sha256'] and data['face_count']==result['num_faces']
    proposals=[]
    for inst in result['instances']:
        ids=inst['face_ids']
        owners=sorted(set(data['face_to_operation'][i] for i in ids))
        proposals.append(dict(id=inst['instance_id'],prediction=inst['class_cn'],face_ids=ids,
                              cad_operations=owners,exact_face_set=len(owners)==1 and
                              sorted(ids)==data['features'][owners[0]]['face_ids']))
    web=json.loads((OUT/'recognition_smoke.json').read_text('utf8'))['results'][0]
    assert web['sha256']==result['part_sha256'] and web['predicted_hole_instances']==len(proposals)
    write_json(OUT/'hole_predictions.json',dict(mode=result['taxonomy_id'],sha256=data['sha256'],predictions=proposals))
    with (OUT/'hole_comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['CAD编号','区域','CAD几何特征','孔模式候选编号','孔模式预测','候选与该操作面集完全一致','CAD面ID'])
        for f in data['features'][1:]:
            found=[p for p in proposals if f['feature_id'] in p['cad_operations']]
            writer.writerow([f['feature_id'],f['parameters']['zone'],f['kind'],' / '.join(str(p['id']) for p in found),
                             ' / '.join(p['prediction'] for p in found) or '无重叠候选',
                             '是' if any(p['exact_face_set'] for p in found) else '否' if found else '',
                             ' '.join(map(str,f['face_ids']))])
    print(len(proposals),sum(p['exact_face_set'] for p in proposals))

if __name__=='__main__':
    compare()
