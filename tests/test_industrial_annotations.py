import copy
import hashlib
import pytest
from scripts.import_annotations import convert_annotation_to_labels
from scripts.prepare_industrial import assign_families, select_candidates


def test_human_annotations_require_complete_matching_nonoverlapping_truth(tmp_path):
    step = tmp_path / 'part.step'
    step.write_bytes(b'fixture')
    annotation = dict(annotation_complete=True, part_sha256=hashlib.sha256(b'fixture').hexdigest(),
        semantic_labels=[1,24,1], instances=[dict(class_id=1,face_ids=[0,2])])
    result = convert_annotation_to_labels(annotation,step,3)
    assert result['inst'] == [[1,0,1],[0,0,0],[1,0,1]]
    for update, error in [({'annotation_complete':False}, 'not marked'),
                          ({'part_sha256':'wrong'}, 'SHA256'),
                          ({'ignored_face_ids':[0]}, 'Ignored'),
                          ({'semantic_labels':[None,24,1]}, 'confirmed'),
                          ({'instances':[]}, 'exactly one')]:
        invalid = copy.deepcopy(annotation)
        invalid.update(update)
        with pytest.raises(ValueError,match=error):
            convert_annotation_to_labels(invalid,step,3)


def test_family_variants_never_cross_candidate_splits():
    records=[]
    for i in range(40):
        records.append(dict(filename=f'{i}.step',path=str(i),part_sha256=str(i),source='Hole' if i%2 else 'Jixia',
            geometric_family_candidate=str(i//2),num_faces=i+1,shape_valid=True,duplicate_of=None))
    assign_families(records)
    selected=select_candidates(records)
    dev={r['family_id'] for r in selected if r['annotation_split']=='dev'}
    test={r['family_id'] for r in selected if r['annotation_split']=='test'}
    assert not dev.intersection(test)
    assert len(selected)==20  # only 20 unique candidate families available
