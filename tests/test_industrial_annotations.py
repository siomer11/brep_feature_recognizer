import copy
import hashlib
import json
from pathlib import Path
import pytest
from scripts.import_annotations import convert_annotation_to_labels, import_annotations
from scripts.prepare_industrial import assign_families, prepare_difficult_cases, select_candidates


def test_provisional_face_sources_survive_a_complete_draft():
    from src.inference import normalize_ground_truth

    draft = dict(semantic_labels=[1, 24], instances=[dict(class_id=1, face_ids=[0])],
                 review_confirmed=False, provisional_face_sources={'background_placeholder': [1]})
    result = normalize_ground_truth(draft, 2, 'example')
    assert result['provisional_face_sources'] == {'background_placeholder': [1]}
    assert result['complete'] and not result['review_confirmed']
    with pytest.raises(ValueError, match='Provisional faces require explicit review'):
        normalize_ground_truth(dict(draft, part_sha256='example', review_confirmed=True), 2, 'example')
    draft['provisional_face_sources']['exterior_stock_guess'] = [1]
    with pytest.raises(ValueError, match='unique, labelled faces'):
        normalize_ground_truth(draft, 2, 'example')


def test_saving_a_draft_keeps_old_trial_sources_until_edit_or_explicit_review():
    from src.instances.annotation_review import preserve_provisional_sources

    old = {'semantic_labels': [24, 24, 24],
           'provisional_face_sources': {'background_placeholder': [0, 1], 'visual_mesh_review': [2]}}
    submitted = {'semantic_labels': [24, 1, 24],
                 'provisional_face_sources': {'exterior_stock_guess': [2]}}
    repaired = preserve_provisional_sources(old, submitted, [0])
    assert repaired['provisional_face_sources'] == {'visual_mesh_review': [2]}
    assert submitted['provisional_face_sources'] == {'exterior_stock_guess': [2]}
    assert preserve_provisional_sources(old, {'semantic_labels': [24, 24, 24]}) == old
    with pytest.raises(ValueError, match='nonempty, unique'):
        preserve_provisional_sources(old, submitted, [0, 0])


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
                          ({'provisional_face_sources':{'background_placeholder':[1]}}, 'Provisional faces'),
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


def test_review_extensions_round_trip_and_require_human_owner(tmp_path):
    from src.inference import normalize_ground_truth
    from src.holes.crosswalk import HOLE_UNCONFIRMED_ID
    from src.utils.taxonomy import FeatureType

    step = tmp_path / 'part.step'
    step.write_bytes(b'fixture')
    digest = hashlib.sha256(step.read_bytes()).hexdigest()
    annotation = dict(annotation_complete=True, review_confirmed=True, part_sha256=digest,
        semantic_labels=[1, 1, 24, 24], instances=[dict(class_id=1, face_ids=[0, 1])],
        hole_subtypes=[dict(face_ids=[1, 0], subtype_id=int(FeatureType.THROUGH_HOLE), source='human_draft')],
        thread_truth=[dict(face_ids=[0, 1], scope='instance', status='coaxial_fastener_clearance'),
                      dict(face_ids=[2, 3], scope='solid', status='modeled_external_thread')],
        confirmed_exterior_fastener_face_ids=[3, 2])
    owners = [0, 0, 1, 1]
    draft = normalize_ground_truth(annotation, 4, digest, owners)
    assert draft['review_confirmed'] and draft['hole_subtypes'][0]['source'] == 'human_draft'
    assert draft['thread_truth'][1]['solid_id'] == 1
    assert draft['confirmed_exterior_fastener_face_ids'] == [2, 3]
    labels = convert_annotation_to_labels(annotation, step, 4, owners=owners)
    assert labels['hole_subtypes'][0] == dict(face_ids=[0, 1], subtype_id=0, source='human_reviewed', solid_id=0)
    assert [row['source'] for row in labels['thread_truth']] == ['human_reviewed'] * 2
    assert labels['confirmed_exterior_fastener_face_ids'] == [2, 3]
    assert normalize_ground_truth(labels, 4, digest, owners)['review_confirmed']
    with pytest.raises(ValueError, match='solid owner'):
        convert_annotation_to_labels(annotation, step, 4, owners=[0, 1, 1, 1])
    with pytest.raises(ValueError, match='solid owner'):
        convert_annotation_to_labels(annotation, step, 4, owners=[0, 0, 1, 2])
    with pytest.raises(ValueError, match='explicit human review'):
        convert_annotation_to_labels(dict(annotation, review_confirmed=False), step, 4)
    with pytest.raises(ValueError, match='compatible instance'):
        convert_annotation_to_labels(dict(annotation, hole_subtypes=[dict(face_ids=[0],
            subtype_id=HOLE_UNCONFIRMED_ID)]), step, 4, owners=owners)
    with pytest.raises(ValueError, match='compatible instance'):
        convert_annotation_to_labels(dict(annotation, hole_subtypes=[dict(face_ids=[0, 1],
            subtype_id=int(FeatureType.CONICAL_BLIND_HOLE))]), step, 4, owners=owners)
    with pytest.raises(ValueError, match='provenance'):
        convert_annotation_to_labels(dict(annotation, hole_subtypes=[dict(face_ids=[0, 1],
            subtype_id=HOLE_UNCONFIRMED_ID, source='geometry_pseudo')]), step, 4, owners=owners)
    with pytest.raises(ValueError, match='overlap a confirmed hole'):
        convert_annotation_to_labels(dict(annotation, confirmed_exterior_fastener_face_ids=[0]),
                                     step, 4, owners=owners)
    repeated_patch = dict(face_ids=[3], scope='solid', status='modeled_external_thread')
    with pytest.raises(ValueError, match='disjoint canonical face IDs'):
        convert_annotation_to_labels(dict(annotation, thread_truth=[*annotation['thread_truth'], repeated_patch]),
                                     step, 4, owners=owners)


def test_initial_difficult_intake_is_deterministic_and_keeps_locked_manifest(tmp_path):
    source = tmp_path / 'Hole'
    source.mkdir()
    cases = [('71', 'used_locked_family', 4, {}), ('54', 'b', 2, {}), ('364', 'c', 1, {}),
             ('assembly', 'd', 3, {}), ('cone', 'e', 1, {'1': 3, '2': 4}),
             ('cylinder', 'f', 1, {'1': 6}), ('locked', 'g', 1, {'1': 9}),
             ('replacement', 'h', 1, {})]
    records = []
    for name, family, solids, surfaces in cases:
        path = source / f'{name}.step'
        payload = name.encode()
        path.write_bytes(payload)
        records.append(dict(source='Hole', filename=path.name, path=str(path), part_sha256=hashlib.sha256(payload).hexdigest(),
                            shape_valid=True, num_faces=10, num_solids=solids, surface_types=surfaces, family_id=family))
    locked = [dict(records[i], annotation_split='test') for i in (0, 6)]
    manifest = tmp_path / 'base.json'
    manifest.write_text(json.dumps(dict(records=records, selected=locked, sources=[str(source)])))
    original = manifest.read_bytes()
    output = tmp_path / 'difficult'
    first = prepare_difficult_cases(manifest, output)
    assert [row['filename'] for row in first['selected']] == [f'{row[0]}.step' for row in cases[:6]]
    assert first['locked_family_audit']['conflicts'] == locked[:1]
    assert [row['family_id'] for row in first['locked_family_audit']['replacement_proposals']] == ['h']
    draft = Path(first['selected'][0]['annotation_path'])
    document = json.loads(draft.read_text())
    assert not document['review_confirmed'] and not document['annotation_complete']
    draft.write_text(json.dumps(dict(document, note='Keep this draft')))
    assert prepare_difficult_cases(manifest, output) == first
    assert json.loads(draft.read_text())['note'] == 'Keep this draft'
    assert manifest.read_bytes() == original


def test_import_rejects_train_test_family_leakage_before_export(tmp_path):
    intake = tmp_path / 'intake.json'
    rows = [dict(annotation_split=split, family_id='shared', part_sha256=split) for split in ('train', 'test')]
    intake.write_text(json.dumps({'selected': rows}))
    output = tmp_path / 'outputs'
    with pytest.raises(ValueError, match='family_id leakage'):
        import_annotations(intake, tmp_path, output, confirm_family_splits=True)
    assert not output.exists()


def test_review_only_intake_cannot_export_scored_data(tmp_path):
    intake = tmp_path / 'draft-only.json'
    intake.write_text(json.dumps({'formal_evaluation_eligible': False, 'selected': []}))
    output = tmp_path / 'exports'
    with pytest.raises(ValueError, match='for draft review only'):
        import_annotations(intake, tmp_path, output, confirm_family_splits=True)
    assert not output.exists()
    audit = import_annotations(intake, tmp_path, output)
    assert not audit['ready'] and not any(audit['splits'].values())


def test_scored_cohort_requires_confirmation_even_for_complete_legacy_labels(tmp_path, monkeypatch):
    import scripts.import_annotations as importer

    step = tmp_path / 'part.step'
    step.write_bytes(b'canonical')
    digest = hashlib.sha256(step.read_bytes()).hexdigest()
    annotation = dict(annotation_complete=True, part_sha256=digest, semantic_labels=[24], instances=[])
    labels_path = tmp_path / 'Hole_part.json'
    labels_path.write_text(json.dumps(annotation))
    intake = tmp_path / 'intake.json'
    intake.write_text(json.dumps({'selected': [dict(source='Hole', filename=step.name, path=str(step),
        annotation_split='test', family_id='held-out', part_sha256=digest, num_faces=1)]}))

    output = tmp_path / 'scored'
    result = import_annotations(intake, tmp_path, output, confirm_family_splits=True)
    assert not result['ready'] and not result['splits']['test']
    assert 'explicit human review' in result['excluded'][0]['reason']
    assert not list((output / 'labels').iterdir())

    monkeypatch.setattr(importer, 'step_face_owners', lambda _step, _count: [0])
    labels_path.write_text(json.dumps(dict(annotation, review_confirmed=True)))
    result = import_annotations(intake, tmp_path, output, confirm_family_splits=True)
    assert result['ready'] and len(result['splits']['test']) == 1
    exported = json.loads(Path(result['splits']['test'][0]['label_path']).read_text(encoding='utf-8'))
    assert exported['review_confirmed'] and exported['part_sha256'] == digest
