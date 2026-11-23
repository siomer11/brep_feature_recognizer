from pathlib import Path
from dataclasses import replace

import pytest
import torch

from src.holes.evidence import HOLE_EVIDENCE_VERSION
from src.inference import InferenceEngine
from src.instances.model import InstanceRecognizer


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def assembly(tmp_path):
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCC.Core.TopoDS import TopoDS_Compound
    from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
    from src.dataset.step_generator import ParametricHoleSTEPGenerator

    builder, shape = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(shape)
    for height in (0., 10.):
        axis = gp_Ax2(gp_Pnt(0, 0, height), gp_Dir(0, 0, 1))
        builder.Add(shape, BRepPrimAPI_MakeCylinder(axis, 3, 5).Shape())
    path = tmp_path / 'assembly.step'
    ParametricHoleSTEPGenerator.save_step(shape, path)
    return path


@pytest.fixture
def engine(tmp_path):
    torch.manual_seed(22)
    model = InstanceRecognizer(variant='unified', num_queries=3, decoder_layers=1,
                               backbone_kwargs=dict(token_dim=64, gat_layers=1, tf_layers=1))
    path = tmp_path / 'unified.pt'
    torch.save(dict(model_config=model.config, model_state_dict=model.state_dict(),
                    hole_evidence_version=HOLE_EVIDENCE_VERSION,
                    hole_subtype_supervision=dict(trained_class_ids=[0, 10], matched_training_instances=2),
                    hole_subtype_calibration=dict(status='validated', source_split='val', validation_domain='primary',
                                                  trusted_support_by_class={'0': 1, '10': 1},
                                                  true_positives_by_class={'0': 1, '10': 1}, validation_macro_f1=1.),
                    thresholds=dict(score_threshold=.5, mask_threshold=.5, subtype_threshold=.5)), path)
    return InferenceEngine(path, device='cpu', model_variant='unified')


def test_single_solid_matches_whole_exactly(engine):
    path = ROOT / 'data/synthetic_steps/part_000.step'
    prepared = engine.prepare_part(path, diagnostics=True)
    whole = engine.infer_part(path, diagnostics=True, prepared=prepared)
    solid = engine.infer_part(path, diagnostics=True, prepared=prepared, assembly_scope='solid', direct_local_graph=True)
    for key in ('per_face', 'instances', 'diagnostics'):
        assert whole[key] == solid[key]
    assert solid['per_solid'] == [dict(solid_id=0, face_count=whole['num_faces'],
                                      emitted_instances=len(whole['instances']), query_capacity=3)]
    assert solid['unassigned_face_ids'] == []
    assert solid['graph_origin'] == 'full'


def test_native_local_matches_induced_with_canonical_geometry(engine, assembly):
    full = engine.prepare_part(assembly, diagnostics=True)
    native = engine.prepare_part(assembly, diagnostics=True, direct_local_graph=True, fast_face_preprocessing=True)
    assert full.aag is not None and native.aag is None
    assert full.prep.parsed.num_faces == native.prep.parsed.num_faces == 6
    whole = engine.infer_part(assembly, diagnostics=True, prepared=full)
    assert any(whole['per_face'][i]['solid_id'] != whole['per_face'][j]['solid_id']
               for i, j in whole['diagnostics']['geometric_edges'])
    induced = engine.infer_part(assembly, diagnostics=True, prepared=full, assembly_scope='solid')
    direct = engine.infer_part(assembly, diagnostics=True, prepared=native, assembly_scope='solid', include_mesh=True)
    direct_plain = engine.infer_part(assembly, assembly_scope='solid', direct_local_graph=True,
                                     fast_face_preprocessing=True)
    projected = engine.infer_part(assembly, diagnostics=True, prepared=full, assembly_scope='solid', direct_local_graph=True)
    from_local_to_whole = engine.infer_part(assembly, diagnostics=True, prepared=native, assembly_scope='whole')
    assert whole['diagnostics'] == from_local_to_whole['diagnostics']
    for key in ('per_face', 'instances', 'diagnostics', 'per_solid'):
        assert induced[key] == direct[key] == projected[key]
    for key in ('per_face', 'instances'):
        assert direct[key] == direct_plain[key]
    assert [mesh['face_id'] for mesh in direct['mesh']] == list(range(direct['num_faces']))
    assert direct['graph_origin'] == 'native_local'
    assert direct['face_preprocessing_backend'] == direct_plain['face_preprocessing_backend'] == 'aabb'
    assert whole['face_preprocessing_backend'] == 'dense'
    assert direct['query_capacity'] == 6
    assert sum(direct['timings'].values()) == pytest.approx(direct['elapsed_ms'])
    for key in ('physical_edges', 'geometric_edges'):
        assert all(direct['per_face'][i]['solid_id'] == direct['per_face'][j]['solid_id']
                   for i, j in direct['diagnostics'][key])


def test_solid_queries_remap_subtypes_and_skip_unknown_faces(engine, assembly, monkeypatch):
    from src.holes import unified
    from src.holes.solids import partition_solids

    parsed_inputs = engine.prepare_part(assembly)
    regions, owners = partition_solids(parsed_inputs.prep.parsed)
    first = regions[0].face_ids
    second = regions[1].face_ids
    owners[first[0]] = None
    owners[first[1]] = None
    regions[1].face_ids = (*second, first[0])
    parsed_inputs = replace(parsed_inputs, partition=(regions, owners))

    feature_calls = []
    def forward(p, graph, perm, inverse, diagnostics=False):
        size = len(p['geo'])
        feature_calls.append(size)
        assert size == 1 or size == 3
        assert graph['spd_matrix'].shape == (size, size)
        logits = torch.full((3, 25), -10.)
        logits[0, 1 if size == 1 else 12] = 10.
        logits[1:, 24] = 10.
        masks = torch.full((3, size), -10.)
        masks[0] = 10.
        subtype = torch.full((3, 13), -10.)
        subtype[0, 0 if size == 1 else 10] = 10.
        return dict(semantic_logits=torch.zeros((size, 25)), query_class_logits=logits,
                    mask_logits=masks, hole_subtype_logits=subtype)

    original = unified.recognize_hole_assembly
    rule_calls = []
    def rules(parsed, **kwargs):
        rule_calls.append(parsed)
        return original(parsed, **kwargs)

    monkeypatch.setattr(engine.model, 'forward', forward)
    monkeypatch.setattr(unified, 'recognize_hole_assembly', rules)
    scoped = engine.infer_part(assembly, prepared=parsed_inputs, assembly_scope='solid')
    assert feature_calls == [1, 3]
    assert rule_calls == [parsed_inputs.prep.parsed]
    assert [(item['solid_id'], item['query_id'], item['local_query_id'], item['face_ids'])
            for item in scoped['instances']] == [(0, 0, 0, [first[2]]), (1, 3, 0, list(second))]
    assert [item['hole']['subtype']['subtype_id'] for item in scoped['instances']] == [0, 10]
    assert scoped['capabilities']['enabled_subtype_ids'] == [0, 10]
    assert scoped['unassigned_faces'] == [dict(face_id=first[0], reason='shared_solid_face'),
                                         dict(face_id=first[1], reason='no_solid_owner')]
    for idx in first[:2]:
        item = scoped['per_face'][idx]
        assert item['face_id'] == idx and item['instance_id'] is None and item['solid_id'] is None
        assert item['semantic_aux_class_id'] is None and item['semantic_aux_score'] is None


def test_legacy_subtype_weights_load_without_enabling_unverified_subtypes(engine, tmp_path):
    checkpoint = torch.load(tmp_path / 'unified.pt', weights_only=False)
    checkpoint.pop('hole_subtype_calibration')
    old_path = tmp_path / 'legacy.pt'
    torch.save(checkpoint, old_path)

    legacy = InferenceEngine(old_path, device='cpu', model_variant='unified')
    assert legacy.thresholds == engine.thresholds
    assert legacy.unified_capabilities['trained_subtype_ids'] == [0, 10]
    assert legacy.unified_capabilities['enabled_subtype_ids'] == []
    assert legacy.unified_capabilities['subtype_threshold'] is None
    assert legacy.unified_capabilities['subtype_calibration']['status'] == 'missing_calibration_metadata'


def test_prepared_must_match_file_and_diagnostics(engine, assembly):
    prepared = engine.prepare_part(assembly)
    with pytest.raises(ValueError, match='Prepared input differs'):
        engine.infer_part(assembly, diagnostics=True, prepared=prepared)
    with pytest.raises(ValueError, match='Prepared input differs'):
        engine.infer_part(ROOT / 'data/synthetic_steps/part_000.step', prepared=prepared)
    with pytest.raises(ValueError, match='Prepared input differs in face preprocessing backend'):
        engine.infer_part(assembly, prepared=prepared, fast_face_preprocessing=True)


def test_all_unowned_faces_preserve_geometry_without_query_instances(engine, assembly, monkeypatch):
    prepared = engine.prepare_part(assembly, diagnostics=True)
    prepared = replace(prepared, partition=((), (None,) * prepared.prep.parsed.num_faces))

    def unexpected_forward(*args, **kwargs):
        pytest.fail('Unowned faces must bypass the query model')

    monkeypatch.setattr(engine.model, 'forward', unexpected_forward)
    result = engine.infer_part(assembly, diagnostics=True, include_mesh=True, prepared=prepared,
                               assembly_scope='solid', direct_local_graph=True)
    faces = list(range(result['num_faces']))
    assert [item['face_id'] for item in result['mesh']] == result['unassigned_face_ids'] == faces
    assert result['query_capacity'] == 0 and result['instances'] == []
    trace = result['diagnostics']
    assert trace['dfs_order'] == trace['physical_edges'] == trace['geometric_edges'] == []
    assert trace['embedding_similarity'] == {} and trace['similarity_omitted']
