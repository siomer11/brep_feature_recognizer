from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def test_diagnostics_preserve_predictions_and_mesh_ids():
    from src.inference import InferenceEngine
    checkpoint = ROOT/'checkpoints/mfcadpp_full3000_best.pt'
    if not checkpoint.is_file():
        pytest.skip("local MFCAD++ checkpoint unavailable")
    engine = InferenceEngine(checkpoint, device='cpu')
    path = ROOT/'data/synthetic_steps/part_000.step'
    plain = engine.infer_part(path)
    traced = engine.infer_part(path, diagnostics=True, include_mesh=True)
    assert plain['per_face'] == traced['per_face']
    assert plain['instances'] == traced['instances']
    assert [m['face_id'] for m in traced['mesh']] == list(range(traced['num_faces']))
    assert sum(traced['timings'].values()) == pytest.approx(traced['elapsed_ms'])
    for face in traced['diagnostics']['faces']:
        assert len(face['ray_segments']) == 128
        assert len(face['probe_rays']) == 26
        assert face['boundary_wires']
        assert sum(face['gate_weights']) == pytest.approx(1, abs=1e-6)
        assert all(r['hit_face_id'] >= 0 for r in face['ray_segments'] if r['hit'])


def test_annotation_does_not_silently_accept_missing_or_wrong_part():
    from src.inference import normalize_ground_truth
    with pytest.raises(ValueError, match='no instance'):
        normalize_ground_truth({'semantic_labels': [1, 24], 'instances': []}, 2, 'abc')
    with pytest.raises(ValueError, match='different STEP'):
        normalize_ground_truth({'part_sha256': 'wrong'}, 2, 'abc')
    gt = normalize_ground_truth({'semantic_labels': [-1, 24], 'instances': []}, 2, 'abc')
    assert not gt['complete'] and gt['unlabeled_face_ids'] == [0] and gt['ignored_face_ids'] == []
    with pytest.raises(ValueError, match='integer'):
        normalize_ground_truth({'semantic_labels': [24.4], 'instances': []}, 1, 'abc')
    with pytest.raises(ValueError, match='Invalid instance'):
        normalize_ground_truth({'semantic_labels': [1], 'instances': [{'class_id': 1, 'face_ids': [0, 0]}]}, 1, 'abc')
    with pytest.raises(ValueError, match='canonical STEP face IDs'):
        normalize_ground_truth({'seg': {'99': 24}, 'instances': []}, 1, 'abc')


def test_masking_hides_all_modalities_and_geometric_shortcuts():
    from src.instances.pretraining import masked_inputs, choose_mask
    prep = {'geo': torch.randn(3,32), 'uv': torch.randn(3,7,8,8)}
    edges = torch.tensor([[0,1,0,2], [1,0,2,0]])
    attrs = torch.ones(4,16)
    attrs[2:,0] = 0
    graph = {'edge_index': edges, 'edge_attr': attrs,
             'pair_geo_matrix': torch.ones(3,3,6), 'spd_matrix': torch.ones(3,3,dtype=torch.long)}
    mask = torch.tensor([True,False,False])
    p,g = masked_inputs(prep,graph,mask)
    assert all(torch.count_nonzero(v[0]) == 0 for v in p.values())
    assert g['edge_index'].shape[1] == 2
    assert not g['edge_attr'][:,1:].any()
    assert not g['pair_geo_matrix'][0].any()
    assert g['spd_matrix'][0,2] == 16
    assert choose_mask(prep,.7,'salient').sum() == 2


def test_without_absolute_positions_context_follows_face_permutation():
    from src.encoding.transformer_encoder import BRepTopologyBackbone
    from src.encoding.aag_builder import CoaxialEnhancedAAGBuilder
    from src.parsing.face_tokenizer import extract_part_preprocessing_inputs

    part = extract_part_preprocessing_inputs(ROOT/'data/synthetic_steps/part_000.step', heal_topology=False)
    graph = CoaxialEnhancedAAGBuilder().build(part.parsed, part.lrf_list).to_tensor_dict()
    features = part.to_tensor_dict()
    permutation = torch.arange(part.parsed.num_faces - 1, -1, -1)
    inverse = torch.argsort(permutation)
    shuffled_features = {key: value[permutation] for key, value in features.items()}
    shuffled_graph = dict(graph, edge_index=inverse[graph['edge_index']],
        spd_matrix=graph['spd_matrix'][permutation][:, permutation],
        pair_geo_matrix=graph['pair_geo_matrix'][permutation][:, permutation],
        node_degrees=graph['node_degrees'][permutation])
    backbone = BRepTopologyBackbone(separate_relations=True, use_absolute_position=False).eval()
    with torch.no_grad():
        original = backbone(features, graph)['face_context']
        shuffled = backbone(shuffled_features, shuffled_graph)['face_context']
    torch.testing.assert_close(original, shuffled[inverse], atol=1e-5, rtol=1e-5)


def test_step_reexport_uses_its_own_face_order_and_rejects_stale_annotation(tmp_path):
    from scipy.optimize import linear_sum_assignment
    from src.dataset.step_generator import ParametricHoleSTEPGenerator
    from src.instances.data import file_sha256, validate_face_order
    from src.inference import normalize_ground_truth, triangulate_faces
    from src.parsing.step_parser import STEPParser

    original = ROOT/'data/synthetic_steps/part_000.step'
    parser = STEPParser(heal_topology=False)
    before = parser.parse(original)
    reexported = tmp_path/'reexported.step'
    ParametricHoleSTEPGenerator.save_step(before.shape, reexported)
    after = parser.parse(reexported)
    validate_face_order(after)
    assert after.num_faces == before.num_faces
    # Re-export is allowed to reorder faces. Compare geometric correspondence.
    distance = np.linalg.norm(before.face_centroids[:, None] - after.face_centroids[None, :], axis=-1)
    difference = np.abs(before.face_areas[:, None] - after.face_areas[None, :])
    rows, columns = linear_sum_assignment(distance + difference)
    np.testing.assert_allclose(distance[rows, columns], 0, atol=1e-5)
    np.testing.assert_allclose(difference[rows, columns], 0, atol=1e-5)
    assert [m['face_id'] for m in triangulate_faces(after)] == list(range(after.num_faces))
    with pytest.raises(ValueError, match='different STEP'):
        normalize_ground_truth({'part_sha256': file_sha256(original)}, after.num_faces, file_sha256(reexported))
