from pathlib import Path

import torch

from src.holes.crosswalk import HOLE_UNCONFIRMED_ID, decode_hole_subtype
from src.holes.evidence import FACE_EVIDENCE_FIELDS, extract_hole_evidence
from src.holes.unified import attach_hole_diagnostics
from src.instances.decoding import decode_predictions
from src.instances.losses import instance_loss
from src.instances.model import InstanceRecognizer, load_query_initialization
from src.parsing.face_tokenizer import extract_part_preprocessing_inputs
from src.encoding.aag_builder import CoaxialEnhancedAAGBuilder
from src.encoding.dfs_linearizer import DegreeHeuristicDFSLinearizer


PART = Path(__file__).resolve().parents[1] / "data/synthetic_steps/part_010.step"


def test_unified_warm_start_preserves_query_and_learns_geometry():
    config = dict(num_queries=4, decoder_layers=1,
                  backbone_kwargs=dict(token_dim=64, gat_layers=1, tf_layers=1))
    baseline = InstanceRecognizer(**config).eval()
    model = InstanceRecognizer(variant="unified", **config).eval()
    load_query_initialization(model, dict(model_config=baseline.config, model_state_dict=baseline.state_dict()))
    prep = extract_part_preprocessing_inputs(PART, heal_topology=False)
    aag = CoaxialEnhancedAAGBuilder().build(prep.parsed, prep.lrf_list)
    graph = aag.to_tensor_dict()
    evidence = extract_hole_evidence(prep.parsed, aag.edge_index)
    graph.update({name: torch.from_numpy(value) for name, value in evidence.items()})
    perm, inv = (torch.from_numpy(value) for value in DegreeHeuristicDFSLinearizer.linearize(aag))
    inputs = (prep.to_tensor_dict(), graph, perm, inv)

    with torch.no_grad():
        original = baseline(*inputs)
    fused = model(*inputs)
    for key in ("query_class_logits", "mask_logits", "semantic_logits"):
        torch.testing.assert_close(fused[key], original[key])
    size = len(FACE_EVIDENCE_FIELDS)
    faces = evidence["hole_face_evidence"]
    assert (faces[:, size:] == 0).any() and (faces[:, size:] == 1).any()

    hole = next(i for i, info in enumerate(prep.parsed.face_analytical_info) if info["type_id"] == 1)
    labels = [1 if i == hole else 24 for i in range(prep.parsed.num_faces)]
    instances = [dict(class_id=1, face_ids=[hole])]
    assert instance_loss(fused, labels, instances)["hole_subtype"].item() == 0
    instances[0]["hole_subtype_id"] = 0
    supervised = instance_loss(fused, labels, instances)
    assert supervised["hole_subtype"].item() > 0
    supervised["total"].backward()
    assert model.geometry_fusion.residual.weight.grad.abs().sum().item() > 0


def test_unified_disagreement_keeps_query_faces_and_general_category():
    prep = extract_part_preprocessing_inputs(PART, heal_topology=False)
    wall = next(i for i, info in enumerate(prep.parsed.face_analytical_info) if info["type_id"] == 1)
    mask = torch.full((1, prep.parsed.num_faces), -10.)
    mask[0, wall] = 10.
    class_logits = torch.full((1, 25), -10.)
    class_logits[0, 12] = 10.  # deliberately disagrees with the measured through hole
    subtype_logits = torch.full((1, 13), -10.)
    subtype_logits[0, 10] = 10.
    outputs = dict(query_class_logits=class_logits, mask_logits=mask, hole_subtype_logits=subtype_logits)
    instances = decode_predictions(outputs, "unified")
    assert decode_hole_subtype(outputs, 0, 12, set(), .5)["subtype_id"] == HOLE_UNCONFIRMED_ID
    assert decode_hole_subtype(outputs, 0, 12, set(), .5, supervised_class_ids={10})['status'] == 'subtype_calibration_required'
    assert decode_hole_subtype(outputs, 0, 12, {0}, .5, supervised_class_ids={0, 10})['status'] == 'uncalibrated_subtype'

    _, owners, _ = attach_hole_diagnostics(prep.parsed, instances, outputs, {10}, .5)
    result, = instances
    assert result["class_id"] == 12 and result["face_ids"] == [wall]
    assert result["solid_id"] == owners[wall]
    hole = result["hole"]
    assert hole["subtype"]["subtype_id"] == 10
    assert hole["geometry"]["rule_subtype_id"] == 0
    assert hole["geometry"]["thread"] is None
    assert "rule_parent_taxonomy_conflict" in hole["conflicts"]
    assert "internal_thread_geometry_unconfirmed" in hole["conflicts"]
    assert "machining_suggestion" not in hole
