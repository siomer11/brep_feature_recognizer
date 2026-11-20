"""Instance-learning behavior tests, independent of CAD parsing and training data."""

import pytest
import torch
from torch import nn

from src.instances.decoding import connected_components_instances, decode_predictions
from src.instances.losses import instance_loss, instance_targets
from src.instances.model import InstanceRecognizer, TransferRecognizer, physical_pairs_and_attributes, required_num_queries


class TinyBackbone(nn.Module):
    token_dim = 256

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(32, 256)

    def forward(self, prep, aag, perm=None, inv=None):
        features = self.projection(prep["geo"])
        return {"face_tokens": features, "gat_tokens": features * 0.75,
                "face_context": features, "cls_global": features.mean(0)}


def inputs(n=4):
    torch.manual_seed(11)
    prep = {"geo": torch.randn(n, 32), "loop_lrf": torch.randn(n, 36), "probe": torch.randn(n, 64)}
    edges = torch.tensor([[0, 1, 1, 2, 2, 3, 0, 2, 1], [1, 0, 2, 1, 3, 2, 2, 0, 1]])
    attrs = torch.zeros(edges.shape[1], 16)
    attrs[:6, 0] = 1
    attrs[2:4, 1] = 1  # Physically shared and coaxial: keep these for boundary supervision.
    attrs[6:8, 1] = 1  # Purely virtual: must not supervise a physical boundary.
    attrs[-1, 0] = 1  # Self loop: not a physical boundary pair.
    return prep, {"edge_index": edges, "edge_attr": attrs}


def confident_semantics(classes):
    logits = torch.full((len(classes), 25), -10.0)
    logits[torch.arange(len(classes)), torch.tensor(classes)] = 10
    return logits


def test_physical_pairs_keep_mixed_edges_remove_virtual_and_loops():
    _, aag = inputs()
    pairs, attrs = physical_pairs_and_attributes(aag)
    assert pairs.tolist() == [[0, 1, 2], [1, 2, 3]]
    assert attrs.shape == (3, 16)
    assert attrs[1, 0] == 1 and attrs[1, 1] == 1
    # Reverse the input direction: symmetric boundary representations are unchanged.
    reversed_aag = {**aag, "edge_index": aag["edge_index"].flip(0)}
    reverse_pairs, reverse_attrs = physical_pairs_and_attributes(reversed_aag)
    assert torch.equal(pairs, reverse_pairs)
    assert torch.equal(attrs, reverse_attrs)


def test_semantic_forward_retains_tensor_and_feature_interface():
    prep, aag = inputs()
    model = TransferRecognizer(TinyBackbone()).eval()
    assert model(prep, aag).shape == (4, 25)
    assert torch.equal(model(prep, aag), model.forward_features(prep, aag)["semantic_logits"])
    assert model.cls_head[0].weight.shape == (256, 644)


@pytest.mark.parametrize("variant", ["boundary", "query"])
def test_instance_model_real_supervision_backpropagates(variant):
    prep, aag = inputs()
    model = InstanceRecognizer(variant=variant, num_queries=4, backbone=TinyBackbone(), decoder_layers=1, dropout=0)
    outputs = model(prep, aag, diagnostics=True)
    assert outputs["semantic_logits"].shape == (4, 25)
    assert outputs["boundary_logits"].shape == (3,)
    assert outputs["face_tokens"].shape == (4, 256)
    if variant == "query":
        assert outputs["mask_logits"].shape == (4, 4)
        assert outputs["query_class_logits"].shape == (4, 25)
    # The first GT instance is disconnected in the physical graph.
    instances = [{"class_id": 1, "face_ids": [0, 2]}, {"class_id": 12, "face_ids": [3]}]
    loss = instance_loss(outputs, torch.tensor([1, 24, 1, 12]), instances)
    assert all(torch.isfinite(value) for value in loss.values())
    loss["total"].backward()
    assert model.boundary_head[0].weight.grad.abs().sum() > 0
    if variant == "query":
        assert model.query_embeddings.weight.grad.abs().sum() > 0
        assert model.mask_embedding[0].weight.grad.abs().sum() > 0


def test_empty_ground_truth_trains_no_object_without_mask_or_stock_edges():
    prep, aag = inputs()
    model = InstanceRecognizer(num_queries=3, backbone=TinyBackbone(), decoder_layers=1, dropout=0)
    outputs = model(prep, aag)
    loss = instance_loss(outputs, torch.full((4,), 24), [])
    assert loss["mask_bce"].item() == 0
    assert loss["mask_dice"].item() == 0
    assert loss["boundary"].item() == 0
    loss["total"].backward()
    assert model.query_class_head.weight.grad.abs().sum() > 0


def test_semantic_only_samples_do_not_generate_instance_targets():
    prep, aag = inputs()
    model = InstanceRecognizer(num_queries=3, backbone=TinyBackbone(), decoder_layers=1)
    loss = instance_loss(model(prep, aag), torch.tensor([1, 1, 24, 12]), None)
    assert torch.equal(loss["total"], loss["semantic"])
    assert loss["query_class"].item() == 0


def test_query_capacity_is_checked_without_truncating_ground_truth():
    logits = torch.randn(3, 25, requires_grad=True)
    outputs = {"semantic_logits": logits, "query_class_logits": torch.randn(2, 25), "mask_logits": torch.randn(2, 3)}
    truth = [{"class_id": 1, "face_ids": [index]} for index in range(3)]
    with pytest.raises(ValueError, match="exceeds query capacity"):
        instance_loss(outputs, torch.ones(3, dtype=torch.long), truth)
    assert required_num_queries([0, 13]) == 64
    assert required_num_queries(iter([65, 5])) == 128


def test_ground_truth_permutation_does_not_change_query_set_loss():
    torch.manual_seed(42)
    outputs = {"semantic_logits": torch.randn(4, 25), "query_class_logits": torch.randn(4, 25), "mask_logits": torch.randn(4, 4)}
    truth = [{"class_id": 1, "face_ids": [0, 2]}, {"class_id": 12, "face_ids": [1]}]
    labels = torch.tensor([1, 12, 1, 24])
    first = instance_loss(outputs, labels, truth)
    second = instance_loss(outputs, labels, list(reversed(truth)))
    assert torch.allclose(first["total"], second["total"], atol=1e-6)


def test_invalid_or_overlapping_targets_and_matrix_disagreement_are_rejected():
    with pytest.raises(ValueError, match="Overlapping"):
        instance_targets([{"class_id": 1, "face_ids": [0]}, {"class_id": 1, "face_ids": [0]}], 2, "cpu")
    with pytest.raises(ValueError, match="stock"):
        instance_targets([{"class_id": 24, "face_ids": [0]}], 2, "cpu")
    with pytest.raises(ValueError, match="Semantic labels and instance"):
        instance_loss({"semantic_logits": torch.randn(2, 25)}, [1, 24], [])
    with pytest.raises(ValueError, match="inst_matrix"):
        instance_loss({"semantic_logits": torch.randn(2, 25)}, [1, 24], [{"class_id": 1, "face_ids": [0]}], torch.eye(2))


def test_boundary_grouping_can_cross_a_face_semantic_error_but_not_a_cut():
    probabilities = confident_semantics([1, 12, 1, 24]).softmax(-1)
    pairs = torch.tensor([[0, 1, 2], [1, 2, 3]])
    instances = connected_components_instances(probabilities, pairs, [0.99, 0.99, 0.99])
    assert instances[0]["face_ids"] == [0, 1, 2]
    assert instances[0]["class_id"] == 1
    split = connected_components_instances(probabilities, pairs, [0.01, 0.01, 0.99])
    assert [item["face_ids"] for item in split] == [[0], [1], [2]]
    baseline = connected_components_instances(probabilities, pairs)
    assert len(baseline) == 3


def test_query_decoding_preserves_disconnected_mask_and_exclusive_assignment():
    classes = confident_semantics([1, 12])
    outputs = {"query_class_logits": classes, "mask_logits": torch.tensor([[9., -9., 9., -9.], [8., 9., 8., -9.]])}
    instances = decode_predictions(outputs, "query")
    assert instances[0]["face_ids"] == [0, 2]
    assert instances[1]["face_ids"] == [1]
    assert 3 not in {face for item in instances for face in item["face_ids"]}
    all_faces = [face for item in instances for face in item["face_ids"]]
    assert len(all_faces) == len(set(all_faces))


def test_all_no_object_and_empty_masks_produce_no_instances():
    outputs = {"query_class_logits": confident_semantics([24, 24]), "mask_logits": torch.full((2, 4), 10.)}
    assert decode_predictions(outputs, "query") == []
    outputs["query_class_logits"] = confident_semantics([1, 12])
    outputs["mask_logits"] = torch.full((2, 4), -10.)
    assert decode_predictions(outputs, "query") == []


def test_query_masks_follow_face_permutation():
    outputs = {"query_class_logits": confident_semantics([1, 12]), "mask_logits": torch.tensor([[9., -9., 9., -9.], [-9., 9., -9., -9.]])}
    permutation = torch.tensor([2, 0, 3, 1])
    reordered = {**outputs, "mask_logits": outputs["mask_logits"][:, permutation]}
    before = decode_predictions(outputs, "query")
    after = decode_predictions(reordered, "query")
    for original, changed in zip(before, after):
        assert set(original["face_ids"]) == set(permutation[changed["face_ids"]].tolist())


def test_empty_physical_graph_is_valid():
    aag = {"edge_index": torch.empty((2, 0), dtype=torch.long), "edge_attr": torch.empty((0, 16))}
    pairs, attrs = physical_pairs_and_attributes(aag)
    assert pairs.shape == (2, 0) and attrs.shape == (0, 16)
    assert connected_components_instances(confident_semantics([24]).softmax(-1), pairs) == []
