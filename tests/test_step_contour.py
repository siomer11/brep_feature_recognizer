import math

import pytest
import torch

from scripts.extract_step_contours import neighbor_masks
from scripts.train_step_contour import fit
from src.instances.decoding import decode_predictions, query_ownership
from src.instances.model import InstanceRecognizer
from src.instances.step_contour import CONTOUR_VERSION, FEATURES, contour_features
from src.instances.training import _cpu_predictions
from src.semantics.graph import _query_observation


def planes(angle=0):
    a = math.radians(angle)
    normals = torch.tensor([[0., 0., 1.], [math.cos(a), math.sin(a), 0.],
                            [-1., 0., 0.], [0., 1., 0.]])
    geo = torch.zeros(4, 32)
    geo[:, 0], geo[:, 10] = 1, .25
    pair = torch.zeros(4, 4, 6)
    pair[:, :, 1] = normals @ normals.T
    edges = torch.tensor([[0, 1, 1, 3, 1, 2], [1, 0, 3, 1, 2, 1]])
    attr = torch.zeros(6, 16)
    attr[:4, 0], attr[:, 11], attr[4:, 1] = 1., .2, 1.
    return geo, dict(edge_index=edges, edge_attr=attr, pair_geo_matrix=pair)


def test_equal_internal_angle_different_outline_and_no_virtual_neighbors():
    masks = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    rect, slant = (contour_features(*planes(a), masks) for a in (0, 17))
    for x in (rect, slant):
        assert x[0, FEATURES.index("internal_tilt_max")] == 0
        assert x[0, FEATURES.index("neighbor_length_max")] == pytest.approx(.2)
        assert x[1].eq(0).all()
    assert rect[0, FEATURES.index("oblique_area_max")] == 0
    assert slant[0, FEATURES.index("oblique_area_max")] == 1
    geo, graph = planes(17)
    perm = torch.tensor([2, 0, 3, 1])
    graph["pair_geo_matrix"] = graph["pair_geo_matrix"][perm][:, perm]
    graph["edge_index"] = perm.argsort()[graph["edge_index"]]
    assert torch.allclose(contour_features(geo[perm], graph, masks[:, perm]), slant)


def test_contour_competes_on_original_masks_only_and_retains_source():
    logits = torch.full((4, 25), -12.)
    logits[range(4), [8, 1, 22, 24]] = 5
    out = dict(query_class_logits=logits, mask_logits=torch.tensor([
        [5., 1., 2., -4.], [-5., -4., 4., -4.], [-5., -4., -4., 4.], [9., 9., 9., 9.],
    ]))
    initial = decode_predictions(out, "unified")
    config = dict(version=CONTOUR_VERSION, score_threshold=.5, mask_threshold=.5)
    model = InstanceRecognizer(variant="unified", backbone=torch.nn.Identity(), use_geometry=False,
                               decoder_layers=1, step_contour=config)
    with torch.no_grad():
        last = model.step_contour_head.layers[-1]
        last.weight.zero_()
        last.bias.copy_(torch.tensor([-1., 2.]))
        model._step_predictions(out, *planes(17))
    refined = decode_predictions(_cpu_predictions(out), "unified")
    assert refined[0]["class_id"] == 10 and initial[0]["class_id"] == 8
    assert refined[0]["face_ids"] == initial[0]["face_ids"] == [0, 1]
    assert refined[1:] == initial[1:]
    evidence = refined[0]["step_classification"]
    assert evidence["disagreement"] and evidence["base_class_id"] == 8
    assert sum(evidence["conditional"].values()) == pytest.approx(1)
    assert refined[0]["class_score"] == pytest.approx(evidence["family_score"] * evidence["conditional"]["10"])
    node = _query_observation(dict(refined[0], class_en="slanted", class_cn="斜面通阶梯"), "unified")
    assert node["evidence"]["step_classification"] == evidence
    changed = decode_predictions(out, "unified", mask_threshold=.9)[0]
    assert changed["face_ids"] == [0] and changed["class_id"] == 8
    assert "step_classification" not in changed
    geo, graph = planes()
    geo[2:, 0] = 0
    model._step_predictions(out, geo, graph)
    assert decode_predictions(out, "unified") == initial


@pytest.mark.parametrize("queries,faces", [(0, 3), (2, 0), (3, 7)])
def test_ownership_matches_original_competition(queries, faces):
    torch.manual_seed(12)
    logits = torch.randn(queries, 25)
    masks = torch.randn(queries, faces)
    out = dict(query_class_logits=logits, mask_logits=masks)
    probs, weights, classes, owned = query_ownership(out, .1, .45)
    scores = probs.max(-1).values
    for f in range(faces):
        valid = [q for q in range(queries) if classes[q] != 24 and scores[q] >= .1 and weights[q, f] >= .45]
        expected = [max(valid, key=lambda q: float(scores[q] * weights[q, f]))] if valid else []
        assert torch.where(owned[:, f])[0].tolist() == expected


def test_trainable_and_deterministic_without_bottom_labels():
    masks = torch.tensor([[1, 1, 0, 0]])
    rows = [dict(features=contour_features(*planes(angle), masks)[0].tolist(),
                 class_id=10 if angle else 8) for angle in (0, 10, 0, 30)] * 5
    x = torch.tensor([r["features"] for r in rows])
    first, second = (fit(rows, 42, 12)(x) for _ in range(2))
    assert torch.equal(first, second)
    assert first.argmax(1).tolist() == [0, 1, 0, 1] * 5


def test_boundary_augmentation_is_local_and_leaves_ground_truth_intact():
    geo, graph = planes(17)
    masks = torch.tensor([[True, True, False, False]])
    expanded, = neighbor_masks(graph, geo, masks)
    assert expanded.tolist() == [[True, True, False, True]]
    assert masks.tolist() == [[True, True, False, False]]
    geo[3, 0] = 0
    empty, = neighbor_masks(graph, geo, masks)
    assert empty.shape == (0, 4)


def test_ensemble_retains_singletons_and_averages_branch_probabilities():
    config = dict(version=CONTOUR_VERSION, score_threshold=.5, mask_threshold=.5, ensemble=True)
    model = InstanceRecognizer(variant="unified", backbone=torch.nn.Identity(), use_geometry=False,
                               decoder_layers=1, step_contour=config)
    logits = torch.full((2, 25), -12.)
    logits[:, 8] = 8.
    outputs = dict(query_class_logits=logits, mask_logits=torch.tensor([[8., 8., -3., -3.], [-3., -3., 8., -3.]]))
    with torch.no_grad():
        for head, ratio in ((model.step_contour_head, 1 / 9), (model.step_boundary_head, 3 / 2)):
            head.layers[-1].weight.zero_()
            head.layers[-1].bias.copy_(torch.tensor([math.log(ratio), 0.]))
        model._step_predictions(outputs, *planes(15))
    pair, singleton = decode_predictions(_cpu_predictions(outputs), "unified")
    assert singleton["class_id"] == 8 and "step_classification" not in singleton
    assert pair["class_id"] == 10 and pair["face_ids"] == [0, 1]
    evidence = pair["step_classification"]
    assert evidence["branch_disagreement"]
    assert evidence["conditional"]["8"] == pytest.approx((.1 + .6) / 2)
