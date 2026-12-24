"""Controlled logits isolate mask changes from the frozen feature encoder."""
import pytest
import torch
from types import SimpleNamespace

from src.instances.decoding import decode_predictions, query_ownership
from src.instances.scoped_training import decode_training_predictions
from src.instances.step_completion import complete_steps
from src.instances.step_ownership import ownership_features, refine_ownership
from src.instances.training import _cpu_predictions
from src.semantics.graph import _query_observation


def graph_data(normals, centers, edges=()):
    n = len(normals)
    geo = torch.zeros(n, 32)
    geo[:, 0], geo[:, 10] = 1, 1 / n
    normals = torch.nn.functional.normalize(torch.tensor(normals, dtype=torch.float64))
    planes = torch.cat((normals, torch.tensor(centers, dtype=torch.float64)), 1)
    pair = torch.zeros(n, n, 6)
    pair[:, :, 1] = normals @ normals.T
    directed = [p for a, b, _ in edges for p in ((a, b), (b, a))]
    attr = torch.zeros(len(directed), 16)
    attr[:, 0], attr[:, 6], attr[:, 11] = 1., 1., .2
    for k, (_, _, tag) in enumerate(edges):
        attr[2*k:2*k+2, tag] = 1.
    return (dict(geo=geo, step_planes=planes),
            dict(edge_index=torch.tensor(directed, dtype=torch.long).reshape(-1, 2).T,
                 edge_attr=attr, pair_geo_matrix=pair))


def predict(data, proposals, *, role=(), link=9., cuts=(), semantic=None):
    prep, graph = data
    n, q = len(prep["geo"]), len(proposals)
    classes = torch.full((q, 25), -12.)
    masks = torch.full((q, n), -10.)
    for i, (category, faces) in enumerate(proposals):
        classes[i, category] = 12.
        masks[i, faces] = 9. - i
    sem = torch.zeros(n, 25)
    if semantic:
        sem[torch.arange(n), semantic] = 10.
    pairs = graph["edge_index"][:, ::2]
    boundary = torch.tensor([8. if tuple(p) in cuts else -8. for p in pairs.T.tolist()])
    out = dict(query_class_logits=classes, mask_logits=masks, semantic_logits=sem,
               physical_pairs=pairs, boundary_logits=boundary)
    config = dict(score_threshold=.5, mask_threshold=.5, chamfer_threshold=.95, link_threshold=.9)

    def head(faces, links):
        return torch.tensor(role or [-10.] * len(faces)), torch.full(links.shape[:2], link)

    refine_ownership(head, config, prep, graph, out, *query_ownership(out, .5, .5))
    return _cpu_predictions(out)


def steps(offset=0.):
    return graph_data([[0, 0, 1], [1, 0, 0]] * 2 + [[0, 1, 0]] * 2,
                      [[2, 0, 2], [4, 0, 5], [2, 8, 2], [4 + offset, 8, 5], [1, 1, 1], [4, 5, 6]])


def test_interrupted_step_preserves_holes_and_unassigned_faces_in_global_scope():
    out = predict(steps(), [(8, [0, 1]), (10, [2, 3]), (1, [4])])
    mapping = torch.tensor([3, 5, 7, 9, 11, 13])
    step, hole = decode_training_predictions({"scoped_outputs": [(7, mapping, out)]}, "unified", {})
    assert step["face_ids"] == [3, 5, 7, 9] and hole["face_ids"] == [11]
    assert step["solid_id"] == 7 and "step_ownership" not in hole
    assert step["step_ownership"]["source_local_queries"] == [0, 0, 1, 1]
    assert step["mask_score"] > .99
    assert len(decode_predictions(out, "unified", mask_threshold=.8)) == 3
    node = _query_observation(dict(step, class_en="step", class_cn="阶梯"), "unified")
    assert node["evidence"]["step_ownership"]["operations"] == ["join_coplanar"]


@pytest.mark.parametrize("offset,link,other", [(1., 9., 8), (0., -9., 8), (0., 9., 22)])
def test_shared_floor_or_low_link_or_incompatible_classes_cannot_merge(offset, link, other):
    out = predict(steps(offset), [(8, [0, 1]), (other, [2, 3])], link=link)
    assert "ownership_masks" not in out
    assert len(decode_predictions(out, "unified")) == 2


def test_separate_learned_chamfer_requires_boundary_and_free_slot():
    data = graph_data([[1, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                      [[0, 0, 0]] * 4, [(0, 1, 3), (0, 3, 3), (0, 2, 2)])
    proposals = [(8, [0, 1, 2]), (24, [])]
    roles = [10., -8., -8.]
    out = predict(data, proposals, role=roles, cuts=[(0, 1)])
    step, bevel = decode_predictions(out, "unified")
    assert (step["face_ids"], bevel["class_id"], bevel["face_ids"]) == ([1, 2], 0, [0])
    assert bevel["step_ownership"]["source_classes"] == [8] and bevel["mask_score"] > .99
    assert "ownership_masks" not in predict(data, proposals, role=roles)
    assert "ownership_masks" not in predict(data, proposals[:1], role=roles, cuts=[(0, 1)])
    assert "ownership_masks" not in predict(data, proposals, cuts=[(0, 1)])


def test_round_bridge_needs_shared_curved_smooth_neighbor():
    data = graph_data([[0, 0, 1], [1, 0, 0], [1, 0, 1]], [[0, 0, 0]] * 3, [(0, 2, 4), (1, 2, 4)])
    proposals = [(0, [0]), (8, [1]), (23, [2])]
    assert "ownership_masks" not in predict(data, proposals)
    data[0]["geo"][2, 0] = 0
    out = predict(data, proposals)
    step, blend = decode_predictions(out, "unified")
    assert step["face_ids"] == [0, 1] and blend["face_ids"] == [2]
    assert "ownership_masks" not in predict(data, proposals, role=[8., -8.])


def test_recover_suppressed_step_only_with_independent_cut_and_semantic_support():
    data = graph_data([[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1]],
                      [[0, 0, 0]] * 4, [(0, 1, 2), (1, 2, 3), (2, 3, 2)])
    proposals = [(8, [0, 1, 2, 3]), (20, [2, 3])]
    sem = [8, 8, 20, 20]
    out = predict(data, proposals, cuts=[(1, 2)], semantic=sem)
    assert [p["face_ids"] for p in decode_predictions(out, "unified")] == [[0, 1], [2, 3]]
    assert "ownership_masks" not in predict(data, proposals, semantic=sem)
    assert "ownership_masks" not in predict(data, proposals, cuts=[(1, 2)])


def test_descriptors_are_pose_independent_even_with_a_distant_origin():
    prep, graph = steps(.04)
    ids = torch.arange(6)
    a = ownership_features(prep, graph, ids)
    planes = prep["step_planes"]
    rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype=torch.float64)
    moved = torch.cat((planes[:, :3] @ rotation, planes[:, 3:] @ rotation + 1e7), dim=1)
    b = ownership_features(dict(prep, step_planes=moved), graph, ids)
    assert all(torch.allclose(first, second) for first, second in zip(a, b))
    assert a[2][0, 2] and not a[2][1, 3]


def complete(data, proposals, semantic, *, cuts=(), strength=8.):
    out = predict(data, proposals, semantic=semantic, cuts=cuts)
    probs, _, labels, masks = query_ownership(out, .5, .5)

    def links(x):
        return torch.full((*x.shape[:2], 1), strength)

    config = dict(link_threshold=.5, semantic_threshold=.8, mask_threshold=.5, score_threshold=.5)
    complete_steps(links, SimpleNamespace(link=links), config, *data, out, probs, labels, masks)
    return _cpu_predictions(out)


def adjacent_levels():
    return graph_data([[0, 0, 1], [1, 0, 0], [0, 0, 1], [1, 0, 0]],
                      [[1, 0, 2], [4, 0, 3], [6, 0, 5], [8, 0, 6]],
                      [(0, 1, 2), (1, 2, 3), (2, 3, 2)])


def test_same_class_requires_two_supported_sides_and_real_cut():
    proposals = [(9, [0, 1, 2, 3]), (24, [])]
    data = adjacent_levels()
    split = complete(data, proposals, [9] * 4, cuts=[(1, 2)])
    left, right = decode_predictions(split, "unified")
    assert left["face_ids"] == [0, 1] and right["face_ids"] == [2, 3]
    assert right["step_ownership"]["source_local_queries"] == [0, 0]
    assert right["step_ownership"]["operations"] == ["split_same_class"]
    assert right["class_score"] > .99
    for rejected in (complete(data, proposals, [9] * 4),
                     complete(data, proposals[:1], [9] * 4, cuts=[(1, 2)]),
                     complete(data, proposals, [9] * 4, cuts=[(1, 2)], strength=-9.)):
        assert decode_predictions(rejected, "unified")[0]["face_ids"] == [0, 1, 2, 3]


def test_complete_missing_side_before_splitting_disconnected_same_class():
    data = graph_data([[0, 0, 1], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]],
                      [[0, 0, 1]] * 5, [(0, 1, 2), (2, 3, 2), (2, 4, 2)])
    out = complete(data, [(22, [0, 1, 2]), (24, [])], [22] * 5)
    original, recovered = decode_predictions(out, "unified")
    assert original["face_ids"] == [0, 1] and recovered["face_ids"] == [2, 3, 4]
    assert recovered["step_ownership"]["source_local_queries"] == [0, None, None]
    assert recovered["step_ownership"]["restored_positions"] == [1, 2]
    assert recovered["mask_score"] > .99
    # A custom threshold may change the original masks, so never reuse stale evidence.
    assert decode_predictions(out, "unified", mask_threshold=.9)[0]["face_ids"] == [0, 1, 2]


def test_complete_only_unclaimed_faces_and_reject_ambiguous_growth():
    data = adjacent_levels()
    out = complete(data, [(9, [0, 1]), (1, [3])], [9, 9, 9, 9])
    step, hole = decode_predictions(out, "unified")
    assert step["face_ids"] == [0, 1, 2] and hole["face_ids"] == [3]
    assert step["step_ownership"]["source_classes"] == [9, 9, None]
    ambiguous = complete(data, [(9, [0, 1]), (9, [3])], [9] * 4)
    assert "ownership_added" not in ambiguous
    out["ownership_added"][1] = .9
    with pytest.raises(ValueError, match="assigned face"):
        decode_predictions(out, "unified")


def test_no_query_recovery_requires_semantics_links_and_distinct_planes():
    proposals = [(24, []), (24, [])]
    data = adjacent_levels()
    out = complete(data, proposals, [22, 22, 24, 24])
    item, = decode_predictions(out, "unified")
    assert item["face_ids"] == [0, 1] and item["class_id"] == 22
    assert item["step_ownership"]["source_local_queries"] == [None, None]
    assert item["step_ownership"]["operations"] == ["restore_faces", "restore_step"]
    for rejected in (complete(data, proposals, [22, 24, 24, 24]),
                     complete(data, proposals, [22, 22, 24, 24], strength=-5.),
                     complete(data, proposals, [24, 24, 24, 24])):
        assert decode_predictions(rejected, "unified") == []


def test_isolated_stock_is_protected_and_linked_coplanar_strip_can_return():
    data = graph_data([[0, 0, 1], [1, 0, 0], [0, 0, 1], [0, 0, 1]],
                      [[0, 0, 0], [1, 0, 3], [2, 2, 0], [3, 2, 0]], [(0, 1, 2), (2, 3, 2)])
    out = complete(data, [(8, [0, 1])], [8, 8, 24, 24])
    assert decode_predictions(out, "unified")[0]["face_ids"] == [0, 1, 2, 3]
    data[0]["step_planes"][3, 5] += .2
    protected = complete(data, [(8, [0, 1])], [8, 8, 24, 24])
    assert decode_predictions(protected, "unified")[0]["face_ids"] == [0, 1]
