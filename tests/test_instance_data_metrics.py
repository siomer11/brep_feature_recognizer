import json
from pathlib import Path

import numpy as np
import pytest

from src.instances.data import (class_covering_subset, decode_instance_matrix,
    label_vector, read_label_record, sanitize_splits, source_fingerprint, validate_labels)
from src.instances.metrics import (_match, aggregate_instance_reports, evaluate_instances,
    paired_pq_bootstrap, semantic_metrics)


def instance(faces, class_id=1, instance_id=1):
    return {"face_ids": faces, "class_id": class_id, "instance_id": instance_id}


def test_original_masks_preserve_disconnected_faces_and_separate_same_class():
    seg = [1, 24, 1, 1]
    matrix = [[1, 0, 1, 0], [0, 0, 0, 0], [1, 0, 1, 0], [0, 0, 0, 1]]
    masks = decode_instance_matrix(matrix, seg)
    assert [item["face_ids"] for item in masks] == [[0, 2], [3]]
    assert masks[0]["face_indices"] == [0, 2]
    assert decode_instance_matrix(np.zeros((3, 3)), [24, 24, 24]) == []


@pytest.mark.parametrize("matrix,seg", [
    ([[1, 1], [0, 1]], [1, 1]),  # asymmetric
    ([[1, 2], [2, 1]], [1, 1]),  # nonbinary
    ([[1, 0], [0, 1]], [1, 24]),  # stock diagonal
    ([[1, 1], [1, 1]], [1, 12]),  # mixed class
    ([[1, 1, 0], [1, 1, 1], [0, 1, 1]], [1, 1, 1]),  # nontransitive
    ([[1.5]], [1]),
    ([[1]], [25]),
])
def test_invalid_relation_never_silently_repaired(matrix, seg):
    with pytest.raises(ValueError):
        decode_instance_matrix(matrix, seg)


def test_missing_label_ids_and_face_count_fail():
    with pytest.raises(ValueError):
        label_vector({"0": 1, "2": 1}, "seg")
    with pytest.raises(ValueError):
        validate_labels({"seg": [1, 24], "inst": [[1]], "bottom": [0, 0]})


def test_official_label_wrapper_and_fingerprints(tmp_path):
    step, label = tmp_path / "p.step", tmp_path / "p.json"
    step.write_text("source", encoding="utf-8")
    label.write_text(json.dumps([["p", {"seg": {"0": 1}, "inst": [[1]], "bottom": {"0": 0}}]]))
    assert read_label_record(label, "p")["seg"] == {"0": 1}
    first = source_fingerprint(step, label)
    assert first != source_fingerprint(step, label, {"heal_topology": True})
    step.write_text("changed", encoding="utf-8")
    assert source_fingerprint(step, label) != first


def test_split_priority_and_deterministic_class_coverage():
    cleaned, exclusions = sanitize_splits({"train": ["a", "b", "c", "c"], "val": ["a", "d"], "test": ["b"]})
    assert cleaned == {"test": ["b"], "val": ["a", "d"], "train": ["c"]}
    assert len(exclusions) == 3
    records = [{"part_id": "a", "class_ids": [1]}, {"part_id": "b", "class_ids": [12]},
               {"part_id": "c", "class_ids": [1, 12]}]
    assert class_covering_subset(records, 1)[0]["part_id"] == "c"
    assert class_covering_subset(records, 2) == class_covering_subset(records, 2)


def test_maximum_cardinality_precedes_best_single_iou():
    iou = np.array([[.9, .6], [.55, .1]])
    assert set(_match(iou, iou >= .5)) == {(0, 1), (1, 0)}


def test_pq_requires_strict_half_iou_and_class_correctness():
    report = evaluate_instances([instance([0])], [instance([0, 1])], 2)
    assert report["f1_50"] == 1
    assert report["pq"] == 0
    wrong_class = evaluate_instances([instance([0], 12)], [instance([0])], 1)
    assert wrong_class["f1_exact"] == wrong_class["pq"] == 0
    assert evaluate_instances([], [], 0)["pq"] == 1


def test_instance_id_and_face_permutation_invariance():
    gt = [instance([0, 2], instance_id=88), instance([3], instance_id=2)]
    predicted = [instance([3], instance_id=99), instance([2, 0], instance_id=5)]
    report = evaluate_instances(predicted, gt, 4)
    assert report["f1_exact"] == report["pq"] == 1
    permutation = [3, 1, 0, 2]
    mapped = lambda items: [{**item, "face_ids": [permutation[i] for i in item["face_ids"]]} for item in items]
    assert evaluate_instances(mapped(predicted), mapped(gt), 4)["pq"] == 1


def test_split_merge_and_overlap_failures():
    split = evaluate_instances([instance([0]), instance([1])], [instance([0, 1])], 2)
    assert split["split_gt_indices"] == [0]
    merge = evaluate_instances([instance([0, 1])], [instance([0]), instance([1])], 2)
    assert merge["merge_pred_indices"] == [0]
    with pytest.raises(ValueError):
        evaluate_instances([instance([0]), instance([0, 1])], [], 2)


def test_dataset_aggregation_uses_counts_and_bootstraps_parts():
    perfect = evaluate_instances([instance([0])], [instance([0])], 1)
    missed = evaluate_instances([], [instance([0]), instance([1])], 2)
    summary = aggregate_instance_reports([perfect, missed])
    assert summary["f1_exact"] == pytest.approx(.5)
    assert summary["pq"] == pytest.approx(.5)
    ci = paired_pq_bootstrap([missed], [perfect], repeats=20)
    assert ci["pq_delta"] == 1 and ci["ci95"] == [1, 1]


def test_semantic_stock_protocol_and_absent_classes():
    report = semantic_metrics([1, 24, 1], [1, 24, 12])
    assert report["face_accuracy"] == pytest.approx(2 / 3)
    assert report["macro_f1"] == pytest.approx(1 / 3)
    assert report["stock_id"] == 24 and report["absent_classes_excluded"]


def test_local_fixture_original_instance_count():
    manifest = Path(__file__).resolve().parents[1] / "data/external_benchmarks/mfinstseg_benchmark/mfinstseg_manifest.json"
    if not manifest.exists():
        pytest.skip("local MFInstSeg regression fixtures unavailable")
    records = json.loads(manifest.read_text(encoding="utf-8"))
    decoded = [validate_labels(record)["instances"] for record in records]
    assert len(records) == 16
    assert sum(map(len, decoded)) == 74
    assert len(decoded[0]) == 13
