import pytest

from src.instances.metrics import evaluate_instances
from src.instances.nonhole_metrics import summarize


def diagnose(pred, truth, n):
    part = dict(part_id="part", ground_truth=truth, predictions=pred,
                metrics=evaluate_instances(pred, truth, n))
    summary, cases = summarize([part], {"part": {"num_faces": n}})
    rows = {r["class_id"]: r for r in summary["per_class"]}
    return summary, rows, cases[0]["events"]


def test_class_confusion_is_paired_but_still_counts_as_fp_and_fn():
    summary, rows, events = diagnose([dict(class_id=10, face_ids=[0, 1])],
                                     [dict(class_id=8, face_ids=[0, 1])], 2)
    assert summary["confusion"] == [dict(truth=8, prediction=10, count=1, exact_faces=1, parts=1)]
    assert rows[8]["fn"] == rows[8]["confused_out"] == 1
    assert rows[10]["fp"] == rows[10]["confused_in"] == 1
    assert rows[10]["truth_parts"] == 0
    assert rows[14]["pq"] is None
    assert [e["kind"] for e in events] == ["confusion", "fn", "fp"]


def test_split_keeps_hole_neighbour_and_exact_half_is_f1_hit():
    summary, rows, events = diagnose(
        [dict(class_id=8, face_ids=[0]), dict(class_id=1, face_ids=[1])],
        [dict(class_id=8, face_ids=[0, 1])], 2)
    assert rows[8]["f1_50"] == 1 and rows[8]["pq"] == 0
    assert rows[8]["same_class_split"] == 0
    assert summary["instances"]["split_count"] == rows[8]["cross_class_split"] == 1
    assert [e["kind"] for e in events] == ["partial", "split"]
    assert events[1]["pred_indices"] == [0, 1]
    assert events[1]["class_ids"] == [8]
    assert 1 not in rows


def test_competing_half_masks_are_flagged_as_ambiguous():
    _, rows, events = diagnose(
        [dict(class_id=10, face_ids=[0]), dict(class_id=22, face_ids=[1])],
        [dict(class_id=8, face_ids=[0, 1])], 2)
    assert rows[8]["confused_out"] == 1
    assert next(e for e in events if e["kind"] == "confusion")["tied"]


def test_merge_counts_on_prediction_and_stock_is_counted_by_face():
    summary, rows, events = diagnose(
        [dict(class_id=8, face_ids=[0, 1, 2, 3])],
        [dict(class_id=8, face_ids=[0]), dict(class_id=22, face_ids=[1])], 5)
    assert rows[8]["merge"] == rows[8]["cross_class_merge"] == 1
    assert rows[22]["merge"] == rows[8]["same_class_merge"] == 0
    assert rows[8]["stock_faces"] == 2 and summary["stock_faces"] == 3
    assert next(e for e in events if e["kind"] == "stock")["stock_face_ids"] == [2, 3]
    assert next(e for e in events if e["kind"] == "merge")["gt_indices"] == [0, 1]


def test_stale_report_is_rejected_after_a_mask_change():
    part = dict(part_id="part", ground_truth=[], predictions=[dict(class_id=8, face_ids=[0])],
                metrics=evaluate_instances([], [], 1))
    with pytest.raises(ValueError, match="stored metrics"):
        summarize([part], {"part": {"num_faces": 1}})
