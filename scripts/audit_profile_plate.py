"""Audit an already-computed STEP-only result against VP-01 operation records."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # Load the Windows OpenMP runtime before OCC.
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from scripts.generate_sourced_thinwall_testset import measure_witness
from scripts.review_plate_stages import (SAMPLE, DEFAULT_OUT, compare, evaluate, load, predictions, reference,
                                         render, write)
from scripts.plate_audit_page import build
from src.parsing.step_parser import STEPParser

TOLERANCE_MM = 1e-4


def check_tables(doc):
    """The CSV uses operation IDs, the inference result uses instance IDs."""
    with (SAMPLE / "features.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        table = list(csv.DictReader(stream))
    for f, record in zip(doc["features"][1:], table, strict=True):
        p = f["parameters"]
        assert int(record["编号"]) == f["feature_id"]
        assert (record["区域"], record["加工面"], record["几何特征"], record["功能组"]) == (
            p["zone"], p["side"], f["kind"], p["group"])
        assert abs(float(record["名义切深_mm"]) - p["depth_mm"]) < TOLERANCE_MM
        assert int(record["面数"]) == len(f["face_ids"])
        assert sorted(map(int, record["STEP回读面ID"].split())) == sorted(f["face_ids"])
        assert np.allclose([float(record["参考X_mm"]), float(record["参考Y_mm"])], p["xy_mm"],
                           rtol=0, atol=TOLERANCE_MM)
    return len(table)


def compare_parameters(p, d):
    checks = []
    for field, value in p.items():
        # xy_mm is a drawing reference, e.g. the centre of an L-shaped loop.
        # It is not necessarily on the feature or even inside the stock.
        if not field.endswith("_mm") or field == "xy_mm":
            continue
        key = {"depth_mm": "nominal_depth_mm", "pads_mm": "pad_centers_xyz_mm",
               "ends_mm": "end_centers_xyz_mm", "start_z_mm": "entry_center_xyz_mm"}.get(field, field)
        actual = d.get(key)
        check = dict(field=field, expected=value, observed=actual, error_mm=None, status="unresolved")
        checks.append(check)
        if actual is None:
            continue
        expected, observed = np.asarray(value), np.asarray(actual)
        missing = 0
        if field in {"pads_mm", "ends_mm"}:
            dist = cdist(expected, observed[:, :2])
            i, j = linear_sum_assignment(dist)
            delta = dist[i, j]
            missing = len(expected) - len(observed)
            if missing:
                check.update(missing_points=np.delete(expected, i, axis=0).tolist())
        elif field == "start_z_mm":
            delta = np.abs(observed[2] - expected)
        elif field in {"size_mm", "window_mm", "shoulder_mm"}:
            # There is no privileged in-plane axis. The first two lengths
            # are interchangeable, but the shoulder depth must stay last.
            assert expected.shape == observed.shape
            expected[:2] = sorted(expected[:2])
            observed[:2] = sorted(observed[:2])
            delta = np.abs(expected - observed)
        else:
            assert observed.shape == expected.shape
            delta = np.abs(expected - observed)
        error = float(np.max(delta))
        status = "mismatch" if error > TOLERANCE_MM or missing < 0 else "partial" if missing else "match"
        check.update(error_mm=error, status=status)
    return checks


def connectivity(doc, result, predicted):
    owners = {f: row["instance_id"] for row in result["instances"] for f in row["face_ids"]}
    edges = {tuple(sorted((owners[a], owners[b]))) for a, b in result["diagnostics"]["physical_edges"]
             if a in owners and b in owners and owners[a] != owners[b]}
    inspection = result["plate_inspection"]
    assert edges == {tuple(q["instance_ids"]) for q in inspection["contacts"]}
    validation = doc["validation"]
    groups = {g["group_id"]: sorted(predicted[i] for i in g["instance_ids"]) for g in inspection["groups"]}
    assert sorted(n for group in groups.values() for n in group) == list(range(1, len(doc["features"])))
    assert len(groups) == validation["removed_volume_components"]
    circuits = {}
    for name, ids in validation["network_feature_ids"].items():
        group_id, = [k for k, members in groups.items() if members == sorted(ids)]
        circuits[name] = dict(group_id=group_id, operations=sorted(ids))
    return dict(instance_contacts=len(edges), groups=len(groups), circuits=circuits,
                multi_instance_groups=[v for v in groups.values() if len(v) > 1])


def gauges(doc, result):
    raw = STEPParser(heal_topology=False).parse(SAMPLE / doc["step"])
    owners = {f: v for v in result["instances"] for f in v["face_ids"]}
    checked = []
    for gauge in doc["validation"]["measurements"]:
        probe = {key: gauge[key] for key in ("name", "kind", "start_mm", "end_mm", "expected_mm")}
        actual = measure_witness(raw, probe)
        assert gauge["boundary_faces"] == actual["boundary_faces"]
        ids = actual["boundary_faces"][0]["face_ids"]
        operation, = {doc["face_to_operation"][f] for f in ids}
        inst = owners[ids[0]]
        params = inst["plate_evidence"]["dimensions"]
        depth = params.get("head_depth_mm", params["nominal_depth_mm"])
        assert abs(depth - actual["measured_mm"]) <= TOLERANCE_MM
        assert abs(depth - gauge["expected_mm"]) <= TOLERANCE_MM
        checked.append(dict(**actual, operation=operation, measured_depth_mm=depth, instance_id=inst["instance_id"]))
    return checked


def legacy_holes(doc):
    saved = load(SAMPLE / "hole_predictions.json")
    assert saved["sha256"] == doc["sha256"]
    exact = {tuple(sorted(entry["face_ids"])): entry["feature_id"] for entry in doc["features"][1:]}
    rows = saved["predictions"]
    ids = {exact[mask] for r in rows if (mask := tuple(sorted(r["face_ids"]))) in exact}
    return dict(candidates=len(rows), exact_mask=len(ids), exact_operations=sorted(ids))


def run(root, history):
    torch.set_num_threads(2)
    dest = root / "verification"
    result = load(dest / "plate.json")
    doc = reference()
    table_count = check_tables(doc)
    stats, *_ = compare(doc, predictions(doc, result))
    if stats["exact"] != table_count or stats["fine"] != table_count or stats["count"] != table_count:
        raise ValueError(f"Resolve mask/class differences before checking dimensions: {stats}")
    records = {tuple(sorted(v["face_ids"])): v for v in doc["features"][1:]}
    masks = {tuple(sorted(r["face_ids"])): r for r in result["instances"]}
    assert records.keys() == masks.keys()
    predicted = {r["instance_id"]: records[key]["feature_id"] for key, r in masks.items()}
    attachments = []
    summary = Counter()
    operations = []
    with (dest / "建模记录对照.csv").open("w", newline="", encoding="utf-8-sig") as file:
        csvout = csv.writer(file)
        csvout.writerow("CAD编号 区域 加工面 CAD类别 识别实例 识别类别 面数 STEP回读面ID 候选片段 连通组 CAD名义切深_mm 推算切深_mm 实际跨度_mm 相交缩短_mm 限制端面所属CAD操作 可核对尺寸 已匹配参数 部分可见参数 待复核".split())
        for key, feature in records.items():
            inst = masks[key]
            p = feature["parameters"]
            op = feature["feature_id"]
            ev = inst["plate_evidence"]
            dims = ev["dimensions"]
            checks = compare_parameters(p, dims)
            counts = Counter(q["status"] for q in checks)
            summary.update(counts)
            diff = round(p["depth_mm"] - dims["axial_span_mm"], 6)
            limits = [dict(operations=[predicted[i] for i in item["instance_ids"]], **item)
                      for item in ev["limiting_floors"]]
            if abs(diff) > TOLERANCE_MM:
                assert abs(dims["cutaway_mm"] - diff) < TOLERANCE_MM
                assert abs(sum(item["offset_mm"] for item in limits) - diff) < TOLERANCE_MM
                for item in limits:
                    for parent in item["operations"]:
                        assert abs(doc["features"][parent]["parameters"]["depth_mm"] - item["offset_mm"]) < TOLERANCE_MM
                attachments.append(op)
            row = dict(operation=op, instance_id=inst["instance_id"], zone=p["zone"], label=feature["kind"],
                       spans=dims, limits=limits, parameters=checks, notes=ev["measurement_notes"],
                       contacts=sorted(predicted[i] for i in ev["connected_instance_ids"]))
            operations.append(row)
            values = "，".join(item["name"] + " " + item["value"] for item in ev["dimension_labels"])
            csvout.writerow([op, p["zone"], p["side"], feature["kind"], inst["instance_id"], inst["class_cn"],
                             len(key), " ".join(map(str, key)), " ".join(map(str, ev["patches"])), ev["group_id"],
                             p["depth_mm"], dims.get("nominal_depth_mm"), dims["axial_span_mm"], diff,
                             " ".join(str(i) for end in limits for i in end["operations"]), values, counts["match"],
                             counts["partial"], "，".join(row["notes"])])
    partial = [row["operation"] for row in operations if any(q["status"] == "partial" for q in row["parameters"])]
    report = dict(sha256=doc["sha256"], checkpoint=result["provenance"]["checkpoint_sha256"], stats=stats,
                  rows_checked=table_count, legacy_holes=legacy_holes(doc), tolerance_mm=TOLERANCE_MM,
                  connectivity=connectivity(doc, result, predicted), gauges=gauges(doc, result),
                  parameter_counts=dict(summary), shorter_walls=attachments, incomplete_points=partial,
                  operations=operations)
    write(dest / "plate_audit.json", report)
    print("parameters", summary, "shorter walls", attachments, "partial", partial, flush=True)
    print("gauges", len(report["gauges"]), "contacts", report["connectivity"]["instance_contacts"],
          "exact legacy hole masks", report["legacy_holes"]["exact_mask"])
    assert not (summary["mismatch"] or summary["unresolved"])
    assert all(q["field"] == "ends_mm" and len(q["missing_points"]) == 1 for row in operations
               for q in row["parameters"] if q["status"] == "partial")
    folder = root / "reference"
    pack = evaluate(folder, "10_release", "自动复判与尺寸复核", result)
    render(doc, pack, folder / "10_release")
    build(history, extra=(report, pack, dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--history", type=Path, default=DEFAULT_OUT)
    run(**vars(p.parse_args()))
