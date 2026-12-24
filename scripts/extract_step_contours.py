"""Export through-step training descriptors from the audited train split only."""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.instances.data import file_sha256, load_instance_sample
from src.instances.scoped_training import solid_samples
from src.instances.step_contour import CONTOUR_VERSION, FEATURES, STEP_CLASSES, contour_features
from src.instances.training import manifest_digest, read_manifest


def neighbor_masks(graph, geo, masks):
    """Simulate a one-face merge at each planar physical boundary, without its label."""
    i, j = graph["edge_index"]
    physical = (graph["edge_attr"][:, 0] > .5) & (i != j) & (geo[j, 0] > .5)
    i, j = i[physical], j[physical]
    expanded = []
    for mask in masks:
        neighbors = j[mask[i] & ~mask[j]].unique()
        variants = mask.repeat(len(neighbors), 1)
        variants[torch.arange(len(neighbors)), neighbors] = True
        expanded.append(variants)
    return expanded


def extract(manifest_path, cache, output, augment=False):
    manifest = read_manifest(manifest_path)
    base = manifest_path.resolve().parent / manifest.get("path_base", ".")
    rows = []
    for r in manifest["splits"]["train"]:
        if not set(STEP_CLASSES).intersection(r["class_ids"]):
            continue
        step, label = base / r["step_path"], base / r["label_path"]
        if file_sha256(step) != r["step_sha256"] or file_sha256(label) != r["label_sha256"]:
            raise ValueError(f"Training source changed: {r['part_id']}")
        sample = load_instance_sample(step, label, cache)
        if not sample["face_order_verified"] or len(sample["face_ids"]) != r["num_faces"]:
            raise ValueError(f"Unverified face order: {r['part_id']}")
        for scope in solid_samples(sample):
            items = [g for g in scope["gt_instances"] if g["class_id"] in STEP_CLASSES]
            if not items:
                continue
            masks = torch.zeros(len(items), len(scope["face_ids"]), dtype=torch.bool)
            for mask, item in zip(masks, items):
                mask[item["face_ids"]] = True
            geo, graph = scope["prep_inputs"]["geo"], scope["aag_inputs"]
            x = contour_features(geo, graph, masks)
            extra = [{} for _ in items]
            if augment:
                variants = neighbor_masks(graph, geo, masks)
                descriptors = contour_features(geo, graph, torch.cat(variants))
                extra = [dict(merged_features=d.tolist()) for d in descriptors.split([len(v) for v in variants])]
            for item, features, augmented in zip(items, x.tolist(), extra, strict=True):
                rows.append(dict(part_id=r["part_id"], class_id=item["class_id"],
                                 faces=[scope["face_ids"][i] for i in item["face_ids"]], features=features,
                                 **augmented))
        if len(rows) % 1000 < 2:
            print(len(rows), "training instances", flush=True)
    payload = dict(version=CONTOUR_VERSION, features=FEATURES, split="train",
                   manifest_digest=manifest_digest(manifest_path), rows=rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    print(len(rows), "training instances saved to", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--augment", action="store_true", help="Also pool masks including a neighboring plane")
    torch.set_num_threads(1)
    args = parser.parse_args()
    extract(args.manifest, args.cache_dir, args.output, args.augment)
