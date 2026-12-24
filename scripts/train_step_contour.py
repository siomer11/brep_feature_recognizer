"""Fit just the through-step classifier and compare frozen queries on validation."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.instances.data import file_sha256, read_label_record, validate_labels
from src.instances.model import InstanceRecognizer
from src.instances.step_audit import compare_steps
from src.instances.step_contour import CONTOUR_VERSION, FEATURES, STEP_CLASSES, StepContourHead
from src.instances.subtype_calibration import checkpoint_subtype_calibration
from src.instances.training import (collect_predictions, evaluate_cached_predictions,
                                    load_manifest_samples, manifest_digest, read_manifest)


def verify_split(checkpoint, original, subset, data):
    """Require the original validation split and a nested training subset, including labels."""
    lineage = checkpoint["provenance"]
    if manifest_digest(original) != lineage["source_manifest_digest"]:
        raise ValueError("Wrong source manifest for frozen backbone")
    if (data["manifest_digest"] != manifest_digest(subset) or data["split"] != "train"
            or data["version"] != CONTOUR_VERSION or tuple(data["features"]) != FEATURES):
        raise ValueError("Wrong training descriptor source or schema")
    full, local = read_manifest(original)["splits"], read_manifest(subset)
    for split in ("train", "val"):
        def identities(records):
            return {(r["part_id"], r["step_sha256"], r["label_sha256"], r.get("family_id")) for r in records}

        wanted, actual = identities(full[split]), identities(local["splits"][split])
        if not actual <= wanted or (split == "val" and actual != wanted):
            raise ValueError(f"{split} differs from original supervision")
        if not {r[1] for r in actual} <= set(lineage[split + "_step_hashes"]):
            raise ValueError(f"{split} is outside the checkpoint lineage")

    expected = Counter()
    base = subset.resolve().parent / local.get("path_base", ".")
    for r in local["splits"]["train"]:
        path = base / r["label_path"]
        if file_sha256(path) != r["label_sha256"]:
            raise ValueError(f"Label source changed: {path}")
        gt = validate_labels(read_label_record(path, r["part_id"]), r["num_faces"])
        expected.update((r["part_id"], g["class_id"], tuple(g["face_ids"]))
                        for g in gt["instances"] if g["class_id"] in STEP_CLASSES)
    observed = Counter((r["part_id"], r["class_id"], tuple(r["faces"])) for r in data["rows"])
    if observed != expected or {k[1] for k in observed} != set(STEP_CLASSES):
        raise ValueError("Training rows differ from annotated train masks")


def fit(rows, seed, epochs):
    torch.manual_seed(seed)
    x = torch.tensor([r["features"] for r in rows], dtype=torch.float32)
    y = torch.tensor([STEP_CLASSES.index(r["class_id"]) for r in rows])
    if x.shape != (len(rows), len(FEATURES)) or not torch.isfinite(x).all():
        raise ValueError("Invalid training features")
    head = StepContourHead()
    head.center.copy_(x.mean(0))
    head.scale.copy_(x.std(0, unbiased=False).clamp_min(.01))
    # Keep the clean descriptors as the reference distribution. For each
    # instance choose at most one neighboring plane per epoch, independent of
    # how many neighbors it has, so complex outlines cannot dominate.
    variants = [r.get("merged_features", []) for r in rows]
    sizes = torch.tensor([len(v) for v in variants])
    if sizes.sum():
        merged = torch.tensor([v for group in variants for v in group], dtype=x.dtype)
        if merged.shape[1:] != x.shape[1:] or not torch.isfinite(merged).all():
            raise ValueError("Invalid boundary augmentation")
        offsets = sizes.cumsum(0) - sizes
    optimizer = torch.optim.AdamW(head.parameters(), lr=.003)
    for _ in range(epochs):
        features, labels = x, y
        if sizes.sum():
            keep = (sizes > 0) & (torch.rand(len(x)) < .5)
            index = offsets + (torch.rand(len(x)) * sizes).long()
            features = torch.cat((x, merged[index[keep]]))
            labels = torch.cat((y, y[keep]))
        for batch in torch.randperm(len(features)).split(128):
            loss = F.cross_entropy(head(features[batch]), labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return head.eval()


def evaluate(checkpoint, samples):
    model = InstanceRecognizer(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    calibration = checkpoint_subtype_calibration(checkpoint, head_enabled=model.hole_subtypes)
    predictions = collect_predictions(model, samples, "cpu")
    return evaluate_cached_predictions(predictions, samples, "unified", checkpoint["thresholds"],
                                       trained_subtypes=calibration["validated_class_ids"])


def run(args):
    torch.set_num_threads(1)
    base = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if (base["assembly_scope"] != "solid" or base["model_config"]["variant"] != "unified"
            or "step_contour" in base["model_config"] or args.epochs < 1):
        raise ValueError("Expected a frozen per-solid unified model and a positive epoch count")
    data = json.loads(args.features.read_text(encoding="utf-8"))
    verify_split(base, args.source_manifest, args.manifest, data)
    rows = data["rows"]
    if args.ensemble and not all("merged_features" in r for r in rows):
        raise ValueError("Ensemble requires descriptors extracted with --augment")
    head = fit([dict(r, merged_features=[]) for r in rows] if args.ensemble else rows, args.seed, args.epochs)
    weights = {"step_contour_head." + k: v for k, v in head.state_dict().items()}
    if args.ensemble:
        augmented = fit(rows, args.seed, args.epochs)
        weights.update({"step_boundary_head." + k: v for k, v in augmented.state_dict().items()})
    config = dict(version=CONTOUR_VERSION, score_threshold=base["thresholds"]["score_threshold"],
                  mask_threshold=base["thresholds"]["mask_threshold"], ensemble=args.ensemble)
    run_info = dict(**config, seed=args.seed, epochs=args.epochs, device="cpu", torch_version=str(torch.__version__),
                    backbone_frozen=True, base_sha256=file_sha256(args.checkpoint), base_epoch=base["epoch"],
                    manifest_digest=data["manifest_digest"], features_sha256=file_sha256(args.features),
                    merged_variants=sum(len(r.get("merged_features", [])) for r in rows),
                    train_parts=len({r["part_id"] for r in rows}),
                    train_counts=dict(Counter(r["class_id"] for r in rows)), test_accessed=False)
    candidate = dict(base, model_config=dict(base["model_config"], step_contour=config),
                     model_state_dict={**base["model_state_dict"], **weights},
                     epoch=args.epochs, provenance=dict(base["provenance"], step_contour=run_info))
    print("Trained", run_info, flush=True)
    samples = load_manifest_samples(args.manifest, "val", args.cache_dir, geometry=base["model_config"]["use_geometry"],
                                    assembly_scope="solid")
    before = evaluate(base, samples)
    after = evaluate(candidate, samples)
    summary, audit = compare_steps(before, after, samples)
    candidate.update(best_val_pq=after["instances"]["pq"], best_val_metrics=after["instances"])
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    path = out / "step_contour.pt"
    if path.resolve() == args.checkpoint.resolve():
        raise ValueError("Output would overwrite the frozen checkpoint")
    torch.save(candidate, path)
    summary.update(training=run_info, split="val", checkpoint_sha256=file_sha256(path))
    for name, result in (("summary", summary), ("boundary_audit", audit),
                         ("val_parts", after["per_part"])):
        (out / (name + ".json")).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    for key in ("base", "candidate"):
        print(key, summary[key]["steps"]["f1_50"], summary[key]["steps"]["pq"], summary[key]["confusion"])
    print("Verified", summary["verified_masks"], "masks. Wrote", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "source-manifest", "manifest", "features", "cache-dir", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--ensemble", action="store_true", help="Average clean and augmented heads on multi-plane masks")
    run(parser.parse_args())
