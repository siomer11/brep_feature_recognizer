"""Fit two face-ownership tasks on the same nested training set as the contour model."""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.instances.data import file_sha256, load_instance_sample
from src.instances.scoped_training import solid_samples
from src.instances.step_contour import STEP_CLASSES
from src.instances.step_geometry import add_step_geometry
from src.instances.step_ownership import CHAMFER, STEPS, VERSION, OwnershipHead, ownership_features
from src.instances.training import manifest_digest, read_manifest


def training_examples(manifest, cache, checkpoint):
    source = checkpoint["provenance"]
    if source["step_contour"]["manifest_digest"] != manifest_digest(manifest):
        raise ValueError("Training split differs from the frozen contour experiment")
    allowed = set(source["train_step_hashes"]) - set(source["val_step_hashes"])
    data = read_manifest(manifest)
    base = manifest.resolve().parent / data.get("path_base", ".")
    parts, rows = [], []
    for r in data["splits"]["train"]:
        if not set(STEP_CLASSES).intersection(r["class_ids"]):
            continue
        step, label = base / r["step_path"], base / r["label_path"]
        if (r["step_sha256"] not in allowed or file_sha256(step) != r["step_sha256"]
                or file_sha256(label) != r["label_sha256"]):
            raise ValueError(f"Unverified training sources for {r['part_id']}")
        sample = load_instance_sample(step, label, cache)
        add_step_geometry(sample, cache)
        parts.append(r["part_id"])
        for scope in solid_samples(sample):
            y = scope["gt_face_labels"]
            ids = torch.where(torch.isin(y, torch.tensor((*STEPS, CHAMFER))))[0]
            if not len(ids):
                continue
            role, pair, _, _ = ownership_features(scope["prep_inputs"], scope["aag_inputs"], ids)
            rel = torch.as_tensor(scope["gt_inst_matrix"])[ids][:, ids]
            a, b = torch.triu_indices(len(ids), len(ids), 1)
            same = rel[a, b].bool() & (y[ids[a]] != CHAMFER)
            rows.append((role, (y[ids] == CHAMFER).float(), pair[a, b], same.float()))
    if len(parts) != source["step_contour"]["train_parts"]:
        raise ValueError("Contour training coverage changed")
    return tuple(torch.cat(t) for t in zip(*rows)), len(parts)


def fit(examples, seed, epochs):
    torch.manual_seed(seed)
    head = OwnershipHead()
    stats = {}
    for branch, name, (x, y) in ((head.chamfer, "chamfer", examples[:2]), (head.link, "link", examples[2:])):
        if not torch.isfinite(x).all() or not 0 < y.sum() < len(y):
            raise ValueError(f"Invalid {name} supervision")
        optimizer = torch.optim.AdamW(branch.parameters(), lr=.005)
        for _ in range(epochs):
            for idx in torch.randperm(len(x)).split(256):
                loss = F.binary_cross_entropy_with_logits(branch(x[idx]).flatten(), y[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        stats[name] = dict(total=len(y), positives=int(y.sum()))
    return head.eval(), stats


def run(args):
    torch.set_num_threads(1)
    base = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if (args.epochs < 1 or base["assembly_scope"] != "solid" or "step_ownership" in base["model_config"]
            or not base["model_config"]["step_contour"]["ensemble"]):
        raise ValueError("Expected a frozen per-solid contour ensemble and a positive epoch count")
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    path = out / "step_ownership.pt"
    if path.resolve() == args.checkpoint.resolve():
        raise ValueError("Refusing to overwrite the previous model")
    examples, count = training_examples(args.manifest, args.cache_dir, base)
    head, stats = fit(examples, args.seed, args.epochs)
    config = dict(version=VERSION, chamfer_threshold=.95, link_threshold=.9)
    info = dict(**config, train_parts=count, examples=stats, seed=args.seed, epochs=args.epochs,
                manifest_digest=manifest_digest(args.manifest), base_sha256=file_sha256(args.checkpoint),
                base_epoch=base["epoch"], device="cpu", test_accessed=False)
    candidate = dict(base, model_config=dict(base["model_config"], step_ownership=config),
                     model_state_dict={**base["model_state_dict"],
                                       **{"ownership_head." + k: v for k, v in head.state_dict().items()}},
                     epoch=args.epochs, provenance=dict(base["provenance"], step_ownership=info))
    for field in ("best_val_pq", "best_val_metrics"):
        candidate.pop(field, None)
    torch.save(candidate, path)
    (out / "training.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "manifest", "cache-dir", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    run(parser.parse_args())
