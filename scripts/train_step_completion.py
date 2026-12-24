"""Fit the optional step completion link head with hard boundary negatives."""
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
from src.instances.step_completion import CompletionHead, VERSION, completion_features
from src.instances.step_contour import STEP_CLASSES
from src.instances.step_geometry import add_step_geometry
from src.instances.step_ownership import STEPS
from src.instances.training import manifest_digest, read_manifest


def extract_examples(sample):
    prep = sample["prep_inputs"]
    ids = torch.where(prep["geo"][:, 0] > .5)[0]
    if len(ids) < 2:
        return None
    labels = sample["gt_face_labels"][ids]
    step = torch.isin(labels, torch.tensor(STEPS))
    features, cp = completion_features(prep, sample["aag_inputs"], ids)
    eligible = (step[:, None] | step[None]) & (cp | (features[:, :, 8] > 0))
    a, b = torch.where(eligible.triu(1))
    if not len(a):
        return None
    y = torch.as_tensor(sample["gt_inst_matrix"])[ids[a], ids[b]]
    stock = ((labels[a] == 24) | (labels[b] == 24)).sum()
    return features[a, b], y.float(), int(stock)


def fit(x, y, seed, epochs):
    if not torch.isfinite(x).all() or not 0 < y.sum() < len(y) or epochs < 1:
        raise ValueError("Invalid link supervision or epoch count")
    torch.manual_seed(seed)
    head = CompletionHead()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.004)
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(256):
            loss = F.binary_cross_entropy_with_logits(head(x[batch]).flatten(), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return head.eval()


def run(args):
    torch.set_num_threads(1)
    base = torch.load(args.base, map_location="cpu", weights_only=False)
    provenance = base["provenance"]
    lineage = provenance["step_ownership"]
    if ("step_completion" in base["model_config"] or base["assembly_scope"] != "solid"
            or manifest_digest(args.manifest) != lineage["manifest_digest"]):
        raise ValueError("Expected the frozen per-solid step ownership model and its training manifest")
    allowed = set(provenance["train_step_hashes"]) - set(provenance["val_step_hashes"])
    data = read_manifest(args.manifest)
    root = args.manifest.resolve().parent / data.get("path_base", ".")
    examples, parts = [], 0
    for row in data["splits"]["train"]:
        if not set(STEP_CLASSES).intersection(row["class_ids"]):
            continue
        step, label = root / row["step_path"], root / row["label_path"]
        if (row["step_sha256"] not in allowed or file_sha256(step) != row["step_sha256"]
                or file_sha256(label) != row["label_sha256"]):
            raise ValueError(f"Unverified training part {row['part_id']}")
        sample = load_instance_sample(step, label, args.cache_dir)
        add_step_geometry(sample, args.cache_dir)
        parts += 1
        for scope in solid_samples(sample):
            batch = extract_examples(scope)
            if batch is not None:
                examples.append(batch)
    if parts != lineage["train_parts"]:
        raise ValueError("Training coverage changed")
    features, targets, stock = zip(*examples)
    x, y = torch.cat(features), torch.cat(targets)
    head = fit(x, y, args.seed, args.epochs)
    config = dict(version=VERSION, link_threshold=.5, semantic_threshold=.8)
    info = dict(**config, base_sha256=file_sha256(args.base), manifest_digest=lineage["manifest_digest"],
                seed=args.seed, epochs=args.epochs, train_parts=parts, pairs=len(x), same=int(y.sum()),
                stock_negatives=sum(stock), device="cpu", test_accessed=False)
    checkpoint = dict(base, model_config=dict(base["model_config"], step_completion=config),
                      model_state_dict={**base["model_state_dict"],
                                        **{"completion_head." + k: v for k, v in head.state_dict().items()}},
                      provenance=dict(provenance, step_completion=info), epoch=args.epochs)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    path = out / "step_completion.pt"
    if path.resolve() == args.base.resolve():
        raise ValueError("Cannot overwrite frozen model")
    torch.save(checkpoint, path)
    (out / "training.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "manifest", "cache-dir", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())
