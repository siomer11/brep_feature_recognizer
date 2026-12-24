"""Reproducible single-part training and validation, with locked test access.

Only the requested manifest split is parsed. Threshold selection consumes the
validation split, and test evaluation is a separate explicit CLI action.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import DATA_VERSION, file_sha256, load_instance_sample
from .decoding import decode_predictions
from .losses import instance_loss
from .metrics import aggregate_instance_reports, evaluate_instances, semantic_metrics
from .model import InstanceRecognizer, load_query_initialization, required_num_queries
from .scoped_training import decode_training_predictions, gather_scoped_outputs, solid_samples
from .subtype_calibration import checkpoint_subtype_calibration, trusted_validation_support


def read_manifest(path: str | Path) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("splits"), dict):
        raise ValueError("Expected an audited manifest with a splits object")
    owners, content_owners, family_owners = {}, {}, {}
    for split in ("train", "val", "test"):
        records = manifest["splits"].get(split, [])
        if not isinstance(records, list):
            raise ValueError(f"Manifest split {split} must be a record list")
        for record in records:
            part_id = record.get("part_id")
            if not part_id or not record.get("step_path") or not record.get("label_path"):
                raise ValueError("Manifest records need part_id, step_path and label_path")
            if part_id in owners:
                raise ValueError(f"Duplicate part ID across/within splits: {part_id}")
            owners[part_id] = split
            fingerprint = record.get("step_sha256")
            if fingerprint and fingerprint in content_owners:
                raise ValueError(f"Duplicate STEP contents: {part_id} and {content_owners[fingerprint]}")
            if fingerprint:
                content_owners[fingerprint] = part_id
            family = record.get("family_id")
            if family is not None:
                if not isinstance(family, str) or not family.strip() or family != family.strip():
                    raise ValueError(f"Invalid family ID: {part_id}")
                if family_owners.setdefault(family, split) != split:
                    raise ValueError(f"Geometry family crosses splits: {family}")
    return manifest


def manifest_digest(path: str | Path) -> str:
    """Portable digest over immutable split IDs/source hashes, excluding paths."""
    manifest = read_manifest(path)
    payload = {"data_version": manifest.get("data_version"), "splits": {
        split: sorted([
            {**{key: record.get(key) for key in ("part_id", "step_sha256", "label_sha256")},
             **({"family_id": record["family_id"]} if "family_id" in record else {})}
            for record in manifest["splits"].get(split, [])
        ], key=lambda record: record["part_id"])
        for split in ("train", "val", "test")
    }}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_manifest_samples(path: str | Path, split: str, cache_dir: str | Path | None = None,
                          *, geometry=False, assembly_scope="whole", solid_geo_normalization=False,
                          step_geometry=False) -> list[dict]:
    """Load exactly one split, verifying saved hashes and face mapping on load."""
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be train, val or test")
    if assembly_scope not in {"whole", "solid"}:
        raise ValueError("assembly_scope must be whole or solid")
    path = Path(path).resolve()
    manifest = read_manifest(path)
    records = manifest["splits"].get(split, [])
    path_base = Path(manifest.get("path_base", "."))
    if not path_base.is_absolute():
        path_base = path.parent / path_base
    samples = []
    for record in records:
        paths = []
        for key, hash_key in (("step_path", "step_sha256"), ("label_path", "label_sha256")):
            source_path = Path(record[key])
            if not source_path.is_absolute():
                source_path = path_base / source_path
            if record.get(hash_key) and file_sha256(source_path) != record[hash_key]:
                raise ValueError(f"Source changed after audit: {record['part_id']} {key}")
            paths.append(source_path)
        preprocessing = {"solid_geo_normalization": True} if solid_geo_normalization else {}
        sample = load_instance_sample(paths[0], paths[1], cache_dir, **preprocessing)
        if geometry:
            from .unified_data import add_geometry_evidence
            add_geometry_evidence(sample, cache_dir)
        if step_geometry:
            from .step_geometry import add_step_geometry
            add_step_geometry(sample, cache_dir)
        sample["manifest_part_id"] = record["part_id"]
        sample["manifest_split"] = split
        sample["family_id"] = record.get("family_id")
        if split == 'test' and manifest.get('source') in ('parametric_assembly_benchmark',
                                                         'parametric_complex_assembly_benchmark'):
            sample['assembly_benchmark_labels'] = json.loads(paths[1].read_text(encoding='utf-8-sig'))
        if assembly_scope == "solid":
            sample["scopes"] = solid_samples(sample)
        samples.append(sample)
    return samples


def nested_training_subset(samples: list[dict], fraction: float, seed: int = 42) -> list[dict]:
    """A seeded hash ordering gives nested 1%/10%/100% supervised subsets."""
    if not 0 < fraction <= 1:
        raise ValueError("label_fraction must lie in (0,1]")
    ordered = sorted(samples, key=lambda sample: hashlib.sha256(
        f"{seed}:{sample.get('manifest_part_id', sample.get('part_name', ''))}".encode()
    ).hexdigest())
    return ordered[:max(1, math.ceil(len(ordered) * fraction))] if ordered else []


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sample_to_device(sample: dict, device):
    return (
        {key: value.to(device) for key, value in sample["prep_inputs"].items()},
        {key: value.to(device) for key, value in sample["aag_inputs"].items()},
        sample["dfs_perm"].to(device), sample["dfs_inv_perm"].to(device),
    )


def forward_sample(model, sample, device):
    return model(*sample_to_device(sample, device))


def _cpu_predictions(output):
    tensors = {key: value.detach().cpu() for key, value in output.items()
            if key in {"semantic_logits", "physical_pairs", "boundary_logits", "query_class_logits", "mask_logits",
                       "hole_subtype_logits", "step_contour_masks", "step_contour_logits", "step_branch_probs"}
            or key.startswith("ownership_")}
    for key in ("candidate_rows", "candidate_config"):
        if key in output:
            tensors[key] = output[key]
    return tensors


@torch.no_grad()
def collect_predictions(model, samples, device):
    model.eval()
    predictions = []
    for sample in samples:
        scopes = sample.get("scopes")
        if scopes is None:
            predictions.append(_cpu_predictions(forward_sample(model, sample, device)))
        else:
            local = [_cpu_predictions(forward_sample(model, scope, device)) for scope in scopes]
            predictions.append(gather_scoped_outputs(scopes, local, len(sample["face_ids"])))
    return predictions


def evaluate_cached_predictions(predictions, samples, variant, thresholds, *, diagnostics=False, summary_only=False,
                                report_holes=False, trained_subtypes=()):
    if len(predictions) != len(samples) or not samples:
        raise ValueError("Evaluation requires equal, nonempty predictions and samples")
    reports, semantic_pred, semantic_gt, per_part = [], [], [], []
    diagnostic_reports = {key: [] for key in ("gt_foreground_gt_boundary", "pred_foreground_gt_boundary",
                                              "gt_foreground_pred_boundary", "full_boundary_prediction")}
    by_class = {category: [] for category in range(24)}
    thresholds = dict(thresholds)
    subtype_threshold = thresholds.pop("subtype_threshold", .5)
    for output, sample in zip(predictions, samples):
        predicted = decode_training_predictions(output, variant, thresholds)
        truth = sample["gt_instances"]
        labels = np.asarray(sample["gt_face_labels"])
        report = evaluate_instances(predicted, truth, len(labels), include_per_class=not summary_only)
        reports.append(report)
        if summary_only:
            continue
        semantic_pred.extend(output["semantic_logits"].argmax(-1).tolist())
        semantic_gt.extend(labels.tolist())
        per_part.append({"part_id": sample.get("manifest_part_id", sample.get("part_name")),
                         "family_id": sample.get("family_id"),
                         "metrics": report, "predictions": predicted, "ground_truth": truth})
        for category, category_report in report["per_class"].items():
            by_class[int(category)].append(category_report)
        if diagnostics:
            pairs = output["physical_pairs"]
            relation = torch.as_tensor(sample["gt_inst_matrix"])
            cuts = 1 - relation[pairs[0], pairs[1]]
            gt_boundary = cuts.float() * 40 - 20
            gt_semantic = torch.full_like(output["semantic_logits"], -20)
            gt_semantic[torch.arange(len(labels)), torch.as_tensor(labels)] = 20
            pred_boundary = output.get("boundary_logits")
            if pred_boundary is None:
                pred_labels = output["semantic_logits"].argmax(-1)
                pred_boundary = (pred_labels[pairs[0]] != pred_labels[pairs[1]]).float() * 40 - 20
            combinations = {
                "gt_foreground_gt_boundary": (gt_semantic, gt_boundary),
                "pred_foreground_gt_boundary": (output["semantic_logits"], gt_boundary),
                "gt_foreground_pred_boundary": (gt_semantic, pred_boundary),
                "full_boundary_prediction": (output["semantic_logits"], pred_boundary),
            }
            for name, (semantic, boundary) in combinations.items():
                diagnostic_output = {**output, "semantic_logits": semantic, "boundary_logits": boundary}
                diagnostic_instances = decode_predictions(diagnostic_output, "boundary", **thresholds)
                diagnostic_reports[name].append(evaluate_instances(
                    diagnostic_instances, truth, len(labels), include_per_class=False))
    if summary_only:
        return {"instances": aggregate_instance_reports(reports)}
    result = {"instances": aggregate_instance_reports(reports),
              "semantic": semantic_metrics(np.asarray(semantic_pred), np.asarray(semantic_gt)),
              "per_part": per_part}
    result["per_class"] = []
    for category, class_reports in by_class.items():
        result["per_class"].append({"class_id": category,
            "num_truth": sum(report["num_truth"] for report in class_reports),
            "num_predicted": sum(report["num_predicted"] for report in class_reports),
            **aggregate_instance_reports(class_reports)})
    if diagnostics:
        result["boundary_oracle_diagnostics"] = {
            name: aggregate_instance_reports(values) for name, values in diagnostic_reports.items()
        }
        result["boundary_oracle_note"] = "Physical-connectivity diagnostic, not a general IoU upper bound"
        result["boundary_prediction_source"] = "semantic_class_equality" if variant == "semantic" else "learned_boundary_head"
    if report_holes or variant == "unified":
        from .unified_metrics import hole_metrics
        result["holes"] = hole_metrics(predictions, samples, per_part, trained_subtypes, subtype_threshold)
    return result


def select_validation_thresholds(predictions, samples, variant, *, hole_ablation=False):
    """Select operating thresholds using validation PQ, then exact-instance F1."""
    candidates = [{"score_threshold": 0.5, "mask_threshold": 0.5, "join_threshold": 0.5}] if variant == "semantic" else (
        [{"score_threshold": score, "mask_threshold": mask, "join_threshold": 0.5}
         for score in (0.1, 0.25, 0.5, 0.75)
         for mask in ((0.4, 0.5, 0.6) if variant == "unified" or hole_ablation else (0.5,))]
        if variant in {"query", "unified"} else
        [{"score_threshold": 0.5, "mask_threshold": 0.5, "join_threshold": join}
         for join in (0.3, 0.5, 0.7)]
    )
    best_key, best_thresholds, best_report = None, None, None
    for thresholds in candidates:
        report = evaluate_cached_predictions(predictions, samples, variant, thresholds, summary_only=True)
        metrics = report["instances"]
        distance = sum(abs(thresholds[k] - .5) for k in ("score_threshold", "join_threshold", "mask_threshold"))
        key = (metrics["pq"], metrics["f1_exact"], metrics["f1_75"], -distance)
        if best_key is None or key > best_key:
            best_key, best_thresholds, best_report = key, thresholds, report
    return best_thresholds, best_report


def select_subtype_threshold(predictions, samples, variant, thresholds, trained_subtypes, *,
                             validation_domain='primary'):
    support = trusted_validation_support(samples)
    eligible = sorted(support.keys() & set(trained_subtypes))
    calibration = {
        'status': 'no_trusted_validation' if trained_subtypes else 'no_trained_subtypes',
        'source_split': 'val',
        'validation_domain': validation_domain,
        'trusted_support_by_class': {str(category): support[category] for category in sorted(support)},
    }
    if not eligible:
        return calibration

    best, selected, true_positives = None, None, {}
    for candidate in (.15, .3, .5, .7):
        report = evaluate_cached_predictions(predictions, samples, variant,
            {**thresholds, "subtype_threshold": candidate}, trained_subtypes=eligible)
        metric = report["holes"]["subtypes"]
        if metric["macro_f1"] is None:
            continue
        macro_f1 = sum(metric['per_class'][str(category)]['f1'] for category in eligible) / len(eligible)
        key = (macro_f1, -abs(candidate - .5))
        if best is None or key > best:
            best, selected = key, candidate
            true_positives = {str(category): metric['per_class'][str(category)]['tp'] for category in eligible}
    if best is None:
        return {**calibration, 'status': 'unscored_validation'}
    calibration.update(true_positives_by_class=true_positives, validation_macro_f1=best[0])
    if not any(true_positives.values()):
        return {**calibration, 'status': 'no_validation_true_positives'}
    return {**calibration, 'status': 'validated', 'threshold': selected}


def train_epoch(model, samples, optimizer, device, *, seed, accumulation_steps=4, boundary_weight=1.0,
                freeze_backbone=False, hole_separation_weight=0.0):
    if accumulation_steps < 1 or not samples:
        raise ValueError("Training requires samples and positive accumulation_steps")
    model.train()
    if freeze_backbone:
        model.backbone.eval()
    ordered = list(samples)
    random.Random(seed).shuffle(ordered)
    totals = {}
    for start in range(0, len(ordered), accumulation_steps):
        chunk = ordered[start:start + accumulation_steps]
        optimizer.zero_grad(set_to_none=True)
        for sample in chunk:
            outputs = forward_sample(model, sample, device)
            semantic_only = model.variant == "semantic"
            loss = instance_loss(outputs, sample["gt_face_labels"],
                                 None if semantic_only else sample["gt_instances"],
                                 None if semantic_only else sample["gt_inst_matrix"], boundary_weight=boundary_weight,
                                 hole_separation_weight=hole_separation_weight,
                                 reviewed_hole_pairs=sample.get("reviewed_hole_pairs"))
            if not torch.isfinite(loss["total"]):
                raise ValueError(f"Non-finite loss for {sample.get('part_name')}")
            (loss["total"] / len(chunk)).backward()
            for key, value in loss.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach())
        nn.utils.clip_grad_norm_([parameter for parameter in model.parameters() if parameter.requires_grad], 1.0)
        optimizer.step()
    return {key: value / len(samples) for key, value in totals.items()}


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _lineage_values(provenance, field, splits=("train", "val")):
    values = set()
    while provenance:
        for split in splits:
            values.update(provenance.get(f"{split}_{field}", []))
        provenance = provenance.get("initialization", {}).get("provenance", {})
    return values


def train_from_manifest(args):
    """Execute a clean, reproducible training run. Never loads the test split."""
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    seed_everything(args.seed)
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    unified = args.variant == "unified"
    report_holes = unified or getattr(args, "hole_metrics", False)
    assembly_scope = getattr(args, "assembly_scope", None) or "whole"
    solid_geo_normalization = getattr(args, "solid_geo_normalization", False)
    multiscale_attention = getattr(args, "multiscale_physical_attention", False)
    if getattr(args, "initialize_query", None) and (solid_geo_normalization or multiscale_attention):
        raise ValueError("Housing architecture ablations require a clean initialization")
    load_options = dict(geometry=unified, assembly_scope=assembly_scope)
    if solid_geo_normalization:
        load_options['solid_geo_normalization'] = True
    primary = read_manifest(args.manifest)
    supplement_path = getattr(args, "subtype_supplement_manifest", None)
    supplement_repeats = getattr(args, "supplement_repeats", 1)
    if type(supplement_repeats) is not int or supplement_repeats < 1:
        raise ValueError("Supplement repeats must be a positive integer")
    if supplement_repeats != 1 and not supplement_path:
        raise ValueError("Repeating samples requires a subtype supplement manifest")
    if supplement_path:
        from .subtype_supplement import require_subtype_labels, validate_supplement

        supplement = read_manifest(supplement_path)
        validate_supplement(primary, supplement)
    train_all = load_manifest_samples(args.manifest, "train", args.cache_dir, **load_options)
    validation = load_manifest_samples(args.manifest, "val", args.cache_dir, **load_options)
    if not train_all or not validation:
        raise ValueError("Training requires nonempty train and val splits; no test fallback is permitted")
    training = nested_training_subset(train_all, args.label_fraction, args.seed)
    subtype_validation = validation
    supplement_provenance = None
    supplemental_scopes = []
    if supplement_path:
        extra_training = load_manifest_samples(supplement_path, "train", args.cache_dir, **load_options)
        subtype_validation = load_manifest_samples(supplement_path, "val", args.cache_dir, **load_options)
        extra_selected = nested_training_subset(extra_training, args.label_fraction, args.seed)
        require_subtype_labels(extra_selected, 'selected train subset')
        require_subtype_labels(subtype_validation, 'val')
        supplemental_scopes = [scope for sample in extra_selected for scope in sample.get('scopes', (sample,))]
        supplement_provenance = dict(
            manifest_digest=manifest_digest(supplement_path), manifest_sha256=file_sha256(supplement_path),
            source=supplement.get('source', 'unspecified'),
            base_training_parts=len(training), supplemental_training_parts=len(extra_selected),
            repeats_per_epoch=supplement_repeats,
            subtype_validation_parts=len(subtype_validation),
            train_part_ids=[sample['manifest_part_id'] for sample in extra_selected],
            val_part_ids=[sample['manifest_part_id'] for sample in subtype_validation],
            family_ids_declared_in_both_manifests=all(
                row.get('family_id') for manifest in (primary, supplement)
                for records in manifest['splits'].values() for row in records),
        )
        train_all += extra_training
        training += extra_selected
    validation_lineage = validation if subtype_validation is validation else validation + subtype_validation
    scoped_training = [scope for sample in training for scope in sample.get("scopes", (sample,))]
    scoped_training.extend(supplemental_scopes * (supplement_repeats - 1))
    train_all_hashes = {file_sha256(sample["step_path"]) for sample in train_all}
    validation_hashes = {file_sha256(sample["step_path"]) for sample in validation_lineage}
    if train_all_hashes & validation_hashes:
        raise ValueError("Training/validation STEP contents overlap")
    counts = [len(scope["gt_instances"]) for sample in train_all + validation_lineage
              for scope in sample.get("scopes", (sample,))]
    num_queries = required_num_queries(counts, args.num_queries)
    backbone_kwargs = {"separate_relations": args.separate_relations,
                       "use_absolute_position": not args.no_absolute_position}
    if solid_geo_normalization:
        backbone_kwargs['solid_geo_normalization'] = True
    if multiscale_attention:
        backbone_kwargs['multiscale_physical_attention'] = True
    decoder_layers = 3
    if getattr(args, "compact", False):
        backbone_kwargs.update(token_dim=64, gat_layers=1, tf_layers=1)
        decoder_layers = 1
    query_path = getattr(args, "initialize_query", None)
    resize_query = getattr(args, "resize_query_initialization", False)
    initialization = {"kind": "random_clean_initialization"}
    if query_path:
        query = torch.load(query_path, map_location="cpu", weights_only=False)
        source = query.get("provenance", {})
        source_hashes = _lineage_values(source, "step_hashes")
        if (not source.get("train_step_hashes") or not source.get("val_step_hashes")
                or not source_hashes.issubset(train_all_hashes | validation_hashes)):
            raise ValueError("Query initialization requires traceable train/validation sources in this split")
        if (not _lineage_values(source, "step_hashes", ("train",)).issubset(train_all_hashes)
                or not _lineage_values(source, "step_hashes", ("val",)).issubset(validation_hashes)):
            raise ValueError("Query weights may only be fitted using this training partition")
        config = query.get("model_config", {})
        backbone_kwargs = config.get("backbone_kwargs", {})
        decoder_layers = config.get("decoder_layers", 3)
        source_queries = config.get("num_queries", 64)
        if not resize_query and source_queries < (num_queries if assembly_scope == "solid" else max(counts)):
            raise ValueError("Query checkpoint capacity is below requirements; use --resize-query-initialization for training")
        num_queries = max(source_queries, num_queries) if resize_query else source_queries
    model = InstanceRecognizer(
        variant=args.variant, num_queries=num_queries, backbone_kwargs=backbone_kwargs, decoder_layers=decoder_layers,
        hole_subtypes=not getattr(args, "no_hole_subtypes", False),
    ).to(device)
    if query_path:
        initialization = {"kind": "explicit_query_checkpoint", "sha256": file_sha256(query_path),
                          "provenance": source, **load_query_initialization(
                              model, query, query_resize_seed=args.seed if resize_query else None)}
    if args.pretrained_backbone:
        pretrained = torch.load(args.pretrained_backbone, map_location="cpu", weights_only=False)
        if "backbone_state_dict" not in pretrained:
            raise ValueError("Expected explicit backbone_state_dict; legacy untraceable checkpoints are not accepted")
        provenance = pretrained.get("provenance", {})
        if provenance.get("source_split") != "train":
            raise ValueError("Pretrained backbone must record provenance.source_split='train'")
        pretrained_hashes = set(provenance.get("train_step_hashes", []))
        if not pretrained_hashes or not pretrained_hashes.issubset(train_all_hashes):
            raise ValueError("Pretraining sources must be recorded and belong to this manifest's training partition")
        model.backbone.load_state_dict(pretrained["backbone_state_dict"], strict=True)
        initialization = {"kind": "explicit_pretrained_backbone", "sha256": file_sha256(args.pretrained_backbone),
                          "provenance": provenance}
    if args.freeze_backbone:
        for parameter in model.backbone.parameters():
            parameter.requires_grad_(False)
    backbone_parameters, head_parameters = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (backbone_parameters if name.startswith("backbone.") else head_parameters).append(parameter)
    optimizer = torch.optim.AdamW([
        {"params": backbone_parameters, "lr": args.backbone_lr},
        {"params": head_parameters, "lr": args.lr},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    provenance = {
        "source_manifest_digest": manifest_digest(args.manifest),
        "manifest_sha256": file_sha256(args.manifest), "data_version": DATA_VERSION,
        "source": primary.get("source", "unspecified"),
        "seed": args.seed, "label_fraction": args.label_fraction, "initialization": initialization,
        "train_part_ids": [sample.get("manifest_part_id") for sample in training],
        "train_fingerprints": [sample["fingerprint"] for sample in training],
        "val_fingerprints": [sample["fingerprint"] for sample in validation_lineage],
        "train_step_hashes": sorted({file_sha256(sample["step_path"]) for sample in training}),
        "val_step_hashes": sorted(validation_hashes),
        "train_family_ids": sorted({sample["family_id"] for sample in training if sample["family_id"]}),
        "val_family_ids": sorted({sample["family_id"] for sample in validation_lineage if sample["family_id"]}),
        "test_accessed": False, "freeze_backbone": args.freeze_backbone,
        "torch_version": torch.__version__, "device": str(device),
    }
    if supplement_provenance is not None:
        provenance["subtype_supplement"] = supplement_provenance
    extra_checkpoint_fields = {"assembly_scope": assembly_scope}
    trained_subtypes = ()
    if unified:
        from src.holes.evidence import HOLE_EVIDENCE_VERSION
        supervised = [instance for sample in training for instance in sample["gt_instances"]
                      if model.hole_subtypes and "hole_subtype_id" in instance]
        trained_subtypes = sorted({item["hole_subtype_id"] for item in supervised})
        extra_checkpoint_fields.update(hole_evidence_version=HOLE_EVIDENCE_VERSION,
            hole_subtype_supervision=dict(trained_class_ids=trained_subtypes,
                matched_training_instances=len(supervised),
                source_counts=dict(Counter(item["hole_subtype_source"] for item in supervised))))
    if report_holes:
        extra_checkpoint_fields["report_holes"] = True
    save_json(output_dir / "run_config.json", {**vars(args), "provenance": provenance,
               "num_queries": num_queries, "num_train": len(training), "num_val": len(validation),
               "num_train_scopes": len(scoped_training)})
    best_key, history = None, []
    for epoch in range(1, args.epochs + 1):
        losses = train_epoch(model, scoped_training, optimizer, device, seed=args.seed + epoch,
                             accumulation_steps=args.accumulation_steps, boundary_weight=args.boundary_weight,
                             freeze_backbone=args.freeze_backbone)
        predictions = collect_predictions(model, validation, device)
        thresholds, validation_report = select_validation_thresholds(
            predictions, validation, args.variant, hole_ablation=report_holes)
        metrics = validation_report["instances"]
        key = (metrics["pq"], metrics["f1_exact"], metrics["f1_75"])
        if unified:
            separate_subtype_validation = subtype_validation is not validation
            subtype_predictions = (collect_predictions(model, subtype_validation, device)
                                   if trained_subtypes and separate_subtype_validation else predictions)
            calibration = select_subtype_threshold(subtype_predictions, subtype_validation, args.variant,
                thresholds, trained_subtypes, validation_domain='supplemental' if separate_subtype_validation else 'primary')
            if calibration['status'] == 'validated':
                thresholds['subtype_threshold'] = calibration['threshold']
                if not separate_subtype_validation:
                    key += (calibration['validation_macro_f1'],)
            extra_checkpoint_fields['hole_subtype_calibration'] = calibration
            validation_report['hole_subtype_calibration'] = calibration
        record = {"epoch": epoch, "losses": losses, "val": metrics, "thresholds": thresholds,
                  "learning_rates": [group["lr"] for group in optimizer.param_groups]}
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        if best_key is None or key > best_key:
            best_key = key
            torch.save({"model_state_dict": model.state_dict(), "model_config": model.config,
                        "thresholds": thresholds, "provenance": provenance, "epoch": epoch,
                        "best_val_pq": metrics["pq"], "best_val_metrics": metrics,
                        "boundary_weight": args.boundary_weight, **extra_checkpoint_fields}, output_dir / "best.pt")
            save_json(output_dir / "best_val_report.json", validation_report)
        scheduler.step()
        save_json(output_dir / "history.json", history)
    checkpoint = torch.load(output_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    calibration = checkpoint_subtype_calibration(checkpoint, head_enabled=unified and model.hole_subtypes)
    final = evaluate_cached_predictions(collect_predictions(model, validation, device), validation,
        args.variant, checkpoint["thresholds"], diagnostics=True,
        report_holes=report_holes, trained_subtypes=calibration['validated_class_ids'])
    complex_validation = bool(supplement_path and supplement.get('source') == 'parametric_complex_assembly_benchmark')
    if unified:
        final['hole_subtype_calibration'] = calibration
    if subtype_validation is not validation and (complex_validation or calibration['status'] == 'validated'):
        subtype_report = evaluate_cached_predictions(
            collect_predictions(model, subtype_validation, device), subtype_validation,
            args.variant, checkpoint['thresholds'], report_holes=True, trained_subtypes=calibration['validated_class_ids'])
        final['supplemental_subtype_validation'] = subtype_report['holes']['subtypes']
        if complex_validation:
            final['complex_housing_validation'] = dict(pq=subtype_report['instances']['pq'],
                                                       hole_f1_50=subtype_report['holes']['instances']['f1_50'])
    final.update({"split": "val", "provenance": provenance, "checkpoint_epoch": checkpoint["epoch"],
                  "assembly_scope": assembly_scope})
    save_json(output_dir / "best_val_report.json", final)
    return {"checkpoint": str((output_dir / "best.pt").resolve()), "best_val": final["instances"],
            "num_train": len(training), "num_val": len(validation), "test_accessed": False}


def evaluate_test_from_manifest(args):
    if not args.checkpoint:
        raise ValueError("--evaluate-test requires --checkpoint")
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if "model_config" not in checkpoint or "thresholds" not in checkpoint:
        raise ValueError("Test evaluation requires a frozen instance checkpoint with model_config and thresholds")
    trained_digest = checkpoint.get("provenance", {}).get("source_manifest_digest")
    actual_digest = manifest_digest(args.manifest)
    if trained_digest != actual_digest and not args.external_evaluation:
        raise ValueError("Manifest differs from training; use --external-evaluation only for a separately declared domain")
    assembly_scope = checkpoint.get("assembly_scope", "whole")
    if getattr(args, "assembly_scope", None) not in (None, assembly_scope):
        raise ValueError("Test assembly scope must match the frozen validation protocol")
    model = InstanceRecognizer(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    geometry = model.variant == "unified" and model.use_geometry
    if geometry:
        from src.holes.evidence import HOLE_EVIDENCE_VERSION
        if checkpoint.get("hole_evidence_version") != HOLE_EVIDENCE_VERSION:
            raise ValueError("Checkpoint hole evidence schema does not match the extractor")
    load_options = {"geometry": True} if geometry else {}
    if "step_ownership" in checkpoint["model_config"]:
        load_options["step_geometry"] = True
    if assembly_scope == "solid":
        load_options["assembly_scope"] = assembly_scope
    if checkpoint["model_config"].get("backbone_kwargs", {}).get("solid_geo_normalization", False):
        load_options["solid_geo_normalization"] = True
    samples = load_manifest_samples(args.manifest, "test", args.cache_dir, **load_options)
    if not samples:
        raise ValueError("Locked test split is empty")
    provenance = checkpoint.get("provenance", {})
    known_hashes = _lineage_values(provenance, "step_hashes")
    if not provenance.get("train_step_hashes") or not provenance.get("val_step_hashes"):
        raise ValueError("Test evaluation requires traceable training and validation STEP hashes")
    if known_hashes.intersection(file_sha256(sample["step_path"]) for sample in samples):
        raise ValueError("Test STEP contents overlap training, validation or pretraining, including external evaluation")
    if _lineage_values(provenance, "family_ids").intersection(sample.get("family_id") for sample in samples):
        raise ValueError("Test geometry families overlap training or validation lineage")
    if model.variant in {"query", "unified"} and any(
        len(scope["gt_instances"]) > model.num_queries for sample in samples for scope in sample.get("scopes", (sample,))
    ):
        raise ValueError("Test instance count exceeds frozen query capacity; report this limitation without truncating truth")
    unified = model.variant == 'unified'
    calibration = checkpoint_subtype_calibration(checkpoint, head_enabled=unified and model.hole_subtypes)
    thresholds = dict(checkpoint['thresholds'])
    if unified and calibration['threshold'] is None:
        thresholds.pop('subtype_threshold', None)
    report = evaluate_cached_predictions(collect_predictions(model, samples, device), samples,
        model.variant, thresholds, diagnostics=True,
        report_holes=checkpoint.get("report_holes", False) or getattr(args, "hole_metrics", False),
        trained_subtypes=calibration['validated_class_ids'])
    if unified:
        report['hole_subtype_calibration'] = calibration
    if samples[0].get('assembly_benchmark_labels') is not None:
        from .assembly_metrics import assembly_challenge_metrics

        labels = {sample['manifest_part_id']: sample['assembly_benchmark_labels'] for sample in samples}
        report['assembly_challenges'] = assembly_challenge_metrics(report['per_part'], labels)
    report.update({"split": "test", "external_evaluation": args.external_evaluation,
        "assembly_scope": assembly_scope, "model_variant": model.variant,
        "test_step_hashes": sorted(file_sha256(sample["step_path"]) for sample in samples),
        "checkpoint_sha256": file_sha256(args.checkpoint), "source_manifest_digest": actual_digest,
        "thresholds": thresholds, "threshold_source": "frozen_validation_selection",
        "training_provenance": checkpoint.get("provenance")})
    output = Path(args.output_dir) / "test_report.json"
    save_json(output, report)
    return {"report": str(output.resolve()), "test_metrics": report["instances"],
            "thresholds_frozen": True}
