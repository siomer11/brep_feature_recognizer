"""Prepare independent synthetic labels or run the three unified ablations."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ARMS = {
    "query": ["--variant", "query"],
    "query_geometry": ["--variant", "unified", "--no-hole-subtypes"],
    "query_geometry_subtypes": ["--variant", "unified"],
}


def prepare_synthetic(source, destination, seed):
    """Recover cut faces from the prior box-and-cutter construction protocol."""
    import numpy as np
    from src.holes.crosswalk import compatible_subtypes
    from src.holes.taxonomy import HOLE_CLASSES
    from src.instances.data import file_sha256
    from src.instances.training import save_json
    from src.parsing.step_parser import STEPParser

    source, destination = Path(source).resolve(), Path(destination).resolve()
    types = {row["en"]: row["class_id"] for row in HOLE_CLASSES}
    groups, excluded = defaultdict(list), Counter()
    seen = set()
    for row in json.loads(source.read_text(encoding="utf-8")):
        features = row["gt_features"]
        double = len(features) == 2 and row["part_id"] % 6 == 5
        if len(features) != 1 and not double:
            excluded["unknown_cutter_placement"] += 1
            continue
        parents = [1 if f["is_through"] else 12 for f in features]
        subtypes = [types[f["type"]] for f in features]
        if any(subtype not in compatible_subtypes(parent) or subtype == 9
               for parent, subtype in zip(parents, subtypes)):
            excluded["taxonomy_or_instance_scope"] += 1
            continue
        name = Path(row["part_name"]).name
        path = source.parent / name
        fingerprint = file_sha256(path)
        if fingerprint in seen:
            excluded["duplicate_step"] += 1
            continue
        part = STEPParser(heal_topology=False).parse(path)
        planes = [i for i, feature in enumerate(part.face_analytical_info) if feature["type_id"] == 0]
        stock_faces = set()
        for dimension in range(3):
            aligned = [i for i in planes if abs(part.face_normals[i, dimension]) > 1 - 1e-8]
            for sign in (-1, 1):
                boundary = max(aligned, key=lambda i: sign * part.face_centroids[i, dimension])
                if np.sign(part.face_normals[boundary, dimension]) == sign:
                    stock_faces.add(boundary)
        cut = sorted(set(range(part.num_faces)) - stock_faces)
        masks = [cut]
        if double:
            # The generator applies separate cutters centered at x=-22 and x=22.
            masks = [[i for i in cut if sign * part.face_centroids[i, 0] > 1e-6] for sign in (-1, 1)]
            left = set(masks[0])
            if any(j in left for i in masks[1] for j, _ in part.face_adj_list[i]):
                excluded["cutters_touch"] += 1
                continue
        if len(stock_faces) != 6 or not all(masks) or sum(map(len, masks)) != len(cut):
            excluded["unexpected_stock_or_cut_topology"] += 1
            continue
        labels = [24] * part.num_faces
        matrix = np.zeros((part.num_faces, part.num_faces), dtype=int)
        annotations = []
        for parent, subtype, mask in zip(parents, subtypes, masks):
            for i in mask:
                labels[i] = parent
            matrix[np.ix_(mask, mask)] = 1
            annotations.append(dict(subtype_id=subtype, face_ids=mask, source="parametric_generator"))
        target = destination / "labels" / f"{path.stem}.json"
        save_json(target, dict(seg=labels, inst=matrix.tolist(), hole_subtypes=annotations,
                               label_source="parametric_generator"))
        record = dict(part_id=path.stem, step_path=str(path), label_path=str(target),
                      step_sha256=fingerprint, label_sha256=file_sha256(target),
                      subtype_ids=subtypes)
        groups[tuple(subtypes) if not double else ("double",)].append(record)
        seen.add(fingerprint)

    splits = {"train": [], "val": [], "test": []}
    rng = random.Random(seed)
    for _, records in sorted(groups.items(), key=lambda item: str(item[0])):
        rng.shuffle(records)
        if len(records) >= 3:
            splits["val"].append(records.pop())
            splits["test"].append(records.pop())
        splits["train"].extend(records)
    if not all(splits.values()):
        raise ValueError("Need independently generated train, validation and test parts")
    save_json(destination / "manifest.json", dict(
        source="parametric_box_and_cutters", data_version=1, seed=seed, splits=splits,
        excluded=dict(excluded), retained={name: len(records) for name, records in splits.items()},
        subtypes_by_split={name: dict(Counter(i for r in records for i in r["subtype_ids"]))
                           for name, records in splits.items()},
        general_label_protocol="synthetic_through_or_blind_from_generator",
    ))
    return destination / "manifest.json"


def freeze_comparison(root, runs, manifest, supplement):
    import torch
    from src.instances.data import file_sha256
    from src.instances.training import manifest_digest, read_manifest, save_json

    documents = {'primary': read_manifest(manifest)}
    if supplement:
        documents['synthetic'] = read_manifest(supplement)
    domains = {}
    for domain, document in documents.items():
        path = manifest if domain == 'primary' else supplement
        domains[domain] = dict(digest=manifest_digest(path), source=document.get('source'),
                               parts={key: len(document['splits'].get(key, [])) for key in ('train', 'val', 'test')})
    selection = {'domains': domains, 'selection_split': 'val', 'checkpoints': {}}
    primary = domains['primary']['digest']
    secondary = domains.get('synthetic', {}).get('digest')
    for name, run in runs.items():
        checkpoint = root / name / 'best.pt'
        config = json.loads((checkpoint.parent/'run_config.json').read_text(encoding='utf-8'))
        history = json.loads((checkpoint.parent/'history.json').read_text(encoding='utf-8'))
        if any(config.get(key) != getattr(run, key) for key in ('variant', 'seed', 'assembly_scope', 'compact', 'epochs',
                                                                'no_hole_subtypes', 'label_fraction')) or len(history) != run.epochs:
            raise ValueError(f'{name} does not match the requested training budget or configuration')
        for key in ('no_absolute_position', 'multiscale_physical_attention', 'solid_geo_normalization'):
            if config.get(key, False) != getattr(run, key, False):
                raise ValueError(f'{name} does not match the requested architecture option {key}')
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        provenance = state['provenance']
        validation = json.loads((checkpoint.parent/'best_val_report.json').read_text(encoding='utf-8'))
        if (provenance.get('source_manifest_digest') != primary or provenance.get('test_accessed') is not False
                or provenance.get('subtype_supplement', {}).get('manifest_digest') != secondary
                or provenance.get('seed') != run.seed or state.get('assembly_scope') != run.assembly_scope
                or state['model_config']['variant'] != run.variant
                or validation.get('checkpoint_epoch') != state['epoch']):
            raise ValueError(f'{name} has incompatible checkpoint provenance')
        selection['checkpoints'][name] = dict(sha256=file_sha256(checkpoint), thresholds=state['thresholds'],
                                               epoch=state['epoch'], validation_pq=validation['instances']['pq'])
    frozen_path = root/'selection.json'
    if frozen_path.exists():
        if json.loads(frozen_path.read_text(encoding='utf-8')) != selection:
            raise ValueError('Existing frozen selection differs from current manifests or checkpoints')
    else:
        save_json(frozen_path, selection)
    return selection


def evaluate_comparison_domain(runs, selection, root, domain, manifest):
    from src.instances.data import file_sha256
    from src.instances.training import evaluate_test_from_manifest, read_manifest

    result = {}
    expected_hashes = [row.get('step_sha256') for row in read_manifest(manifest)['splits']['test']]
    for name, arguments in runs.items():
        args = argparse.Namespace(**vars(arguments))
        args.checkpoint = str(root / name / 'best.pt')
        args.manifest = manifest
        args.output_dir = str(root / name if domain == 'primary' else root / name / 'synthetic_locked')
        args.external_evaluation = domain == 'synthetic'
        path = Path(args.output_dir) / 'test_report.json'
        frozen = selection['checkpoints'][name]
        if file_sha256(args.checkpoint) != frozen['sha256']:
            raise ValueError(f'{name} changed after validation selection')
        if not path.exists():
            evaluate_test_from_manifest(args)
        report = json.loads(path.read_text(encoding='utf-8'))
        if (report['checkpoint_sha256'] != frozen['sha256'] or report['thresholds'] != frozen['thresholds']
                or report['source_manifest_digest'] != selection['domains'][domain]['digest']
                or report['external_evaluation'] != args.external_evaluation
                or report['instances']['num_parts'] != len(expected_hashes)
                or (all(expected_hashes) and report['test_step_hashes'] != sorted(expected_hashes))):
            raise ValueError(f'{path} differs from the frozen validation selection')
        holes = report['holes']
        result[name] = dict(pq=report['instances']['pq'], hole_f1_50=holes['instances']['f1_50'],
                            hole_subtype_macro_f1=holes['subtypes']['macro_f1'], subtype_metrics=holes['subtypes'],
                            merge_count=holes['instances']['merge_count'], split_count=holes['instances']['split_count'],
                            examples=holes['examples'], thresholds=report['thresholds'],
                            assembly_challenges=report.get('assembly_challenges'), report=str(path.resolve()))
    return result


def engineering_recommendation(selection, primary, synthetic):
    baseline, candidate = 'query', 'query_geometry_subtypes'
    official = selection['domains']['primary']
    if (official['source'] != 'official_MFInstSeg' or official['parts'] != {'train': 3000, 'val': 500, 'test': 1000}
            or not synthetic or not synthetic[candidate].get('assembly_challenges')):
        return {'status': 'unverified', 'reason': 'Full official and independent CAD assembly tests are required'}
    delta_pq = primary[candidate]['pq'] - primary[baseline]['pq']
    delta_holes = synthetic[candidate]['hole_f1_50'] - synthetic[baseline]['hole_f1_50']
    if delta_pq >= -.01 - 1e-12 and delta_holes > 0:
        status = 'recommended'
    else:
        status = 'criteria_not_met'
    return dict(status=status, candidate=candidate, official_pq_delta=delta_pq, assembly_hole_f1_delta=delta_holes,
                industrial_release='unverified')


def compare(args, manifest):
    from scripts.train_instances import build_parser
    from src.instances.training import save_json, train_from_manifest

    root = Path(args.output_dir)
    baseline_args = ["--manifest", str(manifest), "--device", args.device, "--seed", str(args.seed),
                     "--epochs", str(args.epochs), "--cache-dir", str(args.cache_dir or root / "cache"),
                     "--hole-metrics", "--assembly-scope", args.assembly_scope,
                     "--label-fraction", str(args.label_fraction)]
    if args.subtype_supplement_manifest:
        baseline_args += ["--subtype-supplement-manifest", args.subtype_supplement_manifest]
    if args.compact:
        baseline_args += ["--compact", "--lr", ".001", "--backbone-lr", ".0003"]
    if args.num_queries is not None or args.compact:
        baseline_args += ["--num-queries", str(args.num_queries if args.num_queries is not None else 8)]
    runs = {}
    if (root/'selection.json').exists() and not args.evaluate_frozen:
        raise ValueError('This output directory already has a frozen selection; use --evaluate-frozen or a new directory')
    for name, flags in ARMS.items():
        arguments = build_parser().parse_args(baseline_args + flags + ["--output-dir", str(root / name)])
        runs[name] = arguments
        if not args.evaluate_frozen:
            train_from_manifest(arguments)
    selection = freeze_comparison(root, runs, manifest, args.subtype_supplement_manifest)
    if args.validation_only:
        return
    primary = evaluate_comparison_domain(runs, selection, root, 'primary', manifest)
    synthetic = None
    if args.subtype_supplement_manifest:
        synthetic = evaluate_comparison_domain(runs, selection, root, 'synthetic', args.subtype_supplement_manifest)
    save_json(root / "comparison.json", dict(
        manifest=str(Path(manifest).resolve()), seed=args.seed, epochs=args.epochs, compact=args.compact,
        label_fraction=args.label_fraction, subtype_supplement_manifest=args.subtype_supplement_manifest,
        split="test", assembly_scope=args.assembly_scope, ablations=primary, synthetic_assembly_ablations=synthetic,
        selection=str((root/'selection.json').resolve()),
        engineering_recommendation=engineering_recommendation(selection, primary, synthetic),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest")
    source.add_argument("--synthetic-manifest", help="Generator manifest alongside its STEP files")
    parser.add_argument("--subtype-supplement-manifest",
                        help="Use the same separately audited training supplement in all three arms")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--assembly-scope", choices=("whole", "solid"), default="whole")
    parser.add_argument("--num-queries", type=int, help="Minimum query budget before capacity preflight")
    parser.add_argument("--label-fraction", type=float, default=1.0,
                        help="Seeded nested training subset, applied separately to each source")
    parser.add_argument("--cache-dir", help="Reuse preprocessed samples across seeds")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validation-only", action="store_true", help="Train and freeze checkpoints without opening test")
    mode.add_argument("--evaluate-frozen", action="store_true", help="Run separate locked tests from existing validation-selected checkpoints")
    mode.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.evaluate_frozen and (not args.manifest or not (Path(args.output_dir)/'selection.json').is_file()):
        parser.error("--evaluate-frozen requires the original --manifest and an existing selection.json")
    manifest = args.manifest or prepare_synthetic(args.synthetic_manifest, args.output_dir, args.seed)
    if args.prepare_only:
        print(manifest)
    else:
        compare(args, manifest)


if __name__ == "__main__":
    main()
