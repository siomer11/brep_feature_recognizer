"""Expand the frozen official training split and compare housing or source mixtures."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.expand_mfinstseg_training import expand_training_split
from scripts.materialize_mfinstseg_frozen import publish_json
from scripts.prepare_mixed_instance_training import prepare_mixed_training
from scripts.run_training_data_expansion import EPOCHS, QUERIES, _validate_partitions, validate_nested
from scripts.search_expanded_weights import (
    OFFICIAL_PQ_MARGIN, _candidate, _check_validation_isolation, _existing_checkpoint,
    _publish_winner, _read, _training_args, rank_candidates,
)
from src.instances.data import file_sha256, load_instance_sample
from src.instances.model import InstanceRecognizer
from src.instances.scoped_training import solid_samples
from src.instances.subtype_supplement import validate_supplement
from src.instances.training import load_manifest_samples, manifest_digest, read_manifest, seed_everything, train_epoch
from src.instances.unified_data import add_geometry_evidence


SEED = 42
REPLICATE_SEED = 43
HOUSING_F1_MARGIN = .02
PLANS = {
    18000: (12000, 'official12000_housing', ((1, False), (3, False))),
    24000: (18000, 'official18000_housing_3x', ((3, False), (3, True))),
}


def load_inputs(args):
    prior_parts, prior_configuration, _ = PLANS[args.train_parts]
    base_path = args.prior_search / f'official_{prior_parts}.json'
    base, housing, challenge, extra = map(read_manifest, (base_path, args.housing, args.hard_housing, args.mftrcad))
    for doc, expected in ((base, (prior_parts, 500, 1000)), (housing, (126, 30, 30)), (challenge, (36, 18, 18))):
        if tuple(len(doc['splits'][split]) for split in ('train', 'val', 'test')) != expected:
            raise ValueError(f'Unexpected partition sizes for {doc.get("data_version")}')
    if base['source'] != 'official_MFInstSeg' or challenge['data_version'] != 'industrial-housing-v1':
        raise ValueError('Expected the official and hard-housing manifests from the preceding study')
    validate_supplement(base, housing)
    validate_supplement(base, extra)
    validate_supplement(housing, extra)
    _check_validation_isolation(base, housing, challenge)
    selection = _read(args.prior_search / 'validation_selection.json')
    digest_key = 'validation_manifest_digests' if prior_parts == 12000 else 'manifest_digests'
    observed_digests = selection['protocol'][digest_key]
    if any(manifest_digest(path) != observed_digests[key] for key, path in (
            ('housing', args.housing), ('hard_housing', args.hard_housing), ('mftrcad', args.mftrcad))):
        raise ValueError('The evaluation manifests differ from the preceding study')
    winner = selection['winner']
    if (winner['configuration'] != prior_configuration
            or winner != _read(args.prior_search / 'locked_summary.json')['winner']):
        raise ValueError('Expected the preceding validation winner and its completed locked report')
    reference = args.prior_search / winner['configuration'] / f"seed-{int(winner['seed'])}"
    repeats = winner.get('supplement_repeats', 1)
    path, state, validation = _existing_checkpoint(_training_args(args, base_path, winner['seed'], reference,
                                                                 supplement_repeats=repeats))
    if (file_sha256(path) != winner['checkpoint_sha256'] or file_sha256(args.prior_search / 'best.pt') != winner['checkpoint_sha256']
            or state['thresholds'] != winner['thresholds'] or validation['instances']['pq'] != winner['official_val_pq']):
        raise ValueError('The reference no longer matches the preceding frozen selection')
    return base_path, base, housing, challenge, reference, winner


def load_audited_expansion(args, base_path, base, housing, challenge):
    if args.reuse_expanded_manifest is None:
        return None
    document = read_manifest(args.reuse_expanded_manifest)
    expansion = document.get('expansion', {})
    splits = ('train', 'val', 'test')
    if (expansion.get('frozen_manifest_sha256') != file_sha256(base_path)
            or expansion.get('partition_sha256') != {split: file_sha256(args.partition_dir / f'{split}.txt') for split in splits}
            or tuple(len(document['splits'][split]) for split in splits) != (args.train_parts, 500, 1000)
            or Path(document.get('path_base', '')) != args.dataset_root
            or any(row.get('face_order_verified') is not True for split in splits for row in document['splits'][split])):
        raise ValueError('The reusable manifest does not match the audited expansion')
    _validate_partitions(document, args.partition_dir)
    validate_nested(base, document, domain='Official MFInstSeg')
    validate_supplement(document, housing)
    validate_supplement(document, read_manifest(args.mftrcad))
    _check_validation_isolation(document, housing, challenge)
    return document


def smoke_training(args, base_path, base, housing, reference, expansion):
    import torch

    sources = [(base_path, base), (args.housing, housing)]
    if expansion is not None:
        sources[0] = (args.reuse_expanded_manifest, expansion)
    if any(mixed for _, mixed in PLANS[args.train_parts][2]):
        sources.append((args.mftrcad, read_manifest(args.mftrcad)))
    scopes = []
    for path, document in sources:
        rows = document['splits']['train']
        if expansion is not None and document is expansion:
            rows = rows[len(base['splits']['train']):]
        row = min(rows, key=lambda item: item['num_faces'])
        base_dir = path.parent / document.get('path_base', '.')
        step, label = (base_dir / row[field] for field in ('step_path', 'label_path'))
        if file_sha256(step) != row['step_sha256'] or file_sha256(label) != row['label_sha256']:
            raise ValueError(f"Changed audited smoke sample: {row['part_id']}")
        sample = load_instance_sample(step, label, args.cache_dir)
        add_geometry_evidence(sample, args.cache_dir)
        scopes.append(solid_samples(sample)[0])
    seed_everything(SEED)
    state = torch.load(reference / 'best.pt', map_location='cpu', weights_only=False)
    model = InstanceRecognizer(**state['model_config']).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    losses = train_epoch(model, scopes, optimizer, args.device, seed=SEED, accumulation_steps=len(scopes))
    print(f'Optimizer smoke passed on {args.device} (loss {losses["total"]:.4f})', flush=True)


def select_candidates(rows, reference):
    floor = reference['housing_val']['hole_f1_50'] - HOUSING_F1_MARGIN
    eligible = [row for row in rows if row['housing_val']['hole_f1_50'] + 1e-12 >= floor]
    return rank_candidates(eligible, reference['official_val_pq'])


def run(args):
    base_path, base, housing, challenge, reference, prior_winner = load_inputs(args)
    document = load_audited_expansion(args, base_path, base, housing, challenge)
    output = args.output_dir
    prior_parts, _, planned_arms = PLANS[args.train_parts]
    protocol = dict(official_train_parts=args.train_parts, epochs=EPOCHS, num_queries=QUERIES,
                    seed=SEED, replicate_seed=REPLICATE_SEED,
                    arms=[dict(supplement_repeats=repeats, include_mftrcad=mixed) for repeats, mixed in planned_arms],
                    official_validation_pq_max_drop=OFFICIAL_PQ_MARGIN,
                    housing_validation_hole_f1_max_drop=HOUSING_F1_MARGIN,
                    validation_priority=['hard_housing_hole_f1', 'hard_housing_pq', 'fewer_hard_housing_merges', 'official_pq'],
                    manifest_digests={key: manifest_digest(path) for key, path in (
                        (f'official{prior_parts}', base_path), ('housing', args.housing),
                        ('hard_housing', args.hard_housing), ('mftrcad', args.mftrcad))})
    publish_json(output / 'protocol.json', protocol)
    manifest_path = output / f'official_{args.train_parts}.json'
    if document is None:
        document = expand_training_split(args.dataset_root, args.partition_dir, base_path, args.train_parts,
                                         SEED, args.workers, args.cache_dir)
        validate_nested(base, document, domain='Official MFInstSeg')
        validate_supplement(document, housing)
        validate_supplement(document, read_manifest(args.mftrcad))
        _check_validation_isolation(document, housing, challenge)
    publish_json(manifest_path, document)
    manifests = {False: manifest_path}
    if any(mixed for _, mixed in planned_arms):
        path = manifest_path.with_name(f'{manifest_path.stem}_plus_mftrcad.json')
        mixed = prepare_mixed_training(manifest_path, args.mftrcad)
        validate_supplement(mixed, housing)
        _check_validation_isolation(mixed, housing, challenge)
        publish_json(path, mixed)
        manifests[True] = path

    samples = load_manifest_samples(args.hard_housing, 'val', args.cache_dir, geometry=True, assembly_scope='solid')
    mftrcad_validation = (load_manifest_samples(args.mftrcad, 'val', args.cache_dir, geometry=True, assembly_scope='solid')
                          if True in manifests else None)
    baseline = _candidate(args, prior_winner['configuration'], base_path, prior_winner['seed'], reference, samples,
                          train=False, supplement_repeats=prior_winner.get('supplement_repeats', 1),
                          mftrcad_validation=mftrcad_validation)
    rows = [baseline]
    for repeats, mixed in planned_arms:
        prefix = f'official{args.train_parts}' + ('_mftrcad' if mixed else '')
        name = f'{prefix}_housing_{repeats}x'
        rows.append(_candidate(args, name, manifests[mixed], SEED, output / name / f'seed-{SEED}', samples,
                               supplement_repeats=repeats, mftrcad_validation=mftrcad_validation))
    prelim = select_candidates(rows[1:], baseline)
    if prelim:
        name = prelim[0]['configuration']
        directory = output / name / f'seed-{REPLICATE_SEED}'
        rows.append(_candidate(args, name, Path(prelim[0]['manifest']), REPLICATE_SEED, directory, samples,
                               supplement_repeats=prelim[0]['supplement_repeats'], mftrcad_validation=mftrcad_validation))
    ranked = select_candidates(rows, baseline)
    _publish_winner(args, dict(protocol=protocol, reference=baseline, candidates=rows, winner=ranked[0],
        eligible_order=[dict(configuration=row['configuration'], seed=row['seed']) for row in ranked]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prior-search', 'housing', 'hard-housing', 'mftrcad', 'dataset-root',
                 'partition-dir', 'cache-dir', 'output-dir'):
        parser.add_argument(f'--{name}', type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--train-parts', type=int, choices=PLANS, default=18000)
    parser.add_argument('--reuse-expanded-manifest', type=lambda value: Path(value).resolve())
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Use positive workers and a new or empty output directory')
    if args.preflight:
        base_path, base, housing, challenge, reference, _ = load_inputs(args)
        expansion = load_audited_expansion(args, base_path, base, housing, challenge)
        smoke_training(args, base_path, base, housing, reference, expansion)
        print('Optimizer, frozen checkpoint and manifests verified', flush=True)
    else:
        run(args)


if __name__ == '__main__':
    main()
