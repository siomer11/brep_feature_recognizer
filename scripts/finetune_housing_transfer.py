"""Fine-tune an already frozen multiscale model on a distinct housing domain."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
from shutil import copyfile
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.holes.evidence import HOLE_EVIDENCE_VERSION
from src.instances.assembly_metrics import assembly_challenge_metrics
from src.instances.data import file_sha256, load_instance_sample, source_fingerprint
from src.instances.model import InstanceRecognizer
from src.instances.subtype_calibration import checkpoint_subtype_calibration, trusted_validation_support
from src.instances.subtype_supplement import validate_supplement
from src.instances.training import (
    _lineage_values, collect_predictions, evaluate_cached_predictions, load_manifest_samples, manifest_digest,
    read_manifest, save_json, seed_everything, select_subtype_threshold, select_validation_thresholds, train_epoch,
)
from src.instances.unified_data import _evidence_fingerprint, add_geometry_evidence


SEED = 42
EPOCHS = 4
ARCHITECTURE = 'physical_multiscale'
EXPECTED_SOURCES = {
    'official': ('official_MFInstSeg', (3000, 500, 1000)),
    'v2': ('parametric_complex_assembly_benchmark', (90, 30, 30)),
    'v1': ('parametric_complex_assembly_benchmark', (36, 18, 18)),
}


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _identity(rows, key):
    return {row[key] for row in rows if row.get(key)}


def _absolute_rows(path, manifest, split):
    base = path.parent / manifest.get('path_base', '.')
    return [{**row, **{key: str((base / row[key]).resolve()) for key in ('step_path', 'label_path')}}
            for row in manifest['splits'][split]]


def _ordered(rows):
    return sorted(rows, key=lambda row: hashlib.sha256(f'{SEED}:{row["part_id"]}'.encode()).hexdigest())


def _rehearsal(v2_rows):
    by_family = defaultdict(lambda: defaultdict(list))
    for row in v2_rows:
        by_family[row['family_id']][row['geometry_id']].append(row)
    pairs = []
    for family in sorted(by_family):
        geometry = by_family[family]
        leader = _ordered(min(rows, key=lambda row: row['part_id']) for rows in geometry.values())[0]
        pair = geometry[leader['geometry_id']]
        if {row['pose'] for row in pair} != {'original', 'rotated'} or len(pair) != 2:
            raise ValueError('V2 rehearsal requires complete pose pairs')
        pairs.extend(sorted(pair, key=lambda row: row['part_id']))
    if len(pairs) != 18:
        raise ValueError('Expected one V2 pose pair per training family')
    return pairs


def _check_unseen(rows, provenance, purpose):
    for field, key in (('step_sha256', 'step_hashes'), ('family_id', 'family_ids'), ('part_id', 'part_ids')):
        if _identity(rows, field) & _lineage_values(provenance, key):
            raise ValueError(f'{purpose} intersects checkpoint lineage on {field}')


def _inputs(args):
    paths = {'official': args.official_manifest, 'v2': args.v2_manifest, 'v1': args.v1_manifest}
    manifests = {name: read_manifest(path) for name, path in paths.items()}
    for name, (source, counts) in EXPECTED_SOURCES.items():
        doc = manifests[name]
        if doc.get('source') != source or tuple(len(doc['splits'][key])
                for key in ('train', 'val', 'test')) != counts:
            raise ValueError(f'Unexpected frozen input for {name}')
    if (manifests['v2'].get('data_version') != 'assembly-complex-housing-v2'
            or manifests['v1'].get('data_version') != 'industrial-housing-v1'):
        raise ValueError('Expected audited V2 base and V1 transfer housing sources')
    for first, second in (('official', 'v2'), ('official', 'v1'), ('v2', 'v1')):
        validate_supplement(manifests[first], manifests[second])
    v1_geometry = {}
    for split, records in manifests['v1']['splits'].items():
        for row in records:
            key = row.get('geometry_id')
            if not key or v1_geometry.setdefault(key, split) != split:
                raise ValueError('V1 pose pair is missing geometry lineage or crosses frozen splits')
    if v1_geometry.keys() & {row.get('geometry_id') for rows in manifests['v2']['splits'].values()
                             for row in rows}:
        raise ValueError('V1 and V2 geometry identities overlap')
    digests = {name: manifest_digest(path) for name, path in paths.items()}
    selection = _read(args.prior_selection)
    frozen = selection['selections'][str(SEED)]['checkpoints'][ARCHITECTURE]
    checkpoint_sha = file_sha256(args.initial_checkpoint)
    if checkpoint_sha != frozen['sha256'] or selection['digests'] != {
            'official': digests['official'], 'housing': digests['v2']}:
        raise ValueError('Initialization and prior domains must match the frozen selection')
    state = torch.load(args.initial_checkpoint, map_location='cpu', weights_only=False)
    provenance = state['provenance']
    config = state['model_config']
    if (state['thresholds'] != frozen['thresholds'] or state['epoch'] != frozen['epoch']
            or provenance['source_manifest_digest'] != digests['official']
            or provenance['subtype_supplement']['manifest_digest'] != digests['v2']
            or provenance['test_accessed'] is not False
            or state['assembly_scope'] != 'solid' or config['variant'] != 'unified'
            or not config['backbone_kwargs'].get('multiscale_physical_attention')
            or not config.get('hole_subtypes') or config['num_queries'] != 64
            or state['hole_evidence_version'] != HOLE_EVIDENCE_VERSION):
        raise ValueError('Checkpoint architecture, validation thresholds or provenance does not match')
    for split in ('train', 'val', 'test'):
        _check_unseen(manifests['v1']['splits'][split], provenance, f'V1 {split}')
    return paths, manifests, digests, frozen, state


def _warm_cache(job):
    row, cache, read_caches, normalized = job
    step, label = Path(row['step_path']), Path(row['label_path'])
    if file_sha256(step) != row['step_sha256'] or file_sha256(label) != row['label_sha256']:
        raise ValueError(f'Changed audited input: {row["part_id"]}')
    preprocessing = {'heal_topology': False, 'solid_geo_normalization': True} if normalized else None
    fingerprint = source_fingerprint(step, label, preprocessing)
    evidence = hashlib.sha256(f'{fingerprint}:{_evidence_fingerprint()}'.encode()).hexdigest()
    for relative in (Path(f'{fingerprint}.pt'), Path('hole_geometry') / f'{evidence}.pt'):
        target = cache / relative
        if target.is_file():
            continue
        previous = next((root / relative for root in read_caches if (root / relative).is_file()), None)
        if previous is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(previous, target)
    sample = load_instance_sample(step, label, cache, solid_geo_normalization=normalized)
    add_geometry_evidence(sample, cache)


def _prewarm(args, rows, normalized):
    jobs = [(row, args.cache_dir, args.read_cache, normalized) for row in rows]
    print(f'Preparing {len(jobs)} audited cache records', flush=True)
    if args.cache_workers == 1:
        for job in jobs:
            _warm_cache(job)
    else:
        with ProcessPoolExecutor(max_workers=args.cache_workers,
                                 mp_context=multiprocessing.get_context('spawn')) as executor:
            for _ in executor.map(_warm_cache, jobs, chunksize=2):
                pass


def _model(state, device):
    model = InstanceRecognizer(**state['model_config']).to(device)
    model.load_state_dict(state['model_state_dict'], strict=True)
    return model


def _summarize(report):
    metrics, holes = report['instances'], report['holes']
    return dict(pq=metrics['pq'], f1_50=metrics['f1_50'], hole_f1_50=holes['instances']['f1_50'],
                hole_subtype_macro_f1=holes['subtypes']['macro_f1'], merge_count=holes['instances']['merge_count'],
                split_count=holes['instances']['split_count'])


def _fit(args, paths, manifests, digests, frozen, state):
    root = args.output_dir
    if root.exists() and any(root.iterdir()):
        raise ValueError('Choose a new fine-tuning output directory')
    v1_train = _absolute_rows(paths['v1'], manifests['v1'], 'train')
    v1_val = _absolute_rows(paths['v1'], manifests['v1'], 'val')
    official = _ordered(_absolute_rows(paths['official'], manifests['official'], 'train'))[:120]
    v2 = _rehearsal(_absolute_rows(paths['v2'], manifests['v2'], 'train'))
    train_rows = v1_train + official + v2
    fit_manifest = root / 'fit_manifest.json'
    save_json(fit_manifest, dict(data_version='housing-transfer-fit-v1',
                                 splits={'train': train_rows, 'val': v1_val, 'test': []}))
    normalized = state['model_config']['backbone_kwargs'].get('solid_geo_normalization', False)
    options = dict(geometry=True, assembly_scope='solid', solid_geo_normalization=normalized)
    _prewarm(args, train_rows + v1_val, normalized)
    training = load_manifest_samples(fit_manifest, 'train', args.cache_dir, **options)
    validation = load_manifest_samples(fit_manifest, 'val', args.cache_dir, **options)
    v1_parts = _identity(v1_train, 'part_id')
    scopes = [scope for sample in training for scope in sample['scopes']]
    scopes.extend(scope for sample in training if sample['manifest_part_id'] in v1_parts
                  for scope in sample['scopes'])
    if max(len(scope['gt_instances']) for scope in scopes) > state['model_config']['num_queries']:
        raise ValueError('Transfer examples exceed the frozen query capacity')
    seed_everything(SEED)
    device = torch.device(args.device)
    model = _model(state, device)
    optimizer = torch.optim.AdamW([
        dict(params=model.backbone.parameters(), lr=5e-5),
        dict(params=[param for name, param in model.named_parameters() if not name.startswith('backbone.')],
             lr=1e-4),
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    source = state.get('hole_subtype_supervision', {})
    support = trusted_validation_support(training)
    subtype_ids = sorted(set(source.get('trained_class_ids', ())) | support.keys())
    subtype_supervision = dict(trained_class_ids=subtype_ids,
        matched_training_instances=sum(support.values()) + source.get('matched_training_instances', 0),
        transfer_support_by_class={str(key): value for key, value in sorted(support.items())})
    provenance = dict(source_manifest_digest=manifest_digest(fit_manifest), source='industrial_housing_v1_transfer',
        seed=SEED, test_accessed=False, domains=digests, rehearsal_counts={'v1': 36, 'official': 120, 'v2': 18},
        targeted_sample_repeat=2, hole_separation_weight=args.hole_separation_weight,
        train_step_hashes=sorted(_identity(train_rows, 'step_sha256')),
        val_step_hashes=sorted(_identity(v1_val, 'step_sha256')),
        train_family_ids=sorted(_identity(train_rows, 'family_id')),
        val_family_ids=sorted(_identity(v1_val, 'family_id')), train_part_ids=sorted(_identity(train_rows, 'part_id')),
        val_part_ids=sorted(_identity(v1_val, 'part_id')),
        initialization=dict(kind='frozen_unified_transfer', sha256=frozen['sha256'], provenance=state['provenance']))
    save_json(root / 'run_config.json', dict(epochs=EPOCHS, domain_digests=digests, provenance=provenance))
    best, history = None, []
    for epoch in range(1, EPOCHS + 1):
        losses = train_epoch(model, scopes, optimizer, device, seed=SEED + epoch,
                             boundary_weight=state.get('boundary_weight', 1.),
                             hole_separation_weight=args.hole_separation_weight)
        predictions = collect_predictions(model, validation, device)
        thresholds, _ = select_validation_thresholds(predictions, validation, 'unified', hole_ablation=True)
        calibration = select_subtype_threshold(predictions, validation, 'unified', thresholds, subtype_ids,
                                               validation_domain='industrial_housing_v1')
        if calibration['status'] == 'validated':
            thresholds['subtype_threshold'] = calibration['threshold']
        validated = [int(key) for key, count in calibration.get('true_positives_by_class', {}).items() if count]
        report = evaluate_cached_predictions(predictions, validation, 'unified', thresholds,
                                             report_holes=True, trained_subtypes=validated)
        scores = _summarize(report)
        key = (scores['pq'], scores['hole_f1_50'])
        history.append(dict(epoch=epoch, validation=scores, thresholds=thresholds, losses=losses))
        print(json.dumps(history[-1]), flush=True)
        if best is None or key > best:
            best = key
            torch.save(dict(model_state_dict=model.state_dict(), model_config=state['model_config'],
                provenance=provenance, thresholds=thresholds, epoch=epoch, assembly_scope='solid',
                boundary_weight=state.get('boundary_weight', 1.), hole_evidence_version=HOLE_EVIDENCE_VERSION,
                hole_subtype_supervision=subtype_supervision, hole_subtype_calibration=calibration,
                report_holes=True), root / 'best.pt')
            save_json(root / 'best_val_report.json', dict(report, split='val', checkpoint_epoch=epoch))
        scheduler.step()
        save_json(root / 'history.json', history)
    candidate = torch.load(root / 'best.pt', map_location='cpu', weights_only=False)
    selection = dict(selection_split='v1_val', domains=digests, epochs=EPOCHS,
                     initial_sha256=frozen['sha256'], checkpoint_sha256=file_sha256(root / 'best.pt'),
                     thresholds=candidate['thresholds'], epoch=candidate['epoch'],
                     hole_separation_weight=args.hole_separation_weight)
    save_json(root / 'validation_selection.json', selection)
    return selection


def _test(args, paths, manifests, digests, frozen, state):
    root = args.output_dir
    selection = _read(root / 'validation_selection.json')
    if (selection['domains'] != digests or selection['selection_split'] != 'v1_val'
            or selection['initial_sha256'] != frozen['sha256']
            or selection['epochs'] != EPOCHS or len(_read(root / 'history.json')) != EPOCHS
            or selection.get('hole_separation_weight', 0.0) != args.hole_separation_weight
            or selection['checkpoint_sha256'] != file_sha256(root / 'best.pt')):
        raise ValueError('Transfer checkpoint or evaluation domains differ from validation freeze')
    existing = root / 'locked_comparison.json'
    if existing.is_file():
        result = _read(existing)
        if result['selection'] != selection:
            raise ValueError('Different evaluation already published in this directory')
        return result
    candidate = torch.load(root / 'best.pt', map_location='cpu', weights_only=False)
    if (candidate['thresholds'] != selection['thresholds'] or candidate['epoch'] != selection['epoch']
            or candidate['provenance'].get('hole_separation_weight', 0.0) != args.hole_separation_weight
            or candidate['provenance']['test_accessed'] is not False):
        raise ValueError('Candidate provenance differs from validation freeze')
    guard = _read(args.prior_locked_comparison)['reports'][str(SEED)]
    baseline_paths = {'v1': args.baseline_v1,
                      'official': Path(guard['official'][ARCHITECTURE]['report']),
                      'v2': Path(guard['complex_housing'][ARCHITECTURE]['report'])}
    baselines = {}
    for domain, path in baseline_paths.items():
        rows = manifests[domain]['splits']['test']
        _check_unseen(rows, candidate['provenance'], f'{domain} locked test')
        baseline = _read(path)
        if (baseline['checkpoint_sha256'] != frozen['sha256'] or baseline['thresholds'] != frozen['thresholds']
                or baseline['source_manifest_digest'] != digests[domain] or baseline['split'] != 'test'
                or baseline['test_step_hashes'] != sorted(_identity(rows, 'step_sha256'))):
            raise ValueError(f'{domain} baseline differs from the frozen protocol')
        baselines[domain] = _summarize(baseline)
    device = torch.device(args.device)
    model = _model(candidate, device)
    new_subtypes = checkpoint_subtype_calibration(candidate, head_enabled=True)['validated_class_ids']
    old_subtypes = checkpoint_subtype_calibration(state, head_enabled=True)['validated_class_ids']
    normalized = candidate['model_config']['backbone_kwargs'].get('solid_geo_normalization', False)
    comparisons = {}
    for domain in ('v1', 'official', 'v2'):
        print(f'Locked test {domain}', flush=True)
        rows = _absolute_rows(paths[domain], manifests[domain], 'test')
        _prewarm(args, rows, normalized)
        samples = load_manifest_samples(paths[domain], 'test', args.cache_dir, geometry=True,
                                        assembly_scope='solid', solid_geo_normalization=normalized)
        predictions = collect_predictions(model, samples, device)
        options = {'v1_validation': (candidate['thresholds'], new_subtypes),
                   'prior_validation': (frozen['thresholds'], old_subtypes)}
        comparisons[domain] = {'baseline': baselines[domain]}
        for source, (thresholds, subtypes) in options.items():
            report = evaluate_cached_predictions(predictions, samples, 'unified', thresholds,
                                                 report_holes=True, trained_subtypes=subtypes)
            if domain != 'official':
                labels = {sample['manifest_part_id']: sample['assembly_benchmark_labels'] for sample in samples}
                report['assembly_challenges'] = assembly_challenge_metrics(report['per_part'], labels)
            path = root / f'{domain}-{source}-test.json'
            save_json(path, dict(report, split='test', threshold_source=source, thresholds=thresholds,
                checkpoint_sha256=selection['checkpoint_sha256'], source_manifest_digest=digests[domain],
                test_step_hashes=sorted(_identity(rows, 'step_sha256'))))
            comparisons[domain][source] = dict(_summarize(report), report=str(path))
            if 'assembly_challenges' in report:
                comparisons[domain][source]['assembly_challenges'] = report['assembly_challenges']['all']
    result = dict(selection=selection, comparisons=comparisons, industrial_status='not_evaluated_on_actual_parts')
    save_json(root / 'locked_comparison.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('fit', 'test'), required=True)
    for field in ('official-manifest', 'v2-manifest', 'v1-manifest', 'initial-checkpoint', 'prior-selection',
                  'prior-locked-comparison', 'baseline-v1', 'output-dir', 'cache-dir'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    parser.add_argument('--read-cache', type=Path, action='append', default=[])
    parser.add_argument('--cache-workers', type=int, default=3)
    parser.add_argument('--hole-separation-weight', type=float, default=0.0)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    args.read_cache = [path.resolve() for path in args.read_cache]
    if args.cache_workers < 1 or args.cache_dir in args.read_cache:
        parser.error('Use a positive worker count and an isolated writable cache')
    if not math.isfinite(args.hole_separation_weight) or args.hole_separation_weight < 0:
        parser.error('--hole-separation-weight must be finite and nonnegative')
    sources = _inputs(args)
    result = (_fit if args.phase == 'fit' else _test)(args, *sources)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
