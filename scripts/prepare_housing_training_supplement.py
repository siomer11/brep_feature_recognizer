"""Append audited industrial-housing training families and evaluate their untouched test families."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.prepare_visual_drafts import write_json
from src.instances.data import file_sha256
from src.instances.subtype_supplement import validate_supplement
from src.instances.training import evaluate_test_from_manifest, manifest_digest, read_manifest


_SPLITS = ('train', 'val', 'test')
_SOURCE = 'parametric_complex_assembly_benchmark'
_BASE_VERSION = 'assembly-complex-housing-v2'
_ADDED_VERSION = 'industrial-housing-v1'
ARCHITECTURE = 'physical_multiscale'


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _audited(path, version):
    manifest = read_manifest(path)
    if manifest.get('source') != _SOURCE or manifest.get('data_version') != version:
        raise ValueError(f'{path} is not an audited {version} manifest')
    audit_name = manifest.get('generation_audit')
    if not isinstance(audit_name, str) or not audit_name:
        raise ValueError(f'{path} has no generation audit')
    audit_path = path.parent / audit_name
    audit = _read(audit_path)
    counts = {split: len(manifest['splits'][split]) for split in _SPLITS}
    if audit.get('status') != 'passed' or audit.get('counts') != counts or not all(counts.values()):
        raise ValueError(f'{path} failed to match its completed generation audit')
    geometry_splits = {}
    for split in _SPLITS:
        for row in manifest['splits'][split]:
            family, geometry = row.get('family_id'), row.get('geometry_id')
            if not family or not geometry or geometry_splits.setdefault(geometry, split) != split:
                raise ValueError(f'{path}: missing family or geometry provenance, or pose pair crosses splits')
    return manifest, dict(manifest_sha256=file_sha256(path), audit_sha256=file_sha256(audit_path), counts=counts)


def _relocate(manifest_path, manifest, row, *, verify):
    base = manifest_path.parent / manifest.get('path_base', '.')
    relocated = dict(row)
    for key in ('step', 'label'):
        path = (base / row[f'{key}_path']).resolve()
        if verify and file_sha256(path) != row[f'{key}_sha256']:
            raise ValueError(f'{row["part_id"]}: {key} hash differs from audited training row')
        relocated[f'{key}_path'] = str(path)
    return relocated


def _freeze(path, data):
    if path.is_file():
        if _read(path) != data:
            raise ValueError(f'{path} already contains a different frozen result')
    else:
        write_json(path, data)


def build(base_path, added_path, output):
    base, base_audit = _audited(base_path, _BASE_VERSION)
    added, added_audit = _audited(added_path, _ADDED_VERSION)
    if tuple(base_audit['counts'].values()) != (90, 30, 30):
        raise ValueError('Base housing must use the existing 90/30/30 cohort')
    validate_supplement(base, added)
    source_geometry, extra_geometry = ({row['geometry_id'] for rows in manifest['splits'].values() for row in rows}
                                       for manifest in (base, added))
    if source_geometry & extra_geometry:
        raise ValueError('Base and added housing geometry IDs overlap')
    splits = {split: [_relocate(base_path, base, row, verify=False) for row in base['splits'][split]]
              for split in _SPLITS}
    extra = [_relocate(added_path, added, row, verify=True) for row in added['splits']['train']]
    splits['train'].extend(extra)
    audit_path = output.with_suffix('.audit.json')
    report = dict(status='passed', counts={split: len(rows) for split, rows in splits.items()},
                  base=base_audit, added=added_audit, added_training_parts=len(extra),
                  added_training_families=sorted({row['family_id'] for row in extra}),
                  retained_evaluation='base housing validation and test only', added_evaluation_assets_opened=False)
    combined = dict(source=_SOURCE, data_version=_BASE_VERSION, seed=base['seed'], splits=splits,
                    generation_audit=audit_path.name, supplement_variant='housing_v2_plus_industrial_housing_v1_train')
    if output.is_file() and _read(output) != combined:
        raise ValueError(f'{output} already contains a different housing manifest')
    _freeze(audit_path, report)
    _freeze(output, combined)
    read_manifest(output)
    return report


def evaluate(study, manifest_path, output, cache, device):
    manifest, audit = _audited(manifest_path, _ADDED_VERSION)
    digest = manifest_digest(manifest_path)
    selection = _read(study / 'validation_selection.json')
    if (selection['protocol']['architecture'] != ARCHITECTURE
            or selection['protocol']['selection_split'] != 'val'):
        raise ValueError('Standalone evaluation requires an existing validation-frozen expansion study')
    checkpoints = {arm: selected['checkpoints'][ARCHITECTURE] for arm, selected in selection['arms'].items()}
    protocol = dict(dataset=_ADDED_VERSION, manifest_digest=digest, audit=audit, checkpoints=checkpoints,
                    study_selection_sha256=file_sha256(study / 'validation_selection.json'), split='test')
    _freeze(output / 'test_protocol.json', protocol)
    expected = sorted(row['step_sha256'] for row in manifest['splits']['test'])
    reports = {}
    for arm, frozen in checkpoints.items():
        checkpoint = study / arm / ARCHITECTURE / 'best.pt'
        if file_sha256(checkpoint) != frozen['sha256']:
            raise ValueError(f'{arm} checkpoint changed after validation selection')
        run_dir = output / arm
        path = run_dir / 'test_report.json'
        if not path.is_file():
            evaluate_test_from_manifest(argparse.Namespace(checkpoint=str(checkpoint), manifest=str(manifest_path),
                output_dir=str(run_dir), cache_dir=str(cache), device=device, assembly_scope='solid',
                external_evaluation=True, hole_metrics=True))
        result = _read(path)
        if (result['checkpoint_sha256'] != frozen['sha256'] or result['thresholds'] != frozen['thresholds']
                or result['source_manifest_digest'] != digest or result['test_step_hashes'] != expected
                or result['instances']['num_parts'] != len(expected) or result['external_evaluation'] is not True):
            raise ValueError(f'{path} differs from the frozen standalone evaluation protocol')
        reports[arm] = dict(report=str(path), pq=result['instances']['pq'],
                            hole_f1_50=result['holes']['instances']['f1_50'],
                            hole_subtype_macro_f1=result['holes']['subtypes']['macro_f1'],
                            assembly_challenges=result.get('assembly_challenges'))
    summary = dict(protocol=protocol, reports=reports, industrial_status='parametric_test_not_industrial_release')
    _freeze(output / 'comparison.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('build')
    prepare.add_argument('--base-manifest', type=Path, required=True)
    prepare.add_argument('--added-manifest', type=Path, required=True)
    prepare.add_argument('--output', type=Path, required=True)
    test = sub.add_parser('evaluate')
    test.add_argument('--study-dir', type=Path, required=True)
    test.add_argument('--manifest', type=Path, required=True)
    test.add_argument('--output-dir', type=Path, required=True)
    test.add_argument('--cache-dir', type=Path, default=ROOT / 'data' / 'instance_cache')
    test.add_argument('--device', default='cuda')
    args = parser.parse_args()
    for name, path in vars(args).items():
        if isinstance(path, Path):
            setattr(args, name, path.expanduser().resolve())
    if args.command == 'build':
        report = build(args.base_manifest, args.added_manifest, args.output)
    else:
        report = evaluate(args.study_dir, args.manifest, args.output_dir, args.cache_dir, args.device)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
