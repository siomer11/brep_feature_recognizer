"""Compare unified masks with rule geometry on the same STEP faces."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.compare_assembly_scopes import summarize_scope
from src.holes.crosswalk import HOLE_PARENT_IDS
from src.holes.taxonomy import STEPPED_BOTTOM_BLIND_HOLE_ID, THREADED_HOLE_ID, hole_class
from src.instances.data import file_sha256
from src.utils.taxonomy import FeatureType


REFERENCE_HASHES = {
    '71': '3215e8ffd5786ecf3e00d446a7d9710f0132f4bb875265583374902ad50e9d98',
    '54': 'ccd97cba1f8e05831966070ffb627d818bef3981d029ea61ca4b0ae0f949ae31',
    '364': 'b130241e4d074f3be75682390dcd5470e7eed77be7f02a8cb27f8293b1d15775',
}
REFERENCE_364 = {556: [556, 670, 843], 591: [591, 816, 835],
                 700: [700, 878, 879], 888: [581, 595, 888]}
REFERENCE_009_STEM = '00000558_41a24c0b74a34217832f5af0_step_009'
REFERENCE_009_SHA256 = 'a16ad28f456405b5c0039e4e98c1562f8fa56b06d957f812d7ee7699278a5e2b'
REFERENCE_009_COVER_GROUPS = {(24, 25, 26), (33, 34, 35), (78, 80, 81), (79, 82, 83)}
REFERENCE_009_MAIN_BORE = {118, 136, 137, 147, 148, 177, 178, 179, 180, 467, 468}
REFERENCE_009_OFFSET_PASSAGE = set(range(138, 145))


def thread_status(hole):
    return (hole.get('thread') or {}).get('status')


def relation_status(hole):
    return (hole.get('fastener_relation') or {}).get('status')


def compare_face_sets(queries, rules):
    """Use canonical face memberships without assigning geometry the role of ground truth."""
    query_by_face = {face: query['instance_id'] for query in queries for face in query['face_ids']}
    rule_by_face = {face: rule['observation_id'] for rule in rules for face in rule['face_ids']}
    query_faces, rule_faces = set(query_by_face), set(rule_by_face)
    shared = query_faces & rule_faces
    query_sizes = {q['instance_id']: len(q['face_ids']) for q in queries}
    rule_sizes = {r['observation_id']: len(r['face_ids']) for r in rules}
    overlaps = Counter((query_by_face[f], rule_by_face[f]) for f in shared)
    query_degree = Counter(query_id for query_id, _ in overlaps)
    rule_degree = Counter(rule_id for _, rule_id in overlaps)
    return dict(query_hole_faces=len(query_faces), rule_observation_faces=len(rule_faces),
                shared_face_ids=sorted(shared), query_only_face_ids=sorted(query_faces - rule_faces),
                rule_only_face_ids=sorted(rule_faces - query_faces),
                query_ids_overlapping_multiple_rules=sorted(q for q, count in query_degree.items() if count > 1),
                rule_ids_overlapping_multiple_queries=sorted(r for r, count in rule_degree.items() if count > 1),
                instance_overlaps=[dict(query_instance_id=q, rule_observation_id=r, intersection_faces=n,
                                        iou=round(n / (query_sizes[q] + rule_sizes[r] - n), 6))
                                   for (q, r), n in sorted(overlaps.items())])


def landmark_checks(part_path, sha256, holes, external, candidates=None):
    stem = Path(part_path).stem
    reference = REFERENCE_009_SHA256 if stem == REFERENCE_009_STEM else REFERENCE_HASHES.get(stem)
    if reference is None:
        return dict(status='not_applicable', checks={})
    if sha256 != reference:
        return dict(status='different_step_revision', expected_sha256=reference, checks={})
    checks = {}

    def check(name, passed, observed):
        checks[name] = dict(passed=bool(passed), observed=observed)

    if stem == REFERENCE_009_STEM:
        cover_depths = {tuple(sorted(h['face_ids'])): h['parameters']['depth_mm'] for h in holes
                        if h['parameters'].get('is_through')
                        and tuple(sorted(h['face_ids'])) in REFERENCE_009_COVER_GROUPS}
        check('cover_stepped_through_hole_depth', cover_depths.keys() == REFERENCE_009_COVER_GROUPS
              and all(isclose(value, 31.35, abs_tol=.05) for value in cover_depths.values()),
              [dict(face_ids=ids, depth_mm=depth) for ids, depth in sorted(cover_depths.items())])
        depths = [h['parameters']['depth_mm'] for h in holes]
        # This part's mesh box diagonal is below 300 mm, including both covers.
        check('trimmed_bore_depth_within_part_size', bool(depths) and all(0 < depth <= 300 for depth in depths),
              max(depths, default=None))
        if candidates is not None:
            masks = [set(row['face_ids']) for row in candidates]
            bore = next((row for row in candidates if set(row['face_ids']) == REFERENCE_009_MAIN_BORE), None)
            check('continuous_main_bore', bore and bore['parameters'].get('is_through') is True,
                  bore['face_ids'] if bore else [])
            passage = next((row for row in candidates if set(row['face_ids']) == REFERENCE_009_OFFSET_PASSAGE), None)
            proof = passage['evidence'] if passage else {}
            relations = {row['relation']: row['target_face_ids'] for row in proof.get('connection_evidence', [])}
            check('offset_passage_connects_to_main_bore_without_absorbing_blind_branch',
                  passage and passage['subtype_id'] is None and passage['parameters'].get('is_through') is None
                  and isclose(passage['parameters'].get('axis_offset_mm', 0), 8., abs_tol=.05)
                  and proof.get('unobstructed_offset_rays') == 5 and proof.get('transition_face_ids') == [139, 144]
                  and relations == {'opens_into': [137], 'connected_blind_branch': [145, 146]}
                  and {145, 146} in masks,
                  dict(face_ids=passage['face_ids'] if passage else [],
                       axis_offset_mm=passage['parameters'].get('axis_offset_mm') if passage else None,
                       verified_rays=proof.get('unobstructed_offset_rays'), connection_targets=relations))
            ring_overlap = sorted(set(range(151, 160)).intersection(set().union(*masks)))
            check('sealing_groove_excluded_from_holes', not ring_overlap, ring_overlap)
            branches = ({115, 116, 117}, {119, 120, 121}, {133, 134, 135}, {457, 458, 487})
            missing = [sorted(group) for group in branches if group not in masks]
            check('separate_radial_ports', not missing, dict(missing=missing))
    elif stem == '71':
        covers = [h['face_ids'] for h in holes if h['solid_id'] in (0, 1)
                  and h['subtype_id'] == FeatureType.COUNTERBORE_HOLE and h['parameters'].get('is_through')]
        stepped = [h['face_ids'] for h in holes if h['subtype_id'] == STEPPED_BOTTOM_BLIND_HOLE_ID]
        modeled_external = sorted(p['solid_id'] for p in external if p['evidence'] == 'modeled_external_thread')
        periodic_count = sum(p['evidence'] == 'periodic_coaxial_external_profile' for p in external)
        clearance = [h for h in holes if relation_status(h) == 'coaxial_fastener_clearance']
        internal = [h['observation_id'] for h in holes if thread_status(h) == 'modeled_internal_thread']
        check('geometry_observation_count', len(holes) == 31, len(holes))
        check('cover_center_bores', len(covers) == 2, covers)
        check('stepped_bottom_blind_bores', len(stepped) == 4, stepped)
        check('modeled_external_thread_solids', modeled_external == [0, 1], modeled_external)
        check('periodic_external_profiles', periodic_count == 8, periodic_count)
        check('clearance_separated_from_internal_threads',
              len(clearance) == 24 and not internal and all(h['subtype_id'] != THREADED_HOLE_ID for h in clearance),
              dict(clearance_observations=len(clearance), internal_observation_ids=internal))
    elif stem == '54':
        region = next((h for h in holes if h['solid_id'] == 10 and h['subtype_id'] == FeatureType.INTERSECTING_HOLE
                       and 213 in h['face_ids']), None)
        axes = region['parameters'].get('axes', []) if region else []
        branch = next((a for a in axes if {216, 218, 220, 450, 451, 487} <= set(a['face_ids'])), None)
        check('side_port_connected_to_center_bore', bool(branch) and len(region['face_ids']) == 26
              and region['evidence'].get('opening_count') == 7,
              dict(face_ids=region['face_ids'] if region else [],
                   opening_count=region['evidence'].get('opening_count') if region else None))
        check('two_sided_conical_branch', bool(branch) and branch.get('is_through')
              and isclose(branch.get('max_diameter_mm', 0), 19., abs_tol=.05)
              and sum(segment.get('surface') == 'cone' for segment in branch.get('segments', [])) >= 2, branch)
    else:
        for face_id, expected in REFERENCE_364.items():
            region = next((h for h in holes if face_id in h['face_ids']), None)
            params = region['parameters'] if region else {}
            profiles = params.get('segments', [])
            check(f'internal_conical_transition_{face_id}', bool(region) and region['face_ids'] == expected
                  and region['subtype_id'] == FeatureType.MULTISTEP_HOLE and params.get('is_through')
                  and [p.get('surface') for p in profiles] == ['cylinder', 'cone', 'cylinder']
                  and isclose(profiles[1].get('included_angle_deg', 0), 60., abs_tol=.05),
                  dict(face_ids=region['face_ids'] if region else [], segments=profiles))
    return dict(status='passed' if all(c['passed'] for c in checks.values()) else 'changed', checks=checks)


def observe_case(engine, step_path):
    from src.holes.unified import hole_geometry_view

    start = perf_counter()
    prepared = engine.prepare_part(step_path)
    measured = engine.measure_assembly_rules(prepared)
    after_measurement = perf_counter()
    result = engine.infer_part(step_path, prepared=prepared, measured_rules=measured)
    rules, solids, owners = measured.observations
    structural = summarize_scope(result)
    if [f['solid_id'] for f in result['per_face']] != list(owners):
        raise ValueError('Rule and unified analysis disagree on canonical solid ownership')
    used = set()
    rule_masks = []
    for index, rule in enumerate(rules):
        ids = sorted(rule['face_ids'])
        if not ids or used.intersection(ids) or len(ids) != len(set(ids)) or any(
            not 0 <= i < len(owners) or owners[i] != rule['solid_id'] for i in ids
        ):
            raise ValueError('Invalid rule mask ownership or duplicate canonical face')
        used.update(ids)
        rule_masks.append(dict(observation_id=index, solid_id=rule['solid_id'], face_ids=ids,
                               subtype_id=rule['class_id'], subtype=hole_class(rule['class_id'])['class_en'],
                               parameters=rule['parameters'], evidence=rule['evidence'], face_roles=rule['face_roles'],
                               thread=rule.get('thread'), fastener_relation=rule.get('fastener_relation')))
    query_masks = [{k: row[k] for k in ('instance_id', 'solid_id', 'class_id', 'class_en', 'class_score',
                                        'mask_score', 'face_ids')} | {'hole': row.get('hole')}
                   for row in result['instances']]
    hole_queries = [q for q in query_masks if q['class_id'] in HOLE_PARENT_IDS]
    predicted_by_face = {face: i for i, row in enumerate(query_masks) for face in row['face_ids']}
    view = hole_geometry_view(rules, query_masks, predicted_by_face)
    external = [profile for solid in solids for profile in solid.get('external_threads', [])]
    fastener_faces = {i for solid in solids if solid['kind'] == 'fastener' for i in solid['face_ids']}
    external_faces = {i for p in external for i in p['face_ids']}
    query_faces = {i for q in hole_queries for i in q['face_ids']}
    internal_rule_faces = {i for row in rule_masks if thread_status(row) == 'modeled_internal_thread'
                           for i in row['face_ids']}
    return dict(part=result['part'], part_sha256=result['part_sha256'], canonical_faces=result['num_faces'],
                solids=[{k: s[k] for k in ('solid_id', 'kind', 'face_ids')} for s in solids],
                query_scope=structural, query_instances=query_masks, rule_observations=rule_masks,
                hole_geometry_view=view,
                disagreement=compare_face_sets(hole_queries, rule_masks),
                exterior_geometry=dict(query_hole_faces_on_rule_fastener_solids=sorted(query_faces & fastener_faces),
                                       rule_fastener_solid_faces=len(fastener_faces),
                                       query_hole_faces_on_external_thread_patches=sorted(query_faces & external_faces),
                                       external_thread_patch_faces=len(external_faces), external_thread_profiles=external,
                                       query_internal_thread_ids_without_rule_internal_profile=[
                                           q['instance_id'] for q in hole_queries
                                           if (q['hole'] or {}).get('subtype', {}).get('subtype_id') == THREADED_HOLE_ID
                                           and not set(q['face_ids']) & internal_rule_faces]),
                landmarks=landmark_checks(step_path, result['part_sha256'], rule_masks, external, view['candidates']),
                preparation_and_rule_wall_ms=(after_measurement - start) * 1000,
                elapsed_wall_ms=(perf_counter() - start) * 1000)


def publish(path, report):
    pending = path.with_name(path.name + '.tmp')
    pending.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    pending.replace(path)


def main():
    from src.inference import create_inference_engine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, nargs='+', default=[ROOT.parent / 'Hole' / f'{part}.step'
                                                                 for part in REFERENCE_HASHES])
    parser.add_argument('--ckpt', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    source_paths = {path.resolve() for path in [args.ckpt, *args.input]}
    if args.output.suffix.lower() != '.json' or args.output.resolve() in source_paths:
        parser.error('--output must be a JSON report separate from the input files')
    engine = create_inference_engine(args.ckpt, args.device, 'unified', assembly_scope='solid',
                                     direct_local_graph=True, fast_face_preprocessing=True)
    report = dict(schema_version=1, evaluation_kind='engineering_rule_comparison', ground_truth_used=False,
                  checkpoint_sha256=file_sha256(args.ckpt), checkpoint=args.ckpt.name,
                  thresholds=engine.thresholds, capabilities=engine.unified_capabilities,
                  device=str(engine.device), model_provenance=engine.provenance, cases=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path in args.input:
        case = observe_case(engine, path)
        report['cases'].append(case)
        publish(args.output, report)
        print(f"{path.name}: {len(case['query_instances'])} query masks, {len(case['rule_observations'])} geometry masks, "
              f"landmarks {case['landmarks']['status']}", flush=True)
    return int(any(c['landmarks']['status'] in {'changed', 'different_step_revision'} for c in report['cases']))


if __name__ == '__main__':
    raise SystemExit(main())
