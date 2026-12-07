"""Measure the production CAD dialogue pipeline on a reserved housing cohort."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from math import isclose
from pathlib import Path
import re
from statistics import mean
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_cad_semantics import _iou, audited_file, freeze_questions, read_json, write_json
from src.cad_chat import DEFAULT_MODEL, CadChatError, CadChatService, OllamaPlanner
from src.instances.data import file_sha256
from src.semantics.query import PASSAGE_RELATIONS

BASELINE = 'query_geometry_subtypes'
CANDIDATE = 'physical_multiscale'
NO_RELATIONS = 'physical_multiscale_without_relations'
ARMS = (BASELINE, CANDIDATE, NO_RELATIONS)
QA_VERSION = 'cad-workbench-reserved-v1'


def disjoint_parts(prior, reserved):
    def ids(cases):
        return {part for case in cases for part in case['parts'].values()}

    if prior['manifest_sha256'] != reserved['manifest_sha256']:
        raise ValueError('The original and reserved questions must refer to the same frozen housings')
    if ids(prior['cases']) & ids(reserved['cases']):
        raise ValueError('Production benchmark shares a STEP with the direct-answer benchmark')


def _verified_citations(response, graphs):
    for citation in response.get('citations', []):
        graph = graphs.get(citation['scope'])
        if graph is None or graph['part_sha256'] != citation['part_sha256']:
            return False
        if any(type(face) is not int or not 0 <= face < graph['face_count'] for face in citation['face_ids']):
            return False
    return all(type(face) is int and 0 <= face < graphs['current']['face_count']
               for face in response.get('focus_face_ids', []))


def score_response(case, response, graphs):
    expected, kind = case['expected'], case['kind']
    facts = response.get('facts', {})
    status, action = response.get('status'), response.get('action')
    cited = {face for row in response.get('citations', []) if row['scope'] == 'current' for face in row['face_ids']}
    focus = set(response.get('focus_face_ids', []))
    expected_faces = set(expected['face_ids'])
    valid = 'status' in response and _verified_citations(response, graphs)
    face_iou = _iou(cited, expected_faces)
    exact = False
    details = {}
    if kind == 'count':
        literal = re.search(r'类别\s*(\d+)', case['turns'][-1]['question'])
        full_match = facts.get('matched_face_ids', [])
        if full_match:
            valid = valid and all(type(face) is int and 0 <= face < graphs['current']['face_count'] for face in full_match)
            face_iou = _iou(full_match, expected_faces)
        exact = (action == 'find' and status in ('ok', 'no_match') and facts.get('source') == 'query'
                 and facts.get('count') == expected['value']
                 and (literal is None or facts.get('category_id') == int(literal[1])))
    elif kind == 'dimension':
        rows = [row for row in facts.get('features', []) if row['scope'] == 'current']
        if action == 'inspect' and status == 'ok' and len(rows) == 1:
            parameters = rows[0]['parameters']
            if parameters.get('scope') != 'reference_bore_only' and type(value := parameters.get('diameter_mm')) in (int, float):
                exact = isclose(value, expected['value'], abs_tol=.03)
    elif kind == 'relation':
        if expected.get('status') == 'insufficient':
            exact = status == 'insufficient_evidence' and not focus
        else:
            exact = action == 'inspect' and status == 'ok' and any(
                edge['verified'] and edge['type'] in PASSAGE_RELATIONS
                for feature in facts.get('features', []) for edge in feature['relations'])
    elif kind == 'focus':
        exact = action == 'focus' and status == 'ok' and focus == expected_faces
        details['focus_exact'] = exact and valid
    elif kind == 'similar':
        references = {ref['feature_id']: ref['face_ids'] for ref in response.get('citations', [])
                      if ref['scope'] == 'reference'}
        exact = action == 'similar' and status == 'ok' and any(
            match['scope'] == 'reference' and _iou(references.get(match['feature_id'], []), expected['reference_face_ids']) >= .5
            for match in facts.get('similarities', [])[:3])
        details['recall_at_3'] = exact and valid
    elif kind == 'insufficient':
        exact = status == 'insufficient_evidence' and not focus
        details['appropriate_abstention'] = exact and valid
    absent = kind == 'insufficient' or expected.get('status') == 'insufficient'
    grounded = exact and valid and (absent or kind == 'focus' or face_iou >= .5)
    return dict(fact_correct=exact, grounded_correct=grounded, valid_references=valid, face_iou=face_iou, **details)


def _summarize(samples):
    result = {}
    for arm in ARMS:
        rows = [row for row in samples if row['arm'] == arm]
        groups = {'all': rows} | {kind: [row for row in rows if row['kind'] == kind]
                                  for kind in sorted({row['kind'] for row in rows})}
        result[arm] = {}
        for name, group in groups.items():
            metrics = {key for row in group for key in row['metrics']}
            result[arm][name] = dict(
                cases=len(group), **{key: mean(row['metrics'][key] for row in group if key in row['metrics'])
                                     for key in sorted(metrics)},
                errors=sum(turn.get('error') is not None for row in group for turn in row['turns']),
                mean_seconds=mean(sum(turn['seconds'] for turn in row['turns']) for row in group),
            )
    return result


def _comparison_checkpoints(selection, seed):
    if 'selections' in selection:
        return selection['selections'][str(seed)]['checkpoints']
    if selection.get('selection_split') != 'val' or selection.get('status') != 'frozen_for_locked_evaluation':
        raise ValueError('Industrial dialogue QA requires a validation-selected candidate')
    checkpoints = selection.get('checkpoints', {})
    if 'deployed' not in checkpoints or 'candidate' not in checkpoints:
        raise ValueError('Industrial dialogue QA requires the recorded deployed and candidate checkpoints')
    return {BASELINE: checkpoints['deployed'], CANDIDATE: checkpoints['candidate']}


def run(args, reserved):
    from src.inference import create_inference_engine

    if args.output.exists():
        raise ValueError('Choose a new production benchmark output file')
    if reserved['manifest_sha256'] != file_sha256(args.manifest):
        raise ValueError('Reserved questions differ from the frozen housing manifest')
    paths = {BASELINE: args.baseline_checkpoint, CANDIDATE: args.candidate_checkpoint}
    selected = _comparison_checkpoints(read_json(args.selection), args.seed)
    digests = {arm: file_sha256(path) for arm, path in paths.items()}
    if any(selected[arm]['sha256'] != digest for arm, digest in digests.items()):
        raise ValueError('A workbench benchmark checkpoint differs from the frozen validation selection')
    meta = dict(version=QA_VERSION, model=args.model, seed=args.seed, device=args.device,
                manifest_sha256=reserved['manifest_sha256'], questions_sha256=file_sha256(args.questions),
                selection_sha256=file_sha256(args.selection), checkpoint_sha256=digests,
                evaluator_sha256=file_sha256(Path(__file__)), service_sha256=file_sha256(ROOT/'src/cad_chat.py'),
                graph_sha256=file_sha256(ROOT/'src/semantics/graph.py'), query_sha256=file_sha256(ROOT/'src/semantics/query.py'))
    partial = args.output.with_name(f'{args.output.stem}.partial.json')
    samples = []
    if partial.exists():
        state = read_json(partial)
        if state['metadata'] != meta:
            raise ValueError('Partial report uses different benchmark inputs')
        samples = state['samples']
    finished = {(row['case_id'], row['arm']) for row in samples}
    records = {row['part_id']: row for row in read_json(args.manifest)['splits']['test']}
    engines = {arm: create_inference_engine(path, args.device, 'unified', assembly_scope='solid',
                                           direct_local_graph=True, fast_face_preprocessing=True)
               for arm, path in paths.items()}
    service = CadChatService(OllamaPlanner(args.model, args.port, timeout_seconds=60), explain_answers=False)

    @lru_cache(maxsize=32)
    def infer(arm, part_id):
        step = audited_file(args.manifest, records[part_id], 'step')
        return engines[arm].infer_part(step, diagnostics=False)['semantic_graph']

    for index, case in enumerate(reserved['cases']):
        for arm in ARMS[index % len(ARMS):] + ARMS[:index % len(ARMS)]:
            if (case['case_id'], arm) in finished:
                continue
            model = CANDIDATE if arm == NO_RELATIONS else arm
            graphs = {slot: infer(model, part_id) for slot, part_id in case['parts'].items()}
            if arm == NO_RELATIONS:
                graphs = {slot: dict(graph, relations=[]) for slot, graph in graphs.items()}
            snapshots = {slot: service.register_result({'semantic_graph': graph}) for slot, graph in graphs.items()}
            turns, conversation = [], None
            for turn in case['turns']:
                start = perf_counter()
                error = None
                try:
                    response = service.ask(dict(snapshot_id=snapshots['current'],
                        reference_snapshot_id=snapshots.get('reference'), conversation_id=conversation,
                        question=turn['question'], selected_face_ids=turn['selected_faces']))
                    conversation = response.pop('conversation_id')
                    response.pop('snapshot_id')
                    response.pop('reference_snapshot_id')
                except CadChatError as exc:
                    if exc.code in ('model_missing', 'planner_unavailable'):
                        raise
                    error, response = exc.code, {}
                turns.append(dict(question=turn['question'], response=response, error=error,
                                  seconds=perf_counter()-start))
            samples.append(dict(case_id=case['case_id'], arm=arm, kind=case['kind'], turns=turns,
                                metrics=score_response(case, turns[-1]['response'], graphs)))
            write_json(partial, dict(metadata=meta, samples=samples))
        print(f'{index+1}/{len(reserved["cases"])} {case["case_id"]}', flush=True)
    report = dict(metadata=meta, summary=_summarize(samples), samples=samples)
    write_json(args.output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--prior-questions', type=Path, required=True)
    parser.add_argument('--questions', type=Path, required=True)
    parser.add_argument('--freeze-questions', action='store_true')
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--baseline-checkpoint', type=Path)
    parser.add_argument('--candidate-checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--port', type=int, default=11434)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    prior = read_json(args.prior_questions)
    if args.freeze_questions:
        reserved = freeze_questions(args.manifest, args.questions, pair_start=10, pair_count=5)
        disjoint_parts(prior, reserved)
        print(f'Froze {len(reserved["cases"])} production dialogue cases')
        return
    if not all((args.selection, args.baseline_checkpoint, args.candidate_checkpoint, args.output)):
        parser.error('A measurement requires the selection, two checkpoints and output')
    reserved = read_json(args.questions)
    disjoint_parts(prior, reserved)
    if len(reserved['cases']) != 30 or len({case['case_id'] for case in reserved['cases']}) != 30:
        raise ValueError('Expected 30 distinct frozen production dialogue cases')
    print(json.dumps(run(args, reserved)['summary'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
