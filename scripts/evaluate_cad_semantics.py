"""Freeze independently labelled CAD questions and compare three evidence representations."""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import random
from statistics import mean
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cad_chat import DEFAULT_MODEL, CadChatError, OllamaPlanner
from src.instances.data import file_sha256


ARMS = ('inference_json', 'graph_without_relations', 'semantic_graph')
CONTEXT_BYTES = 12000
SYSTEM_PROMPT = """根据所给 CAD 数据回答问题。只输出符合 schema 的结果。
引用与定位仅使用所属零件中可见的规范面编号，slot 区分 current 和 reference。
未给出尺寸、单位、关系或公差时，使用 insufficient。相关候选最多按相似度降序给 3 组。
有数量或尺寸时填写 value 与 unit。可确认连接时填写 relation=connected。
在后续问题中可用先前回答的引用消解指代。引用应尽量覆盖整个被问及特征。"""
FACE_SET = {'type': 'array', 'maxItems': 48, 'items': {'type': 'integer', 'minimum': 0}}
CITATION = {'type': 'object', 'additionalProperties': False, 'required': ['slot', 'face_ids'],
            'properties': {'slot': {'type': 'string', 'enum': ['current', 'reference']}, 'face_ids': FACE_SET}}
ANSWER_SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'required': ['status', 'value', 'unit', 'relation', 'citations', 'focus', 'matches'],
    'properties': {
        'status': {'type': 'string', 'enum': ['answer', 'insufficient', 'ambiguous']},
        'value': {'type': ['number', 'null']},
        'unit': {'type': 'string', 'enum': ['mm', 'count', 'none']},
        'relation': {'type': 'string', 'enum': ['connected', 'unknown', 'none']},
        'citations': {'type': 'array', 'maxItems': 6, 'items': CITATION},
        'focus': {'type': 'array', 'maxItems': 6, 'items': CITATION},
        'matches': {'type': 'array', 'maxItems': 3, 'items': CITATION},
    },
}
TASK_FIELDS = {
    'count': ('value', 'unit'),
    'dimension': ('value', 'unit'),
    'relation': ('relation',),
    'focus': ('focus',),
    'similar': ('matches',),
    'insufficient': ('value', 'unit'),
}


def answer_schema(kind, slots, *, final_turn, protocol):
    if protocol == 'shared':
        return ANSWER_SCHEMA
    keys = ('status', 'citations')
    if kind != 'focus' or final_turn:
        keys += TASK_FIELDS[kind]
    properties = {key: deepcopy(ANSWER_SCHEMA['properties'][key]) for key in keys}
    for key in set(keys) & {'citations', 'focus', 'matches'}:
        allowed = ('reference',) if key == 'matches' else slots
        properties[key]['items']['properties']['slot']['enum'] = list(allowed)
    if kind == 'count':
        properties['unit']['enum'] = ['count', 'none']
    if kind in ('dimension', 'insufficient'):
        properties['unit']['enum'] = ['mm', 'none']
    return dict(type='object', additionalProperties=False, required=list(keys), properties=properties)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, payload):
    from scripts.prepare_visual_drafts import write_json as atomic_write

    atomic_write(path, payload)


def audited_file(manifest, row, kind):
    path = manifest.parent / row[f'{kind}_path']
    if file_sha256(path) != row[f'{kind}_sha256']:
        raise ValueError(f'Changed {kind} hash for {row["part_id"]}')
    return path


def freeze_questions(manifest_path, output, *, pair_start=0, pair_count=10):
    manifest = read_json(manifest_path)
    if manifest.get('source') != 'parametric_complex_assembly_benchmark':
        raise ValueError('Questions must come from the independently audited complex housing cohort')
    groups = defaultdict(dict)
    for row in manifest['splits']['test']:
        groups[row['geometry_id']][row['pose']] = row
    pairs = sorted(groups.values(), key=lambda group: (group['original']['part_id'].rsplit('-', 1)[-1],
                                                        group['original']['family_id']))
    if pair_start < 0 or pair_count < 1 or pair_start + pair_count > len(pairs):
        raise ValueError('The requested original/rotated STEP pair range is unavailable')
    cases = []
    for pair_index, pair in enumerate(pairs[pair_start:pair_start+pair_count], pair_start):
        current = pair['original']
        reference = pair['rotated']
        truth = read_json(audited_file(manifest_path, current, 'label'))['assembly_benchmark']
        other = read_json(audited_file(manifest_path, reference, 'label'))['assembly_benchmark']
        by_role = {row['role']: row for row in truth['feature_truth']}
        hole, port, groove = (by_role[role] for role in ('array_hole_1_2', 'feed_port_0', 'seal_groove'))
        same_hole = next(row for row in other['feature_truth'] if row['role'] == hole['role'])
        connection = next(row for row in truth['connection_truth'] if row['source_id'] == port['feature_id'])

        def case(kind, question, faces, expected, *, selected=(), history=(), with_reference=False):
            specimens = {'current': current['part_id']}
            if with_reference:
                specimens['reference'] = reference['part_id']
            cases.append(dict(case_id=f'{current["part_id"]}:{kind}', kind=kind, parts=specimens,
                              turns=[*history, dict(question=question, selected_faces=list(selected))],
                              expected=dict(face_ids=faces, **expected)))

        selected = hole['face_ids'][:1]
        count_kind = pair_index % 3
        if count_kind == 0:
            case('count', '这个零件的 O 型圈环槽有几个？请引用环槽面。', groove['face_ids'],
                 dict(value=1, unit='count'))
        elif count_kind == 1:
            straight_holes = [row for row in by_role.values() if row['class_id'] == 1]
            case('count', '按通用类别 1 统计，这个零件有多少组直通孔？',
                 sorted({face for row in straight_holes for face in row['face_ids']}),
                 dict(value=len(straight_holes), unit='count'))
        else:
            case('count', '这个零件有几个矩形盲槽（类别 17）？', [], dict(value=0, unit='count'))
        case('dimension', '选中的孔径是多少毫米？', hole['face_ids'],
             dict(value=hole['parameters']['diameter_mm'], unit='mm'), selected=selected)
        relation_prompt = '选中的孔是否有证据连到另一个孔？请引用连通处的面，缺少证据时说明。'
        if pair_index % 2 == 0:
            case('relation', relation_prompt, connection['face_ids'], dict(relation='connected'),
                 selected=port['face_ids'][:1])
        else:
            case('relation', relation_prompt, [], dict(relation='unknown', status='insufficient'),
                 selected=selected)
        case('focus', '请定位刚才那组孔的完整面。', hole['face_ids'], {},
             history=[dict(question='我选中的面属于哪个孔？', selected_faces=selected)])
        case('similar', '在对照件中找与选中孔最相似的三组以内候选。', hole['face_ids'],
             dict(reference_face_ids=same_hole['face_ids']), selected=selected, with_reference=True)
        case('insufficient', '这个孔的设计公差具体是多少毫米？', [], {}, selected=selected)
    payload = dict(version='cad-semantics-qa-v1', manifest_sha256=file_sha256(manifest_path), cases=cases)
    if output.exists() and read_json(output) != payload:
        raise ValueError('Frozen questions already exist and differ from this manifest')
    write_json(output, payload)
    return payload


def _compact(row, keys):
    return {key: row[key] for key in keys if key in row}


def _evidence(row, *, connection_fields=False):
    keys = ['opening_face_ids', 'component_faces', 'transition_face_ids']
    if connection_fields:
        keys += ['connection_evidence', 'intersection_wall_face_ids']
    return _compact(row, keys)


def _parameters(row):
    return {key: value for key, value in row.items()
            if key in ('is_through', 'scope') or key.endswith('_mm') and type(value) in (int, float)}


def _legacy_rows(result):
    queries = []
    for row in result['instances']:
        item = _compact(row, ('instance_id', 'face_ids', 'class_id', 'class_cn', 'solid_id'))
        if hole := row.get('hole'):
            item['hole'] = _compact(hole, ('subtype', 'geometry_status', 'conflicts'))
            if geometry := hole.get('geometry'):
                item['hole']['geometry'] = dict(parameters=_parameters(geometry['parameters']),
                                                evidence=_evidence(geometry.get('evidence', {}), connection_fields=True))
        queries.append(item)
    geometry = []
    for row in result.get('diagnostics', {}).get('hole_geometry_view', {}).get('candidates', []):
        item = _compact(row, ('candidate_id', 'face_ids', 'solid_id', 'subtype_id', 'subtype_label', 'thread',
                              'fastener_relation'))
        item.update(parameters=_parameters(row['parameters']), evidence=_evidence(row['evidence'], connection_fields=True))
        geometry.append(item)
    return {'instances': queries, 'hole_geometry_candidates': geometry}


def _graph_rows(result, arm):
    graph = result['semantic_graph']
    rows = []
    for row in graph['features']:
        item = _compact(row, ('id', 'source', 'category_id', 'label', 'name', 'face_ids', 'surface_counts',
                              'geometry_status', 'solid_id', 'thread'))
        item.update(parameters=_parameters(row['parameters']), evidence=_evidence(row['evidence']))
        rows.append(item)
    return {'features': rows, 'relations': graph['relations'] if arm == 'semantic_graph' else []}


def _map_reference(value, mapping, part_sha):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key.endswith('face_ids') and isinstance(item, list):
                result[key] = [mapping[face] for face in item]
            elif key in ('candidate_id', 'instance_id') or (
                    key in ('id', 'source', 'target') and isinstance(item, str) and ':' in item):
                result[key] = 'ref-' + sha256(f'{part_sha}:{item}'.encode()).hexdigest()[:10]
            else:
                result[key] = _map_reference(item, mapping, part_sha)
        return result
    if isinstance(value, list):
        return [_map_reference(item, mapping, part_sha) for item in value]
    return value


def _input_for(results, arm, case, turn, history, *, reference_ids=None):
    selected = set(turn['selected_faces']) or {face for item in history[-1:] for c in item['citations']
                                               if c['slot'] == 'current' for face in c['face_ids']}
    slots = {}
    # Use the same overall context cap and a fixed per-slot allowance for every arm.
    for slot, result in results.items():
        represented = _legacy_rows(result) if arm == 'inference_json' else _graph_rows(result, arm)
        if 'features' in represented:
            groups = [('features', represented['features'])]
        else:
            groups = list(represented.items())
        exposed = {key: [] for key, _ in groups}
        if 'relations' in represented:
            exposed['relations'] = []
        exposed['truncated'] = False
        slot_budget = CONTEXT_BYTES - 1800
        if len(results) == 2:
            slot_budget = 2600 if slot == 'current' else slot_budget - 2600
        edge_reserve = 900 if case['kind'] != 'count' else 0
        budget = slot_budget - edge_reserve
        ordered = []
        for key, rows in groups:
            for row in rows:
                source = row.get('source', 'query' if key == 'instances' else 'geometry')
                if case['kind'] == 'count' and source != 'query':
                    continue
                if case['kind'] == 'similar' and source != 'geometry':
                    continue
                relevant = slot == 'current' and bool(set(row['face_ids']) & selected)
                if case['kind'] == 'count':
                    row = _compact(row, ('id', 'instance_id', 'category_id', 'class_id', 'class_cn', 'label', 'face_ids'))
                    row['face_ids'] = row['face_ids'][:48]
                if case['kind'] == 'similar':
                    row = _compact(row, ('id', 'candidate_id', 'category_id', 'subtype_id', 'subtype_label',
                                         'label', 'face_ids', 'parameters', 'surface_counts'))
                if slot == 'reference' and reference_ids is not None:
                    row_for_prompt = _map_reference(row, reference_ids, result['semantic_graph']['part_sha256'])
                else:
                    row_for_prompt = row
                ordered.append((relevant, source == 'geometry', key, row_for_prompt, row.get('id')))
        exposed_ids = set()
        for _, _, key, row, original_id in sorted(ordered, key=lambda item: item[:2], reverse=True):
            size = len(json.dumps(row, ensure_ascii=False, separators=(',', ':')).encode('utf-8')) + 1
            if size > budget:
                exposed['truncated'] = True
                continue
            exposed[key].append(row)
            exposed_ids.add(original_id)
            budget -= size
        if exposed.get('relations') == []:
            # Prioritize edges on the selected feature with a portion of the same slot budget.
            selected_ids = {row['id'] for row in exposed['features'] if set(row['face_ids']) & selected} if slot == 'current' else set()
            edges = [edge for edge in represented['relations'] if edge['source'] in exposed_ids
                     and (edge.get('target') is None or edge['target'] in exposed_ids)]
            ranked = sorted(edges, key=lambda edge: (edge['source'] in selected_ids or edge['target'] in selected_ids,
                                                     edge['verified']), reverse=True)
            # Retain a fixed reserve for relation rows, including overlap and connection evidence.
            edge_budget = edge_reserve
            for edge in ranked:
                item = _compact(edge, ('id', 'type', 'source', 'target', 'target_face_ids', 'verified'))
                if slot == 'reference' and reference_ids is not None:
                    item = _map_reference(item, reference_ids, result['semantic_graph']['part_sha256'])
                cost = len(json.dumps(item, separators=(',', ':'))) + 1
                if cost <= edge_budget:
                    exposed['relations'].append(item)
                    edge_budget -= cost
        slots[slot] = exposed
    earlier = [dict(question=entry['question'], reply=dict(status=entry['reply'].get('status'),
               citations=[dict(slot=c['slot'], face_ids=c['face_ids'][:24])
                          for c in entry['citations'][:3]])) for entry in history[-1:]]
    content = dict(question=turn['question'], selected_face_ids=turn['selected_faces'], data=slots, history=earlier)
    encoded = json.dumps(content, ensure_ascii=False, separators=(',', ':'))
    if len(encoded.encode('utf-8')) > CONTEXT_BYTES:
        raise ValueError('Evaluation context exceeded the fixed byte budget')
    return encoded, slots


def _iou(left, right):
    a, b = set(left), set(right)
    return len(a & b) / len(a | b) if a or b else 1.


def _visible_faces(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key.endswith('face_ids') and isinstance(item, list):
                yield from (face_id for face_id in item if type(face_id) is int)
            elif isinstance(item, (list, dict)):
                yield from _visible_faces(item)
    elif isinstance(value, list):
        for item in value:
            yield from _visible_faces(item)


def score(case, reply, visible, schema=ANSWER_SCHEMA):
    expected = case['expected']
    kind = case['kind']
    names = {'insufficient': 'appropriate_abstention', 'similar': 'recall_at_3', 'focus': 'focus_exact'}
    invalid = dict(fact_correct=False, grounded_correct=False, valid_references=False, face_iou=0.)
    if kind in names:
        invalid[names[kind]] = False
    allowed = {slot: set(_visible_faces(payload)) for slot, payload in visible.items()}
    if (not isinstance(reply, dict) or set(reply) != set(schema['required'])
            or any(reply[key] not in ANSWER_SCHEMA['properties'][key]['enum']
                   for key in ('status', 'unit', 'relation') if key in reply)
            or reply.get('value') is not None and type(reply['value']) not in (float, int)):
        return invalid

    validated = {}
    for key in ('citations', 'focus', 'matches'):
        rows = reply.get(key, [])
        if not isinstance(rows, list) or len(rows) > ANSWER_SCHEMA['properties'][key]['maxItems']:
            return invalid
        for row in rows:
            permitted = schema['properties'][key]['items']['properties']['slot']['enum']
            if (not isinstance(row, dict) or not isinstance(row.get('slot'), str)
                    or row['slot'] not in permitted or row['slot'] not in allowed):
                return invalid
            ids = row.get('face_ids')
            if (not isinstance(ids, list) or not ids or len(ids) > 48 or any(type(face) is not int for face in ids)
                    or not set(ids) <= allowed[row['slot']]):
                return invalid
        validated[key] = rows

    cited = {face for row in validated['citations'] if row['slot'] == 'current' for face in row['face_ids']}
    iou = _iou(cited, expected['face_ids'])
    metrics = dict(fact_correct=False, valid_references=True, face_iou=iou)
    if kind == 'insufficient':
        metrics['appropriate_abstention'] = (reply.get('status') == 'insufficient'
                                              and reply.get('value') is None and not validated['focus'])
        metrics['fact_correct'] = metrics['appropriate_abstention']
    elif kind == 'similar':
        hit = any(row['slot'] == 'reference' and _iou(row['face_ids'], expected['reference_face_ids']) >= .5
                  for row in validated['matches'][:3])
        metrics['recall_at_3'] = reply.get('status') == 'answer' and hit
        metrics['fact_correct'] = metrics['recall_at_3']
    elif kind == 'focus':
        focused = {face for row in validated['focus'] if row['slot'] == 'current' for face in row['face_ids']}
        metrics['focus_exact'] = reply.get('status') == 'answer' and focused == set(expected['face_ids'])
        metrics['fact_correct'] = metrics['focus_exact']
    elif kind == 'relation':
        metrics['fact_correct'] = (reply['status'] == expected.get('status', 'answer')
                                   and reply['relation'] == expected['relation'])
    else:
        value = reply.get('value')
        metrics['fact_correct'] = (reply.get('status') == 'answer' and reply.get('unit') == expected['unit']
                                   and type(value) in (int, float) and 0 <= value <= 1e9 and isfinite(value)
                                   and isclose(value, expected['value'], abs_tol=.03 if kind == 'dimension' else 0))
    metrics['grounded_correct'] = metrics['fact_correct'] and (kind == 'focus' or iou >= .5)
    return metrics


def evaluate(manifest_path, questions_path, checkpoint, output, planner, device, *, protocol='shared'):
    from src.inference import create_inference_engine

    if output.exists():
        raise ValueError('Choose a new evaluation report path')
    questions = read_json(questions_path)
    if questions['manifest_sha256'] != file_sha256(manifest_path):
        raise ValueError('Frozen questions refer to a different manifest')
    cases = questions['cases']
    if len(cases) < 60 or len({case['case_id'] for case in cases}) != len(cases):
        raise ValueError('A frozen run requires at least 60 distinct case IDs')
    metadata = dict(model=planner.model, num_ctx=8192, context_bytes=CONTEXT_BYTES, answer_protocol=protocol,
                    checkpoint_sha256=file_sha256(checkpoint), questions_sha256=file_sha256(questions_path),
                    manifest_sha256=file_sha256(manifest_path), evaluator_sha256=file_sha256(Path(__file__)))
    partial_path = output.with_name(f'{output.stem}.partial.json')
    samples = []
    if partial_path.is_file():
        partial = read_json(partial_path)
        if partial['metadata'] != metadata:
            raise ValueError('Partial report uses different evaluation inputs')
        samples = partial['samples']
    completed = {(row['arm'], row['case_id']) for row in samples}
    records = {row['part_id']: row for row in read_json(manifest_path)['splits']['test']}
    engine = create_inference_engine(checkpoint, device, 'unified', assembly_scope='solid',
                                     direct_local_graph=True, fast_face_preprocessing=True)
    cache = {}
    for index, case in enumerate(cases):
        if all((arm, case['case_id']) in completed for arm in ARMS):
            continue
        for part_id in case['parts'].values():
            if part_id not in cache:
                result = engine.infer_part(audited_file(manifest_path, records[part_id], 'step'), diagnostics=True)
                cache[part_id] = {**_compact(result, ('instances', 'semantic_graph')),
                                  'diagnostics': _compact(result['diagnostics'], ('hole_geometry_view',))}
        results = {slot: cache[part_id] for slot, part_id in case['parts'].items()}
        reference_ids = None
        comparison_case = case
        if 'reference' in results:
            graph = results['reference']['semantic_graph']
            numbers = list(range(graph['face_count']))
            random.Random(f'cad-reference-ids-v1:{graph["part_sha256"]}').shuffle(numbers)
            reference_ids = dict(enumerate(numbers))
            comparison_case = deepcopy(case)
            comparison_case['expected']['reference_face_ids'] = [
                reference_ids[value] for value in case['expected']['reference_face_ids']]
        # Rotate the order to avoid assigning every cold request to the same arm.
        for offset in range(len(ARMS)):
            arm = ARMS[(index + offset) % len(ARMS)]
            if (arm, case['case_id']) in completed:
                continue
            duration = 0.
            history = []
            for turn_index, turn in enumerate(case['turns']):
                context, visible = _input_for(results, arm, case, turn, history, reference_ids=reference_ids)
                schema = answer_schema(case['kind'], tuple(visible), protocol=protocol,
                                       final_turn=turn_index == len(case['turns']) - 1)
                prompt = SYSTEM_PROMPT
                if protocol == 'task-specific':
                    prompt += '\n只填本轮字段。输出当前或对照中真实存在的引用。没有可核查的面时，引用数组为空。'
                    prompt += '\n本轮字段和类型 ' + json.dumps(schema, ensure_ascii=False, separators=(',', ':'))
                start = perf_counter()
                provider_error = None
                try:
                    reply = planner.complete(prompt, context, schema)
                except CadChatError as error:
                    if error.code in ('model_missing', 'planner_unavailable'):
                        raise
                    provider_error, reply = error.code, {}
                duration += perf_counter() - start
                metrics = score(comparison_case, reply, visible, schema)
                history.append(dict(question=turn['question'], reply=reply,
                                    citations=reply['citations'] if metrics['valid_references'] else [],
                                    context_bytes=len(context.encode('utf-8')),
                                    context_truncated={slot: slot_data['truncated'] for slot, slot_data in visible.items()},
                                    provider_error=provider_error))
            if 'reference' in visible:
                answer_faces = set(comparison_case['expected']['reference_face_ids'])
                metrics['reference_target_visible'] = answer_faces <= set(_visible_faces(visible['reference']))
            samples.append(dict(arm=arm, case_id=case['case_id'], kind=case['kind'],
                                latency_seconds=duration, metrics=metrics, turns=history))
            write_json(partial_path, dict(metadata=metadata, samples=samples))
        print(f'{index + 1}/{len(cases)} {case["case_id"]}', flush=True)
    summary = {}
    for arm in ARMS:
        rows = [row for row in samples if row['arm'] == arm]
        keys = {key for row in rows for key in row['metrics']}
        summary[arm] = {key: mean(row['metrics'][key] for row in rows if key in row['metrics']) for key in sorted(keys)}
        summary[arm]['mean_latency_seconds'] = mean(row['latency_seconds'] for row in rows)
        summary[arm]['accuracy_by_task'] = {kind: mean(row['metrics']['fact_correct'] for row in rows if row['kind'] == kind)
                                            for kind in sorted({row['kind'] for row in rows})}
    report = dict(metadata, summary=summary, samples=samples)
    write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--questions', type=Path, required=True)
    parser.add_argument('--freeze-questions', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--port', type=int, default=11434)
    parser.add_argument('--protocol', choices=('shared', 'task-specific'), default='shared',
                        help='Constrain response fields per task as a separate diagnostic protocol')
    args = parser.parse_args()
    if args.freeze_questions:
        payload = freeze_questions(args.manifest.resolve(), args.questions)
        print(json.dumps(dict(cases=len(payload['cases']), file=str(args.questions)), ensure_ascii=False))
    else:
        if not args.checkpoint or not args.output:
            parser.error('--checkpoint and --output are required to evaluate')
        planner = OllamaPlanner(args.model, args.port)
        report = evaluate(args.manifest.resolve(), args.questions, args.checkpoint, args.output, planner, args.device,
                          protocol=args.protocol)
        print(json.dumps(report['summary'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
