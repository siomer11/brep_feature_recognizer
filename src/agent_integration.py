"""Connect workspace runs to the existing STEP inference and semantic tools."""

from __future__ import annotations

from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path

from .agent_workspace import WorkspaceError


def recognition_fingerprint(engine, checkpoint):
    from .instances.data import file_sha256
    from .semantics.graph import SCHEMA_VERSION

    root = Path(__file__).parent
    code = [root / 'inference.py', root / 'semantics/graph.py', root / 'dataset/public_benchmarks.py']
    for package in ('parsing', 'holes', 'encoding', 'instances'):
        code.extend(sorted((root / package).glob('*.py')))
    manifest = '\n'.join(f'{path.relative_to(root).as_posix()} {file_sha256(path)}' for path in code)
    implementation = sha256(manifest.encode('utf-8')).hexdigest()
    return {'checkpoint_sha256': file_sha256(checkpoint), 'engine_sha256': implementation,
            'model_variant': engine.model_variant, 'graph_schema': SCHEMA_VERSION,
            'assembly_scope': engine.assembly_scope, 'direct_local_graph': engine.direct_local_graph,
            'fast_face_preprocessing': engine.fast_face_preprocessing, 'thresholds': engine.thresholds,
            'subtype_threshold': getattr(engine, 'subtype_threshold', None), 'device': str(engine.device)}


def _graph(artifact):
    result = artifact['payload']
    graph = result.get('semantic_graph')
    if not isinstance(graph, dict) or graph.get('part_sha256') != result.get('part_sha256'):
        raise WorkspaceError(409, 'snapshot_mismatch', '识别快照缺少匹配的 STEP 语义图。')
    return graph


def _annotation(part, head, reviewed_annotation):
    return {'revision': head['id'] if head else None, 'ground_truth': reviewed_annotation(part),
            'protected_face_ids': head.get('protected_face_ids', []) if head else []}


def make_draft_validator(reviewed_annotation):
    from .agent_actions import validate_draft_patch

    def validate(part, draft, result, head=None):
        return validate_draft_patch(_graph({'payload': result}), draft,
                                    annotation=_annotation(part, head, reviewed_annotation))

    return validate


def _confirmed_annotation(part, result, reviewed_annotation):
    truth = reviewed_annotation(part)
    if not truth or truth.get('review_confirmed') is not True:
        return None
    from .inference import normalize_ground_truth

    verified = normalize_ground_truth(truth, result['num_faces'], part['part_sha256'])
    if not verified['review_confirmed']:
        return None
    revision = sha256(json.dumps(truth, sort_keys=True, allow_nan=False).encode('utf-8')).hexdigest()
    return {'revision': revision, 'semantic_labels': verified['semantic_labels']}


def _recognize(context, inputs, scope, infer, reviewed_annotation):
    prefix = 'current' if scope == 'current' else 'reference'
    part_id = inputs.get(f'{prefix}_part_id')
    if part_id is None:
        return None
    pinned = inputs.get(f'{prefix}_artifact_id')
    if pinned:
        artifact = context.artifact(pinned)
        if artifact['kind'] != 'recognition' or artifact['part_id'] != part_id:
            raise WorkspaceError(409, 'snapshot_mismatch', '识别快照与当前零件不匹配。')
        _graph(artifact)
        context.emit('snapshot_loaded', {'scope': scope, 'artifact_id': pinned})
        return artifact
    part, payload = context.read_step(part_id)
    context.emit('recognizing', {'scope': scope, 'filename': part['filename']})
    result = infer(part['filename'], payload)
    context.check_cancelled()
    if result.get('part_sha256') != part['part_sha256']:
        raise WorkspaceError(409, 'snapshot_mismatch', '识别结果与导入的 STEP 内容不匹配。')
    _graph({'payload': result})
    try:
        confirmed = _confirmed_annotation(part, result, reviewed_annotation)
    except (ValueError, OSError):
        context.emit('annotation_unavailable', {'scope': scope, 'message': '无法加载已确认的人工标注。'})
    else:
        if confirmed is not None:
            result = {**result, 'human_annotation': confirmed}
    artifact = context.save_artifact('recognition', result, part_id=part_id)
    context.emit('recognized', {'scope': scope, 'face_count': result.get('num_faces')})
    return {**artifact, 'payload': result, 'part_id': part_id}


def _bind_evidence(response, current, reference, project_id):
    bindings = {'current': current, 'reference': reference}
    scoped = []
    for citation in response.get('citations', ()):
        artifact = bindings.get(citation.get('scope'))
        if artifact is None:
            raise ValueError('分析证据缺少对应的识别快照。')
        graph = _graph(artifact)
        if (citation.get('part_sha256') != graph['part_sha256'] or
                any(type(face) is not int or not 0 <= face < graph['face_count'] for face in citation['face_ids'])):
            raise ValueError('分析证据引用了不匹配的 STEP 或规范面。')
        scoped.append({**citation, 'artifact_id': artifact['id'], 'project_id': project_id})
    response.update(citations=scoped)


def _recent_features(task, context, current, reference, graph):
    runs = task.get('runs', [])
    index = next(i for i, run in enumerate(runs) if run['id'] == context.run_id)
    parent = runs[index]['parent_run_id']
    while parent is not None:
        index = next(i for i, run in enumerate(runs[:index]) if run['id'] == parent)
        parent = runs[index]['parent_run_id']
    previous = next((run['result'] for run in reversed(runs[:index])
                     if run['state'] == 'succeeded' and 'response' in (run['result'] or {})), None)
    if (previous is None or previous['current_artifact_id'] != current['id'] or
            previous['reference_artifact_id'] != (reference['id'] if reference else None)):
        return ()
    known = {row['id'] for row in graph['features']}
    recent = {cite['feature_id'] for cite in previous['response']['citations']
              if cite['scope'] == 'current' and cite['artifact_id'] == current['id'] and cite['feature_id'] in known}
    return tuple(recent) if len(recent) == 1 else ()


def publish_answer(context, task, inputs, current, reference, response):
    """Bind final evidence and reports to the destination workspace without replanning."""
    from .agent_actions import build_agent_reports
    part = {'id': current['part_id']}
    result = {'current_artifact_id': current['id'], 'reference_artifact_id': reference['id'] if reference else None}
    patch = response.pop('proposal', None)
    proposal = context.save_proposal(part['id'], current['id'], patch, response['citations']) if patch else None
    result.update(response=response, proposal_id=proposal['id'] if proposal else None)
    context.emit('reporting', {'status': response['status'], 'has_proposal': proposal is not None})
    snapshots = {scope: {'id': artifact['id'], 'part_id': artifact['part_id'], 'sha256': artifact['sha256'],
                         'part_sha256': artifact['payload']['part_sha256'], 'fingerprint': artifact['fingerprint']}
                 for scope, artifact in (('current', current), ('reference', reference)) if artifact is not None}
    reports = build_agent_reports({**task, 'question': inputs.get('question'), 'snapshots': snapshots,
        'result': {**response, 'proposal_id': result['proposal_id']}, 'run_id': context.run_id}, context.events())
    for output in ('markdown', 'json'):
        artifact = context.save_artifact(f'report_{output}', reports[output], part_id=part['id'])
        result[f'report_{output}_id'] = artifact['id']
    return result


def analyze_snapshots(context, task, inputs, current, reference, reviewed_annotation, planner=None, planner_lock=None):
    """Run the same CAD tools on pinned snapshots, independent of how the answer is stored."""
    from .agent_actions import REVIEW_ACTIONS, execute_agent_action, prepare_agent_plan
    from .cad_chat import CadChatError

    if reference and reference['fingerprint'] != current['fingerprint']:
        raise WorkspaceError(409, 'model_revision_mismatch', '两件的识别配置不同，请使用当前配置重新识别两件。')
    graph = _graph(current)
    reference_graph = _graph(reference) if reference else None
    selected = inputs.get('selected_face_ids', [])
    if any(face >= graph['face_count'] for face in selected):
        raise ValueError('选面已超出当前识别快照，重新选择面后再运行。')
    context.check_cancelled()
    context.emit('planning', {'question': inputs.get('question'), 'action': inputs.get('action')})
    if inputs.get('action'):
        plan = {'action': inputs['action']}
        provenance = {'source': 'deterministic', 'provider_attempted': False, 'reason': 'typed_action'}
    else:
        recent = _recent_features(task, context, current, reference, graph)
        with planner_lock if planner_lock is not None else nullcontext():
            context.check_cancelled()
            plan, provenance = prepare_agent_plan(inputs['question'], graph, reference_graph=reference_graph,
                selected_face_ids=selected, recent_feature_ids=recent, planner=planner, include_provenance=True)
    context.check_cancelled()
    context.emit('measuring', {'action': plan['action']})
    part = {'id': inputs['current_part_id'], 'part_sha256': graph['part_sha256']}
    annotation = None
    if plan['action'] in REVIEW_ACTIONS or (plan['action'] == 'diagnose' and plan.get('scope') != 'reference'):
        annotation = _annotation(part, context.current_draft(part['id']), reviewed_annotation)
    response = execute_agent_action(graph, plan, reference_graph=reference_graph, selected_face_ids=selected,
                                    annotation=annotation)
    response['plan_provenance'] = provenance
    _bind_evidence(response, current, reference, context.project_id)
    explain = getattr(planner, 'explain', None)
    if (explain and provenance['reason'] in ('accepted', 'literal_override') and
            response['status'] in ('ok', 'ambiguous')):
        context.emit('organizing', {'action': plan['action']})
        with planner_lock if planner_lock is not None else nullcontext():
            context.check_cancelled()
            try:
                response['explanation'] = explain(inputs['question'], response)
            except (CadChatError, ValueError):
                response['explanation'] = {'mode': 'grounded', 'paragraphs': []}
    context.check_cancelled()
    return response


def make_agent_executor(infer, reviewed_annotation, planner=None, planner_lock=None):
    def execute(context, kind, inputs):
        current = _recognize(context, inputs, 'current', infer, reviewed_annotation)
        reference = _recognize(context, inputs, 'reference', infer, reviewed_annotation)
        result = {'current_artifact_id': current['id'], 'reference_artifact_id': reference['id'] if reference else None}
        if kind == 'recognize':
            return result
        task = context.task()
        response = analyze_snapshots(context, task, inputs, current, reference, reviewed_annotation,
                                     planner, planner_lock)
        return publish_answer(context, task, inputs, current, reference, response)

    return execute
