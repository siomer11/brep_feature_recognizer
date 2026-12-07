"""Bounded CAD workspace operations over immutable recognition evidence."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from html import escape
from math import isfinite
import json
import re

from src.cad_chat import (CadChatError, MAX_QUESTION_LENGTH, MAX_SELECTED_FACES, _as_reference_response,
                          _bind_references, _CAPABILITY, _catalog, _FEATURE_TOKEN, _HISTORY_REFERENCE)
from src.holes.crosswalk import HOLE_PARENT_IDS, compatible_subtypes
from src.semantics.graph import SCHEMA_VERSION
from src.semantics.query import (MAX_RESULTS, PASSAGE_RELATIONS, QUERY_SPEC, execute_query, validate_plan)


DRAFT_SCHEMA = 'cad-agent-draft-patch-v1'
REVIEW_ACTIONS = {'split_review': 'split', 'merge_review': 'merge', 'class_review': 'class'}
AGENT_ACTIONS = ('about', 'overview', 'count', 'face_info', 'inspect', 'passage', 'compare', 'similar', 'diagnose',
                 *REVIEW_ACTIONS)
_READ_ACTIONS = frozenset((*QUERY_SPEC['properties']['action']['enum'], 'count', 'passage'))
_PATCH_FIELDS = {'schema_version', 'part_sha256', 'base_revision', 'base_annotation_revision',
                 'kind', 'solid_id', 'query_feature_ids',
                 'before', 'after', 'evidence'}
_REF_TEXT = re.compile(r'对照件|参考件|另一[件份个]|第二[件份个]|跨件|在对照[中里]|对照\s*(?:query:|geometry:)|'
                       r'\breference\b', re.I)
_SOLID_TEXT = re.compile(r'(?:实体|solid)\s*[#＃]?\s*(\d+)', re.I)
_DIMENSION_TEXT = re.compile(r'孔径|孔深|直径|深度|径向.*(?:多大|尺寸)|轴向.*(?:多长|多深|尺寸)|'
                             r'\b(?:diameter|depth)\b', re.I)
_DIMENSION_FILTER = re.compile(r'筛选|大于|小于|等于|至少|至多|不[小大少超]|超过|之间|区间|范围|比较|对比|'
                               r'哪些孔|多少个孔|几[个组处]孔|公差|[<>]|\b(?:at least|under|above|compare)\b', re.I)
_SEARCH_SOURCES = {
    'geometry': re.compile(r'几何(?:候选|层|测量|实测|量测)|实测(?:几何|尺寸)|以几何为准'),
    'query': re.compile(r'原始查询|查询层|识别实例'),
}
_QUERY_CLASSES = frozenset({1, 12})
_MAX_REPORT_EVENTS = 60
_MAX_REPORT_ITEMS = 30
_MAX_REPORT_SECTION_BYTES = 16_384


def _literal_plan(question, graph, reference, selected, recent):
    named = list(dict.fromkeys(_FEATURE_TOKEN.findall(question.lower())))
    review_text = re.search(r'草稿|提议|申请复核|proposal|draft', question, re.I)
    negative = re.search(r'不要|无需|不需要|别(?:生成|创建|提交|修改|保存|改)|仅(?:分析|解释)|do not|don\x27t',
                         question, re.I)
    if review_text and not negative:
        choices = [action for action, pattern in (
            ('split_review', r'拆分|拆开|split'), ('merge_review', r'合并|归并|merge'),
            ('class_review', r'类别|改类|改判|重分类|classif'),
        ) if re.search(pattern, question, re.I)]
        if choices:
            if len(choices) != 1 or _REF_TEXT.search(question):
                return {'action': 'clarify'}
            return dict(action=choices[0], **({'feature_ids': named} if named else {}))

    target_ref = bool(_REF_TEXT.search(question))
    scope = 'reference' if target_ref else 'current'
    focus = reference if target_ref and reference is not None else graph
    anchor_faces = () if target_ref else selected
    anchor_history = set() if target_ref else recent
    if re.search(r'(?:孔|掩码|查询|识别).*(?:粘连|合并|并成|并到|合成一个|拆成|误拆)|'
                 r'(?:粘连|误合并|误拆|合并|拆分).*(?:孔|掩码|查询)|'
                 r'类别.*(?:不一致|冲突)|merged holes|mask diagnosis', question, re.I):
        return dict(action='diagnose', scope=scope, **({'feature_ids': named} if named else {}))
    if re.search(r'相通|互通|连通|通(?:向|往|到|入)|连接到|connect|passage', question, re.I):
        plan = _bind_references({'action': 'inspect'}, question, focus, None, anchor_history, anchor_faces)
        return dict(plan, scope=scope) if plan.get('detail') == 'connectivity' else None
    if re.search(r'比较|对比|差多少|\bcompar', question, re.I):
        plan = _bind_references({'action': 'compare'}, question, graph, reference, recent, selected)
        if plan.get('feature_ids'):
            return plan
    if re.search(r'相似|最像|\bsimilar', question, re.I):
        plan = _bind_references({'action': 'similar'}, question, graph, None, recent, selected)
        if plan.get('feature_ids'):
            return dict(plan, use_reference=target_ref)
    if re.search(r'概览|概况|总结|介绍(?:这|该|当前|对照)|\boverview\b', question, re.I):
        return dict(action='overview', scope=scope)
    if re.search(r'\b(?:count|how many)\b.*\bholes?\b', question, re.I):
        state = re.search(r'\b(through|blind)[ -]holes?\b', question, re.I)
        return dict(action='count', scope=scope, **({'hole_state': state[1].lower()} if state else {}))
    if _DIMENSION_TEXT.search(question) and not _DIMENSION_FILTER.search(question):
        measured = _bind_references({'action': 'inspect'}, question, focus, None, anchor_history, anchor_faces)
        if measured.get('feature_ids'):
            return dict(measured, scope=scope)
    plan = _bind_references({'action': 'clarify'}, question, focus, None, anchor_history, anchor_faces)
    if plan['action'] == 'hole_summary' and (solid := _SOLID_TEXT.search(question)):
        plan['solid_id'] = int(solid[1])
    if plan['action'] == 'clarify' and re.search(r'检查|查看|解释|是什么|尺寸|\binspect', question, re.I):
        plan = _bind_references({'action': 'inspect'}, question, focus, None, anchor_history, anchor_faces)
        if not (named or anchor_faces or plan.get('feature_ids')) and plan.get('detail') != 'design_tolerance':
            return None
    if plan['action'] != 'clarify':
        return dict(plan, scope=scope)
    return None


def _selected(graph, face_ids):
    if (not isinstance(face_ids, (list, tuple, set, frozenset)) or len(face_ids) > MAX_SELECTED_FACES
            or any(type(i) is not int or not 0 <= i < graph['face_count'] for i in face_ids)):
        raise ValueError('选面必须属于当前 STEP 的规范面编号。')
    return sorted(set(face_ids))


def _bind_search_source(plan, sources, named):
    if plan['action'] not in ('find', 'hole_summary', 'count') or not sources:
        return plan
    if len(sources) != 1:
        return {'action': 'clarify'}
    source, = sources
    proposed = plan.get('feature_ids', [])
    if not isinstance(proposed, list) or len(proposed) > MAX_RESULTS:
        raise ValueError('搜索特征编号无效。')
    if (any(not isinstance(identifier, str) or not identifier.startswith(source + ':')
            for identifier in (*named, *proposed))
            or 'category_id' in plan and plan.get('source', 'query') != source):
        return {'action': 'clarify'}
    if named and plan['action'] == 'find':
        return dict(plan, source=source, feature_ids=named)
    return dict(plan, source=source)


def prepare_agent_plan(question, graph, *, reference_graph=None, selected_face_ids=(), planner=None,
                       recent_feature_ids=(), include_provenance=False):
    """Use local intent planning when available. Model output may only select read actions."""
    if not isinstance(question, str) or not question.strip() or len(question) > MAX_QUESTION_LENGTH:
        raise ValueError('请输入有效的 CAD 工作台问题。')
    question = question.strip()
    selected = _selected(graph, selected_face_ids)
    if (not isinstance(recent_feature_ids, (list, tuple, set, frozenset)) or len(recent_feature_ids) > MAX_RESULTS
            or any(not isinstance(value, str) or not 1 <= len(value) <= 48 for value in recent_feature_ids)):
        raise ValueError('历史特征编号无效。')
    recent = set(recent_feature_ids) & {row['id'] for row in graph['features']}
    fallback = _literal_plan(question, graph, reference_graph, selected, recent) or {'action': 'clarify'}
    named = list(dict.fromkeys(_FEATURE_TOKEN.findall(question.lower())))
    sources = {source for source, pattern in _SEARCH_SOURCES.items() if pattern.search(question)}
    model = getattr(planner, 'model', None)

    def outcome(plan, reason, *, attempted=False):
        if not include_provenance:
            return plan
        provenance = dict(source='local_model' if reason == 'accepted' else 'deterministic',
                          provider_attempted=attempted, reason=reason)
        if attempted and isinstance(model, str):
            provenance['model'] = model[:128]
        if plan['action'] == 'about' and isinstance(model, str):
            provenance['configured_model'] = model[:128]
        return plan, provenance

    if _CAPABILITY.fullmatch(question) or re.fullmatch(r'你(?:是|用的?)(?:什么)?(?:大模型|语言模型)[吗呢？?]*', question):
        return outcome({'action': 'about'}, 'deterministic_recipe')
    bound_fallback = _bind_search_source(fallback, sources, named)
    if fallback['action'] != 'clarify' and bound_fallback['action'] == 'clarify':
        return outcome(bound_fallback, 'source_conflict')
    fallback = bound_fallback
    if fallback['action'] in (*REVIEW_ACTIONS, 'diagnose'):
        return outcome(fallback, 'deterministic_recipe')
    if _HISTORY_REFERENCE.search(question) and not _FEATURE_TOKEN.search(question.lower()) and not selected:
        if _REF_TEXT.search(question) or len(recent) != 1:
            return outcome({'action': 'clarify'}, 'deterministic_recipe')
        if fallback.get('feature_ids'):
            return outcome(fallback, 'deterministic_recipe')
    if planner is None:
        return outcome(fallback, 'no_provider')
    scoped = 'reference' if _REF_TEXT.search(question) else 'current'
    context = {'current': _catalog(graph, question, set(selected), recent, 44),
               'history': [{'citations': [{'scope': 'current', 'feature_id': value} for value in sorted(recent)]}]
                          if recent else []}
    if reference_graph is not None:
        context['reference'] = _catalog(reference_graph, question, set(), set(), 28)
    schema = deepcopy(QUERY_SPEC)
    schema['properties']['action']['enum'].append('clarify')
    try:
        candidate = planner(question, context, schema)
        if candidate == {'action': 'clarify'}:
            return outcome(fallback, 'provider_clarified', attempted=True)
        if (not isinstance(candidate, dict) or candidate.keys() - QUERY_SPEC['properties'].keys()
                or candidate.get('action') not in QUERY_SPEC['properties']['action']['enum']):
            return outcome(fallback, 'provider_invalid', attempted=True)
        # Literal IDs, stock faces, and count domains take precedence over a planner's interpretation.
        if (fallback['action'] in ('count', 'hole_summary', 'face_info', 'compare')
                or fallback.get('detail') == 'connectivity'
                or fallback['action'] == 'inspect' and fallback.get('feature_ids') and _DIMENSION_TEXT.search(question)
                and not _DIMENSION_FILTER.search(question)):
            return outcome(fallback, 'literal_override', attempted=True)
        if candidate['action'] in ('compare', 'similar'):
            candidate = _bind_references(candidate, question, graph, reference_graph, recent, selected)
            if candidate['action'] == 'similar':
                candidate['use_reference'] = scoped == 'reference'
        else:
            focus = reference_graph if scoped == 'reference' and reference_graph is not None else graph
            candidate = _bind_references(candidate, question, focus, None, recent if scoped == 'current' else set(),
                                         selected if scoped == 'current' else ())
            if candidate['action'] in _READ_ACTIONS:
                candidate['scope'] = scoped
        if candidate['action'] == 'clarify':
            return outcome(fallback, 'literal_override', attempted=True)
        candidate = _bind_search_source(candidate, sources, named)
        if candidate['action'] == 'clarify':
            return outcome(candidate, 'source_conflict', attempted=True)
        plan, _ = _read_plan(candidate)
        for field, part in (('feature_ids', reference_graph if candidate.get('scope') == 'reference' else graph),
                            ('reference_feature_ids', reference_graph)):
            if part is not None and set(plan.get(field, ())) - {row['id'] for row in part['features']}:
                return outcome(fallback, 'provider_invalid', attempted=True)
        if candidate == fallback:
            return outcome(fallback, 'literal_override', attempted=True)
        return outcome(candidate, 'accepted', attempted=True)
    except CadChatError as exc:
        reason = 'provider_invalid' if exc.code == 'invalid_plan' else 'provider_unavailable'
    except (ValueError, TypeError):
        reason = 'provider_invalid'
    except OSError:
        reason = 'provider_unavailable'
    return outcome(fallback, reason, attempted=True)


def _read_plan(plan):
    fields = dict(plan)
    scope = fields.pop('scope', 'current')
    if scope not in ('current', 'reference'):
        raise ValueError('CAD 查询范围无效。')
    if 'use_reference' in fields and (plan['action'] != 'similar' or type(fields.pop('use_reference')) is not bool):
        raise ValueError('相似检索范围无效。')
    if fields['action'] == 'passage':
        if fields.keys() - {'action', 'feature_ids', 'limit'}:
            raise ValueError('孔道检查只接受特征编号和结果上限。')
        fields.update(action='inspect', detail='connectivity')
    if fields['action'] == 'count':
        feature_filter = fields.keys() - {'action', 'source', 'solid_id', 'hole_state', 'limit'}
        fields['action'] = 'find' if feature_filter or fields.get('source') == 'external' else 'hole_summary'
    if scope == 'reference' and fields['action'] in ('compare', 'similar'):
        raise ValueError('对比和相似检索从当前件出发。')
    return validate_plan(fields), scope


def _result(action, status, answer, *, facts=None, citations=()):
    return dict(action=action, status=status, answer=answer, facts=facts or {}, citations=list(citations),
                focus_face_ids=sorted({face for row in citations if row['scope'] == 'current'
                                       for face in row['face_ids']}))


def _citation(graph, feature, scope):
    identifier = feature['id']
    return dict(id=f'{scope}:{identifier}', scope=scope, part_sha256=graph['part_sha256'], feature_id=identifier,
                face_ids=list(feature['face_ids']), source=feature['source'], label=feature['label'])


def _hole_masks(graph):
    query = {}
    geometry = {}
    by_face = defaultdict(list)
    solids = {solid['solid_id']: set(solid.get('face_ids', ())) for solid in graph['solids']}
    for row in graph['features']:
        if row.get('kind') != 'hole':
            continue
        if row['source'] == 'query' and row.get('category_id') in HOLE_PARENT_IDS:
            query[row['id']] = row
        elif row['source'] == 'geometry':
            geometry[row['id']] = row
            for face_id in row['face_ids']:
                by_face[face_id].append(row['id'])
    classes = {identifier: _geometry_class(row, solids) for identifier, row in geometry.items()}
    return query, geometry, by_face, solids, classes


def _geometry_class(row, solids):
    """Require material probes and axial boundary evidence before inferring a general class."""
    parameters, proof = row['parameters'], row['evidence']
    through = parameters.get('is_through')
    if (parameters.get('scope') == 'reference_bore_only' or type(through) is not bool
            or not all(type(parameters.get(key)) in (int, float)
                       and isfinite(parameters[key]) and parameters[key] > 0 for key in ('diameter_mm', 'depth_mm'))):
        return None
    class_id = 1 if through else 12
    if row.get('category_id') == 9 or row.get('category_id') not in compatible_subtypes(class_id):
        return None
    support = proof.get('radial_material_support')
    opening_count = proof.get('opening_count')
    if (proof.get('probe_method') != 'occt_solid_classification' or type(support) not in (int, float)
            or not .82 <= support <= 1 or type(opening_count) is not int or opening_count < (2 if through else 1)
            or not proof.get('aperture_edge_ids')):
        return None
    solid_faces = solids.get(row['solid_id'], set())
    openings = set(proof.get('opening_face_ids', ()))
    if not openings or not openings <= solid_faces or not set(row['face_ids']) <= solid_faces:
        return None
    ends = proof.get('axial_probe', ())
    axial_openings = sum(end.get('outside_clear') is True and end.get('aperture_supported') is True for end in ends)
    if len(ends) != 2 or axial_openings != (2 if through else 1):
        return None
    if not through:
        roles = row.get('face_roles', {})
        if not any(roles.get(face, roles.get(str(face))) in ('flat_bottom', 'conical_drill_tip')
                   for face in row['face_ids']):
            return None
    return class_id


def _targets(plan, query, selected):
    ids = plan.get('feature_ids')
    if ids is not None:
        validate_plan(dict(action='inspect', feature_ids=ids))
        if not ids or any(identifier not in query for identifier in ids):
            return []
        return [query[identifier] for identifier in sorted(ids)]
    return [row for row in query.values() if set(selected).intersection(row['face_ids'])]


def _neighbors(row, geometry, by_face):
    ids = {identifier for face in row['face_ids'] for identifier in by_face.get(face, ())}
    return [geometry[identifier] for identifier in sorted(ids) if geometry[identifier]['solid_id'] == row['solid_id']]


def _review_context(graph, annotation):
    context = annotation if annotation is not None else {}
    if not isinstance(context, dict) or context.keys() - {'revision', 'ground_truth', 'protected_face_ids'}:
        raise ValueError('标注底稿上下文无效。')
    revision = context.get('revision')
    if revision is not None and (not isinstance(revision, str) or not re.fullmatch(r'[A-Za-z0-9._-]{1,128}', revision)):
        raise ValueError('标注底稿版本无效。')
    protected = _protected_faces(graph, context.get('protected_face_ids', ()))
    truth = context.get('ground_truth')
    truth_revision = None
    if truth is not None:
        if not isinstance(truth, dict) or truth.get('part_sha256') != graph['part_sha256']:
            raise ValueError('人工标注底稿与 STEP 不匹配。')
        labels = truth.get('semantic_labels')
        if (not isinstance(labels, list) or len(labels) != graph['face_count'] or
                any(value is not None and (type(value) is not int or not -1 <= value <= 24) for value in labels)):
            raise ValueError('人工底稿面标签无效。')
        protected.update(_protected_faces(graph, truth.get('ignored_face_ids', ())))
        protected.update(i for i, label in enumerate(labels) if label is not None and label >= 0)
        try:
            truth_revision = sha256(json.dumps(truth, sort_keys=True, allow_nan=False).encode()).hexdigest()
        except (ValueError, TypeError) as exc:
            raise ValueError('人工底稿内容无效。') from exc
    return revision, truth_revision, protected


def _protected_faces(graph, face_ids):
    if (not isinstance(face_ids, (list, tuple, set, frozenset))
            or any(type(face) is not int or not 0 <= face < graph['face_count'] for face in face_ids)):
        raise ValueError('底稿保护范围含有非规范面编号。')
    return set(face_ids)


def _mask(face_ids, class_id):
    return dict(face_ids=sorted(face_ids), class_id=class_id)


def _coverage(rows):
    counts = Counter(face for row in rows for face in row['face_ids'])
    return set(counts), all(count == 1 for count in counts.values())


def _change(graph, kind, query_rows, masks, annotation):
    if (not query_rows or len(query_rows) > MAX_RESULTS or (kind == 'merge' and len(query_rows) < 2)
            or (kind != 'merge' and len(query_rows) != 1)):
        return None, '请明确选中需要复核的识别孔掩码。', ()
    _, geometry, by_face, solids, measured_classes = masks
    left, distinct_query = _coverage(query_rows)
    solid = query_rows[0]['solid_id']
    home = solids.get(solid, set())
    if (type(solid) is not int or not left or not left <= home or not distinct_query
            or any(row['solid_id'] != solid or row['category_id'] not in _QUERY_CLASSES for row in query_rows)):
        return None, '类别或实体归属不足以支持单实体圆孔草稿。', ()
    anchors = {row['id'] for row in query_rows}
    if any(row['source'] == 'query' and row['id'] not in anchors and left.intersection(row['face_ids'])
           for row in graph['features']):
        return None, '受影响面也属于其他识别特征，需要先核对重叠。', ()
    geometry_rows = {other['id']: other for row in query_rows for other in _neighbors(row, geometry, by_face)}
    measured = list(geometry_rows.values())
    right, distinct_geometry = _coverage(measured)
    classes = [measured_classes[row['id']] for row in measured]
    if len(measured) > MAX_RESULTS or len(left) > MAX_SELECTED_FACES:
        return None, '涉及的面或孔组较多，请分组复核。', measured
    if (kind == 'split' and len(measured) < 2) or (kind != 'split' and len(measured) != 1):
        return None, '重叠的几何候选数量不足以支撑这项调整。', measured
    if left != right or not distinct_geometry or any(class_id is None for class_id in classes):
        return None, '面集未形成完整的一一分区，或孔口、孔底及材料探测证据不足。', measured
    if kind == 'split' and any(edge['verified'] and edge['type'] in PASSAGE_RELATIONS
                               and edge['source'] in geometry_rows and edge['target'] in geometry_rows
                               for edge in graph['relations']):
        return None, '候选之间存在已测得的孔道连接，需人工判断实例边界。', measured
    same_class = all(row['category_id'] == classes[0] for row in query_rows)
    if kind == 'merge' and not same_class:
        return None, '合并会同时改变类别，请先单独复核类别差异。', measured
    if kind == 'class' and same_class:
        return None, '完整匹配的几何和识别掩码给出相同通用类别。', measured
    revision, truth_revision, protected = _review_context(graph, annotation)
    if left & protected:
        return None, '受影响面已有人工标注、忽略记录或已批准的草稿，请保留这些边界。', measured
    before = sorted((_mask(row['face_ids'], row['category_id']) for row in query_rows), key=lambda row: row['face_ids'])
    after = sorted((_mask(row['face_ids'], class_id) for row, class_id in zip(measured, classes)),
                   key=lambda row: row['face_ids'])
    evidence = [_citation(graph, row, 'current') for row in (*query_rows, *measured)]
    patch = dict(schema_version=DRAFT_SCHEMA, part_sha256=graph['part_sha256'], base_revision=revision,
                 base_annotation_revision=truth_revision, kind=kind,
                 solid_id=solid, query_feature_ids=sorted(anchors), before=before, after=after, evidence=evidence)
    return patch, '', measured


def validate_draft_patch(graph, patch, *, annotation=None):
    """Rebuild the exact proposed patch from current authoritative evidence and draft base."""
    if (not isinstance(graph, dict) or graph.get('schema_version') != SCHEMA_VERSION or not isinstance(patch, dict)
            or patch.keys() != _PATCH_FIELDS or patch.get('schema_version') != DRAFT_SCHEMA
            or patch.get('part_sha256') != graph.get('part_sha256') or patch.get('kind') not in REVIEW_ACTIONS.values()):
        raise ValueError('草稿补丁格式、作用范围或 STEP 绑定无效。')
    masks = _hole_masks(graph)
    anchors = _targets({'feature_ids': patch['query_feature_ids']}, masks[0], ())
    expected, reason, _ = _change(graph, patch['kind'], anchors, masks, annotation)
    if expected is None:
        raise ValueError(reason)
    try:
        exact = json.dumps(patch, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise ValueError('草稿补丁不是有效的结构化内容。') from exc
    if not exact:
        raise ValueError('证据、草稿底稿版本或补丁内容已变化。')
    return expected


def _diagnosis(graph, plan, selected, scope, annotation):
    action = plan['action']
    masks = _hole_masks(graph)
    query, geometry, by_face, _, measured_classes = masks
    targets = _targets(plan, query, selected)
    if action != 'diagnose':
        patch, reason, measured = _change(graph, REVIEW_ACTIONS[action], targets, masks, annotation)
        citations = [_citation(graph, row, scope) for row in (*targets, *measured[:MAX_RESULTS])]
        response = _result(action, 'proposal' if patch else 'insufficient_evidence',
                           (f'已生成待审批的独立草稿预览，涉及 {len(patch["before"])} 组原始掩码和 '
                            f'{len(patch["after"])} 组建议掩码。' if patch else reason), citations=citations)
        if patch:
            response['proposal'] = patch
        return response

    explicit = 'feature_ids' in plan or bool(selected)
    if not targets and explicit:
        return _result(action, 'insufficient_evidence', '未在指定面或特征编号中找到识别孔掩码。')
    targets = targets if explicit else list(query.values())
    findings = []
    cited = {}
    examined = 0
    overlapping_query = defaultdict(list)
    for row in query.values():
        for other in _neighbors(row, geometry, by_face):
            overlapping_query[other['id']].append(row)
    for row in targets:
        examined += 1
        measured = _neighbors(row, geometry, by_face)
        if not measured:
            continue
        related = [row]
        if len(measured) > 1:
            kind = 'split'
        else:
            related = overlapping_query[measured[0]['id']]
            kind = 'merge' if len(related) > 1 else 'class'
        identifiers = sorted(item['id'] for item in related)
        if any(finding['query_feature_ids'] == identifiers for finding in findings):
            continue
        patch, reason, _ = _change(graph, kind, related, masks, annotation)
        overlaps = []
        for source in related[:MAX_RESULTS]:
            source_faces = set(source['face_ids'])
            for target in measured[:MAX_RESULTS]:
                target_faces = set(target['face_ids'])
                shared = sorted(source_faces & target_faces)
                if shared:
                    overlaps.append(dict(query_feature_id=source['id'], geometry_feature_id=target['id'],
                                         shared_face_ids=shared, iou=len(shared) / len(source_faces | target_faces),
                                         verified_geometry=measured_classes[target['id']] is not None))
        if kind == 'class' and not patch and not explicit and set(row['face_ids']) == set(measured[0]['face_ids']):
            if measured_classes[measured[0]['id']] in (None, row['category_id']):
                continue
        findings.append(dict(kind=kind, query_feature_ids=identifiers[:MAX_RESULTS],
                             geometry_feature_ids=[item['id'] for item in measured[:MAX_RESULTS]],
                             query_count=len(related), geometry_count=len(measured),
                             solid_id=row['solid_id'], overlaps=overlaps, change_ready=patch is not None, reason=reason))
        for item in (*related[:MAX_RESULTS], *measured[:MAX_RESULTS]):
            cited[item['id']] = _citation(graph, item, scope)
        if len(findings) >= plan.get('limit', 10):
            break
    ready = sum(finding['change_ready'] for finding in findings)
    answer = (f'已核对 {examined}/{len(targets)} 个识别孔掩码，展示 {len(findings)} 组几何对应，'
              f'其中 {ready} 组的证据支持发起独立草稿复核。面集交叠只表明两种观察共享这些面。')
    return _result(action, 'ok' if findings else 'insufficient_evidence', answer,
                   facts=dict(diagnosis=findings, checked_query_count=examined, target_query_count=len(targets),
                              change_ready_count=ready),
                   citations=list(cited.values()))


def _read_graph(graph, plan, selected, reference, action):
    if plan.get('detail') != 'connectivity':
        return execute_query(graph, plan, selected_face_ids=selected, reference_graph=reference)
    requested = plan.get('feature_ids', ())
    if not requested:
        return execute_query(graph, {**plan, 'source': 'geometry'}, selected_face_ids=selected)
    features = {row['id']: row for row in graph['features']}
    aliases = []
    geometry_ids = []
    for identifier in requested:
        row = features.get(identifier)
        if row is None or row['source'] != 'query':
            geometry_ids.append(identifier)
            continue
        aliases.append(_citation(graph, row, 'current'))
        exact = [other['id'] for other in features.values() if other['source'] == 'geometry'
                 and other['solid_id'] == row['solid_id'] and other['face_ids'] == row['face_ids']]
        if len(exact) != 1:
            return _result(action, 'insufficient_evidence', '识别掩码没有唯一同面几何孔道，请选择具体几何候选。',
                           citations=aliases)
        geometry_ids.append(exact[0])
    if len(set(geometry_ids)) != len(geometry_ids):
        return _result(action, 'insufficient_evidence', '这些编号指向同一几何孔道，请指定另一个孔道。', citations=aliases)
    value = execute_query(graph, {**plan, 'feature_ids': geometry_ids}, selected_face_ids=selected)
    value['citations'] = aliases + value['citations']
    return value


def execute_agent_action(graph, plan, *, reference_graph=None, selected_face_ids=(), annotation=None):
    """Execute a typed CAD action. Even a proposal is an in-memory patch until approval."""
    if (not isinstance(graph, dict) or graph.get('schema_version') != SCHEMA_VERSION or reference_graph is not None
            and (not isinstance(reference_graph, dict) or reference_graph.get('schema_version') != SCHEMA_VERSION)):
        raise ValueError('工艺语义图版本无效。')
    if not isinstance(plan, dict) or not isinstance(plan.get('action'), str):
        raise ValueError('需要一个有效的工作台操作。')
    action = plan['action']
    selected = _selected(graph, selected_face_ids)
    if action == 'about' and plan.keys() == {'action'}:
        return _result(action, 'ok', '我是 STEP 工艺工作台助手。可以查看孔与面、查证连通、比较零件、诊断掩码，'
                       '证据充分时还可以提出独立标注草稿。尺寸、类别和面号来自当前识别快照。',
                       facts={'capabilities': list(AGENT_ACTIONS[1:])})
    if action == 'clarify' and plan.keys() == {'action'}:
        return _result(action, 'clarify', '请指定 CAD 操作、当前或对照模型、识别特征编号或选中的面。')
    if action in REVIEW_ACTIONS or action == 'diagnose':
        if plan.keys() - {'action', 'feature_ids', 'limit', 'scope'}:
            raise ValueError('草稿复核和诊断只接受识别特征编号、范围和显示数量。')
        if 'limit' in plan:
            validate_plan(dict(action='inspect', limit=plan['limit']))
        scope = plan.get('scope', 'current')
        if scope not in ('current', 'reference') or action in REVIEW_ACTIONS and scope != 'current':
            raise ValueError('独立草稿仅支持当前件。')
        if scope == 'reference':
            if reference_graph is None:
                return _result(action, 'insufficient_evidence', '请先加载对照 STEP。')
            return _diagnosis(reference_graph, plan, (), scope, None)
        return _diagnosis(graph, plan, selected, scope, annotation)
    if action not in _READ_ACTIONS:
        raise ValueError('工作台不支持该操作。')
    query_plan, scope = _read_plan(plan)
    if scope == 'reference':
        if reference_graph is None:
            return _result(action, 'insufficient_evidence', '请先加载对照 STEP。')
        value = _as_reference_response(_read_graph(reference_graph, query_plan, (), None, action))
    else:
        counterpart = reference_graph if plan.get('use_reference', True) else None
        if counterpart is None and (plan.get('use_reference') or plan.get('reference_feature_ids')):
            return _result(action, 'insufficient_evidence', '请先加载对照 STEP。')
        value = _read_graph(graph, query_plan, selected, counterpart, action)
    return dict(value, action=action)


def _bounded(value, depth=0):
    if depth >= 8:
        return None
    if isinstance(value, dict):
        return {str(key)[:96]: _bounded(item, depth + 1) for key, item in list(value.items())[:_MAX_REPORT_ITEMS]}
    if isinstance(value, (tuple, list)):
        return [_bounded(item, depth + 1) for item in value[:256]]
    if isinstance(value, str):
        return value[:2500]
    if type(value) is float:
        return value if isfinite(value) else None
    return value if type(value) in (bool, int) else None


def _report_line(value):
    return re.sub(r'([\\`*_\[\]#|])', r'\\\1', escape(' '.join(str(value).split())))


def _report_data(content):
    fields = ('question', 'action', 'status', 'answer', 'message', 'facts', 'citations', 'proposal_id', 'artifact_id',
              'plan_provenance', 'explanation')
    row = _bounded({key: content[key] for key in fields if key in content})
    if len(json.dumps(row, ensure_ascii=False).encode()) > _MAX_REPORT_SECTION_BYTES:
        row.pop('facts', None)
        row['truncated'] = True
        if len(json.dumps(row, ensure_ascii=False).encode()) > _MAX_REPORT_SECTION_BYTES:
            row['citations'] = row.get('citations', [])[:3]
    return row


def build_agent_reports(task, events):
    """Return Markdown and JSON renderings of the same capped task timeline."""
    public = {key: _bounded(task[key]) for key in ('id', 'project_id', 'title', 'status', 'created_at', 'run_id') if key in task}
    result = task.get('result') or {}
    summary = _report_data({'question': task.get('question'), **result})
    if 'citations' in result:
        summary['citations'] = result['citations']
    rows = []
    for event in events[-_MAX_REPORT_EVENTS:]:
        row = {key: _bounded(event[key]) for key in ('id', 'seq', 'kind', 'type', 'stage', 'status', 'created_at', 'run_id')
               if key in event}
        content = event.get('data', event.get('payload', {}))
        if isinstance(content, dict):
            row['data'] = _report_data(content)
        rows.append(row)
    omitted = max(0, len(events) - len(rows))
    snapshots = _bounded(task.get('snapshots', {}))
    report = dict(schema_version='cad-agent-report-v1', task=public, snapshots=snapshots, summary=summary,
                  events=rows, omitted_event_count=omitted)
    lines = [f'# {_report_line(public.get("title") or "CAD 工作台报告")}', '']
    if snapshots:
        lines += ['## 数据版本', '']
        for scope, snapshot in snapshots.items():
            role = '当前件' if scope == 'current' else '对照件'
            weight = snapshot['fingerprint'].get('checkpoint_sha256', '')
            lines += [f'- {_report_line(role)}快照 `{snapshot["id"]}` · 识别权重 `{weight}`']
        lines.append('')
    if omitted:
        lines += [f'省略较早的 {omitted} 条事件。', '']
    for row in [{'stage': '本次分析', 'data': summary}, *rows]:
        details = row.get('data') or {}
        label = row.get('stage') or row.get('kind') or row.get('type') or '事件'
        lines.extend([f'## {_report_line(label)}', ''])
        for field in ('question', 'action', 'status', 'answer', 'message'):
            if details.get(field):
                lines.extend([_report_line(details[field]), ''])
        provenance = details.get('plan_provenance')
        if isinstance(provenance, dict):
            mode = '本地模型' if provenance.get('source') == 'local_model' else '确定性工具'
            provider = provenance.get('model', '') if mode == '本地模型' else ''
            lines.extend([_report_line(f'规划使用{mode} {provider}'), ''])
            if configured := provenance.get('configured_model'):
                lines.extend([_report_line(f'已配置本地模型 {configured}'), ''])
        for cite in details.get('citations') or ():
            if not isinstance(cite, dict):
                continue
            faces = '、'.join(f'#{face}' for face in cite.get('face_ids', ()) if type(face) is int)
            binding = cite.get('artifact_id') or cite.get('part_sha256') or ''
            lines.append('- ' + _report_line(f'{cite.get("scope", "")} {cite.get("feature_id", "")} {faces} {binding}'))
        for paragraph in (details.get('explanation') or {}).get('paragraphs', []):
            lines += ['', _report_line(paragraph['text'])]
        lines.append('')
    return dict(markdown='\n'.join(lines).rstrip() + '\n', json=report)
