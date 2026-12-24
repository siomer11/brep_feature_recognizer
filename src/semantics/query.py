"""Validate and execute read-only queries over machining feature observations."""
from collections import Counter
from math import isfinite

from src.holes.crosswalk import HOLE_PARENT_IDS, compatible_subtypes
from src.holes.taxonomy import HOLE_CLASSES

from .graph import RELATIONS, SCHEMA_VERSION, SOURCES


ACTIONS = ('overview', 'hole_summary', 'face_info', 'find', 'inspect', 'focus', 'compare', 'similar')
INSPECTION_DETAILS = ('connectivity', 'design_tolerance', 'alignment')
HOLE_STATES = ('through', 'blind')
PASSAGE_RELATIONS = {'opens_into', 'connected_blind_branch', 'intersects'}
MAX_RESULTS = 20
_GENERAL_CATEGORY_MAX = 24  # MFInstSeg labels, including the stock class.
_ID_LIST = {'type': 'array', 'maxItems': MAX_RESULTS, 'items': {'type': 'string', 'minLength': 1, 'maxLength': 48}}
QUERY_SPEC = {
    'type': 'object', 'additionalProperties': False, 'required': ['action'],
    'properties': {
        'action': {'type': 'string', 'enum': list(ACTIONS)},
        'source': {'type': 'string', 'enum': list(SOURCES)},
        'feature_ids': _ID_LIST,
        'reference_feature_ids': _ID_LIST,
        'face_ids': {'type': 'array', 'minItems': 1, 'maxItems': MAX_RESULTS,
                     'items': {'type': 'integer', 'minimum': 0}},
        'solid_id': {'type': 'integer', 'minimum': 0},
        'category': {'type': 'string', 'minLength': 1, 'maxLength': 80},
        'category_id': {'type': 'integer', 'minimum': 0, 'maximum': _GENERAL_CATEGORY_MAX},
        'is_through': {'type': 'boolean'},
        'hole_state': {'type': 'string', 'enum': list(HOLE_STATES)},
        'relation': {'type': 'string', 'enum': list(RELATIONS)},
        'detail': {'type': 'string', 'enum': list(INSPECTION_DETAILS)},
        'diameter_min_mm': {'type': 'number', 'minimum': 0},
        'diameter_max_mm': {'type': 'number', 'minimum': 0},
        'limit': {'type': 'integer', 'minimum': 1, 'maximum': MAX_RESULTS},
    },
}
_SOURCE_LABEL = {'query': '识别实例', 'geometry': '几何候选', 'external': '外牙形', 'candidate': '加工候选'}
_DIMENSIONS = {'diameter_mm': '孔径', 'depth_mm': '轴向深度', 'counterbore_diameter_mm': '孔口大径',
               'counterbore_depth_mm': '孔口段深度', 'slot_length_mm': '槽长', 'major_diameter_mm': '外牙大径',
               'minor_diameter_mm': '外牙小径', 'pitch_mm': '螺距', 'axis_offset_mm': '轴线偏置'}
_RATIO_DIMENSIONS = {
    'depth_to_diameter': ('depth_mm', 'diameter_mm'),
    'mouth_to_bore': ('counterbore_diameter_mm', 'diameter_mm'),
    'mouth_depth_fraction': ('counterbore_depth_mm', 'depth_mm'),
    'slot_length_to_diameter': ('slot_length_mm', 'diameter_mm'),
    'thread_root_to_crest': ('minor_diameter_mm', 'major_diameter_mm'),
    'pitch_to_diameter': ('pitch_mm', 'major_diameter_mm'),
    'offset_to_diameter': ('axis_offset_mm', 'diameter_mm'),
}
_WEIGHTS = {'dimensions': .5, 'face_profile': .3, 'relations': .2}
_RELATION_LABEL = {'face_overlap': '面集交叠', 'intersects': '孔壁相交', 'opens_into': '开口连通',
                   'connected_blind_branch': '连通盲支路', 'coaxial_fastener_clearance': '紧固件同轴间隙',
                   'possible_mating_thread': '疑似配合'}
# Canonical IDs assigned by the STEP parser's SURFACE_TYPE_MAP.
_SURFACE_LABELS = ('平面', '圆柱面', '圆锥面', '球面', '环面', 'B 样条曲面', '贝塞尔曲面',
                   '旋转曲面', '拉伸曲面', '偏置或其他曲面')


def validate_plan(plan):
    """Apply the public query shape without an additional JSON Schema dependency."""
    if not isinstance(plan, dict) or plan.keys() - QUERY_SPEC['properties'].keys():
        raise ValueError('Invalid semantic query fields')
    if plan.get('action') not in ACTIONS:
        raise ValueError('Unsupported semantic query action')
    if 'source' in plan and plan['source'] not in SOURCES:
        raise ValueError('Unsupported observation source')
    if 'relation' in plan and plan['relation'] not in RELATIONS:
        raise ValueError('Unsupported feature relation')
    if 'detail' in plan and (plan['detail'] not in INSPECTION_DETAILS or plan['action'] != 'inspect'):
        raise ValueError('Unsupported inspection detail')
    if 'hole_state' in plan and (plan['action'] != 'hole_summary' or plan['hole_state'] not in HOLE_STATES):
        raise ValueError('Unsupported hole summary state')
    if plan['action'] == 'hole_summary' and (
            plan.keys() - {'action', 'source', 'solid_id', 'hole_state', 'limit'} or plan.get('source') in ('external','candidate')):
        raise ValueError('Hole summary accepts only hole sources and summary filters')
    if plan['action'] == 'face_info' and plan.keys() - {'action', 'face_ids', 'limit'}:
        raise ValueError('Face inspection accepts only face IDs and a result limit')
    if 'face_ids' in plan:
        ids = plan['face_ids']
        if (plan['action'] != 'face_info' or not isinstance(ids, list) or not 1 <= len(ids) <= MAX_RESULTS
                or any(type(value) is not int or value < 0 for value in ids) or len(set(ids)) != len(ids)):
            raise ValueError('Invalid face IDs for face inspection')
    for name in ('feature_ids', 'reference_feature_ids'):
        if name not in plan:
            continue
        ids = plan[name]
        if (not isinstance(ids, list) or len(ids) > MAX_RESULTS
                or any(not isinstance(value, str) or not 0 < len(value) <= 48 for value in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError(f'Invalid {name}')
    if plan.get('reference_feature_ids') and plan['action'] != 'compare':
        raise ValueError('Reference feature IDs require compare')
    if 'solid_id' in plan and (type(plan['solid_id']) is not int or plan['solid_id'] < 0):
        raise ValueError('Invalid solid ID')
    category = plan.get('category', '')
    if 'category' in plan and (not isinstance(category, str) or not category.strip() or len(category) > 80):
        raise ValueError('Invalid feature category')
    if 'category_id' in plan:
        source = plan.get('source', 'query')
        category_id = plan['category_id']
        maximum = {'query': _GENERAL_CATEGORY_MAX, 'geometry': len(HOLE_CLASSES) - 1, 'candidate': 23}.get(source, -1)
        if type(category_id) is not int or not 0 <= category_id <= maximum:
            raise ValueError('Invalid category ID for the observation source')
    if 'is_through' in plan and type(plan['is_through']) is not bool:
        raise ValueError('Invalid through state')
    low, high = plan.get('diameter_min_mm', 0), plan.get('diameter_max_mm')
    for name in ('diameter_min_mm', 'diameter_max_mm'):
        if name in plan and (not _finite_number(plan[name]) or plan[name] < 0):
            raise ValueError('Diameter limits must be finite numbers in millimetres')
    if high is not None and low > high:
        raise ValueError('The minimum diameter exceeds the maximum')
    limit = plan.get('limit', 10)
    if type(limit) is not int or not 1 <= limit <= MAX_RESULTS:
        raise ValueError('Invalid result limit')
    validated = dict(plan)
    if 'category_id' in validated:
        validated.setdefault('source', 'query')
    return validated


def _finite_number(value):
    return type(value) in (int, float) and -1e30 <= value <= 1e30 and isfinite(value)


def _index(graph):
    if graph['schema_version'] != SCHEMA_VERSION:
        raise ValueError('Unsupported semantic graph version')
    return {row['id']: row for row in graph['features']}


def _ids(index, ids):
    if any(feature_id not in index for feature_id in ids):
        raise ValueError('Feature ID does not belong to the requested STEP')
    return [index[feature_id] for feature_id in ids]


def _measure(feature):
    parameters = feature['parameters']
    return {} if parameters.get('scope') == 'reference_bore_only' else parameters


def _select(graph, index, plan, faces):
    ids = plan.get('feature_ids', [])
    filters = set(plan).intersection({'category', 'category_id', 'solid_id', 'is_through',
                                      'diameter_min_mm', 'diameter_max_mm', 'relation'})
    source = plan.get('source', graph['active_source'] if not ids else None)
    rows = _ids(index, ids) if ids else index.values()
    if source:
        rows = [row for row in rows if row['source'] == source]
    if faces and not ids and not filters and plan['action'] in ('inspect', 'focus', 'compare', 'similar'):
        rows = [row for row in rows if faces.intersection(row['face_ids'])]
    if 'category' in plan:
        category = plan['category'].casefold().strip()
        rows = [row for row in rows if any(category in (name or '').casefold()
                for name in (row['label'], row.get('name'), row['kind']))]
    if 'category_id' in plan:
        rows = [row for row in rows if row.get('category_id') == plan['category_id']]
    if 'solid_id' in plan:
        rows = [row for row in rows if row['solid_id'] == plan['solid_id']]
    if 'is_through' in plan:
        rows = [row for row in rows if _measure(row).get('is_through') is plan['is_through']]
    if 'diameter_min_mm' in plan or 'diameter_max_mm' in plan:
        low, high = plan.get('diameter_min_mm', 0), plan.get('diameter_max_mm', float('inf'))
        rows = [row for row in rows if _finite_number(diameter := _measure(row).get('diameter_mm'))
                and low <= diameter <= high]
    if 'relation' in plan:
        linked = {item for relation in graph['relations'] if relation['type'] == plan['relation']
                  for item in (relation['source'], relation['target'])}
        rows = [row for row in rows if row['id'] in linked]
    return list(rows)


def _relations_for(graph, feature, relation_type=None):
    return [row for row in graph['relations'] if (not relation_type or row['type'] == relation_type)
            and (row['source'] == feature['id'] or row['target'] == feature['id'])]


def _fact(row, graph, scope, relation_type=None):
    return dict(feature_id=row['id'], scope=scope, part_sha256=graph['part_sha256'], source=row['source'],
                kind=row['kind'], label=row['label'], category_id=row.get('category_id'), solid_id=row['solid_id'],
                face_ids=row['face_ids'], parameters=row['parameters'], surface_counts=row['surface_counts'],
                geometry_status=row.get('geometry_status'), predicted_subtype=row.get('predicted_subtype'),
                conflicts=row.get('conflicts', []), thread=row.get('thread'), operation=row.get('operation'),
                evidence=row['evidence'], relations=_relations_for(graph, row, relation_type))


def _feature_text(row):
    values = [f'{_DIMENSIONS[field]} {value:g} mm' for field, value in row['parameters'].items()
              if field in _DIMENSIONS and _finite_number(value)]
    if row['kind'] == 'hole':
        through = row['parameters'].get('is_through')
        values.append('实测通孔' if through is True else '实测盲孔' if through is False else '通盲缺少测量证据')
    text = f'{_SOURCE_LABEL[row["source"]]} {row["label"]}（{row["id"]}）'
    if values:
        qualifier = '参考孔段：' if row['parameters'].get('scope') == 'reference_bore_only' else ''
        text += '，' + qualifier + '，'.join(values)
    return text


def _inspect_text(feature, index):
    evidence = feature['evidence']
    reasons = []
    if feature['geometry_status'] == 'partial_overlap':
        reasons.append('识别实例与几何测量的面集部分重叠，整组尺寸待确认')
    if opening_faces := evidence.get('opening_face_ids'):
        opening_count = evidence.get('opening_count')
        faces = '、'.join(f'#{face_id}' for face_id in opening_faces[:MAX_RESULTS])
        known = f'确认 {opening_count} 个孔口，' if type(opening_count) is int else ''
        reasons.append(f'{known}开口支撑面为 {faces}')
    if ends := evidence.get('axial_probe'):
        open_ends = sum(bool(end.get('aperture_supported') and end.get('outside_clear')) for end in ends)
        reasons.append(f'{len(ends)} 个轴端中有 {open_ends} 个同时满足开口和外侧通畅')
    if components := evidence.get('component_faces'):
        reasons.append(f'测量证据记录 {len(components)} 组组成面')
    for relation in feature['relations'][:MAX_RESULTS]:
        kind = relation['type']
        if kind == 'face_overlap':
            continue
        outgoing = relation['source'] == feature['feature_id']
        target = index.get(relation['target'] if outgoing else relation['source'])
        name = target['label'] if target else '关联区域'
        support = relation['target_face_ids'] if outgoing else target['face_ids'] if target else []
        faces = '、'.join(f'#{face_id}' for face_id in support[:MAX_RESULTS])
        if kind == 'opens_into':
            text = f'开口通向{name}' if outgoing else f'{name}开口通向当前特征'
        else:
            text = f'{_RELATION_LABEL[kind]}关联到{name}'
        reasons.append(text + (f'，关联面 {faces}' if faces else ''))
    if operation := feature['operation']:
        reasons.append('几何支持的工序建议为' + '、'.join(operation['operations']))
    return '。'.join(reasons)


def _response(status, answer, facts, features=(), *, focus=False, relation_citations=()):
    citations = [dict(id=f'{item["scope"]}:{item["feature_id"]}', feature_id=item['feature_id'],
                      part_sha256=item['part_sha256'], scope=item['scope'], face_ids=item['face_ids'],
                      source=item['source'], label=item['label']) for item in features]
    focus_faces = sorted({face_id for item in citations if item['scope'] == 'current'
                          for face_id in item['face_ids']}) if focus else []
    return dict(status=status, answer=answer, facts=dict(facts, features=list(features)),
                citations=citations + list(relation_citations), focus_face_ids=focus_faces)


def _relation_citations(feature, graph):
    citations = []
    for row in feature['relations'][:MAX_RESULTS]:
        if row['type'] == 'face_overlap':
            continue
        ids = set(row['target_face_ids'])
        for field in ('transition_face_ids', 'opening_face_ids'):
            ids.update(row['evidence'].get(field, []))
        ids = sorted(face for face in ids if type(face) is int and 0 <= face < graph['face_count'])
        if ids:
            citations.append(dict(id=f'current:{row["id"]}', feature_id=feature['feature_id'], source=feature['source'],
                                  scope='current', part_sha256=graph['part_sha256'], face_ids=ids,
                                  label=_RELATION_LABEL[row['type']]))
    return citations


def _hole_state(row):
    if row['source'] == 'query':
        return 'blind' if row['category_id'] == 12 else 'through'
    value = _measure(row).get('is_through')
    return 'through' if value is True else 'blind' if value is False else None


def _hole_summary(graph, plan):
    selected_source = plan.get('source')
    sources = (selected_source,) if selected_source else ('query', 'geometry')
    state = plan.get('hole_state')
    solid_id = plan.get('solid_id')
    counts = {}
    faces = {}
    features = []
    unknown_geometry = None
    for source in sources:
        holes = [row for row in graph['features'] if row['source'] == source
                 and (solid_id is None or row['solid_id'] == solid_id)
                 and (row.get('category_id') in HOLE_PARENT_IDS if source == 'query' else row['kind'] == 'hole')]
        if source == 'geometry':
            unknown_geometry = sum(_hole_state(row) is None for row in holes)
        matching = [row for row in holes if state is None or _hole_state(row) == state]
        counts[source] = len(matching)
        faces[source] = sorted({face for row in matching for face in row['face_ids']})
        features.extend(_fact(row, graph, 'current') for row in matching[:plan.get('limit', 10)])

    name = {'through': '通孔', 'blind': '盲孔'}.get(state, '孔')
    labels = {'query': f'通用识别类别的{name}', 'geometry': f'几何测得的{name}' if state else '孔几何候选'}
    summary = '，'.join(f'{labels[source]} {count} 组' for source, count in counts.items())
    if solid_id is not None:
        solid = next((row for row in graph['solids'] if row['solid_id'] == solid_id), {})
        summary = f'{solid.get("name") or f"实体 #{solid_id + 1}"}中，' + summary
    if state and unknown_geometry:
        summary += f'。另有 {unknown_geometry} 组几何候选通盲待确认'
    facts = dict(source=selected_source, counts_by_source=counts, matched_face_ids_by_source=faces,
                 hole_state=state, solid_id=solid_id, unknown_geometry_count=unknown_geometry)
    if selected_source:
        facts.update(count=counts[selected_source], matched_face_ids=faces[selected_source])
    return _response('ok', summary + '。', facts, features)


def _face_info(graph, face_ids, limit):
    if not face_ids:
        return _response('ambiguous', '请选择或指定要查看的规范面。', {'faces': []})
    records = {row['face_id']: row for row in graph.get('face_records', ())}
    if any(face_id not in records for face_id in face_ids):
        return _response('insufficient_evidence', '当前识别记录缺少所选面的几何信息。', {'faces': []})
    selected = face_ids[:limit]
    features_by_face = {face_id: [] for face_id in selected}
    for feature in graph['features']:
        roles = feature.get('face_roles', {})
        for face_id in feature['face_ids']:
            if face_id in features_by_face:
                features_by_face[face_id].append(dict(feature_id=feature['id'], source=feature['source'],
                    label=feature['label'], face_role=roles.get(face_id, roles.get(str(face_id)))))

    solids = {row['solid_id']: row.get('name') for row in graph['solids']}
    facts = []
    descriptions = []
    citations = []
    for face_id in selected:
        record = records[face_id]
        surface = record.get('surface_type')
        surface_label = (_SURFACE_LABELS[surface] if type(surface) is int and 0 <= surface < len(_SURFACE_LABELS)
                         else '曲面类型待确认')
        solid_name = solids.get(record.get('solid_id'))
        memberships = features_by_face[face_id]
        facts.append(dict(record, surface_label=surface_label, solid_name=solid_name, memberships=memberships))
        description = f'面 #{face_id} 为{surface_label}'
        if solid_name:
            description += f'，属于{solid_name}'
        if classification := record.get('class_cn'):
            description += f'，当前识别标签为{classification}'
        if memberships:
            description += f'，有 {len(memberships)} 条工艺特征来源记录'
        else:
            description += '，当前结果未将此面归入工艺特征实例'
        descriptions.append(description)
        citations.append(dict(id=f'current:face:{face_id}', feature_id=f'face:{face_id}', source='brep_face',
                              scope='current', part_sha256=graph['part_sha256'], face_ids=[face_id], label=f'面 #{face_id}'))
    response = _response('ok', '；'.join(descriptions) + '。', dict(count=len(face_ids), faces=facts),
                         relation_citations=citations)
    response['focus_face_ids'] = selected
    return response


def _alignment(graph, index, feature):
    feature_id = feature['feature_id']
    edges = sorted((edge for edge in feature['relations'] if edge['type'] == 'face_overlap'),
                   key=lambda edge: (-edge['evidence']['iou'], edge['id']))[:MAX_RESULTS]
    feature['relations'] = edges
    if not edges:
        return _response('insufficient_evidence', '未找到这组面在识别实例和几何候选之间的重叠证据。',
                         {'alignment': []}, [feature])
    counterparts = []
    explanations = []
    alignments = []
    citations = []
    for edge in edges:
        other_id = edge['target'] if edge['source'] == feature_id else edge['source']
        other = index[other_id]
        evidence = edge['evidence']
        shared = edge['target_face_ids']
        exact = evidence['identical_face_set']
        iou = evidence['iou']
        counterparts.append(_fact(other, graph, 'current', 'face_overlap'))
        explanations.append(f'{_SOURCE_LABEL[other["source"]]} {other["label"]}（{other_id}）的面集重叠率 {iou:.1%}，'
                            + ('面集一致' if exact else f'共同面 {len(shared)} 张，整组面集不同'))
        alignments.append(dict(feature_id=feature_id, counterpart_feature_id=other_id, relation_id=edge['id'],
                               iou=iou, identical_face_set=exact, intersection_face_ids=shared))
        citations.append(dict(id=f'current:{edge["id"]}', feature_id=feature_id, source=feature['source'],
                              scope='current', part_sha256=graph['part_sha256'], face_ids=shared, label='共同面'))
    answer = f'{_SOURCE_LABEL[feature["source"]]} {feature["label"]}（{feature_id}）与' + '；'.join(explanations) + '。'
    return _response('ok', answer, {'alignment': alignments}, [feature, *counterparts], relation_citations=citations)


def _connectivity_between(graph, index, plan):
    first_id, second_id = plan['feature_ids']
    first, second = _ids(index, [first_id, second_id])
    features = [_fact(row, graph, 'current') for row in (first, second)]
    pair = {first_id, second_id}
    kind = plan.get('relation')
    edges = [edge for edge in features[0]['relations'] if edge['verified'] and edge['type'] in PASSAGE_RELATIONS
             and {edge['source'], edge['target']} == pair and (kind is None or edge['type'] == kind)]
    for feature in features:
        feature['relations'] = edges
    facts = {'connectivity': edges}
    if not edges:
        return _response('insufficient_evidence', '现有几何证据未确认这两个指定特征之间的直接孔道连通。', facts, features)
    descriptions = []
    for edge in edges:
        origin, destination = (index[edge[key]] for key in ('source', 'target'))
        connector = '开口通向' if edge['type'] == 'opens_into' else f'经{_RELATION_LABEL[edge["type"]]}关联至'
        descriptions.append(f'{origin["label"]}（{origin["id"]}）{connector}{destination["label"]}（{destination["id"]}）')
    citations = _relation_citations(features[0], graph)
    return _response('ok', '；'.join(descriptions) + '。', facts, features, relation_citations=citations)


def _compare(graph, rows, reference_graph, plan):
    reference_ids = plan.get('reference_feature_ids', [])
    if reference_ids and reference_graph is None:
        raise ValueError('Reference feature IDs require a loaded reference STEP')
    left = [_fact(row, graph, 'current') for row in rows[:MAX_RESULTS]]
    right = [_fact(row, reference_graph, 'reference')
             for row in _ids(_index(reference_graph), reference_ids)] if reference_ids else []
    expected_count = len(rows) == 1 and len(right) == 1 if reference_ids else len(rows) == 2
    if not expected_count:
        return _response('ambiguous', '请选择两个特征进行对比，跨模型时每个模型选择一个。', {}, left + right)
    first, second = left + right
    a, b = _measure(first), _measure(second)
    differences = {name: round(a[name] - b[name], 6) for name in _DIMENSIONS
                   if _finite_number(a.get(name)) and _finite_number(b.get(name))}
    summary = '；'.join(f'{_DIMENSIONS[name]}差 {delta:g} mm' for name, delta in differences.items())
    answer = f'{first["label"]}（{first["feature_id"]}）与{second["label"]}（{second["feature_id"]}）'
    answer += f'。当前特征减去对照特征，{summary}。' if differences else '。两者缺少可直接比较的整特征尺寸。'
    return _response('ok', answer, {'differences_mm': differences}, [first, second], focus=True)


def _signature(graph, row):
    return {(edge['type'], 'out' if edge['source'] == row['id'] else 'in')
            for edge in _relations_for(graph, row) if edge['verified']}


def _ratios(feature):
    parameters = _measure(feature)
    ratios = {}
    for name, (numerator, denominator) in _RATIO_DIMENSIONS.items():
        a, b = parameters.get(numerator), parameters.get(denominator)
        if _finite_number(a) and _finite_number(b) and a > 0 and b > 0:
            ratios[name] = a / b
    return ratios


def _histogram_overlap(first, second):
    left_n, right_n = sum(first.values()), sum(second.values())
    if left_n and right_n:
        return sum(min(first[key] / left_n, second[key] / right_n) for key in first.keys() & second.keys())
    return None


def _score(first, second, first_edges, second_edges):
    values = {}
    a, b = _ratios(first), _ratios(second)
    dimensions = {name: min(a[name], b[name]) / max(a[name], b[name]) for name in sorted(a.keys() & b.keys())}
    if dimensions:
        values['dimensions'] = sum(dimensions.values()) / len(dimensions)
    surfaces = _histogram_overlap(first['surface_counts'], second['surface_counts'])
    roles = _histogram_overlap(Counter(first.get('face_roles', {}).values()), Counter(second.get('face_roles', {}).values()))
    profile = [value for value in (surfaces, roles) if value is not None]
    if profile:
        values['face_profile'] = sum(profile) / len(profile)
    if first_edges and second_edges:
        values['relations'] = len(first_edges & second_edges) / len(first_edges | second_edges)
    coverage = sum(_WEIGHTS[name] for name in values)
    if not coverage:
        return None
    weighted_support = sum(_WEIGHTS[name] * score for name, score in values.items())
    return dict(score=round(weighted_support / coverage, 6), coverage=round(coverage, 6),
                weighted_support=round(weighted_support, 6),
                components={name: round(score, 6) for name, score in values.items()},
                compared_dimensions=list(dimensions))


def _same_category(first, second):
    if first['kind'] != second['kind']:
        return False
    if first['source'] == second['source']:
        a, b = first.get('category_id'), second.get('category_id')
        return a == b if a is not None or b is not None else first['label'] == second['label']
    by_source = {first['source']: first, second['source']: second}
    if by_source.keys() == {'query', 'geometry'}:
        return by_source['geometry'].get('category_id') in compatible_subtypes(by_source['query'].get('category_id'))
    return False


def _similar(graph, rows, reference_graph, plan, limit):
    if len(rows) != 1:
        return _response('ambiguous', '请选择一个起始特征。', {},
                         [_fact(row, graph, 'current') for row in rows[:limit]])
    first, = rows
    target = reference_graph if reference_graph is not None else graph
    scope = 'reference' if reference_graph is not None else 'current'
    target_index = _index(target)
    target_rows = [row for row in target_index.values() if _same_category(first, row)
                   and (scope == 'reference' or row['id'] != first['id'])]
    source = plan.get('source', first['source'])
    eligible = [row for row in target_rows if row['source'] == source]
    if not eligible and scope == 'reference' and 'source' not in plan:
        source = target['active_source']
        eligible = [row for row in target_rows if row['source'] == source]
    filters = {key: plan[key] for key in ('category', 'category_id', 'solid_id', 'is_through', 'diameter_min_mm',
                                         'diameter_max_mm', 'relation') if key in plan}
    if filters:
        allowed = {row['id'] for row in _select(target, target_index, dict(filters, action='find', source=source), set())}
        eligible = [row for row in eligible if row['id'] in allowed]
    relations = _signature(graph, first)
    matches = []
    for row in eligible:
        score = _score(first, row, relations, _signature(target, row))
        if score is not None:
            matches.append((row, score))
    matches.sort(key=lambda item: (-item[1]['score'], -item[1]['coverage'], item[0]['id']))
    matches = matches[:limit]
    root = _fact(first, graph, 'current')
    features = [root] + [_fact(row, target, scope) for row, _ in matches]
    ranked = [dict(score, feature_id=row['id'], scope=scope) for row, score in matches]
    if not ranked:
        return _response('no_match', '在当前对比范围内未找到有可比证据的同类特征。',
                         {'similarities': ranked, 'target_source': source}, features)
    best = ranked[0]
    answer = (f'最相似的是{matches[0][0]["label"]}（{best["feature_id"]}）。'
              f'相似度 {best["score"]:.1%}，可用证据权重覆盖 {best["coverage"]:.0%}。')
    return _response('ok', answer, {'similarities': ranked, 'weights': _WEIGHTS, 'target_source': source}, features, focus=True)


def execute_query(graph, plan, *, selected_face_ids=(), reference_graph=None):
    """Execute an allowlisted plan. All numbers and face references come from the graph."""
    plan = validate_plan(plan)
    index = _index(graph)
    if any(type(face) is not int or not 0 <= face < graph['face_count'] for face in selected_face_ids):
        raise ValueError('A selected face does not belong to the current STEP')
    faces = set(selected_face_ids)
    action = plan['action']
    if action == 'hole_summary':
        return _hole_summary(graph, plan)
    if action == 'face_info':
        requested = plan.get('face_ids', sorted(faces))
        if any(face_id >= graph['face_count'] for face_id in requested):
            raise ValueError('A requested face does not belong to the current STEP')
        return _face_info(graph, requested, plan.get('limit', 10))
    if plan.get('detail') == 'connectivity' and len(plan.get('feature_ids', [])) == 2:
        return _connectivity_between(graph, index, plan)
    seed_plan = {key: plan[key] for key in ('action', 'source', 'feature_ids') if key in plan} if action == 'similar' else plan
    rows = _select(graph, index, seed_plan, faces)
    limit = plan.get('limit', 10)
    if action == 'compare':
        return _compare(graph, rows, reference_graph, plan)
    if action == 'similar':
        return _similar(graph, rows, reference_graph, plan, limit)

    features = [_fact(row, graph, 'current', plan.get('relation')) for row in rows[:limit]]
    counts = {source: sum(row['source'] == source for row in index.values()) for source in SOURCES
              if source != 'candidate' or any(row['source']=='candidate' for row in index.values())}
    sources = {row['source'] for row in rows}
    source = plan.get('source') or (next(iter(sources)) if len(sources) == 1 else graph['active_source'])
    facts = dict(count=len(rows), counts_by_source=counts, source=source)
    if action == 'find':
        facts['matched_face_ids'] = sorted({face_id for row in rows for face_id in row['face_ids']})
        if 'category_id' in plan:
            facts['category_id'] = plan['category_id']
    if action == 'overview':
        solid_count = len(graph['solids']) if graph.get('solid_partition_known', True) else None
        solid_text = f'{solid_count} 个已分区实体' if solid_count is not None else '实体未分区'
        answer = (f'模型含 {graph["face_count"]} 个面，{solid_text}。'
                  + '，'.join(f'{_SOURCE_LABEL[source]} {counts[source]} 项' for source in counts) + '。')
        if (alignment := graph.get('hole_alignment')) and alignment['candidate_count']:
            facts['hole_alignment'] = alignment
            answer += (f'同实体内，{alignment["matched_count"]}/{alignment["candidate_count"]} 个几何孔候选'
                       '与圆孔查询掩码一一对应。')
        return _response('ok', answer, dict(facts, solid_count=solid_count, face_count=graph['face_count']), features)
    if plan.get('detail') == 'design_tolerance':
        return _response('insufficient_evidence', '当前 STEP 的已提取证据缺少设计公差标注。', facts,
                         features if len(features) == 1 else [])
    if not rows:
        return _response('no_match', f'{_SOURCE_LABEL[facts["source"]]}中未找到匹配且有相应证据的特征。', facts)
    if action == 'inspect' and len(rows) != 1:
        return _response('ambiguous', '请从这些匹配中选择一个特征，再查看证据。', facts, features)
    if plan.get('detail') == 'alignment':
        return _alignment(graph, index, features[0])
    if plan.get('detail') == 'connectivity':
        features[0]['relations'] = [row for row in features[0]['relations']
                                    if row['verified'] and row['type'] in PASSAGE_RELATIONS]
        if not features[0]['relations']:
            return _response('insufficient_evidence', '现有几何证据未确认这组面与其他孔道连通。', facts, features)

    answer = '；'.join(_feature_text(row) for row in rows[:limit])
    if action == 'inspect' and (explanation := _inspect_text(features[0], index)):
        answer += '。' + explanation
    if plan.get('relation'):
        answer = f'匹配「{_RELATION_LABEL[plan["relation"]]}」{len(rows)} 项。' + answer
    elif action == 'find':
        answer = f'找到 {len(rows)} 项。' + answer
    if len(rows) > limit:
        answer += f'。显示前 {limit} 项'
    relation_refs = _relation_citations(features[0], graph) if action == 'inspect' else []
    return _response('ok', answer + '。', facts, features, focus=action in ('focus', 'inspect'),
                     relation_citations=relation_refs)
