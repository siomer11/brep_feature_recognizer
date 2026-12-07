"""Give the local answer model selectable facts from the current STEP snapshot."""
from collections.abc import Callable
import json


ANSWER_INSTRUCTIONS = '''你是 CAD 工艺特征助手。根据用户意图，从当前 STEP 查询已经证实的事实中组织简短解释。
优先选与问题直接相关的事实，用章节说明来源、判据、尺寸或缺失证据。不要将原始识别预测和 B-Rep 几何测量当成同一套结果。
只选择给出的事实 ID 和章节标签。不写新事实、推测、自由文本或额外字段。正文和可定位证据由服务端填充。'''
_TITLES = ('结论', '识别依据', '尺寸依据', '待核验', '使用方式')
_DIMENSIONS = {'diameter_mm': '孔径', 'depth_mm': '深度', 'counterbore_diameter_mm': '孔口大径',
               'counterbore_depth_mm': '孔口段深度', 'axis_offset_mm': '轴线偏置',
               'min_diameter_mm': '最小孔段直径', 'max_diameter_mm': '最大孔段直径'}
_SCOPES = {'current': '当前件', 'reference': '对照件'}
_SOURCES = {'query': '原始查询', 'geometry': '几何候选', 'external': '外牙几何'}


def evidence_cards(response):
    """Return bounded, server-rendered evidence for one executed query."""
    cards = {}
    answer = response['answer']
    facts = response.get('facts', {})
    citations = response.get('citations', [])
    feature_citations = {(row['scope'], row['feature_id']): row['id'] for row in citations}

    def add(text, references=()):
        if text and len(cards) < 16:
            cards[f'f{len(cards)+1}'] = dict(text=text, citation_ids=list(dict.fromkeys(references)))

    if len(answer) <= 420:
        add(answer, (row['id'] for row in citations[:4]))
    for note in facts.get('capabilities', []):
        add(note)
    if facts.get('counts_by_source') and (facts.get('hole_count_policy') or response.get('action') == 'hole_summary'):
        add('原始查询使用通用特征分类，几何候选使用 STEP 孔壁和开口证据。同一个孔可能出现在两层，数量不能相加。')
    if alignment := facts.get('hole_alignment'):
        if alignment.get('candidate_count'):
            add(f'同实体内有 {alignment["matched_count"]}/{alignment["candidate_count"]} 组几何孔候选与圆孔查询掩码一一对应。')
    if response.get('status') in ('ok', 'ambiguous'):
        for feature in facts.get('features', [])[:8]:
            ref = feature_citations.get((feature['scope'], feature['feature_id']))
            refs = [ref] if ref else []
            label = feature['label']
            prefix = f'{_SCOPES.get(feature["scope"], feature["scope"])}{_SOURCES.get(feature["source"], "")}「{label}」'
            params = feature.get('parameters', {})
            measurements = [f'{title} {params[key]:g} mm' for key, title in _DIMENSIONS.items()
                            if type(params.get(key)) in (int, float)]
            if measurements:
                qualifier = '的参考孔段测得' if params.get('scope') == 'reference_bore_only' else '测得'
                add(prefix + qualifier + '、'.join(measurements) + '。', refs)
            if feature.get('geometry_status') in ('partial_overlap', 'unresolved_rule_overlap'):
                add(prefix + '的查询面集与几何证据只部分重叠，整组尺寸仍待核验。', refs)
            if (operation := feature.get('operation')) and operation.get('operations'):
                add(prefix + '的候选工序为' + '、'.join(operation['operations']) + '。', refs)
    if not cards and len(answer) > 420:
        sentences = answer.split('。')
        if sentences[0] and len(sentences[0]) <= 420:
            add(sentences[0] + '。', (row['id'] for row in citations[:4]))
    return cards


def compose_answer(question, response, model, complete: Callable):
    """The model orders evidence; only known facts render as text and links."""
    cards = evidence_cards(response)
    if not cards:
        return {'mode': 'grounded', 'paragraphs': []}
    schema = {'type': 'object', 'additionalProperties': False, 'required': ['sections'], 'properties': {
        'sections': {'type': 'array', 'minItems': 1, 'maxItems': 3, 'items': {
            'type': 'object', 'additionalProperties': False, 'required': ['title', 'fact_ids'], 'properties': {
                'title': {'type': 'string', 'enum': list(_TITLES)},
                'fact_ids': {'type': 'array', 'minItems': 1, 'maxItems': 2,
                             'items': {'type': 'string', 'enum': list(cards)}},
            },
        }},
    }}
    content = json.dumps(dict(question=question, status=response.get('status'), facts=cards),
                         ensure_ascii=False, separators=(',', ':'))
    data = complete(ANSWER_INSTRUCTIONS, content, schema)
    if not isinstance(data, dict) or data.keys() != {'sections'}:
        raise ValueError('Invalid answer sections object')
    sections = data['sections']
    if not isinstance(sections, list) or not 1 <= len(sections) <= 3:
        raise ValueError('Invalid answer section count')
    paragraphs, seen = [], set()
    for section in sections:
        if (not isinstance(section, dict) or section.keys() != {'title', 'fact_ids'}
                or section['title'] not in _TITLES or not isinstance(section['fact_ids'], list)
                or not 1 <= len(section['fact_ids']) <= 2):
            raise ValueError('Invalid answer section')
        ids = section['fact_ids']
        if any(not isinstance(item, str) or item not in cards for item in ids):
            raise ValueError('Answer refers to facts outside this STEP result')
        selected = [cards[item] for item in dict.fromkeys(ids) if item not in seen]
        if selected:
            seen.update(ids)
            paragraphs.append(dict(text=section['title'] + ' · ' + ''.join(item['text'] for item in selected),
                citation_ids=list(dict.fromkeys(ref for item in selected for ref in item['citation_ids']))))
    return dict(mode='local_model', model=model, paragraphs=paragraphs)
