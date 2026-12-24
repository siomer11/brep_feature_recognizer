"""Project recognition measurements onto a shared, face-addressable graph."""
from collections import Counter, defaultdict
from copy import deepcopy

from src.holes.crosswalk import HOLE_PARENT_IDS
from src.holes.taxonomy import hole_class


SCHEMA_VERSION = 'brep-semantic-graph-v1'
SOURCES = ('query', 'geometry', 'external', 'candidate')
RELATIONS = ('face_overlap', 'intersects', 'opens_into', 'connected_blind_branch',
             'coaxial_fastener_clearance', 'possible_mating_thread')


def _face_ids(values, count):
    ids = sorted(set(values))
    if any(type(face_id) is not int or not 0 <= face_id < count for face_id in ids):
        raise ValueError('Semantic graph references a face outside the current STEP')
    return ids


def _query_observation(instance, recognition):
    hole = instance.get('hole', {})
    geometry = hole.get('geometry', {})
    status = hole.get('geometry_status', 'unmeasured')
    query_evidence = instance.get('evidence', {})
    # A partial measurement has its own geometry candidate and cannot describe
    # the query mask as a whole, even if some wall faces coincide.
    exact = status == 'same_faces' and geometry.get('iou') == 1.0
    evidence = dict(geometry.get('evidence', {})) if exact else {}
    if 'step_classification' in instance:
        evidence['step_classification'] = deepcopy(instance['step_classification'])
    if 'step_ownership' in instance:
        evidence['step_ownership'] = deepcopy(instance['step_ownership'])
    if 'candidate_revision' in instance:
        evidence['candidate_revision'] = deepcopy(instance['candidate_revision'])
    if 'profile_review' in instance:
        evidence['profile_review'] = deepcopy(instance['profile_review'])
    if 'plate_evidence' in instance:
        evidence['plate_review'] = deepcopy(instance['plate_evidence'])
    kind = (instance['family'] if 'plate_evidence' in instance else
            'hole' if instance['class_id'] in HOLE_PARENT_IDS else 'feature')
    conflicts = list(hole.get('conflicts', []))
    if instance.get('profile_review', {}).get('needs_review'):
        conflicts.append('profile_needs_review')
    return dict(id=f'query:{instance["instance_id"]}', source='query',
                recognition=query_evidence.get('mask_source', recognition),
                query_id=instance.get('query_id'), covered_solid_ids=query_evidence.get('covered_solid_ids', []),
                kind=kind,
                category_id=instance['class_id'], label=instance['class_cn'], name=instance['class_en'],
                solid_id=instance.get('solid_id'), face_ids=instance['face_ids'],
                class_score=instance.get('class_score'), mask_score=instance.get('mask_score'),
                predicted_subtype=hole.get('subtype'), geometry_status=status, conflicts=conflicts,
                parameters=(instance['plate_evidence']['measures'] if 'plate_evidence' in instance
                            else geometry.get('parameters', {}) if exact else {}),
                evidence=evidence,
                thread=geometry.get('thread') if exact else None,
                operation=hole.get('machining_suggestion') if exact else None)


def _geometry_observation(item):
    subtype = item.get('subtype_id', item.get('class_id'))
    category = hole_class(subtype) if subtype is not None else {}
    candidate_id = item.get('candidate_id', item.get('instance_id'))
    operation = None
    if category:
        operation = dict(source='geometry_based_suggestion', method_id=category['method_id'],
                         method_cn=category['method_cn'], operations=category['suggested_operations'])
    return dict(id=f'geometry:{candidate_id}', source='geometry', kind='hole',
                category_id=subtype, label=item.get('subtype_label') or item.get('class_cn', '孔型未确认'),
                name=category.get('class_en'), solid_id=item['solid_id'], face_ids=item['face_ids'],
                source_rule_indices=item.get('source_rule_indices', []),
                parameters=item.get('parameters', {}), face_roles=item.get('face_roles', {}),
                evidence=item.get('evidence', {}), thread=item.get('thread'), operation=operation)


def _external_observation(solid_id, index, profile):
    status = profile['evidence']
    return dict(id=f'external:{solid_id}:{index}', source='external', kind='external_thread',
                label='建模外螺纹' if status == 'modeled_external_thread' else '周期性同轴外牙形',
                name=status, solid_id=solid_id, face_ids=profile['face_ids'],
                parameters={key: value for key, value in profile.items() if key.endswith('_mm')},
                evidence=dict(profile_type=status, axis_vector=profile.get('axis_vector')))


def _relations(geometry_items, features, count):
    by_id = {feature['id']: feature for feature in features}
    by_face = defaultdict(list)
    external_by_solid = defaultdict(list)
    for feature in features:
        if feature['source'] == 'geometry':
            for face_id in feature['face_ids']:
                by_face[feature['solid_id'], face_id].append(feature['id'])
        if feature['source'] == 'external':
            external_by_solid[feature['solid_id']].append(feature)

    relations = []
    for item in geometry_items:
        source = f'geometry:{item.get("candidate_id", item.get("instance_id"))}'
        feature = by_id[source]
        for overlap in item.get('query_overlaps', []):
            target = f'query:{overlap["instance_id"]}'
            other = by_id[target]
            shared = sorted(set(feature['face_ids']) & set(other['face_ids']))
            relations.append(dict(type='face_overlap', source=source, target=target, target_face_ids=shared,
                                  verified=False, evidence=dict(iou=overlap['iou'], intersection_faces=len(shared),
                                                                 identical_face_set=feature['face_ids'] == other['face_ids'])))

        connections = item.get('evidence', {}).get('connection_evidence', [])
        for connection in connections:
            target_faces = _face_ids(connection['target_face_ids'], count)
            matches = {target for face_id in target_faces for target in by_face[feature['solid_id'], face_id]
                       if target != source and set(target_faces) <= set(by_id[target]['face_ids'])}
            target, = matches if len(matches) == 1 else (None,)
            relations.append(dict(type=connection['relation'], source=source, target=target,
                                  target_face_ids=target_faces, verified=True,
                                  evidence={key: value for key, value in connection.items()
                                            if key not in ('relation', 'target_face_ids')}))

        intersections = item.get('evidence', {}).get('intersection_wall_face_ids', [])
        target_groups = defaultdict(set)
        for face_id in _face_ids(intersections, count):
            for target in by_face[feature['solid_id'], face_id]:
                if target != source:
                    target_groups[target].add(face_id)
        for target, face_ids in sorted(target_groups.items()):
            relations.append(dict(type='intersects', source=source, target=target,
                                  target_face_ids=sorted(face_ids), verified=True,
                                  evidence=dict(method='noncoaxial_walls_with_shared_edge')))

        fastener = item.get('fastener_relation')
        if fastener:
            matches = [profile for profile in external_by_solid[fastener['fastener_solid_id']]
                       if profile['parameters'].get('major_diameter_mm') is not None
                       and profile['parameters'].get('pitch_mm') is not None
                       and round(profile['parameters']['major_diameter_mm'], 6) == fastener['fastener_major_diameter_mm']
                       and round(profile['parameters']['pitch_mm'], 6) == fastener['fastener_pitch_mm']]
            matched, = matches if len(matches) == 1 else (None,)
            relations.append(dict(type=fastener['status'], source=source,
                                  target=matched['id'] if matched else None,
                                  target_face_ids=matched['face_ids'] if matched else [],
                                  verified=fastener['status'] == 'coaxial_fastener_clearance', evidence=fastener))
    return [dict(row, id=f'relation:{index}') for index, row in enumerate(relations)]


def build_semantic_graph(result, geometry_view=None):
    """Build a JSON graph from a canonical shared inference result, without re-parsing STEP."""
    if geometry_view is None:
        geometry_view = result.get('diagnostics', {}).get('hole_geometry_view')
    count = result['num_faces']
    hole_only = result['model_variant'] == 'hole'
    if geometry_view is not None:
        geometry_items = geometry_view['candidates']
    else:
        geometry_items = result['instances'] if hole_only else []
    features = [] if hole_only else [_query_observation(item, result['instance_method']) for item in result['instances']]
    features += [_geometry_observation(item) for item in geometry_items]
    solids = []
    for solid in result.get('solids', []):
        solid_id = solid['solid_id']
        solids.append(dict(solid_id=solid_id, name=solid['name'], kind=solid['kind'],
                           face_ids=_face_ids(solid['face_ids'], count)))
        features += [_external_observation(solid_id, index, profile)
                     for index, profile in enumerate(solid.get('external_threads', []))]

    surfaces = {face['face_id']: face['surface_type'] for face in result['per_face']}
    face_records = [{key: face[key] for key in ('face_id', 'solid_id', 'surface_type', 'class_id', 'class_cn')
                     if key in face} for face in result['per_face']]
    for feature in features:
        feature['face_ids'] = _face_ids(feature['face_ids'], count)
        feature['surface_counts'] = dict(sorted(Counter(str(surfaces[face]) for face in feature['face_ids']).items()))
    relations = _relations(geometry_items, features, count)
    if 'feature_candidates' in result:
        by_id = {node['id']: node for node in features}
        for item in result['feature_candidates']:
            candidate = deepcopy(item)
            candidate['face_ids'] = _face_ids(candidate['face_ids'], count)
            candidate['surface_counts'] = dict(sorted(Counter(
                str(surfaces[face]) for face in candidate['face_ids']).items()))
            if candidate['id'] in by_id:
                raise ValueError('Duplicate candidate identity')
            by_id[candidate['id']] = candidate
            features.append(candidate)
            for other in candidate['evidence']['final']:
                target = by_id[f'query:{other["instance_id"]}']
                shared = sorted(set(target['face_ids']).intersection(candidate['face_ids']))
                if not shared or candidate['solid_id'] != target['solid_id']:
                    raise ValueError('Invalid solid or mask overlap')
                relations.append(dict(id=f'relation:{len(relations)}', type='face_overlap',
                    source=candidate['id'], target=target['id'], target_face_ids=shared,
                    verified=False, evidence=dict(iou=other['iou'], intersection_faces=len(shared),
                    identical_face_set=candidate['face_ids']==target['face_ids'])))
    active_source = 'geometry' if hole_only or (geometry_view or {}).get('suggested') else 'query'
    alignment = (geometry_view or {}).get('alignment') if result['model_variant'] == 'unified' else None
    return deepcopy(dict(schema_version=SCHEMA_VERSION, part_sha256=result['part_sha256'],
                         active_source=active_source, face_count=count, face_records=face_records, solids=solids,
                         solid_partition_known='solids' in result, model_variant=result['model_variant'],
                         taxonomy_id=result.get('taxonomy_id'), checkpoint=result.get('ckpt'),
                         features=features, relations=relations,
                         hole_alignment=alignment))
