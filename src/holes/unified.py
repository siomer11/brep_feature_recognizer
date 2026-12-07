"""Post-decode measurements and diagnostics for unified recognition."""
from collections import Counter, defaultdict
from copy import deepcopy

from .assembly import recognize_hole_assembly
from .crosswalk import HOLE_PARENT_IDS, HOLE_UNCONFIRMED_ID, compatible_subtypes, decode_hole_subtype
from .taxonomy import HOLE_CLASSES, THREADED_HOLE_ID, hole_class


def hole_geometry_view(rule_holes, instances, predicted_by_face):
    """Expose measured hole candidates and their correspondence to the decoded masks."""
    candidates = []
    correspondence = defaultdict(list)
    for rule_index, region in enumerate(rule_holes):
        # An empty axis list is meaningful: the parent intersection alone
        # supplies insufficient evidence for an individual bore.
        for observation in region.get('axis_candidates', [region]):
            members = observation['face_ids']
            fastener = observation.get('fastener_relation') or region.get('fastener_relation')
            if fastener and fastener['hole_face_id'] not in members:
                fastener = None
            thread = observation.get('thread')
            if thread is None and fastener and fastener['status'] == 'possible_mating_thread':
                thread = fastener
            counts = Counter(predicted_by_face[f] for f in members if f in predicted_by_face)
            overlaps = []
            candidate_id = len(candidates)
            for index, count in sorted(counts.items()):
                instance = instances[index]
                iou = count / (len(members) + len(instance['face_ids']) - count)
                overlaps.append(dict(instance_id=index, class_id=instance['class_id'],
                                     iou=iou, intersection_faces=count))
                correspondence[index].append((candidate_id, iou))
            subtype = observation['class_id']
            category = hole_class(subtype) if subtype is not None else {}
            candidates.append(dict(
                candidate_id=candidate_id, source_rule_indices=observation.get('source_rule_indices', [rule_index]),
                solid_id=region['solid_id'],
                face_ids=members, subtype_id=subtype,
                subtype_label=observation.get('subtype_label') or category.get('class_cn', '孔型未确认'),
                parameters=observation['parameters'], evidence=observation['evidence'],
                method_cn=category.get('method_cn'), face_roles=observation['face_roles'],
                thread=thread, fastener_relation=fastener,
                query_overlaps=overlaps,
            ))

    aligned = []
    for candidate in candidates:
        if len(candidate['query_overlaps']) != 1:
            continue
        overlap, = candidate['query_overlaps']
        index = overlap['instance_id']
        instance = instances[index]
        if (instance['class_id'] in (1, 12) and overlap['iou'] >= .5
                and len(correspondence[index]) == 1 and instance['solid_id'] is not None
                and instance['solid_id'] == candidate['solid_id']):
            aligned.append(candidate['candidate_id'])
    alignment = dict(candidate_count=len(candidates), matched_count=len(aligned), matched_candidate_ids=aligned)
    reason = None
    if candidates and not instances:
        reason = 'no_query_instances'
    elif candidates and not aligned and all(instance['class_id'] in (1, 12) for instance in instances):
        # Keep general features in view when the query layer has mixed categories.
        reason = 'unresolved_round_hole_masks'
    return dict(source='brep_geometry', candidates=candidates, suggested=reason is not None, reason=reason,
                alignment=alignment)


def attach_hole_diagnostics(parsed, instances, outputs, trained_subtypes, subtype_threshold,
                            diagnostics=False, solid_partition=None, *, rule_observations=None, supervised_subtypes=(),
                            include_geometry_view=False):
    """Compare masks to fresh or previously measured evidence for this parsed part."""
    if rule_observations is None:
        rule_holes, solids, owners = recognize_hole_assembly(parsed, solid_partition=solid_partition)
    else:
        # The returned diagnostics expose nested geometry and update per-solid
        # counts. Keep every request's data separate from cached measurements.
        rule_holes, solids, owners = deepcopy(rule_observations)
    predicted_by_face = {f: i for i, instance in enumerate(instances) for f in instance['face_ids']}
    rule_by_pred = defaultdict(list)
    rule_by_face = {}
    split_rules = set()
    for index, region in enumerate(rule_holes):
        overlaps = Counter(predicted_by_face[f] for f in region['face_ids'] if f in predicted_by_face)
        if len(overlaps) > 1:
            split_rules.add(index)
        for i, count in overlaps.items():
            pred_size = len(instances[i]['face_ids'])
            rule_size = len(region['face_ids'])
            rule_by_pred[i].append((count / (pred_size + rule_size - count), index, count))
        for face_id in region['face_ids']:
            rule_by_face[face_id] = region

    for i, instance in enumerate(instances):
        solid_ids = {owners[f] for f in instance['face_ids']}
        instance['solid_id'] = next(iter(solid_ids)) if len(solid_ids) == 1 else None
        comparisons = sorted(rule_by_pred[i], reverse=True)
        parent = instance['class_id']
        instance['evidence'] = dict(
            mask_source='transformer_query', query_id=instance['query_id'],
            covered_solid_ids=sorted(s for s in solid_ids if s is not None),
        )
        if parent not in HOLE_PARENT_IDS and not comparisons:
            continue
        subtype = decode_hole_subtype(outputs, instance['query_id'], parent, trained_subtypes, subtype_threshold,
                                      supervised_class_ids=supervised_subtypes)
        subtype_id = subtype['subtype_id']
        subtype['label'] = (HOLE_CLASSES[subtype_id]['cn'] if subtype_id != HOLE_UNCONFIRMED_ID else '孔型未确认')
        hole = dict(subtype=subtype, geometry_status='no_rule_overlap', conflicts=[])
        instance['hole'] = hole
        if subtype['status'] == 'incompatible_taxonomy':
            hole['conflicts'].append('taxonomy_scope')
        if not comparisons:
            if subtype_id == THREADED_HOLE_ID:
                hole['conflicts'].append('internal_thread_geometry_missing')
            continue
        hole['rule_overlaps'] = [
            dict(hole_subtype_id=rule_holes[index]['class_id'], iou=iou, intersection_faces=count,
                 rule_face_count=len(rule_holes[index]['face_ids']))
            for iou, index, count in comparisons
        ]
        iou, index, _ = comparisons[0]
        rule = rule_holes[index]
        ambiguous = len(comparisons) > 1 or index in split_rules
        exact = iou == 1.0
        if not exact:
            hole['conflicts'].append('face_set_difference')
        if ambiguous:
            hole['conflicts'].append('ambiguous_rule_overlap')
        if (iou < .5 or ambiguous or instance['solid_id'] is None
                or instance['solid_id'] != rule['solid_id']):
            hole['geometry_status'] = 'unresolved_rule_overlap'
            if subtype_id == THREADED_HOLE_ID:
                hole['conflicts'].append('internal_thread_geometry_unconfirmed')
            continue
        rule_type = rule['class_id']
        category = hole_class(rule_type)
        hole['geometry_status'] = 'same_faces' if exact else 'partial_overlap'
        hole['geometry'] = dict(source='brep_rule_measurement', iou=iou,
                                rule_subtype_id=rule_type, rule_subtype_label=category['class_cn'],
                                parameters=rule['parameters'], evidence=rule['evidence'],
                                thread=rule.get('thread'), fastener_relation=rule.get('fastener_relation'))
        parameters = rule['parameters']
        compatible = rule_type in compatible_subtypes(parent)
        if parent in (1, 12) and parameters.get('scope') != 'reference_bore_only':
            through = parameters.get('is_through')
            if through is not None and through != (parent == 1):
                compatible = False
        if not compatible:
            hole['conflicts'].append('rule_parent_taxonomy_conflict')
        if subtype_id != HOLE_UNCONFIRMED_ID and subtype_id != rule_type:
            hole['conflicts'].append('neural_rule_subtype_difference')
        if subtype_id == THREADED_HOLE_ID and (rule.get('thread') or {}).get('status') != 'modeled_internal_thread':
            hole['conflicts'].append('internal_thread_geometry_unconfirmed')
        if exact and compatible and subtype_id in (rule_type, HOLE_UNCONFIRMED_ID):
            hole['machining_suggestion'] = dict(source='measured_geometry', method_id=category['method_id'],
                                               method_cn=category['method_cn'], operations=category['suggested_operations'])

    counts = Counter(item['solid_id'] for item in instances)
    for solid in solids:
        solid['num_instances'] = counts[solid['solid_id']]
    if not diagnostics and not include_geometry_view:
        return solids, owners, None
    view = hole_geometry_view(rule_holes, instances, predicted_by_face)
    if not diagnostics:
        return solids, owners, (None, None, view)
    summary = dict(
        detected_holes=len(rule_holes),
        subtype_counts=dict(Counter(HOLE_CLASSES[h['class_id']]['en'] for h in rule_holes)),
        thread_status_counts=dict(Counter(h['thread']['status'] for h in rule_holes if h.get('thread'))),
        fastener_relation_counts=dict(Counter(h['fastener_relation']['status'] for h in rule_holes
                                            if h.get('fastener_relation'))),
        unmatched_face_ids=sorted(rule_by_face.keys() - predicted_by_face.keys()),
    )
    return solids, owners, (summary, rule_by_face, view)
