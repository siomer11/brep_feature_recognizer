"""Recognize hole instances and record separate thread and assembly evidence."""
from collections import Counter, defaultdict

from .recognizer import recognize_holes
from .solids import partition_solids
from .thread_geometry import annotate_mating_threads, detect_external_threads, recognize_modeled_internal_threads


def _merge_modeled_threads(instances, modeled):
    # A thread patch and the smooth geometry of the same hole share its wall faces.
    patches = [set(patch['face_ids']) for patch in modeled]
    combined = []
    for hole in instances:
        faces = set(hole['face_ids'])
        overlaps = [i for i, patch in enumerate(patches) if patch & faces]
        if not overlaps:
            combined.append(hole)
        elif len(overlaps) == 1:
            thread = modeled[overlaps[0]]
            thread['face_ids'] = sorted(faces | set(thread['face_ids']))
            thread['face_roles'] = {**hole['face_roles'], **thread['face_roles']}
            thread['parameters'] = {**hole['parameters'], **thread['parameters']}
            evidence = {**hole['evidence'], **thread['evidence']}
            evidence['notes'] = hole['evidence'].get('notes', []) + thread['evidence'].get('notes', [])
            thread['evidence'] = evidence
    return sorted(combined + modeled, key=lambda instance: instance['face_ids'][0])


def _attach_bore_profiles(part, regions, owners, observations):
    from .bore_profile import nested_bore_profiles
    from .offset_passage import offset_bore_profiles

    by_solid = defaultdict(list)
    for rule_id, rule in enumerate(observations):
        for axis_id, candidate in enumerate(rule.get('axis_candidates', [rule])):
            by_solid[rule['solid_id']].append((rule_id, axis_id, candidate))
    for solid in regions:
        entries = by_solid[solid.solid_id]
        if len(entries) < 2:
            continue
        replacements = {}
        owned = [face for face in solid.face_ids if owners[face] == solid.solid_id]
        rows = [entry[2] for entry in entries]
        nested = nested_bore_profiles(part, solid, rows, owned)
        offset = offset_bore_profiles(part, solid, rows, owned)
        nested_faces = {i for profile in nested for i in profile['face_ids']}
        profiles = nested + [profile for profile in offset if nested_faces.isdisjoint(profile['face_ids'])]
        for profile in profiles:
            members = [entries[i] for i in profile['member_indices']]
            # Preserve each contributor even when both axes came from the same
            # intersection. The hole-system baseline still owns its original mask.
            evidence = dict(profile['evidence'], component_faces=[
                dict(rule_index=rule_id, axis_index=axis_id, face_ids=row['face_ids'])
                for rule_id, axis_id, row in members])
            candidate = {k: v for k, v in profile.items() if k != 'member_indices'}
            candidate.update(solid_id=solid.solid_id, evidence=evidence,
                             source_rule_indices=sorted({rule_id for rule_id, _, _ in members}))
            for rule_id, axis_id, _ in members:
                replacements[rule_id, axis_id] = None
            replacements[members[0][:2]] = candidate
        for rule_id in sorted({rule_id for rule_id, _ in replacements}):
            rule = observations[rule_id]
            revised = []
            for axis_id, row in enumerate(rule.get('axis_candidates', [rule])):
                replacement = replacements.get((rule_id, axis_id), row)
                if replacement is not None:
                    revised.append(replacement)
            rule['axis_candidates'] = revised


def recognize_hole_assembly(part, *, solid_partition=None):
    partition = solid_partition if solid_partition is not None else partition_solids(part)
    regions, owners = partition
    external = [profile for profile in detect_external_threads(part, regions)
                if all(owners[i] == profile['solid_id'] for i in profile['face_ids'])]
    smooth = recognize_holes(part, solid_partition=partition)
    modeled = [hole for region in regions
               for hole in recognize_modeled_internal_threads(part, region)
               if all(owners[i] == region.solid_id for i in hole['face_ids'])]
    instances = _merge_modeled_threads(smooth, modeled)
    instances = annotate_mating_threads(part, instances, external)
    _attach_bore_profiles(part, regions, owners, instances)

    counts = Counter(hole['solid_id'] for hole in instances)
    profiles_by_solid = {}
    for profile in external:
        low, high = profile['axial_range_mm']
        profiles_by_solid.setdefault(profile['solid_id'], []).append(dict(profile, length_mm=high - low))
    solids = []
    for region in regions:
        sid = region.solid_id
        profiles = profiles_by_solid.get(sid, [])
        periodic_profile = any(p['evidence'] == 'periodic_coaxial_external_profile' for p in profiles)
        kind = 'workpiece' if counts[sid] else 'fastener' if periodic_profile else 'other'
        name = f'外牙形实体 #{sid + 1}' if kind == 'fastener' else f'实体 #{sid + 1}'
        row = dict(solid_id=sid, name=name, kind=kind, num_holes=counts[sid],
                   face_ids=[i for i in region.face_ids if owners[i] == sid], external_threads=profiles)
        solids.append(row)
    return instances, solids, owners
