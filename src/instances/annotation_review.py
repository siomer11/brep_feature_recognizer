"""Canonical instance-linked annotations for human review drafts and labels."""
from src.holes.crosswalk import HOLE_PARENT_IDS, HOLE_UNCONFIRMED_ID, compatible_subtypes


INSTANCE_THREAD_STATUSES = ("modeled_internal_thread", "smooth_hole", "coaxial_fastener_clearance")
EXTERNAL_THREAD_STATUS = "modeled_external_thread"
PROVISIONAL_FACE_SOURCES = frozenset({
    "relaxed_section_candidate", "analytic_round_bore", "exterior_stock_guess",
    "background_placeholder", "invalid_topology_placeholder", "visual_mesh_review",
})


def review_schema():
    from src.holes.taxonomy import HOLE_CLASSES

    return {
        "hole_subtypes": HOLE_CLASSES + [{"class_id": HOLE_UNCONFIRMED_ID, "cn": "孔型未确认"}],
        "compatible_subtypes": {
            category: sorted(compatible_subtypes(category) | {HOLE_UNCONFIRMED_ID})
            for category in HOLE_PARENT_IDS
        },
        "thread_statuses": {
            "modeled_internal_thread": "实体内牙",
            "smooth_hole": "已确认光孔",
            "coaxial_fastener_clearance": "已确认同轴间隙",
            "modeled_external_thread": "实体外牙",
        },
    }


def step_face_owners(step_path, expected_faces):
    from pathlib import Path
    from src.holes.solids import partition_solids
    from src.parsing.step_parser import STEPParser

    parsed = STEPParser(heal_topology=False).parse(Path(step_path))
    if parsed.num_faces != expected_faces:
        raise ValueError('Canonical STEP face count differs from the annotation')
    return partition_solids(parsed)[1]


def _face_set(value, num_faces):
    if (not isinstance(value, list) or not value
            or any(type(i) is not int or not 0 <= i < num_faces for i in value)
            or len(set(value)) != len(value)):
        raise ValueError("Review requires a nonempty, unique list of canonical face IDs")
    return frozenset(value)


def _check_owner(entry, faces, owners):
    declared = entry.get("solid_id")
    if declared is not None and (type(declared) is not int or declared < 0):
        raise ValueError("Invalid review solid_id")
    if owners is None:
        return declared
    actual = {owners[i] for i in faces}
    if len(actual) != 1 or None in actual or (declared is not None and declared not in actual):
        raise ValueError("Reviewed faces must have one matching STEP solid owner")
    return next(iter(actual))


def normalize_review(data, instances, num_faces, *, owners=None, trusted=False):
    """Validate optional extensions without inferring review status from the shape."""
    by_faces = {frozenset(instance["face_ids"]): instance for instance in instances}
    confirmed = data.get("review_confirmed", False)
    if type(confirmed) is not bool:
        raise ValueError("review_confirmed must be a boolean")
    metadata = {"review_confirmed": confirmed}
    fields = ("hole_subtypes", "thread_truth", "confirmed_exterior_fastener_face_ids")
    if trusted and any(field in data for field in fields) and not confirmed:
        raise ValueError("Subtype and thread labels require explicit human review confirmation")
    if fields[-1] in data:
        negatives = data[fields[-1]]
        if negatives == []:
            metadata[fields[-1]] = []
        else:
            faces = _face_set(negatives, num_faces)
            hole_faces = {face for instance in instances if instance['class_id'] in HOLE_PARENT_IDS
                          for face in instance['face_ids']}
            if faces.intersection(hole_faces):
                raise ValueError("Reviewed exterior/fastener faces overlap a confirmed hole")
            if owners is not None and any(owners[i] is None for i in faces):
                raise ValueError("Reviewed exterior/fastener faces must have STEP solid owners")
            metadata[fields[-1]] = sorted(faces)

    used = set()
    thread_faces = set()
    for field in ("hole_subtypes", "thread_truth"):
        if field not in data:
            continue
        entries = data[field]
        if not isinstance(entries, list):
            raise ValueError(f"{field} must be a list")
        metadata[field] = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("Invalid review label")
            faces = _face_set(entry.get("face_ids"), num_faces)
            source = entry.get("source", "human_draft")
            if source not in ("human_draft", "human_reviewed") or (source == "human_reviewed" and not confirmed):
                raise ValueError("Review label has invalid or unconfirmed provenance")
            instance = by_faces.get(faces)
            parent = instance["class_id"] if instance is not None else None
            owner = _check_owner(entry, faces, owners)
            record = {"face_ids": sorted(faces), "source": "human_reviewed" if trusted else "human_draft"}
            if owner is not None:
                record["solid_id"] = owner
            if field == "hole_subtypes":
                category = entry.get("subtype_id")
                if type(category) is not int or parent not in HOLE_PARENT_IDS or (
                    category != HOLE_UNCONFIRMED_ID and category not in compatible_subtypes(parent)
                ):
                    raise ValueError("Hole subtype must match a complete compatible instance")
                record["subtype_id"] = category
                key = field, faces
            else:
                status = entry.get("status")
                scope = entry.get("scope")
                if scope == "instance" and status in INSTANCE_THREAD_STATUSES and parent in HOLE_PARENT_IDS:
                    key = field, faces
                elif scope == "solid" and status == EXTERNAL_THREAD_STATUS:
                    key = field, scope, faces
                else:
                    raise ValueError("Thread review must identify a full hole instance or an exterior patch on one solid")
                if thread_faces.intersection(faces):
                    raise ValueError("Reviewed thread cases must use disjoint canonical face IDs")
                thread_faces.update(faces)
                record.update(scope=scope, status=status)
            if key in used:
                raise ValueError("Duplicate review label on the same face set")
            used.add(key)
            metadata[field].append(record)
    return metadata


def validate_instance_owners(instances, owners):
    for instance in instances:
        _check_owner(instance, instance['face_ids'], owners)


def normalize_provisional_sources(data, labels, ignored):
    if not isinstance(data, dict) or not data.keys() <= PROVISIONAL_FACE_SOURCES:
        raise ValueError('Unknown or invalid provisional face source')
    result = {}
    seen = set(ignored)
    for source, values in data.items():
        ids = _face_set(values, len(labels))
        if ids.intersection(seen) or any(labels[i] < 0 for i in ids):
            raise ValueError('Provisional sources must refer to unique, labelled faces')
        result[source] = sorted(ids)
        seen.update(ids)
    return result


def normalize_annotation_provenance(data, labels, ignored, *, trusted=False):
    """Retain source markers and prevent active trial labels from becoming truth."""
    if 'provisional_face_sources' not in data:
        return {}
    sources = normalize_provisional_sources(data['provisional_face_sources'], labels, ignored)
    if sources and (trusted or data.get('review_confirmed') is True):
        raise ValueError('Provisional faces require explicit review before the annotation can be confirmed or scored')
    return {'provisional_face_sources': sources}


def preserve_provisional_sources(previous, submitted, reviewed_face_ids=None):
    """Only a face edit or explicit review can retire a stored trial source."""
    old_sources = previous.get('provisional_face_sources', {})
    if not old_sources:
        return submitted

    def ordered_labels(document):
        labels = document.get('semantic_labels', document.get('seg'))
        if isinstance(labels, dict):
            try:
                labels = [labels[str(i)] for i in range(len(labels))]
            except KeyError as exc:
                raise ValueError('Canonical face labels must have consecutive keys') from exc
        if not isinstance(labels, list):
            raise ValueError('Canonical face labels are required when editing trial annotations')
        return [int(label) if label is not None else -1 for label in labels]

    old_labels, labels = ordered_labels(previous), ordered_labels(submitted)
    if len(old_labels) != len(labels):
        raise ValueError('Trial annotation face count changed')
    reviewed = (frozenset() if reviewed_face_ids is None or reviewed_face_ids == []
                else _face_set(reviewed_face_ids, len(labels)))
    ignored = set(submitted.get('ignored_face_ids', []))
    sources = normalize_provisional_sources(submitted.get('provisional_face_sources', {}), labels, ignored)
    by_face = {i: source for source, ids in sources.items() for i in ids}
    for source, ids in normalize_provisional_sources(old_sources, old_labels, previous.get('ignored_face_ids', [])).items():
        for i in ids:
            if i in reviewed:
                by_face.pop(i, None)
            elif labels[i] == old_labels[i] and i not in ignored:
                by_face[i] = source
    retained = {}
    for i, source in sorted(by_face.items()):
        retained.setdefault(source, []).append(i)
    return {**submitted, 'provisional_face_sources': retained}
