"""Load independent subtype annotations and cached raw geometry for unified training."""
import hashlib
from functools import lru_cache
from pathlib import Path

TRUSTED_SUBTYPE_SOURCES = frozenset({"parametric_generator", "human_reviewed"})
SUBTYPE_SOURCES = TRUSTED_SUBTYPE_SOURCES | {"geometry_rule_pseudo"}


def attach_hole_subtype_labels(instances, annotations):
    from src.holes.crosswalk import compatible_subtypes, HOLE_PARENT_IDS, HOLE_UNCONFIRMED_ID

    if not isinstance(annotations, list):
        raise ValueError("hole_subtypes must be a list of instance annotations")
    by_faces = {frozenset(item["face_ids"]): item for item in instances}
    seen = set()
    for annotation in annotations:
        faces = annotation.get("face_ids")
        if not isinstance(faces, list) or any(type(face) is not int for face in faces):
            raise ValueError("Each subtype label must identify its instance by integer face_ids")
        face_set = frozenset(faces)
        if len(face_set) != len(faces) or face_set not in by_faces or face_set in seen:
            raise ValueError("Subtype labels must attach exactly once to a complete GT instance mask")
        seen.add(face_set)
        subtype = annotation.get("subtype_id")
        source = annotation.get("source")
        if type(subtype) is not int or not 0 <= subtype <= HOLE_UNCONFIRMED_ID or source not in SUBTYPE_SOURCES:
            raise ValueError("Invalid hole subtype ID or label provenance")
        instance = by_faces[face_set]
        instance["hole_subtype_source"] = source
        compatible = compatible_subtypes(instance["class_id"])
        if source not in TRUSTED_SUBTYPE_SOURCES:
            instance["pseudo_hole_subtype_id"] = subtype
        elif subtype in compatible or (subtype == HOLE_UNCONFIRMED_ID and instance["class_id"] in HOLE_PARENT_IDS):
            instance["hole_subtype_id"] = subtype
        else:
            raise ValueError("Trusted hole subtype conflicts with its general category")


@lru_cache(maxsize=1)
def _evidence_fingerprint():
    from .data import file_sha256

    root = Path(__file__).resolve().parents[1] / "holes"
    return hashlib.sha256("".join(file_sha256(path) for path in sorted(root.glob("*.py"))).encode()).hexdigest()


def add_geometry_evidence(sample, cache_dir):
    """Use the same face order and graph edges as the base cached sample."""
    import torch
    from src.holes.evidence import extract_hole_evidence
    from src.parsing.step_parser import STEPParser
    from .data import validate_face_order

    digest = hashlib.sha256(f'{sample["fingerprint"]}:{_evidence_fingerprint()}'.encode()).hexdigest()
    cache_path = Path(cache_dir) / "hole_geometry" / f"{digest}.pt" if cache_dir is not None else None
    if cache_path is not None and cache_path.is_file():
        evidence = torch.load(cache_path, map_location="cpu", weights_only=True)
    else:
        parsed = STEPParser(heal_topology=False).parse(sample["step_path"])
        validate_face_order(parsed)
        if parsed.num_faces != len(sample["face_ids"]):
            raise ValueError("Geometry preprocessing and model face count differ")
        evidence = {key: torch.as_tensor(value) for key, value in
                    extract_hole_evidence(parsed, sample["aag_inputs"]["edge_index"].numpy()).items()}
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            # Concurrent experiment workers may compute the same features.
            import tempfile
            with tempfile.NamedTemporaryFile(dir=cache_path.parent, suffix=".pt", delete=False) as stream:
                temporary = Path(stream.name)
            try:
                torch.save(evidence, temporary)
                temporary.replace(cache_path)
            finally:
                temporary.unlink(missing_ok=True)
    sample["aag_inputs"] = {**sample["aag_inputs"], **evidence}
    return sample
