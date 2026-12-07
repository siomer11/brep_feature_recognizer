"""Validated MFInstSeg supervision, reproducible manifests and feature caches.

Stock is semantic class 24 and has an all-zero instance row. Instance masks
are decoded from the supplied equivalence relation, never from CAD adjacency.
"""
from __future__ import annotations

import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

DATA_VERSION = "mfinstseg-instance-v2"
STOCK_ID = 24


def _integer_array(value: Any, name: str) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite numbers")
    if not np.all(array == np.floor(array)):
        raise ValueError(f"{name} must contain integers")
    return array.astype(np.int64)


def label_vector(value: Any, name: str, num_faces: int | None = None) -> np.ndarray:
    """Read a full zero-based face-index dictionary or vector; missing IDs fail."""
    if isinstance(value, dict):
        try:
            converted = {int(key): item for key, item in value.items()}
        except (ValueError, TypeError) as error:
            raise ValueError(f"{name}: non-integer face ID") from error
        size = len(value) if num_faces is None else num_faces
        if len(converted) != len(value) or set(converted) != set(range(size)):
            raise ValueError(f"{name}: expected exactly face IDs 0..{size - 1}")
        value = [converted[index] for index in range(size)]
    result = _integer_array(value, name)
    if result.ndim != 1 or (num_faces is not None and len(result) != num_faces):
        raise ValueError(f"{name}: face count mismatch")
    return result


def decode_instance_matrix(matrix: Any, semantic_labels: Any, stock_id: int = STOCK_ID) -> list[dict]:
    """Validate and decode unique nonzero relation rows into disjoint instances.

    Non-transitive/overlapping relations cannot uniquely recover original
    instances and are rejected instead of being silently closed or split.
    """
    labels = label_vector(semantic_labels, "seg")
    if np.any((labels < 0) | (labels > stock_id)):
        raise ValueError("seg: class ID out of range")
    relation = _integer_array(matrix, "inst")
    n = len(labels)
    if relation.shape != (n, n):
        raise ValueError(f"inst: expected {(n, n)}, got {relation.shape}")
    if not np.all((relation == 0) | (relation == 1)):
        raise ValueError("inst must be binary")
    if not np.array_equal(relation, relation.T):
        raise ValueError("inst must be symmetric")
    foreground = labels != stock_id
    if not np.array_equal(np.diag(relation).astype(bool), foreground):
        raise ValueError("inst diagonal must be one for feature faces and zero for stock")
    if np.any(relation[~foreground]) or np.any(relation[:, ~foreground]):
        raise ValueError("stock faces must have zero instance rows and columns")
    result, visited = [], set()
    for index in np.flatnonzero(foreground):
        if int(index) in visited:
            continue
        face_ids = np.flatnonzero(relation[index]).tolist()
        if not np.all(relation[face_ids] == relation[index]):
            raise ValueError("inst is not an equivalence relation (overlapping/non-transitive masks)")
        class_ids = np.unique(labels[face_ids])
        if len(class_ids) != 1:
            raise ValueError("one instance contains multiple semantic classes")
        visited.update(face_ids)
        class_id, instance_id = int(class_ids[0]), len(result) + 1
        result.append({"instance_id": instance_id, "class_id": class_id, "face_ids": face_ids,
                       "feature_id": instance_id, "type_id": class_id, "face_indices": face_ids})
    return result


def read_label_record(label_path: str | Path, part_id: str | None = None) -> dict:
    """Accept official ``[[part_id, labels]]`` JSON and direct label objects."""
    value = json.loads(Path(label_path).read_text(encoding="utf-8"))
    if isinstance(value, dict) and "seg" in value:
        return value
    if isinstance(value, list):
        records = [item for item in value if isinstance(item, list) and len(item) == 2
                   and isinstance(item[1], dict) and "seg" in item[1]]
        if part_id is not None:
            matched = [item for item in records if Path(str(item[0])).stem == Path(part_id).stem]
            if len(matched) == 1:
                return matched[0][1]
        if len(records) == 1:
            return records[0][1]
    raise ValueError(f"Unsupported or ambiguous label JSON: {label_path}")


def validate_labels(record: dict, num_faces: int | None = None) -> dict:
    seg = label_vector(record["seg"], "seg", num_faces)
    instances = decode_instance_matrix(record["inst"], seg)
    bottom = label_vector(record["bottom"], "bottom", len(seg)) if "bottom" in record else None
    if bottom is not None and np.any((bottom != 0) & (bottom != 1)):
        raise ValueError("bottom must be binary")
    return {"semantic": seg, "instances": instances,
            "inst_matrix": _integer_array(record["inst"], "inst"), "bottom": bottom}


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _preprocessing_code_fingerprint() -> str:
    root = Path(__file__).resolve().parents[2]
    files = [*sorted((root / "src/parsing").glob("*.py")),
             root / "src/encoding/aag_builder.py", root / "src/encoding/dfs_linearizer.py",
             root / "src/utils/geo_utils.py", root / "src/utils/taxonomy.py", Path(__file__)]
    hashes = {path.relative_to(root).as_posix(): file_sha256(path) for path in files}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def source_fingerprint(step_path: str | Path, label_path: str | Path,
                       preprocessing: dict | None = None) -> str:
    payload = {"version": DATA_VERSION, "step_sha256": file_sha256(step_path),
               "label_sha256": file_sha256(label_path), "preprocessing_code": _preprocessing_code_fingerprint(),
               "numpy_version": np.__version__, "preprocessing": preprocessing or {"heal_topology": False}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def validate_face_order(parsed) -> None:
    """Check official explorer-index protocol against the actual parsed faces."""
    from OCC.Core.TopAbs import TopAbs_FACE
    from OCC.Core.TopExp import TopExp_Explorer
    explorer, index = TopExp_Explorer(parsed.shape, TopAbs_FACE), 0
    while explorer.More():
        if index >= len(parsed.faces) or not parsed.faces[index].IsSame(explorer.Current()):
            raise ValueError("STEP face order differs from official label index protocol")
        index += 1
        explorer.Next()
    if index != len(parsed.faces):
        raise ValueError("STEP face count differs from official label index protocol")


def load_instance_sample(step_path: str | Path, label_path: str | Path,
                         cache_dir: str | Path | None = None, *, solid_geo_normalization=False) -> dict:
    """Load and optionally content-cache one fully validated official sample.

    Cache records contain tensors and metadata only. They deliberately do not
    pickle OCC objects; callers needing meshes should parse the same STEP again.
    """
    import torch
    from src.holes.solids import partition_solids
    from src.parsing.face_tokenizer import extract_part_preprocessing_inputs, solid_normalized_geo
    from src.encoding.aag_builder import CoaxialEnhancedAAGBuilder
    from src.encoding.dfs_linearizer import DegreeHeuristicDFSLinearizer
    step_path, label_path = Path(step_path), Path(label_path)
    preprocessing = {"heal_topology": False, "solid_geo_normalization": True} if solid_geo_normalization else None
    fingerprint = source_fingerprint(step_path, label_path, preprocessing)
    cache_path = Path(cache_dir) / f"{fingerprint}.pt" if cache_dir is not None else None
    if cache_path is not None and cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("fingerprint") == fingerprint and cached.get("data_version") == DATA_VERSION:
            return cached
    record = read_label_record(label_path, step_path.stem)
    labels = validate_labels(record)
    if "hole_subtypes" in record:
        from .unified_data import attach_hole_subtype_labels
        attach_hole_subtype_labels(labels["instances"], record["hole_subtypes"])
    prep = extract_part_preprocessing_inputs(step_path, heal_topology=False)
    validate_face_order(prep.parsed)
    if len(labels["semantic"]) != prep.parsed.num_faces:
        raise ValueError("STEP and label face counts disagree")
    aag = CoaxialEnhancedAAGBuilder().build(prep.parsed, prep.lrf_list)
    perm, inverse = DegreeHeuristicDFSLinearizer.linearize(aag)
    owners = partition_solids(prep.parsed)[1]
    if solid_geo_normalization:
        prep.geo_features = solid_normalized_geo(prep.parsed, owners)
    sample = {"part_name": step_path.stem, "step_path": str(step_path.resolve()),
              "label_path": str(label_path.resolve()), "data_version": DATA_VERSION,
              "fingerprint": fingerprint, "label_source": record.get("label_source", "MFInstSeg_true_instance_matrix"),
              "face_ids": list(range(prep.parsed.num_faces)), "face_order_verified": True,
              "solid_owners": owners,
              "prep_inputs": prep.to_tensor_dict(), "aag_inputs": aag.to_tensor_dict(),
              "dfs_perm": torch.as_tensor(perm, dtype=torch.long),
              "dfs_inv_perm": torch.as_tensor(inverse, dtype=torch.long),
              "gt_face_labels": torch.as_tensor(labels["semantic"], dtype=torch.long),
              "gt_instances": labels["instances"], "gt_inst_matrix": labels["inst_matrix"],
              "physical_adj": aag.physical_adj_matrix,
              "gt_bottom_labels": (torch.as_tensor(labels["bottom"], dtype=torch.long)
                                   if labels["bottom"] is not None else None)}
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(sample, cache_path)
    return sample


def sanitize_splits(splits: dict[str, list[str]]) -> tuple[dict[str, list[str]], list[dict]]:
    """Deduplicate IDs with test > val > train priority, keeping audit records."""
    cleaned, exclusions, seen = {}, [], {}
    for split in ("test", "val", "train"):
        selected = []
        for raw in splits.get(split, []):
            part_id = Path(str(raw).strip()).stem
            if not part_id:
                continue
            if part_id in seen:
                exclusions.append({"part_id": part_id, "excluded_split": split,
                                   "kept_split": seen[part_id], "reason": "duplicate_id"})
            else:
                seen[part_id] = split
                selected.append(part_id)
        cleaned[split] = sorted(selected)
    return cleaned, exclusions


def class_covering_subset(records: list[dict], count: int, seed: int = 42) -> list[dict]:
    """Deterministic greedy rare-class coverage followed by seeded sampling."""
    if count < 0:
        raise ValueError("count must be nonnegative")
    candidates = sorted(records, key=lambda item: item["part_id"])
    random.Random(seed).shuffle(candidates)
    chosen, covered = [], set()
    while len(chosen) < min(count, len(records)):
        remaining = [item for item in candidates if item not in chosen]
        best = max(remaining, key=lambda item: len(set(item.get("class_ids", [])) - covered))
        if not (set(best.get("class_ids", [])) - covered):
            chosen.extend(remaining[:count - len(chosen)])
            break
        chosen.append(best)
        covered.update(best.get("class_ids", []))
    return sorted(chosen, key=lambda item: item["part_id"])
