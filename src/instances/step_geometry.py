"""Optional plane data for the step ownership head, in canonical face order."""
from pathlib import Path

import numpy as np
import torch


def plane_data(parsed):
    # Keep double precision until taking differences. A distant assembly origin
    # must not turn a parallel offset into a false coincidence.
    return torch.as_tensor(np.column_stack((parsed.face_normals, parsed.face_centroids)), dtype=torch.float64)


def add_step_geometry(sample, cache_dir):
    from src.parsing.step_parser import STEPParser
    from .data import validate_face_order

    cache = Path(cache_dir) / "step_planes_v1" / (sample["fingerprint"] + ".pt") if cache_dir else None
    if cache and cache.is_file():
        planes = torch.load(cache, map_location="cpu", weights_only=True)
    else:
        parsed = STEPParser(heal_topology=False).parse(sample["step_path"])
        validate_face_order(parsed)
        planes = plane_data(parsed)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(planes, cache)
    if planes.shape != (len(sample["face_ids"]), 6) or not torch.isfinite(planes).all():
        raise ValueError("Invalid plane data or face count")
    sample["prep_inputs"] = {**sample["prep_inputs"], "step_planes": planes}
