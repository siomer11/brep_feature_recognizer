"""Project supervision and predictions between canonical and solid-local faces."""

from collections import defaultdict

import numpy as np
import torch

from src.encoding.local_graph import induce_graph

from .decoding import decode_predictions


def solid_samples(sample):
    """Keep a GT instance intact or report incompatible ownership."""
    owners = sample["solid_owners"]
    faces_by_solid = defaultdict(list)
    for face, owner in enumerate(owners):
        if owner is not None:
            faces_by_solid[owner].append(face)
    name = sample.get("manifest_part_id", sample.get("part_name"))
    if not faces_by_solid:
        raise ValueError(f"{name}: per-solid supervision requires at least one uniquely assigned face")
    instances_by_solid = defaultdict(list)
    for instance in sample["gt_instances"]:
        instance_owners = {owners[face] for face in instance["face_ids"]}
        if len(instance_owners) != 1 or None in instance_owners:
            raise ValueError(f"{name}: ground-truth instance has ambiguous or cross-solid face ownership")
        instances_by_solid[instance_owners.pop()].append(instance)

    if len(faces_by_solid) == 1 and None not in owners:
        return [{**sample, "solid_id": next(iter(faces_by_solid))}]

    scopes = []
    for solid_id, faces in sorted(faces_by_solid.items()):
        indices = {face: local for local, face in enumerate(faces)}
        graph, perm, inverse = induce_graph(sample["aag_inputs"], faces)
        instances = []
        for index, item in enumerate(instances_by_solid[solid_id], start=1):
            local_faces = [indices[face] for face in item["face_ids"]]
            instances.append({**item, "instance_id": index, "feature_id": index,
                              "face_ids": local_faces, "face_indices": local_faces})
        bottom = sample["gt_bottom_labels"]
        scopes.append({**sample, "solid_id": solid_id, "face_ids": faces,
                       "prep_inputs": {key: value[faces] for key, value in sample["prep_inputs"].items()},
                       "aag_inputs": graph, "dfs_perm": perm, "dfs_inv_perm": inverse,
                       "gt_instances": instances, "gt_face_labels": sample["gt_face_labels"][faces],
                       "gt_inst_matrix": sample["gt_inst_matrix"][np.ix_(faces, faces)],
                       "physical_adj": sample["physical_adj"][np.ix_(faces, faces)],
                       "gt_bottom_labels": None if bottom is None else bottom[faces]})
    return scopes


def gather_scoped_outputs(scopes, local_outputs, face_count):
    """Gather face-level logits while retaining independent mask competition."""
    semantic = local_outputs[0]["semantic_logits"].new_full((face_count, 25), -20.)
    semantic[:, 24] = 20.
    scoped_outputs, pairs, boundary, subtype = [], [], [], []
    for scope, output in zip(scopes, local_outputs, strict=True):
        face_ids = torch.as_tensor(scope["face_ids"], dtype=torch.long)
        semantic[face_ids] = output["semantic_logits"]
        pairs.append(face_ids[output["physical_pairs"]])
        if "boundary_logits" in output:
            boundary.append(output["boundary_logits"])
        if "hole_subtype_logits" in output:
            subtype.append(output["hole_subtype_logits"])
        scoped_outputs.append((scope["solid_id"], face_ids, output))
    gathered = {"semantic_logits": semantic, "physical_pairs": torch.cat(pairs, dim=1),
                "scoped_outputs": scoped_outputs}
    if boundary:
        gathered["boundary_logits"] = torch.cat(boundary)
    if subtype:
        gathered["hole_subtype_logits"] = torch.cat(subtype)
    return gathered


def decode_training_predictions(output, variant, thresholds):
    if "scoped_outputs" not in output:
        return decode_predictions(output, variant, **thresholds)
    predictions = []
    query_offset = 0
    for solid_id, face_ids, local in output["scoped_outputs"]:
        for instance in decode_predictions(local, variant, **thresholds):
            global_item = {**instance, "solid_id": solid_id, "instance_id": len(predictions),
                           "face_ids": face_ids[instance["face_ids"]].tolist()}
            if "query_id" in instance:
                global_item["query_id"] = query_offset + instance["query_id"]
            predictions.append(global_item)
        if "query_class_logits" in local:
            query_offset += len(local["query_class_logits"])
    return predictions
