"""Build the same local face graph for scoped inference and training."""

import numpy as np
import torch

from .aag_builder import AAGGraphData, CoaxialEnhancedAAGBuilder
from .dfs_linearizer import DegreeHeuristicDFSLinearizer


def induce_graph(inputs: dict[str, torch.Tensor], face_ids, *, max_spd=16):
    """Induce the graph in the given face order and recompute scoped topology."""
    edges = inputs["edge_index"]
    attributes = inputs["edge_attr"]
    face_count = inputs["node_degrees"].numel()
    ids = torch.as_tensor(face_ids, dtype=torch.long, device=edges.device)
    if ids.ndim != 1 or not ids.numel() or ids.min() < 0 or ids.max() >= face_count:
        raise ValueError("A local graph requires a nonempty list of valid face IDs")
    if ids.unique().numel() != ids.numel():
        raise ValueError("Local graph face IDs must be unique")

    index = edges.new_full((face_count,), -1)
    index[ids] = torch.arange(ids.numel(), device=ids.device)
    mapped_edges = index[edges]
    keep = (mapped_edges >= 0).all(0)
    local_edges = mapped_edges[:, keep]
    local_attributes = attributes[keep]
    pairs = inputs["pair_geo_matrix"].index_select(0, ids).index_select(1, ids)
    coaxial = inputs["coaxial_adj"].index_select(0, ids).index_select(1, ids)

    edge_array = local_edges.detach().cpu().numpy()
    attribute_array = local_attributes.detach().cpu().numpy()
    physical = np.zeros((ids.numel(), ids.numel()), dtype=np.int32)
    physical_edges = (attribute_array[:, 0] > .5) & (edge_array[0] != edge_array[1])
    physical[tuple(edge_array[:, physical_edges])] = 1
    coaxial_array = (coaxial.detach().cpu().numpy() > .5).astype(np.int32)
    np.fill_diagonal(coaxial_array, 0)
    spd = CoaxialEnhancedAAGBuilder._compute_spd_matrix(physical, coaxial_array, max_spd)
    graph = AAGGraphData(ids.numel(), edge_array, attribute_array, physical, coaxial_array,
                         physical.sum(1), coaxial_array.sum(1), spd, pairs.detach().cpu().numpy())
    perm, inverse = DegreeHeuristicDFSLinearizer.linearize(graph)

    scoped = {
        "edge_index": local_edges,
        "edge_attr": local_attributes,
        "node_degrees": inputs["node_degrees"].new_tensor(graph.node_degrees),
        "spd_matrix": inputs["spd_matrix"].new_tensor(graph.spd_matrix),
        "pair_geo_matrix": pairs,
        "coaxial_adj": coaxial,
    }
    if "hole_face_evidence" in inputs:
        scoped["hole_face_evidence"] = inputs["hole_face_evidence"].index_select(0, ids)
    if "hole_edge_evidence" in inputs:
        scoped["hole_edge_evidence"] = inputs["hole_edge_evidence"][keep]
    return scoped, ids.new_tensor(perm), ids.new_tensor(inverse)
