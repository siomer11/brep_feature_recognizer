import numpy as np
import pytest

from src.dataset.step_generator import ParametricHoleSTEPGenerator
from src.encoding.aag_builder import CoaxialEnhancedAAGBuilder
from src.parsing.lrf_builder import AxisStabilizedLRFBuilder
from src.parsing.step_parser import STEPParser


def test_direct_subset_preserves_induced_geometry_and_recomputes_paths():
    shape, _ = ParametricHoleSTEPGenerator.create_complex_benchmark_part()
    part = STEPParser(heal_topology=False).parse(shape)
    frames = AxisStabilizedLRFBuilder().build_all(part)
    builder = CoaxialEnhancedAAGBuilder()
    full = builder.build(part, frames)
    ids = np.arange(0, part.num_faces, 2)
    local = builder.build(part, frames, face_ids=ids)

    kept = np.isin(full.edge_index, ids).all(axis=0)
    np.testing.assert_array_equal(ids[local.edge_index], full.edge_index[:, kept])
    np.testing.assert_array_equal(local.edge_attr, full.edge_attr[kept])
    np.testing.assert_array_equal(local.pair_geo_matrix, full.pair_geo_matrix[np.ix_(ids, ids)])
    np.testing.assert_array_equal(local.spd_matrix, builder._compute_spd_matrix(
        full.physical_adj_matrix[np.ix_(ids, ids)], full.coaxial_adj_matrix[np.ix_(ids, ids)]))
    with pytest.raises(ValueError, match="canonical face IDs"):
        builder.build(part, frames, face_ids=ids[::-1])
