import numpy as np
import pytest

from src.parsing.fov_raycaster import DeterministicBRepRayIntersector


@pytest.fixture
def intersectors(monkeypatch):
    # Each group includes overlapping triangles, so a byte-for-byte match also
    # checks that spatial partitioning preserves the original order for ties.
    def build_mesh(self):
        self.v0 = np.column_stack((np.tile([0., 100., 200., 300.], 40), np.zeros((160, 2))))
        self.e1 = np.tile([1., 0., 0.], (160, 1))
        self.e2 = np.tile([0., 1., 0.], (160, 1))
        self.tri_normals = np.tile([0., 0., 1.], (160, 1))
        self.tri_face_ids = np.arange(160, dtype=np.int32)
        self.tri_concavity = np.linspace(0, 1, 160)
        self.c21_T = np.ascontiguousarray(np.cross(self.e2, self.e1).T)
        self.v0_T = np.ascontiguousarray(self.v0.T)
        self.e1_T = np.ascontiguousarray(self.e1.T)
        self.e2_T = np.ascontiguousarray(self.e2.T)

    monkeypatch.setattr(DeterministicBRepRayIntersector, '_build_equivariant_mesh', build_mesh)
    return DeterministicBRepRayIntersector(None), DeterministicBRepRayIntersector(None, use_ray_bounds=True)


def assert_same_rays(intersectors, origins, directions, **kwargs):
    dense, bounded = (engine.cast_rays_batch(origins, directions, **kwargs) for engine in intersectors)
    for expected, actual in zip(dense, bounded):
        assert expected.dtype == actual.dtype
        assert expected.tobytes() == actual.tobytes()
    return bounded


def test_bounds_preserve_common_origin_and_original_hit_order(intersectors):
    origins = np.tile([.2, .2, -1.], (5, 1))
    directions = np.array([[0., 0., 1.], [0., 0., -1.], [1., 0., 0.], [-.21, 0., 1.], [.5, .31, 1.]])
    bounded = intersectors[1]
    candidates = bounded._ray_bounds.candidate_triangles(origins, directions, .001)
    assert 0 < len(candidates) < len(bounded.v0)
    assert np.all(candidates[:-1] < candidates[1:])
    rays = assert_same_rays(intersectors, origins, directions, ignore_face_id=0)
    assert rays[-1].tolist() == [4, -1, -1, 4, -1]


def test_bounds_include_relaxed_triangle_and_varying_origins(intersectors):
    origins = np.array([[-.01, .2, -1.], [100.71, .31, -1.], [.2, -.05, -.25 * 1.1e-7], [.2, .2, -1.]])
    directions = np.array([[0., 0., 1.], [0., 0., 1.], [0., 1., 1.1e-7], [0., 0., -1.]])
    candidates = intersectors[1]._ray_bounds.candidate_triangles(origins, directions, .001)
    assert 0 < len(candidates) < len(intersectors[1].v0)
    rays = assert_same_rays(intersectors, origins, directions)
    assert rays[0][:3].min() > 0
    assert rays[-1].tolist() == [0, 1, -1, -1]
    assert_same_rays(intersectors, origins[0:1], directions[0:1], min_t=np.nextafter(1., 0.))


def test_bounds_fall_back_when_all_blocks_are_selected(intersectors):
    origins = np.array([[x + .2, .2, -1.] for x in (0., 100., 200., 300.)])
    directions = np.tile([0., 0., 1.], (len(origins), 1))
    assert intersectors[1]._ray_bounds.candidate_triangles(origins, directions, .001) is None
    assert assert_same_rays(intersectors, origins, directions)[-1].tolist() == [0, 1, 2, 3]
    assert_same_rays(intersectors, origins[:0], directions[:0])
    misses = origins + [0., 0., 2.]
    assert intersectors[1]._ray_bounds.candidate_triangles(misses, directions, .001).size == 0
    assert assert_same_rays(intersectors, misses, directions)[-1].tolist() == [-1] * 4
