import numpy as np
import pytest

from fold_geometry import corners, valid_plans


def test_rigid_fold_preserves_all_distances_and_rotates_foot():
    flat = corners(59, 0, 16, 28, True)
    tower = corners(59, 8, 16, 28, True)

    def distances(p):
        return np.linalg.norm(p[:, None] - p[None, :], axis=-1)

    np.testing.assert_allclose(distances(tower), distances(flat), atol=1e-12)
    np.testing.assert_allclose((tower[1] - tower[0]) / 16, [np.cos(.4), np.sin(.4)])


def test_warp_tapers_roof_and_leaves_stage_flat():
    stage = corners(6, 9, 6, 10, False)
    np.testing.assert_array_equal(stage, [[3, 0], [9, 0], [9, 10], [3, 10]])
    patch = corners(59, 8, 16, 28, False)
    radii = np.linalg.norm(patch - [9, 125], axis=1)
    np.testing.assert_allclose(radii, [125, 125, 97, 97])
    assert np.linalg.norm(patch[3] - patch[2]) < np.linalg.norm(patch[1] - patch[0])


@pytest.mark.parametrize("rigid,method", [(True, "frame"), (False, "warp")])
def test_reuse_requires_unchanged_geometry(rigid, method):
    old = (20, 1)
    assert valid_plans(old, old, 4, 5, rigid) == {(method, "refresh"), (method, "reuse")}
    for new in [(21, 1), (20, 2), (99, 9)]:
        assert valid_plans(old, new, 4, 5, rigid) == {(method, "refresh")}


def test_zero_fold_does_not_identify_a_unique_method():
    assert valid_plans((59, 0), (59, 0), 16, 28, True) == {
        ("frame", "reuse"), ("frame", "refresh"), ("warp", "reuse"), ("warp", "refresh")
    }
