#!/usr/bin/env python

import numpy as np
import scipy.sparse

from caiman.base.rois import distance_masks


def _reference(a, b, cm_a, cm_b, max_dist):
    """Pair by pair weighted Jaccard distance, which distance_masks should return."""
    a, b = a.toarray(), b.toarray()
    D = np.ones((a.shape[-1], b.shape[-1]))
    for i in range(a.shape[-1]):
        for j in range(b.shape[-1]):
            if np.linalg.norm(np.array(cm_a[i]) - np.array(cm_b[j])) < max_dist:
                union = np.maximum(a[:, i], b[:, j]).sum()
                if union > 0:
                    D[i, j] = 1 - np.minimum(a[:, i], b[:, j]).sum() / union
    return D


def _random_masks(rng, n_pixels, n, dtype):
    dense = (rng.random((n_pixels, n)) < 0.3).astype(dtype)
    if n > 1:
        dense[:, 0] = 0  # an empty component
    return scipy.sparse.csc_matrix(dense)


def test_distance_masks_matches_pairwise_definition():
    rng = np.random.default_rng(0)
    for dtype in (bool, np.uint8, np.int32, np.float32, np.float64):
        for n_a, n_b in ((1, 1), (7, 4), (4, 9), (0, 3), (3, 0)):
            a = _random_masks(rng, 40, n_a, dtype)
            b = _random_masks(rng, 40, n_b, dtype)
            cm_a = [tuple(c) for c in rng.integers(0, 20, (n_a, 2))]
            cm_b = [tuple(c) for c in rng.integers(0, 20, (n_b, 2))]
            D = distance_masks([a, b], [cm_a, cm_b], max_dist=10)[0]
            assert np.array_equal(D, _reference(a, b, cm_a, cm_b, 10)), (dtype, n_a, n_b)


def test_distance_masks_chains_consecutive_sessions():
    rng = np.random.default_rng(1)
    masks = [_random_masks(rng, 30, n, float) for n in (3, 5, 2)]
    cms = [[list(c) for c in rng.integers(0, 8, (n, 2))] for n in (3, 5, 2)]
    D = distance_masks(masks, cms, max_dist=6)
    assert [d.shape for d in D] == [(3, 5), (5, 2)]
    for k, d in enumerate(D):
        assert np.array_equal(d, _reference(masks[k], masks[k + 1], cms[k], cms[k + 1], 6))


def test_distance_masks_weighted():
    rng = np.random.default_rng(2)
    a, b = (_random_masks(rng, 40, n, float) for n in (6, 5))
    a.data, b.data = rng.random(a.nnz), rng.random(b.nnz)
    cm_a, cm_b = rng.integers(0, 20, (6, 2)), rng.integers(0, 20, (5, 2))
    D = distance_masks([a, b], [cm_a, cm_b], max_dist=10)[0]
    np.testing.assert_allclose(D, _reference(a, b, cm_a, cm_b, 10), atol=1e-12)


def test_distance_masks_identical_masks_have_zero_distance():
    for values in (np.ones(5, bool), np.full(5, 0.5), np.full(5, 255, np.uint8)):
        mask = scipy.sparse.csc_matrix(values[:, None])
        assert distance_masks([mask, mask], [[(0, 0)], [(0, 0)]], max_dist=10)[0] == 0, values.dtype


def test_distance_masks_chunk_size_does_not_change_result():
    rng = np.random.default_rng(3)
    a, b = (_random_masks(rng, 40, n, float) for n in (6, 5))
    cms = [np.zeros((6, 2)), np.zeros((5, 2))]  # all 30 pairs are close enough
    expected = distance_masks([a, b], cms, max_dist=10)[0]
    for chunk_size in (1, 7, 30):
        assert np.array_equal(distance_masks([a, b], cms, max_dist=10, chunk_size=chunk_size)[0], expected)
