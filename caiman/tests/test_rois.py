#!/usr/bin/env python

import numpy as np
import scipy.sparse

from caiman.base.rois import distance_masks


def _reference(a, b, cm_a, cm_b, max_dist):
    """Pair by pair definition of the matrix that distance_masks returns."""
    D = np.ones((a.shape[-1], b.shape[-1]))
    for i in range(a.shape[-1]):
        for j in range(b.shape[-1]):
            if np.linalg.norm(np.array(cm_a[i]) - np.array(cm_b[j])) < max_dist:
                union = (a[:, [i]] + b[:, [j]]).sum()
                inter = np.array(a[:, i].T.dot(b[:, j]).todense()).squeeze()
                if union > 0:
                    D[i, j] = 1 - 1. * inter / (union - inter)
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
