#!/usr/bin/env python

import numpy as np
import numpy.testing as npt
import pytest

from caiman.utils import stats


@pytest.mark.parametrize("mode", [stats.mode_robust, stats.mode_robust_fast])
def test_mode_robust_three_samples(mode):
    """the half-sample mode of three samples is the mean of the two closest ones"""
    npt.assert_allclose(mode(np.array([0., 1., 5.])), 0.5)
    npt.assert_allclose(mode(np.array([0., 4., 5.])), 4.5)
    npt.assert_allclose(mode(np.array([0., 2., 4.])), 2.)
    # the densest half of these samples is [10, 14, 15]
    npt.assert_allclose(mode(np.array([0., 10., 14., 15., 30.])), 14.5)
