#!/usr/bin/env python

import numpy.testing as npt
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from caiman.source_extraction.cnmf import utilities


def _test_gaussian_filter(D):
    """test agreement with scipy.ndimage"""
    img = np.random.rand(*(10,)*D)
    gSig = (5, 3, 2, 4)[:D]
    for mode in ('nearest', 'reflect', 'constant', 'mirror'):
        for truncate in (2, 4):
            sc = ndi.gaussian_filter(img, gSig, mode=mode, truncate=truncate, cval=2)
            cv = utilities.gaussian_filter(img, gSig, mode=mode, truncate=truncate, cval=2)
            npt.assert_allclose(sc, cv)


def test__test_gaussian_filter_1d():
    _test_gaussian_filter(1)


def test__test_gaussian_filter():
    _test_gaussian_filter(2)


def test__test_gaussian_filter_3d():
    _test_gaussian_filter(3)


def test__test_gaussian_filter_4d():
    _test_gaussian_filter(4)


def test_gaussian_filter_output():
    """test array in which to place the output"""
    for D in (1, 2, 3):
        img = np.random.rand(*(10,)*D)
        out = np.zeros_like(img)
        tmp = utilities.gaussian_filter(img, (5, 3, 2, 4)[:D], output=out)
        npt.assert_array_equal(out, tmp)
        tmp = utilities.gaussian_filter(img, (5, 3, 2, 4)[:D], output=out, mode='constant', cval=2)
        npt.assert_array_equal(out, tmp)


def _test_uniform_filter(D):
    """test agreement with scipy.ndimage"""
    img = np.random.rand(*(10,)*D)
    size = (5, 3, 2, 4)[:D]
    for mode in ('nearest', 'reflect', 'constant', 'mirror'):
        sc = ndi.uniform_filter(img, size, mode=mode, cval=2)
        cv = utilities.uniform_filter(img, size, mode=mode, cval=2)
        npt.assert_allclose(sc, cv)


def test_uniform_filter_1d():
    _test_uniform_filter(1)


def test_uniform_filter():
    _test_uniform_filter(2)


def test_uniform_filter_3d():
    _test_uniform_filter(3)


def test_uniform_filter_output():
    """test array in which to place the output"""
    for D in (1, 2, 3):
        img = np.random.rand(*(10,)*D)
        out = np.zeros_like(img)
        tmp = utilities.uniform_filter(img, (5, 3, 2, 4)[:D], output=out)
        npt.assert_array_equal(out, tmp)
        tmp = utilities.uniform_filter(img, (5, 3, 2, 4)[:D], output=out, mode='constant', cval=2)
        npt.assert_array_equal(out, tmp)


def _test_maximum_filter(D):
    """test agreement with scipy.ndimage"""
    img = np.random.rand(*(10,)*D)
    size = (5, 3, 2, 4)[:D]
    for mode in ('nearest', 'reflect', 'constant', 'mirror'):
        sc = ndi.maximum_filter(img, size, mode=mode)
        cv = utilities.maximum_filter(img, size, mode=mode)
        npt.assert_allclose(sc, cv)


def test_maximum_filter_1d():
    _test_maximum_filter(1)


def test_maximum_filter():
    _test_maximum_filter(2)


def test_maximum_filter_3d():
    _test_maximum_filter(3)


def test_maximum_filter_output():
    """test array in which to place the output"""
    for D in (1, 2, 3):
        img = np.random.rand(*(10,)*D)
        out = np.zeros_like(img)
        tmp = utilities.maximum_filter(img, (5, 3, 2, 4)[:D], output=out)
        npt.assert_array_equal(out, tmp)


def test_peak_local_max():
    for D in (1, 2, 3):
        img = np.random.rand(*(10,)*D)
        for m in (1, 2, 3, 4):
            npt.assert_array_equal(peak_local_max(img, min_distance=m),
                                   utilities.peak_local_max(img, min_distance=m))


def test_axcov():
    data = np.random.randn(1000)
    maxlag = 5
    C = utilities.axcov(data, maxlag)
    print(C)

    npt.assert_allclose(C, np.concatenate((np.zeros(maxlag), np.array([1]), np.zeros(maxlag))), atol=1)


def test_detrend_df_f_use_fast():
    """use_fast approximates the exact running percentile"""
    np.random.seed(0)
    T = 1250
    spikes = np.zeros(T)
    spikes[100::200] = 50
    C = 100 + np.arange(T) / 100 + np.convolve(spikes, .9**np.arange(50))[:T]
    C = np.stack([C, 2 * C[::-1]])
    YrA = np.random.randn(2, T)
    A = np.kron(np.eye(2), np.full((4, 1), .5))
    b = np.full((8, 1), .5)
    f = 100 + 10 * np.sin(np.arange(T) / 500)[None]
    for detrend_only in (False, True):
        exact, fast = [utilities.detrend_df_f(A, b, C, f, YrA, frames_window=250, use_fast=use_fast,
                                              detrend_only=detrend_only) for use_fast in (False, True)]
        npt.assert_allclose(fast, exact, atol=.05 * exact.max())
