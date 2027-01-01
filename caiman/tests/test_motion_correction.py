#!/usr/bin/env python

import cv2
import numpy.testing as npt
import numpy as np
from scipy.fft import fft2
from scipy.ndimage import gaussian_filter
from skimage.data import lfw_subset
import caiman as cm
from caiman.motion_correction import _dft2, apply_shifts_dft, compute_template_freqs, MotionCorrect, motion_correct_iteration, motion_correct_iteration_fast, register_translation, register_translation_3d, tile_and_correct, tile_and_correct_3d


def gen_frame_n_templ(true_shifts=np.array([2, 4])):
    if len(true_shifts) == 2:
        img = lfw_subset()[25].astype(np.float32)
        templ = img[4:20, 4:24]
        frame = img[4-true_shifts[0]:20-true_shifts[0], 4-true_shifts[1]:24-true_shifts[1]]
        nans = np.ones((16, 20), dtype=bool)
        nans[:-true_shifts[0], :-true_shifts[1]] = False
    elif len(true_shifts) == 3:
        img = lfw_subset()[np.array([0, 10, 25, 40, 50])].transpose(1, 2, 0)
        templ = img[4:20, 4:24, 1:5]
        frame = img[4-true_shifts[0]:20-true_shifts[0],
                    4-true_shifts[1]:24-true_shifts[1],
                    1-true_shifts[2]:5-true_shifts[2]]
        nans = np.ones((16, 20, 4), dtype=bool)
        nans[:-true_shifts[0], :-true_shifts[1], :-true_shifts[2]] = False
    return frame, templ, nans


def _test_register_n_apply(D):
    true_shifts = np.array([2, 4, 1])[:D]
    frame, templ, nans = gen_frame_n_templ(true_shifts)
    reg = register_translation if D == 2 else register_translation_3d
    shifts, src_freq, phasediff = reg(frame, templ)
    npt.assert_allclose(shifts, true_shifts)
    frame_cor = apply_shifts_dft(src_freq, -shifts, phasediff, is_freq=True, border_nan=True)
    npt.assert_array_equal(np.isnan(frame_cor), nans)
    npt.assert_allclose(frame_cor[~nans], templ[~nans], 1e-5)


def test_register_n_apply():
    _test_register_n_apply(2)


def test_register_n_apply_3d():
    _test_register_n_apply(3)


def test_dft2_matches_numpy():
    # _dft2 reinterprets OpenCV's two-channel output as complex; check it against numpy's FFT
    rng = np.random.default_rng(0)
    for dtype in (np.float32, np.float64):
        img = rng.random((24, 31)).astype(dtype)
        freq = _dft2(img)
        assert freq.dtype == np.complex128
        assert freq.shape == img.shape
        npt.assert_allclose(freq, np.fft.fft2(img.astype(np.float64)) / img.size, atol=1e-6)


def test_register_translation_fourier_precision():
    # A low-contrast peak can move if the inverse DFT promotes complex64 to complex128.
    template = np.ones((32, 32), dtype=np.float32)
    template[0, 0] = 1.01
    source = fft2(np.roll(template, (2, 4), axis=(0, 1)))
    target = fft2(template)

    # Use the original two-channel OpenCV calculation as the reference.
    product = source * target.conj()
    channels = np.dstack((product.real, product.imag))
    corr = cv2.dft(channels, flags=cv2.DFT_INVERSE | cv2.DFT_SCALE)
    corr = corr[:, :, 0] + 1j * corr[:, :, 1]
    peak = np.unravel_index(np.abs(corr).argmax(), corr.shape)
    shifts, _, phase = register_translation(source, target, space="fourier")
    npt.assert_array_equal(shifts, peak)
    assert phase.dtype == np.float32


def test_register_translation_negative_real_peak():
    # Patch phases are interpolated, so -pi and +pi cannot be used interchangeably.
    patch = np.ones((16, 16), dtype=np.float64)
    _, _, phase = register_translation(patch, -patch, upsample_factor=1)
    assert phase == np.pi


def test_register_translation_precomputed_target():
    # passing the DFT of the target must give exactly the same result as computing it inside
    true_shifts = np.array([2, 4])
    frame, templ, _ = gen_frame_n_templ(true_shifts)
    frame, templ = frame.astype(np.float64), templ.astype(np.float64)
    for upsample_factor in (1, 10):
        shifts, src_freq, phasediff = register_translation(frame, templ, upsample_factor=upsample_factor)
        shifts2, src_freq2, phasediff2 = register_translation(frame, templ, upsample_factor=upsample_factor,
                                                              target_freq=_dft2(templ))
        npt.assert_array_equal(shifts, shifts2)
        npt.assert_array_equal(src_freq, src_freq2)
        assert phasediff == phasediff2
        npt.assert_allclose(shifts, true_shifts, atol=.5)


def test_tile_and_correct_template_freqs():
    # tile_and_correct must return the same frame and shifts when given precomputed template DFTs
    rng = np.random.default_rng(0)
    templ = gaussian_filter(rng.random((96, 80)), 2).astype(np.float32) * 100
    frame = np.roll(templ, (2, -1), (0, 1)) + rng.normal(0, .01, templ.shape).astype(np.float32)
    add_to_movie = 5
    for kwargs in (dict(strides=None, overlaps=None, max_deviation_rigid=0),
                   dict(strides=(32, 32), overlaps=(16, 16), max_deviation_rigid=3),
                   dict(strides=(32, 32), overlaps=(16, 16), max_deviation_rigid=3, gSig_filt=(3, 3))):
        kwargs.update(max_shifts=(6, 6), add_to_movie=add_to_movie, shifts_opencv=True)
        template_freqs = compute_template_freqs(templ, kwargs['strides'], kwargs['overlaps'],
                                                add_to_movie=add_to_movie,
                                                max_deviation_rigid=kwargs['max_deviation_rigid'])
        assert (template_freqs[1] is None) == (kwargs['max_deviation_rigid'] == 0)
        out = tile_and_correct(frame, templ, **kwargs)
        out_freqs = tile_and_correct(frame, templ, template_freqs=template_freqs, **kwargs)
        npt.assert_array_equal(out[0], out_freqs[0])
        npt.assert_array_equal(np.ravel(out[1]), np.ravel(out_freqs[1]))


def _test_tile_and_correct(D):
    true_shifts = np.array([2, 4, 1])[:D]
    frame, templ, _ = gen_frame_n_templ(true_shifts)
    tac = tile_and_correct if D == 2 else tile_and_correct_3d
    frame_cor, shifts = tac(frame, templ, None, None, (4,)*D, max_deviation_rigid=0)[:2]
    npt.assert_allclose(shifts, -true_shifts, .2)
    nans = np.isnan(frame_cor)
    npt.assert_allclose(np.corrcoef(frame_cor[~nans].ravel(), templ[~nans].ravel())[0, 1], 1, .06)


def test_tile_and_correct():
    _test_tile_and_correct(2)


def test_tile_and_correct_3d():
    _test_tile_and_correct(3)


def _test_iteration(fast):
    true_shifts = np.array([2, 4])
    frame, templ, nans = gen_frame_n_templ(true_shifts)
    if fast:
        frame_cor, shifts = motion_correct_iteration_fast(frame, templ, 4, 4)
    else:
        frame_cor, _, shifts, _ = motion_correct_iteration(frame, templ, 1, 4, 4)
    npt.assert_allclose(shifts, -true_shifts)
    npt.assert_allclose(np.corrcoef(frame_cor[~nans].ravel(), templ[~nans].ravel())[0, 1], 1)


def test_motion_correct_iteration():
    _test_iteration(False)


def test_motion_correct_iteration_fast():
    _test_iteration(True)


def gen_data(D=2, noise=.01, T=300, framerate=30, firerate=2., motion=True):
    N = 4                                                      # number of neurons
    dims = [(40, 50), (12, 14, 16)][D - 2]                     # size of image
    sig = (2, 2, 2)[:D]                                        # neurons size
    bkgrd = 1                                                  # fluorescence baseline
    gamma = .9                                                 # calcium decay time constant
    np.random.seed(5)
    centers = np.asarray([[np.random.randint(4, x - 4) for x in dims] for i in range(N)])

    S = np.random.rand(N, T) < firerate / float(framerate)
    S[:, 0] = 0
    C = S.astype(np.float32)
    for i in range(1, T):
        C[:, i] += gamma * C[:, i - 1]

    if motion:
        sig_m = np.array(sig)
        shifts = -np.transpose([np.convolve(np.random.randn(T-10),
                                            np.ones(11)/11*s) for s in sig_m])
    else:
        sig_m = np.zeros(D, dtype=int)
        shifts = None

    A = np.zeros(tuple(np.array(dims) + sig_m * 4) + (N,), dtype=np.float32)
    for i in range(N):
        A[tuple(centers[i] + sig_m*2) + (i,)] = 1.
    A = gaussian_filter(A, sig + (0,))
    A /= np.sqrt(np.sum(A.reshape((-1, N), order='F')**2, 0))

    Yr = A.reshape((-1, N), order='F').dot(C)
    Yr += noise * np.random.randn(*Yr.shape)
    Y = bkgrd + Yr.T.reshape((-1,) + tuple(np.array(dims) + sig_m * 4), order='F')
    if motion:
        Y = np.array([cm.motion_correction.apply_shifts_dft(
            img, sh, 0, is_freq=False, border_nan='copy')
            for img, sh in zip(Y, -shifts)], dtype=np.float32)
        for d in range(D):
            Y = np.take(Y, range(2*sig_m[d], Y.shape[d+1]-2*sig_m[d]), d+1)
            A = np.take(A, range(2*sig_m[d], A.shape[d]-2*sig_m[d]), d)
    return Y, C, S, A.reshape((-1, N), order='F'), centers, dims, shifts


def _test_motion_correct_rigid(D):
    Y, C, S, A, centers, dims, shifts = gen_data(D)
    fname = cm.movie(Y).save('testMovie.tif')
    params_dict = {
                   'motion': {
                             'border_nan': True,
                             'is3D': D == 3,
                             'max_shifts': (4, 4), # maximum allowed rigid shifts (in pixels)
                             'pw_rigid': False,    # flag for performing non-rigid motion correction
                             }   
                  }
    opts = cm.source_extraction.cnmf.params.CNMFParams(params_dict=params_dict)
    mc = MotionCorrect(fname, dview=None, **opts.get_group('motion'))
    mc.motion_correct(save_movie=True)
    npt.assert_(np.corrcoef(shifts.T, np.transpose(mc.shifts_rig))[:D, D:].diagonal().mean() > .8)
    Y_cor = cm.load(mc.mmap_file, is3D=(D == 3))
    nans = np.isnan(Y_cor)
    npt.assert_(np.corrcoef(Y_cor[~nans], Y[~nans])[0, 1] > .8)


def test_motion_correct_rigid():
    _test_motion_correct_rigid(2)


def test_motion_correct_rigid_3d():
    _test_motion_correct_rigid(3)


def _test_apply_shifts_movie_memmap(D):
    Y, _, _, _, _, _, shifts = gen_data(D, T=20)
    fname = cm.movie(Y).save('testMovie.tif')
    mc = MotionCorrect(fname, is3D=(D == 3))
    mc.shifts_rig = list(shifts)
    Y_cor = np.asarray(mc.apply_shifts_movie(fname), dtype=np.float32)
    npt.assert_equal(Y_cor.shape, Y.shape)
    for order in ('F', 'C'):
        fname_mmap = mc.apply_shifts_movie(fname, save_memmap=True, order=order)
        npt.assert_equal(cm.load_memmap(fname_mmap)[1], Y.shape[1:])
        npt.assert_array_equal(cm.load(fname_mmap), Y_cor)


def test_apply_shifts_movie_memmap():
    _test_apply_shifts_movie_memmap(2)


def test_apply_shifts_movie_memmap_3d():
    _test_apply_shifts_movie_memmap(3)
