#!/usr/bin/env python
import h5py
import logging
import numpy as np
import numpy.testing as npt
import os
from caiman.base import movies
from caiman.paths import caiman_datadir


def test_load_iter():
    fname = os.path.join(caiman_datadir(), 'example_movies', 'demoMovie.tif')
    for subindices in (None, slice(100, None, 2)):
        m = movies.load_iter(fname, subindices=subindices)
        S = 0
        while True:
            try:
                S += np.sum(next(m))
            except StopIteration:
                break
        npt.assert_allclose(S, movies.load(fname, subindices=subindices).sum(), rtol=1e-6)


def test_save_hdf5_without_file_name(tmp_path, caplog):
    """ A movie that never came from a file should save without a warning """
    caplog.set_level(logging.WARNING, logger='caiman')
    fname = str(tmp_path / 'movie.hdf5')
    for file_name, n_names in ((None, 0), (['a.tif', None], 1)):
        movies.movie(np.zeros((3, 4, 5), dtype='float32'), file_name=file_name).save(fname)
        with h5py.File(fname, 'r') as f:
            assert len(f['mov'].attrs['file_name']) == n_names
    assert 'No file saved' not in caplog.text


def test_load_keeps_metadata(tmp_path):
    """ The arguments describing the movie should be used for every file format """
    mov = movies.movie(np.random.default_rng(0).random((6, 4, 5), dtype='float32'))
    for extension in ('tif', 'hdf5', 'nwb', 'mmap'):
        fname = mov.save(str(tmp_path / f'movie.{extension}'))
        loaded = movies.load(fname, fr=10, start_time=2, meta_data={'key': 'value'})
        npt.assert_array_equal(loaded, mov)
        assert loaded.fr == 10, extension
        assert loaded.start_time == 2, extension
        assert loaded.meta_data == [{'key': 'value'}], extension
        assert loaded.file_name == [os.path.basename(fname)], extension


def test_to2D_to3D():
    def reference_to2D(mov, order: str):
        return mov.T.reshape((-1, mov.shape[0]), order=order)

    # set up small test movies
    rng = np.random.default_rng()
    T, y, x, z = 10, 6, 4, 2
    movie_3D = movies.movie(rng.random((T, y, x)))
    movie_4D = movies.movie(rng.random((T, y, x, z)))

    for movie in (movie_3D, movie_4D):
        for order in ('F', 'C'):
            shape = movie.shape
            movie_flat = movie.to2DPixelxTime(order=order)
            npt.assert_array_equal(movie_flat, reference_to2D(movie, order))
            movie_from_flat = movie_flat.to3DFromPixelxTime(shape, order)
            npt.assert_array_equal(movie_from_flat, movie)
