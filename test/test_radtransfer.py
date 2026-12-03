"""radtransfer: the observer is at +z, whatever the number of threads."""

import numba
import numpy as np
import pytest
from meshoid.radiation import radtransfer


def emitter_and_screen(z_screen, n=4000, seed=0):
    """Optically thin emitters near z = 0 and an absorbing screen of optical depth 5 at z_screen"""
    rng = np.random.default_rng(seed)
    x = np.r_[np.c_[rng.uniform(-0.3, 0.3, (n, 2)), rng.uniform(-0.05, 0.05, n)],
              np.c_[rng.uniform(-0.5, 0.5, (n, 2)), z_screen + rng.uniform(-0.05, 0.05, n)]]
    m = np.r_[np.full(n, 1e-6 / n), np.full(n, 1.0 / n)]
    j = np.r_[np.full((n, 1), 1e6), np.zeros((n, 1))]
    kappa = np.r_[np.full((n, 1), 1e-6), np.full((n, 1), 5.0)]
    return j, m, kappa, x, np.full(2 * n, 0.08)


@pytest.mark.parametrize("threads", [1, 4])
def test_screen_absorbs_only_in_front(threads):
    before = numba.get_num_threads()
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    try:
        flux = {z: radtransfer(*emitter_and_screen(z), 32, 1.0).sum() for z in (0.4, -0.4)}
    finally:
        numba.set_num_threads(before)
    assert flux[0.4] < 0.05 * flux[-0.4]
