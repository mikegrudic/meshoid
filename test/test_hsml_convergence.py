"""Regression tests for issue #12: HsmlIter must terminate, and say so when it
stops short of the requested tolerance."""

import warnings

import numpy as np
import pytest
from scipy.spatial import KDTree
from meshoid.kernel_density import HsmlIter

# Neighbor distances from the issue: a duplicate-laden 3x3x3 lattice block on a
# float32 grid. |n_ngb - 32| bottoms out at ~1e-13, the roundoff of the kernel sum.
_D = 2.0**-8
LATTICE_ROW = np.array([[0.0] + [_D] * 4 + [np.sqrt(2) * _D] * 16 + [np.sqrt(3) * _D] * 27])


def test_roundoff_stall_terminates_and_warns():
    """A tolerance below roundoff must end in a stall warning, not a hang or the iteration cap."""
    h_ref = HsmlIter(LATTICE_ROW, des_ngb=32, error_norm=1e-6)
    with pytest.warns(RuntimeWarning, match="stopped converging") as record:
        h = HsmlIter(LATTICE_ROW, des_ngb=32, error_norm=1e-13)
    assert not any("max_iter" in str(w.message) for w in record)
    assert np.isclose(h[0], h_ref[0], rtol=1e-6, atol=0)


def test_iteration_cap_warns():
    rng = np.random.default_rng(0)
    d, _ = KDTree(rng.random((200, 3))).query(rng.random((200, 3)), 48)
    with pytest.warns(RuntimeWarning, match="hit max_iter=3"):
        HsmlIter(d, des_ngb=32, error_norm=1e-6, max_iter=3)


def test_ordinary_data_is_silent():
    rng = np.random.default_rng(1)
    x = rng.random((2000, 3))
    d, _ = KDTree(x).query(x, 48)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        h = HsmlIter(d, des_ngb=32, error_norm=1e-6)
    assert np.all(np.isfinite(h)) and np.all(h > 0)
