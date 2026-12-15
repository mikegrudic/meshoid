"""Regression tests for issue #6: grid deposition on non-periodic data with a
list-valued center, and error propagation out of the deposition threads."""

import numpy as np
import pytest
from meshoid import Meshoid
from meshoid.grid_deposition import GridDensity, _run_parallel_splatting


def _mesh(seed=0, N=3000):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((N, 3))
    m = np.full(N, 1.0 / N)
    return Meshoid(x, m=m), x, m


def test_issue6_deposit_to_grid_list_center():
    """The literal repro from the issue: non-periodic data, center given as a list."""
    M, x, m = _mesh()
    g = M.DepositToGrid(m, size=1.0, center=[0, 0, 0], res=32)
    assert np.all(np.isfinite(g))
    assert np.array_equal(g, M.DepositToGrid(m, size=1.0, center=np.zeros(3), res=32))


@pytest.mark.parametrize("method", ["SurfaceDensity", "Projection", "ProjectedAverage", "MassWeightedAverage"])
def test_projections_accept_list_center(method):
    M, x, m = _mesh()
    f = np.ones_like(m)
    a = getattr(M, method)(f, size=1.0, center=[0, 0, 0], res=32)
    b = getattr(M, method)(f, size=1.0, center=np.zeros(3), res=32)
    assert np.array_equal(a, b, equal_nan=True)


def test_serial_path_accepts_list_center():
    M, x, m = _mesh()
    h = M.SmoothingLength()
    a = GridDensity(m, x, h, (0, 0, 0), 1.0, res=16, parallel=False)
    b = GridDensity(m, x, h, np.zeros(3), 1.0, res=16, parallel=False)
    assert np.array_equal(a, b)


def test_worker_exception_reaches_the_caller():
    """A failing deposition thread must raise its own error in the caller, not a
    downstream error from summing a missing result."""

    def failing_core(*args):
        raise ValueError("deposition core failed")

    x = np.zeros((10, 3))
    with pytest.raises(ValueError, match="deposition core failed"):
        _run_parallel_splatting(failing_core, np.ones(10), x, np.ones(10), np.zeros(3), 1.0, 8, -1.0)
