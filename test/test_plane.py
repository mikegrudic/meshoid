"""Tests for the `plane` argument (issue #3): projections along x/y, and Slice with
explicit basis vectors."""

import numpy as np
import pytest
from meshoid import Meshoid

# Must match Slice: plane 'x' -> image axes (y, z), 'y' -> (x, z), sightline last.
AXES = {"x": [1, 2, 0], "y": [0, 2, 1]}
PROJECTIONS = ["SurfaceDensity", "Projection", "ProjectedAverage", "MassWeightedAverage"]


def _data(seed=0, N=3000):
    rng = np.random.default_rng(seed)
    # anisotropic, so a wrong axis choice changes the image
    x = rng.standard_normal((N, 3)) * np.array([1.0, 0.5, 0.25])
    m = rng.uniform(0.5, 1.5, N) / N
    return x, m


@pytest.mark.parametrize("plane", ["x", "y"])
@pytest.mark.parametrize("method", PROJECTIONS)
def test_projection_plane_equals_projecting_permuted_data(method, plane):
    """Projecting along x (or y) equals projecting along z after permuting the coordinates."""
    x, m = _data()
    f = x[:, 0] ** 2 + 1.0
    center = np.array([0.1, -0.2, 0.05])
    kw = dict(size=2.0, res=48)
    got = getattr(Meshoid(x, m=m), method)(f, center=center, plane=plane, **kw)
    ax = AXES[plane]
    want = getattr(Meshoid(x[:, ax], m=m), method)(f, center=center[ax], **kw)
    assert np.allclose(got, want, rtol=1e-9, atol=0, equal_nan=True)
    assert not np.allclose(got, getattr(Meshoid(x, m=m), method)(f, center=center, **kw), equal_nan=True)


def test_projection_plane_periodic_box():
    rng = np.random.default_rng(1)
    x, m = rng.random((3000, 3)), np.full(3000, 1 / 3000)
    x[:, 0] *= 0.3  # anisotropic
    got = Meshoid(x, m=m, boxsize=1.0).SurfaceDensity(m, plane="y", res=32)
    want = Meshoid(x[:, AXES["y"]], m=m, boxsize=1.0).SurfaceDensity(m, res=32)
    assert np.allclose(got, want, rtol=1e-9, atol=0)


def test_projection_rejects_bad_planes():
    x, m = _data()
    M = Meshoid(x, m=m)
    with pytest.raises(ValueError):
        M.SurfaceDensity(m, plane="X")
    with pytest.raises(NotImplementedError):
        M.SurfaceDensity(m, plane=[np.array([0, 1.0, 0]), np.array([0, 0, 1.0])])


def test_slice_basis_vectors_match_named_planes():
    x, m = _data()
    M = Meshoid(x, m=m)
    f, kw = x[:, 0], dict(size=1.0, center=np.zeros(3), res=24)
    for plane in ("x", "y", "z"):
        e1, e2 = np.eye(3)[{"x": [1, 2], "y": [0, 2], "z": [0, 1]}[plane]]
        assert np.array_equal(M.Slice(f, plane=[e1, e2], **kw), M.Slice(f, plane=plane, **kw))


def test_slice_oblique_basis_reconstructs_linear_field():
    """On an oblique plane, an order-1 slice of a linear field must equal the field
    evaluated at center + u*e1 + v*e2."""
    rng = np.random.default_rng(2)
    x = rng.random((20000, 3))
    a = np.array([1.0, -2.0, 3.0])
    M = Meshoid(x, m=np.full(len(x), 1 / len(x)))
    e1 = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    e2 = np.array([-1.0, 1.0, 2.0]) / np.sqrt(6)
    center, size, res = np.full(3, 0.5), 0.4, 16
    s = M.Slice(x @ a, size=size, center=center, res=res, plane=[e1, e2], order=1)
    u = np.linspace(-size / 2, size / 2, res + 1)
    u = (u[1:] + u[:-1]) / 2
    U, V = np.meshgrid(u, u, indexing="ij")
    want = (center + U[..., None] * e1 + V[..., None] * e2) @ a
    assert np.allclose(s, want, rtol=0, atol=1e-8)


def test_slice_rejects_bad_planes():
    x, m = _data()
    M = Meshoid(x, m=m)
    with pytest.raises(ValueError):
        M.Slice(x[:, 0], plane="X")
    with pytest.raises(ValueError):
        M.Slice(x[:, 0], plane=[np.array([1.0, 0, 0]), np.array([1.0, 1.0, 0])])
