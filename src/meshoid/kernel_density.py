import warnings
from numba import vectorize, float32, float64, njit, jit, prange, cfunc
import numpy as np
from scipy.integrate import quad
from .periodic import nearest_image


@cfunc("float64(float64)", fastmath=True)
def kernel(q):
    """Cubic-spline kernel function"""
    if q <= 0.5:
        return 1 - 6 * q**2 + 6 * q**3
    elif q <= 1.0:
        return 2 * (1 - q) ** 3
    else:
        return 0


kernel_norm = {dim: 1.0 / quad(lambda x: kernel(x) * np.pi * (2 * x) ** (dim - 1), 0, 1)[0] for dim in range(1, 4)}
kernel_norm[1] *= 0.5


@jit(fastmath=True, cache=True)
def dkernel(dx, h):
    """Spatial derivative of cubic spline kernel function"""
    dim = dx.shape[-1]
    r = 0
    for k in range(dim):
        r += dx[k] * dx[k]
    r = np.sqrt(r)
    q = r / h
    if q == 0 or q >= 1:
        return np.zeros(dim)
    # chain rule: dk/dx = dk/dq dq/dr dr/dx
    if q <= 0.5:
        dk = -12 * q + 18 * q**2
    elif q <= 1.0:
        dk = -6 * (1 - q) ** 2
    dk /= h
    result = np.empty(dim)
    for k in range(dim):
        result[k] = -dk * dx[k] / r
    return result


@njit(parallel=True, fastmath=True, cache=True)
def dkernel_ngb_sum(x, h, ngb, boxsize):
    """Neighbor sum of spatial derivative of cubic spline kernel function"""
    N, dim = x.shape
    result = np.zeros_like(x)
    for i in prange(N):
        dx = np.empty(dim)
        x0, h0 = x[i], h[i]
        for n in ngb[i]:
            for k in range(dim):
                dx[k] = x[n, k] - x0[k]
                if boxsize is not None:
                    dx[k] = nearest_image(dx[k], boxsize)
            dk = dkernel(dx, h0)
            for k in range(dim):
                result[i, k] += dk[k]
    return result


# @njit(parallel=True, fastmath=True)
# def kernel_gradient(f, x, h, ngb, boxsize):
#     """SPH-style kernel gradient estimator"""
#     N, dim = x.shape
#     result = np.zeros_like(x)
#     for i in prange(N):
#         dx = np.empty(dim)
#         x0, h0 = x[i], h[i]
#         for n in ngb[i]:
#             for k in range(dim):
#                 dx[k] = x[n, k] - x0[k]
#                 if boxsize is not None:
#                     dx[k] = nearest_image(dx[k], boxsize)
#             dk = dkernel(dx, h0)
#             k = kernel()
#             for k in range(dim):
#                 result[i, k] += f[n] * dk[k]
#     return result


_HSML_CONVERGED, _HSML_STALLED, _HSML_MAXITER = 0, 1, 2


def HsmlIter(neighbor_dists, des_ngb, dim=3, error_norm=1e-6, max_iter=200):
    """
    Performs the iteration to get smoothing lengths, according to Eq. 26 in Hopkins 2015 MNRAS 450.

    Arguments
    ---------
    neighbor_dists: (N, Nngb) array of distances from particles to their Nngb nearest neighbors

    Keyword arguments
    -----------------
    dim - Dimensionality (default: 3)
    error_norm - Tolerance in the particle number density to stop iterating at (default: 1e-6)
    max_iter - Maximum bisection steps per particle (default: 200)

    A particle stops early, with a RuntimeWarning, if the bisection stops converging
    (typically error_norm below the roundoff of the kernel sum) or hits max_iter.
    Such particles get the last iterate.
    """
    hsml, status, residual = _hsml_iter(neighbor_dists, des_ngb, dim, error_norm, max_iter)
    for code, what in (
        (_HSML_STALLED, "stopped converging (bisection bracket no longer shrinking)"),
        (_HSML_MAXITER, f"hit max_iter={max_iter}"),
    ):
        bad = np.flatnonzero(status == code)
        if bad.size:
            warnings.warn(
                f"HsmlIter: {bad.size} of {len(hsml)} particles {what} before reaching "
                f"error_norm={error_norm:g}; worst |n_ngb - des_ngb| = {np.max(residual[bad]):.3g}, "
                f"first indices {bad[:10].tolist()}. Returning the last iterate for these.",
                RuntimeWarning,
                stacklevel=2,
            )
    return hsml


@jit(fastmath=True, parallel=True)
def _hsml_iter(neighbor_dists, des_ngb, dim, error_norm, max_iter):
    """Bisection core of HsmlIter; returns (hsml, status, residual) per particle."""
    if dim == 3:
        norm = 32.0 / 3
    elif dim == 2:
        norm = 40.0 / 7
    else:
        norm = 8.0 / 3
    N, num_ngb = neighbor_dists.shape
    hsml = np.zeros(N)
    status = np.zeros(N, dtype=np.int8)
    residual = np.zeros(N)
    bound_coeff = 1.0 / (1 - (2 * norm) ** (-1.0 / 3))
    for i in prange(N):
        # Count exactly-coincident neighbors (zero distance, incl. the particle
        # itself). As h -> 0+ only these survive the kernel sum, contributing
        # norm * n_coincident to the effective neighbor number. If that already
        # meets/exceeds des_ngb the root-find has no positive solution and would
        # collapse h to zero (giving infinite density downstream). Coincident
        # points don't make the smoothing length ill-defined, though: fall back
        # to the radius that geometrically encloses des_ngb neighbors, reaching
        # past the coincident block to the nearest distinct neighbor if needed.
        n_coincident = 0
        for j in range(num_ngb):
            if neighbor_dists[i, j] > 0:
                break
            n_coincident += 1
        if norm * n_coincident >= des_ngb:
            idx = des_ngb - 1
            if n_coincident > idx:
                idx = n_coincident
            if idx > num_ngb - 1:
                idx = num_ngb - 1
            hsml[i] = neighbor_dists[i, idx]
            continue

        upper = neighbor_dists[i, des_ngb - 1] * bound_coeff
        lower = neighbor_dists[i, 1]
        h = (upper + lower) / 2
        error = np.inf
        status[i] = _HSML_MAXITER
        for _ in range(max_iter):
            width = upper - lower
            h = (upper + lower) / 2
            n_ngb = 0.0
            for j in range(num_ngb):
                q = neighbor_dists[i, j] / h
                n_ngb += kernel(q)
            n_ngb *= norm
            if n_ngb > des_ngb:
                upper = h
            else:
                lower = h
            error = np.fabs(n_ngb - des_ngb)
            if error <= error_norm:
                status[i] = _HSML_CONVERGED
                break
            # Bisection halves the bracket each step. Once upper and lower are adjacent floats
            # the midpoint rounds onto an endpoint and h repeats forever, with the residual
            # stuck at the roundoff of the kernel sum.
            if upper - lower >= 0.75 * width:
                status[i] = _HSML_STALLED
                break
        hsml[i] = h
        residual[i] = error
    return hsml, status, residual


@njit(fastmath=True, error_model="numpy", cache=True)
def kernel2d(q):
    """Returns the normalized 2D spline kernel evaluated at radius q"""
    if q <= 0.5:
        kernel = 1 - 6 * q * q * (1 - q)
    elif q <= 1.0:
        a = 1 - q
        kernel = 2 * a * a * a
    else:
        return 0.0
    return kernel * 1.8189136353359467


@njit(fastmath=True, error_model="numpy", cache=True)
def kernel3d(q):
    """Returns the normalized 3D spline kernel evaluated at radius q"""
    if q <= 0.5:
        kernel = 1 - 6 * q * q * (1 - q)
    elif q <= 1.0:
        a = 1 - q
        kernel = 2 * a * a * a
    else:
        return 0.0
    return kernel * 2.546479089470325


@vectorize([float32(float32), float64(float64)], cache=True)
def Kernel_v(q):
    """
    Un-normalized cubic-spline kernel function

    Arguments:
        q - array containing radii at which to evaluate the kernel,
        scaled to the kernel support radius (between 0 and 1)
    """
    if q <= 0.5:
        return 1 - 6 * q**2 + 6 * q**3
    elif q <= 1.0:
        return 2 * (1 - q) ** 3
    else:
        return 0.0
