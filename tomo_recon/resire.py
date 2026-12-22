"""RESIRE: real space iterative reconstruction (Pham et al., Sci. Rep. 13, 5624, 2023,
doi 10.1038/s41598-023-31124-7), written from the paper for a tilted rotation axis.

Minimizes 1/2 sum_i |A_i(O) - b_i|^2 by gradient descent from an empty object:

    O <- O - t / (n N) * sum_i A_i^T (A_i(O) - b_i),   then positivity and support

with n projections, N voxels along the beam and the normalized step t. The paper
guarantees convergence for t <= 1 and uses t = 2 in its experiments.

A_i is the matched real-space projector of recon_tomo_tv_tilted (linear splatting),
in place of the paper's Fourier-slice or sub-voxel Radon projector. It handles an
axis tilted in the detector plane and pixels outside the measured field of view.
On the GPU the same projector runs as CUDA kernels (gpu_projector), about 10x faster.
"""
import numpy as np

from gpu_projector import GpuTiltedAxisProjector
from recon_tomo_tv_tilted import TiltedAxisProjector, detect_gpu


def largest_eigenvalue(A, weight, iterations=12):
    """Largest eigenvalue of A^T W A. All entries are >= 0, so ones is a good start."""
    xp = A.xp
    v = xp.ones(A.volume_shape, dtype=xp.float32)
    value = 0.0
    for _ in range(iterations):
        v /= xp.sqrt(xp.sum(v * v, dtype=xp.float64)).astype(xp.float32)
        v = A.adjoint(weight * A.forward(v))
        value = float(xp.sqrt(xp.sum(v * v, dtype=xp.float64)))
    return value


def resire(projections, angles, *, n_iter=150, step=2.0, positivity=True,
           support_radius=0.0, output_size=None, use_gpu='auto', rotation_center=None,
           axis_tilt_deg=0.0, axis_reference_row=None, valid_mask=None, check=None,
           on_iteration=None, verbose=True):
    """Reconstruct projections (angle, row, column) into a (row, y, x) volume.

    step            normalized step t; reduced automatically if it would diverge
    support_radius  keep only a cylinder of this fraction of the half width (0 = off)
    check           called during every projection; it may raise to stop
    on_iteration    called as on_iteration(k, volume) after iteration k = 1, 2, ...
    Returns (volume, info); info has the R-factor after each iteration.
    """
    b = np.asarray(projections, dtype=np.float32)
    if b.ndim != 3 or len(b) != len(angles) or not np.isfinite(b).all():
        raise ValueError('Expected finite projections (angle, row, column) matching angles')
    if int(n_iter) < 1 or not step > 0:
        raise ValueError('RESIRE needs at least one iteration and a positive step')
    gpu = detect_gpu() if use_gpu == 'auto' else bool(use_gpu)
    if gpu and not detect_gpu():
        raise RuntimeError('GPU requested but CuPy/CUDA is unavailable')
    projector = GpuTiltedAxisProjector if gpu else TiltedAxisProjector
    A = projector(b.shape[1:], angles, output_size, rotation_center,
                  axis_tilt_deg, axis_reference_row, check=check)
    xp = A.xp
    weight = A.forward(xp.ones(A.volume_shape, dtype=xp.float32)) > 1e-6
    if valid_mask is not None:
        weight &= xp.asarray(np.asarray(valid_mask, dtype=bool))
    if not bool(xp.any(weight)):
        raise ValueError('No valid detector rays overlap the reconstruction volume')
    weight = weight.astype(xp.float32)
    b = xp.asarray(b) * weight
    size = xp.maximum(xp.sum(xp.abs(b), axis=(1, 2)), 1e-12)

    s = float(step) / (len(b) * A.n)
    limit = 1.9 / largest_eigenvalue(A, weight)         # gradient descent needs s < 2 / L
    if s > limit:
        if verbose:
            print('  step t = %g would diverge here; using t = %.3g'
                  % (step, limit * len(b) * A.n), flush=True)
        s = limit
    support = None
    if support_radius > 0:
        r = np.hypot(*(np.indices((A.n, A.n)) - (A.n - 1) / 2))
        support = xp.asarray(r <= support_radius * A.n / 2)

    def residual_of(volume):
        residual = weight * A.forward(volume) - b
        return residual, float(xp.mean(xp.sum(xp.abs(residual), axis=(1, 2)) / size))

    volume = xp.zeros(A.volume_shape, dtype=xp.float32)
    residual, history = -b, []
    for k in range(1, int(n_iter) + 1):
        volume -= s * A.adjoint(residual)
        if positivity:
            xp.maximum(volume, 0, out=volume)
        if support is not None:
            volume *= support
        residual, r_factor = residual_of(volume)
        history.append(r_factor)
        if verbose and (k % 10 == 0 or k in (1, int(n_iter))):
            print('  RESIRE %4d/%d: R-factor %.4f' % (k, n_iter, r_factor), flush=True)
        if on_iteration is not None:
            on_iteration(k, volume)
    return (xp.asnumpy(volume) if gpu else volume,
            dict(r_factor=history, step=s * len(b) * A.n, used_gpu=gpu))
