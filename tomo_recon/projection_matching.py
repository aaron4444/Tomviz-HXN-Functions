"""Refine the alignment of a tilt series against its own reconstruction.

Every round reconstructs the series, projects the reconstruction again, and moves each
measured projection onto its reprojection (projection matching). Neighbouring projections
cannot reveal a slow drift; this can, because only a consistent series gives a sharp volume.

Stacks are (tilt, row, column) with rows along the rotation axis. Transforms are 3 x 3 and map
output (column, row) to the original image, as in align_tomography_normalized. The result has
a vertical axis in the middle column: no axis file is needed, center = (columns - 1) / 2.
"""
import numpy as np
from scipy.ndimage import gaussian_filter


def shift_matrix(dx, dy):
    return np.array([[1.0, 0, dx], [0, 1, dy], [0, 0, 1]])


def warp(stack, transforms, order=1, check=None):
    from scipy.ndimage import affine_transform
    out = np.empty(stack.shape, np.float32)
    for k, (p, m) in enumerate(zip(stack, transforms)):
        if check:
            check()
        out[k] = affine_transform(p, m[:2, :2][::-1, ::-1], m[:2, 2][::-1], order=order,
                                  mode='constant', output=np.float32)
    return out


def inside(shape, transforms, valid=None, margin=2.0):
    """Output pixels that were really measured. valid: optional (tilt, row, column) input mask."""
    n, h, w = shape
    yy, xx = np.indices((h, w), float)
    mask = np.empty(shape, bool)
    for k, t in enumerate(transforms):
        x = t[0, 0] * xx + t[0, 1] * yy + t[0, 2]
        y = t[1, 0] * xx + t[1, 1] * yy + t[1, 2]
        mask[k] = (x >= margin) & (x <= w - 1 - margin) & (y >= margin) & (y <= h - 1 - margin)
    if valid is not None:
        mask &= warp(valid.astype(np.float32), transforms) > 0.99
    return mask


def center_of_mass(stack, transforms, mask=None):
    """Move the center of mass of every projection to the middle column: the rotation axis then
    goes through the center of mass of the sample. Only for a sample complete across the axis."""
    a = warp(stack, transforms)
    if mask is not None:
        a = a * mask
    a = np.maximum(a - 0.02 * np.percentile(a, 99, axis=(1, 2))[:, None, None], 0)
    x = np.arange(a.shape[2])
    com = (a.sum(1) * x).sum(1) / a.sum((1, 2))
    return np.stack([t @ shift_matrix(c - (a.shape[2] - 1) / 2, 0) for t, c in zip(transforms, com)])


def upright(transforms, shape, center, tilt_deg, reference_row):
    """Turn and move all projections so that the given axis becomes the middle column."""
    n, h, w = shape
    phi, mx, my = np.deg2rad(tilt_deg), (w - 1) / 2, (h - 1) / 2
    x = center + np.tan(phi) * (my - reference_row)
    c, s = np.cos(phi), np.sin(phi)
    turn = np.array([[c, s, x - c * mx - s * my], [-s, c, my + s * mx - c * my], [0, 0, 1]])
    return np.stack([t @ turn for t in transforms])


def reconstruct(stack, angles, mask, iterations=30, check=None, tv=0.0, on_iteration=None,
                positivity=True, **geometry):
    """Accelerated SIRT, on the GPU. Returns the volume and its projections.

    mask: measured pixels; the others do not count. tv: strength of the 3D total variation
    smoothing after every step, relative to the brightness of the volume."""
    import cupy as cp
    from fuse_tomography import _tv3
    from gpu_projector import GpuTiltedAxisProjector
    projector = GpuTiltedAxisProjector(stack.shape[1:], angles, check=check, **geometry)
    m = cp.asarray(mask, cp.float32)
    data = cp.asarray(stack, cp.float32) * m
    row = cp.maximum(projector.forward(cp.ones(projector.volume_shape, cp.float32)), 1e-2)
    column = cp.maximum(projector.adjoint(m), 1e-2)
    x = cp.zeros(projector.volume_shape, cp.float32)
    y, t = x, 1.0
    low = 0 if positivity else -cp.inf
    # About the value inside the sample: the longest rays over the width of the sample.
    bright = float(np.percentile(stack[mask], 99)) / (stack.shape[2] / 2)
    for k in range(iterations):
        new = cp.maximum(y + projector.adjoint((data - projector.forward(y) * m) / row) / column, low)
        if tv > 0:
            new = cp.maximum(_tv3(cp, new, tv * bright), low)
        t2 = float(1 + (1 + 4 * t * t) ** 0.5) / 2          # not a NumPy number: keeps float32
        y = new + (t - 1) / t2 * (new - x)
        x, t = new, t2
        if on_iteration:
            on_iteration(k + 1, x)
    return x.get(), projector.forward(x).get()


def _move(measured, predicted, mask, sigma, limit):
    """Shift (dx, dy) that brings `measured` onto `predicted`: least squares with a gain."""
    w = gaussian_filter(mask.astype(np.float32), sigma)
    use = (w > 0.98) & mask
    if use.mean() < 0.05:
        return np.zeros(2), False
    smooth = lambda a: gaussian_filter(a * mask, sigma) / np.maximum(w, 1e-3)
    a, b = smooth(measured), smooth(predicted)
    gy, gx = np.gradient(a)
    # b = gain * (a + dx gx + dy gy) + offset
    m = np.stack([gx[use], gy[use], a[use], np.ones(use.sum())], 1).astype(float)
    v, *_ = np.linalg.lstsq(m, b[use].astype(float), rcond=None)
    if v[2] <= 0:
        return np.zeros(2), False
    d = v[:2] / v[2]
    size = np.hypot(*d)
    return (d if size <= limit else d * limit / size), True


def refine(stack, angles, transforms, valid=None, rounds=8, iterations=30, sigma=1.5,
           limit=2.0, tolerance=0.05, check=None, report=print, keep_mass=True):
    """Returns the refined transforms and a history of (misfit, median and largest move)."""
    transforms, history = np.array(transforms, float), []
    for k in range(rounds):
        if check:
            check()
        a = warp(stack, transforms)
        mask = inside(stack.shape, transforms, valid)
        # Equal brightness of all projections, from what is measured in each.
        _, p = reconstruct(a, angles, mask, iterations, check)
        gain = np.array([(q * r * m).sum() / max((q * q * m).sum(), 1e-9) for q, r, m in zip(a, p, mask)])
        a *= (gain / np.exp(np.log(gain).mean()))[:, None, None]
        _, p = reconstruct(a, angles, mask, iterations, check)
        misfit = float(np.linalg.norm((p - a) * mask) / np.linalg.norm(a * mask))
        moves = np.array([_move(q, r, m, sigma, limit)[0] for q, r, m in zip(a, p, mask)])
        moves[:, 1] -= np.median(moves[:, 1])          # a common shift along the axis is free
        transforms = np.stack([t @ shift_matrix(*d) for t, d in zip(transforms, moves)])
        size = np.hypot(*moves.T)
        history.append((misfit, float(np.median(size)), float(size.max())))
        if report:
            report('  round %d: misfit %.4f, moved by %.2f pixels (median), %.2f (largest)'
                   % (k + 1, *history[-1]))
        if np.percentile(size, 90) < tolerance:
            break
    return transforms, history


def locate(image, predicted, transform, search=80, sigma=2.0, least=0.3):
    """Place an image that the sample partly leaves: masked normalized correlation with the
    reprojection. Returns the transform and the correlation; overlap below `least` is ignored."""
    h, w = image.shape
    a = warp(image[None], [np.eye(3) @ transform])[0]
    m = inside((1, h, w), [transform])[0].astype(float)
    a, b = gaussian_filter(a, sigma), gaussian_filter(np.asarray(predicted, float), sigma)
    size = (2 * h, 2 * w)
    f = lambda v: np.fft.rfft2(v, size)
    corr = lambda u, v: np.fft.irfft2(f(u) * np.conj(f(v)), size)       # shift of v onto u
    one = np.ones_like(b)
    n = np.maximum(corr(one, m), 1)
    sb, sbb = corr(b, m), corr(b * b, m)
    sa, saa, sab = corr(one, a * m), corr(one, a * a * m), corr(b, a * m)
    top = sab - sa * sb / n
    value = top / np.sqrt(np.maximum(saa - sa * sa / n, 1e-9) * np.maximum(sbb - sb * sb / n, 1e-9))
    value[n < least * h * w] = -1
    dy, dx = (np.fft.fftfreq(k, 1 / k)[:, None] if i == 0 else np.fft.fftfreq(k, 1 / k)[None]
              for i, k in enumerate(size))
    value[(abs(dy) > search).repeat(size[1], 1) | (abs(dx) > search).repeat(size[0], 0)] = -1
    i, j = np.unravel_index(value.argmax(), value.shape)
    return transform @ shift_matrix(-dx[0, j], -dy[i, 0]), float(value[i, j])
