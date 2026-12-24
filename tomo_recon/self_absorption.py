"""Correct soft X-ray maps for absorption inside the sample, on the way to the detector.

The fluorescence detector looks across the beam, perpendicular to the rotation axis, so the
X-rays of a voxel cross the part of the sample on that side. The absorber (for example gold,
from a line that is hardly absorbed) is taken from its own reconstruction. For every tilt the
fraction that escapes is computed, weighted along the beam like the absorber, and the
projection is divided by it: exact if the element is distributed like the absorber along the
beam, an approximation otherwise.
"""
import numpy as np


def escape(volume, angles, strengths, side=1, check=None):
    """Escaping fraction (strengths, tilt, row, column) for absorption strengths per unit of the
    volume and pixel. volume: (row, y, x); side: +1 or -1, the end of the columns that faces
    the detector. Geometry as in gpu_projector, axis in the middle."""
    import cupy as cp
    from cupyx.scipy.ndimage import map_coordinates
    v = cp.asarray(volume, cp.float32)
    rows, n = v.shape[0], v.shape[1]
    c = (n - 1) / 2
    beam, u = cp.meshgrid(cp.arange(n) - c, cp.arange(n) - c, indexing='ij')
    out = np.ones((len(strengths), len(angles), rows, n), np.float32)
    row = cp.broadcast_to(cp.arange(rows)[:, None, None], (rows, n, n))
    for k, theta in enumerate(np.deg2rad(np.asarray(angles, float))):
        if check:
            check()
        x, y = np.cos(theta) * u - np.sin(theta) * beam, np.sin(theta) * u + np.cos(theta) * beam
        where = cp.stack([row, cp.broadcast_to(y + c, row.shape), cp.broadcast_to(x + c, row.shape)])
        turned = map_coordinates(v, where, order=1)                      # (row, beam, column)
        path = cp.cumsum(turned[:, :, ::-side], axis=2)[:, :, ::-side] - 0.5 * turned
        total = turned.sum(1)
        for i, strength in enumerate(strengths):
            left = (turned * cp.exp(-strength * path)).sum(1)
            out[i, k] = cp.where(total > 1e-3 * total.max(), left / cp.maximum(total, 1e-9), 1).get()
    return out


def fit(measured, absorber, angles, mask, side=0, strength=0.0, iterations=25, check=None,
        report=print):
    """Correct `measured` (tilt, row, column) with the reconstruction of `absorber`.

    side: +1 or -1 as in escape(), 0 to find it; strength: absorption exponent over the thickest
    absorber, 0 to fit it. The right correction makes the projections agree better with one
    volume. Returns the corrected stack, the escaping fraction, side and strength."""
    from projection_matching import reconstruct
    unit = float(np.percentile(absorber[mask], 99))
    if unit <= 0:
        raise ValueError('The absorber is empty')
    volume, _ = reconstruct(absorber, angles, mask, iterations, check)
    every = max(1, len(angles) // 60)
    use = slice(None, None, every)

    def misfit(e):
        q = measured[use] / np.maximum(e[use], 0.05)
        _, p = reconstruct(q, angles[use], mask[use], iterations, check)
        return float(np.linalg.norm((p - q) * mask[use]) / np.linalg.norm(q * mask[use]))

    if side == 0 or strength <= 0:
        grid = np.array([0.15, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.6])
        base = misfit(np.ones_like(measured))
        found = {}
        for s in ([side] if side else [1, -1]):
            errors = np.array([misfit(e) for e in escape(volume, angles, grid / unit, s, check)])
            k = int(errors.argmin())
            best = float(grid[k])
            if 0 < k < len(grid) - 1:
                p = np.polyfit(grid[k - 1:k + 2], errors[k - 1:k + 2], 2)
                best = float(-p[1] / 2 / p[0]) if p[0] > 0 else best
            found[s] = (float(errors[k]), best)
        side = min(found, key=lambda s: found[s][0])
        error, best = found[side]
        report('  detector at the %s of the image; misfit %.4f without correction, %.4f with '
               'strength %.2f' % ('end' if side > 0 else 'start', base, error, best))
        if error > base * 0.998:
            raise ValueError('No self-absorption could be measured in this map (misfit %.4f '
                             'without and %.4f with a correction). Fit a stronger line, and '
                             'enter its strength and side here.' % (base, error))
        strength = best if strength <= 0 else strength
    e = escape(volume, angles, [strength / unit], side, check)[0]
    return measured / np.maximum(e, 0.05), e, side, strength
