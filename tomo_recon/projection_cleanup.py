"""Clean a tilt series before and after alignment: phase background, cut-off tilts, intensity.

Arrays are (along the rotation axis, across it, tilt), as Tomviz stores a series whose
rotation axis is array x.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, median_filter


def flatten_phase(stack, smooth_along=6.0, smooth_across=2.0, clip=True):
    """Phase relative to the air on both sides of the sample.

    Ptychography gives the phase up to an offset and a slope, and it sags next to large
    objects. In every line across the axis the lowest point on either side of the sample is
    taken as air, the straight line between them is subtracted, and what lies outside is 0.
    Returns the new stack and the two borders (2, along, tilt)."""
    out = np.zeros(stack.shape, np.float32)
    n, m, count = stack.shape
    borders = np.zeros((2, n, count), np.float32)
    y = np.arange(m, dtype=np.float32)
    for k in range(count):
        p = np.nan_to_num(np.asarray(stack[:, :, k], np.float32))
        used = p != 0                                  # exact zeros: outside the scan
        lines = used.mean(1) > 0.3
        if not lines.any():
            continue
        weight = gaussian_filter(used.astype(np.float32), (smooth_along, smooth_across))
        s = gaussian_filter(p * used, (smooth_along, smooth_across)) / np.maximum(weight, 1e-3)
        inside = used & (y >= 3) & (y < m - 3)
        s = np.where(inside, s, np.inf)
        good = np.where(inside & lines[:, None], s, np.nan)
        level = np.nanpercentile(good, 60)
        heavy = np.where(np.isfinite(good) & (good > level), good - level, 0)
        total = heavy.sum(1)
        middle = np.divide((heavy * y).sum(1), total, out=np.full(n, np.nan), where=total > 0)
        middle = np.where(np.isfinite(middle), middle, np.nanmedian(middle))
        left = np.where(y[None] < middle[:, None], s, np.inf)
        right = np.where(y[None] >= middle[:, None], s, np.inf)
        # The border: the first point from the sample outwards that is nearly as low as the
        # lowest. The lowest itself can be far away where the air is flat.
        top = np.nanmax(np.where(np.isfinite(s), s, np.nan), 1, initial=-np.inf)
        near = lambda side: side <= side.min(1)[:, None] + 0.07 * np.maximum(top - side.min(1), 0)[:, None]
        with np.errstate(invalid='ignore'):
            a, b = near(left), near(right)
        e0, e1 = m - 1 - a[:, ::-1].argmax(1), b.argmax(1)
        ok = np.isfinite(left.min(1)) & np.isfinite(right.min(1)) & lines
        if not ok.any():
            continue
        rows = np.arange(n)
        fill = lambda v: np.interp(rows, rows[ok], np.asarray(v, float)[ok])
        size = 2 * int(2 * smooth_along) + 1
        clean = lambda v: gaussian_filter1d(median_filter(fill(v), size, mode='nearest'), smooth_along / 2)
        l0, l1 = clean(np.where(ok, s[rows, e0], 0)), clean(np.where(ok, s[rows, e1], 0))
        e0, e1 = clean(e0), clean(e1)
        slope = (l1 - l0) / np.maximum(e1 - e0, 1)
        flat = p - (l0[:, None] + slope[:, None] * (y[None] - e0[:, None]))
        flat[(y[None] < e0[:, None]) | (y[None] > e1[:, None]) | ~used] = 0
        out[:, :, k] = np.maximum(flat, 0) if clip else flat
        borders[:, :, k] = e0, e1
    return out, borders


def cut_off(stack, limit=0.15, width=3):
    """For every tilt, the signal at the borders across the axis relative to the sample's
    (99th percentile), and whether it is above the limit: the sample leaves the scan there."""
    peak = np.percentile(stack, 99, axis=(0, 1))
    edge = np.maximum(stack[:, :width].mean((0, 1)), stack[:, -width:].mean((0, 1)))
    share = edge / np.maximum(peak, 1e-12)
    return share, share > limit


def intensity_factors(stack, margin=0.1):
    """Factor for every tilt that makes the signal of each line across the axis constant.

    A sample turning about the axis keeps the total of every such line, also when it leaves
    the image along the axis, where the total of the frame is no measure. Returns the factors
    and the remaining variation of the line totals, before and after."""
    n = stack.shape[0]
    a = max(1, int(margin * n))
    lines = np.asarray(stack[a:-a].sum(1), float)
    use = np.median(lines, 1) > 0.2 * np.median(lines, 1).max()
    lines = lines[use]
    factor = np.ones(lines.shape[1])
    for _ in range(20):
        reference = np.median(lines * factor, 1)
        factor = 1 / np.maximum(np.median(lines / reference[:, None], 0), 1e-6)
    factor /= np.exp(np.log(factor).mean())
    spread = lambda v: float(np.median(v.std(1) / v.mean(1)))
    return factor, spread(lines), spread(lines * factor)
