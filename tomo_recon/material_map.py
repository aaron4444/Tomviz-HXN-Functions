"""Which material is where: XRF tells the materials apart, phase gives the sharper border.

The main metal is grown from sure places (bright in XRF and in phase) and sure background
until the two meet at an edge of the phase. The other elements are thresholded in their own
maps, which must be free of copies of the main metal (see element_overlap.py).
"""
import re

import numpy as np
from scipy import ndimage as ndi


def onto(v, spacing, shape, to, shift=(0, 0, 0)):
    """v on the grid of another volume with the same center. shift in the unit of the voxels."""
    zoom = [t / s for s, t in zip(spacing, to)]
    offset = [(n - 1) / 2 + (q - (m - 1) / 2 * t) / s
              for n, m, s, t, q in zip(v.shape, shape, spacing, to, shift)]
    return ndi.affine_transform(v, zoom, offset, shape, np.float32, order=1, mode='constant')


def edges(v, sigma=1.2, field=0.79):
    g = ndi.gaussian_gradient_magnitude(v, sigma)
    return (g - g.mean()) * circle(v.shape, field)


def circle(shape, share):
    """The round field of a tomogram; the rotation axis is the first axis."""
    b, c = [(np.arange(n) - (n - 1) / 2) / (n / 2) for n in shape[1:]]
    return np.hypot(b[:, None], c[None]) < share


def find_shift(main, spacing, phase, phase_spacing):
    """Offset of the phase against the XRF, from the edges in both, to a part of a voxel."""
    step = max(spacing)
    shape = tuple(int(round(n * s / step)) for n, s in zip(main.shape, spacing))
    blur = [0.42 * step / s for s in phase_spacing]
    a = edges(onto(main, spacing, shape, (step,) * 3))
    b = edges(onto(ndi.gaussian_filter(phase, blur), phase_spacing, shape, (step,) * 3))
    c = np.fft.fftshift(np.fft.irfftn(np.fft.rfftn(a) * np.fft.rfftn(b).conj(), a.shape))
    m = np.array(np.unravel_index(c.argmax(), c.shape))
    out = []
    for i in range(3):
        if not 0 < m[i] < c.shape[i] - 1:
            raise ValueError('XRF and phase do not match: no common position was found')
        l0, l1, l2 = (c[tuple(m + np.eye(3, dtype=int)[i] * j)] for j in (-1, 0, 1))
        out.append((m[i] - c.shape[i] // 2 + .5 * (l0 - l2) / (l0 - 2 * l1 + l2)) * step)
    return tuple(out)


def unit(v, percent=99.9):
    return np.clip(v / (np.percentile(v, percent) or 1.), 0, None).astype(np.float32)


def unit_phase(v):
    """1 is the bright metal; the outer part, with streaks, is not looked at."""
    a, b, c = (slice(int(round(n * m)), n - int(round(n * m)))
               for n, m in zip(v.shape, (0.161, 0.2206, 0.2206)))
    return v / (np.percentile(v[a, b, c], 99.7) or 1.)


def level_of(main):
    """Upper of the two levels that divide the map in three (Otsu)."""
    from skimage.filters import threshold_multiotsu
    s = main.ravel()[::max(1, main.size // 3000000)]
    return float(threshold_multiotsu(s[s > .02], 3)[1])


def grow_metal(main, phase, level, seed=1.1, background=0.75, near=0.6, phase_metal=0.35,
               phase_empty=0.18):
    """main and phase scaled to 1. The numbers are shares of the level, and phase values."""
    from skimage.segmentation import watershed
    slope = ndi.gaussian_gradient_magnitude(phase, 1.)
    seeds = np.zeros(phase.shape, np.int32)
    seeds[ndi.maximum_filter(main, 5) < level * background] = 1
    seeds[(main > level * seed) & (phase > phase_metal)] = 2
    seeds[phase < phase_empty] = 1
    if not (seeds == 2).any():
        return np.zeros(phase.shape, bool), seeds
    metal = watershed(slope, seeds) == 2
    metal &= ndi.maximum_filter(main, 3) > level * near
    return ndi.binary_opening(metal), seeds


def read_rules(text):
    """'Ni_K own signal: 0.35; Si_K own signal: 0.12-0.35' -> [(name, low, high)]"""
    rules = []
    for part in filter(None, (q.strip() for q in re.split(r'[;\n]', text or ''))):
        name, _, value = part.rpartition(':')
        m = re.fullmatch(r'\s*([0-9.]+)\s*(?:-\s*([0-9.]+))?\s*', value)
        if not name.strip() or not m:
            raise ValueError('Cannot read "%s". Write for example  Ni_K own signal: 0.35;  '
                             'Si_K own signal: 0.12-0.35' % part)
        low = float(m[1])
        rules.append((name.strip(), low, float(m[2]) if m[2] else low))
    return rules


def by_level(v, low, high):
    from skimage.filters import apply_hysteresis_threshold
    return apply_hysteresis_threshold(v, low, high) if high > low else v > low


def number_pieces(mask, voxel, smallest):
    """Connected pieces, without those smaller than a cube of this size."""
    label, n = ndi.label(mask, np.ones((3, 3, 3)))
    keep = np.bincount(label.ravel(), minlength=n + 1) >= max(4, smallest**3 / np.prod(voxel))
    keep[0] = False
    new = np.zeros(n + 1, np.int32)
    new[keep] = np.arange(1, keep.sum() + 1)
    return new[label]
