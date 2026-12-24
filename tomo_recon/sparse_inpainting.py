"""Fill in maps of which only some pixels were measured, by Bayesian dictionary learning.

Beta-process factor analysis (Zhou et al., IEEE Trans. Image Process. 21, 130 (2012)), the
published method behind sub-sampled electron microscopy (Stevens et al., Microscopy 63, 41
(2014)); this is an independent implementation. Every small patch of the image is a sum of
a few of K learned patterns. Patterns, the choice of patterns and the noise are all drawn
in turn from their probability given the measured pixels (Gibbs sampling), and the last
draws are averaged. Nothing is trained in advance.

All maps and an optional guide (ptychographic phase, HAADF) are treated as the channels of
one image: they share the choice of patterns, so that a well measured channel tells where
the edges of a sparse one are.
"""
import numpy as np

from probe_deconvolution import _xp

ANCHOR = 0.3, 0.035      # weight of the local mean in the gaps: times the measured
                         # fraction, and at least
PATTERNS = ['random pixels', 'row hopping', 'every few rows']


def sampling_mask(shape, fraction, pattern=0, seed=0):
    """True where a pixel is measured, for a trial of a sparse scan."""
    h, w = shape
    rng = np.random.default_rng(seed)
    if fraction >= 1:
        return np.ones(shape, bool)
    if pattern == 0:
        return rng.random(shape) < fraction
    step = max(int(round(1 / fraction)), 1)
    rows = np.arange(h)[:, None]
    if pattern == 2:
        return np.broadcast_to((rows + rng.integers(step)) % step == 0, shape).copy()
    # The beam moves along a row and jumps by at most one row per pixel: the quickest path.
    walk = rng.integers(-1, 2, (h // step + 1, w)).cumsum(1) + rng.integers(step, size=(h // step + 1, 1))
    return rows % step == (walk % step)[np.arange(h) // step]


def find_mask(maps):
    """Measured pixels (frames, rows, columns) of maps (channels, frames, rows, columns).

    Pixels that are not a number were not measured. Without any, zeros are looked at: empty
    space around a sample is also zero, but gaps in the brightest parts of a frame mean that
    it was scanned sparsely. Only then are pixels that are zero in every map taken as gaps."""
    from scipy.ndimage import gaussian_filter
    bad = np.isnan(maps).all(0)
    if bad.any():
        return ~bad
    seen = (maps != 0).any(0)
    out = np.ones(seen.shape, bool)
    size = np.maximum(maps.mean((1, 2, 3), keepdims=True), 1e-30)
    for i, some in enumerate(seen):
        if some.mean() > 0.95 or not some.any():
            continue
        total = (maps[:, i] / size[:, 0]).sum(0)
        weight = gaussian_filter(some.astype(np.float32), 3)
        local = gaussian_filter(total.astype(np.float32), 3) / np.maximum(weight, 1e-3)
        local[weight < 0.01] = 0
        bright = local >= np.percentile(local[some], 70)
        if some[bright].mean() < 0.75:
            out[i] = some
    return out


def mask_is_doubtful(maps, mask):
    """True if a mask from find_mask() is denser where the maps are bright. A scan does not
    know what is bright: there, scanned pixels without a single count were taken as gaps."""
    from scipy.ndimage import gaussian_filter
    for i, seen in enumerate(mask):
        if seen.mean() > 0.95:
            continue
        near = gaussian_filter(fill(maps[:, i], seen), (0, 4, 4))
        near = (near / np.maximum(near.mean((1, 2), keepdims=True), 1e-30)).sum(0)
        low, high = np.percentile(near, (40, 80))
        if seen[near <= low].mean() < 0.5 * seen[near >= high].mean():
            return True
    return False


def fill(maps, mask, sigma=2.0):
    """Quick estimate: local mean of the measured pixels. For matching and first looks."""
    from scipy.ndimage import gaussian_filter
    s = (0,) * (maps.ndim - 2) + (sigma, sigma)
    m = np.broadcast_to(mask, maps.shape).astype(np.float32)
    weight = gaussian_filter(m, s)
    wide = tuple(4 * v for v in s)
    far = gaussian_filter(maps * m, wide) / np.maximum(gaussian_filter(m, wide), 1e-6)
    near = (gaussian_filter(maps * m, s) + 1e-3 * far) / (weight + 1e-3)
    return np.where(m > 0, maps, near).astype(np.float32)


def _starts(n, size, stride):
    """Irregular positions, on average stride apart. With regular ones and a scan of every
    few rows, the same rows of all patches would be empty and could not be learned."""
    steps = np.random.default_rng(n).integers(max(stride - 1, 1), stride + 2, n)
    s = np.concatenate([[0], np.cumsum(steps)])
    return np.append(s[s < n - size], n - size)


class _Patches:
    """Between images (channels, frames, rows, columns) and patches (patches, values)."""

    def __init__(self, xp, shape, size, stride):
        self.xp, self.shape, self.size = xp, shape, size
        c, f, h, w = shape
        y, x = _starts(h, size, stride), _starts(w, size, stride)
        corner = (np.arange(f)[:, None, None] * h * w + y[None, :, None] * w + x).reshape(-1, 1)
        inside = (np.arange(size)[:, None] * w + np.arange(size)).reshape(1, -1)
        self.index = xp.asarray(corner + inside)                 # patch, pixel
        self.count = xp.bincount(self.index.ravel(), minlength=f * h * w).astype(xp.float32)

    def take(self, images):
        flat = images.reshape(self.shape[0], -1)
        return self.xp.concatenate([c[self.index] for c in flat], 1)

    def average(self, patches):
        xp, c, p = self.xp, self.shape[0], self.size ** 2
        out = [xp.bincount(self.index.ravel(), patches[:, i * p:(i + 1) * p].ravel(),
                           minlength=self.count.size) / self.count for i in range(c)]
        return xp.stack(out).reshape(self.shape).astype(xp.float32)


class Dictionary:
    def __init__(self, atoms, use, power, precision):
        self.atoms, self.use, self.power, self.precision = atoms, use, power, precision


def _sample(xp, rng, data, mask, patches, known, atoms, sweeps, keep, learn, check):
    """Gibbs sampling. data and mask are (channels, frames, rows, columns)."""
    c, f, h, w = data.shape
    size = patches.size
    values = c * size * size
    y, m = patches.take(data), patches.take(mask)
    n = len(y)
    # Patches without a measured pixel carry no information; they take the average ones.
    channel = xp.repeat(xp.arange(c), size * size)
    if known is None:
        # Start from smooth cosine patterns, the same in every channel, plus noise.
        t = np.cos(np.pi * (np.arange(size) + .5)[:, None] * np.arange(size)[None] / size)
        order = sorted(((a + b, a, b) for a in range(size) for b in range(size)))
        start = np.stack([np.outer(t[:, a], t[:, b]).ravel()
                          for _, a, b in (order * (atoms // len(order) + 1))[:atoms]])
        start /= np.linalg.norm(start, axis=1, keepdims=True)
        start = np.concatenate([start * s for s in
                                np.random.default_rng(0).uniform(.3, 1, (c, atoms, 1))], 1)
        D = xp.asarray(start / np.linalg.norm(start, axis=1, keepdims=True), xp.float32)
        pi = xp.full(atoms, 0.2, xp.float32)
        power = xp.ones(atoms, xp.float32)
        precision = xp.ones(c, xp.float32)
    else:
        D, pi, power, precision = (a.copy() for a in (known.atoms, known.use, known.power,
                                                      known.precision))
        atoms = len(D)
    Z = xp.zeros((n, atoms), xp.float32)                          # choice times strength
    residual = m * y
    result, kept = xp.zeros(data.shape, xp.float32), 0
    for sweep in range(sweeps):
        check()
        g = precision[channel]                                    # noise precision per value
        for k in range(atoms):
            d, old = D[k], Z[:, k]
            residual += m * old[:, None] * d
            gd = g * d
            a = m @ (gd * d) + power[k]                           # precision of the strength
            b = residual @ gd
            # Probability that this pattern is used, with its strength integrated out.
            odds = (xp.log(pi[k] / (1 - pi[k])) + 0.5 * xp.log(power[k] / a) + b * b / (2 * a))
            on = rng.random(n, dtype=xp.float32) < 1 / (1 + xp.exp(-xp.clip(odds, -40, 40)))
            new = xp.where(on, b / a + rng.standard_normal(n, dtype=xp.float32) / xp.sqrt(a), 0)
            if learn:
                z2 = new * new
                q = g * (z2 @ m) + values
                mean = g * (new @ residual) / q
                d = mean + rng.standard_normal(values, dtype=xp.float32) / xp.sqrt(q)
                D[k] = d
            Z[:, k] = new
            residual -= m * new[:, None] * d
        used = (Z != 0).sum(0).astype(xp.float32)
        if learn:
            # Beta(1/K, 1 - 1/K) prior: patterns that nobody uses fade away.
            # Double precision: CuPy misreads single precision parameters.
            used = used.astype(xp.float64)
            share = rng.beta(used + 1 / atoms, n - used + 1 - 1 / atoms)
            pi = xp.clip(share, 1e-5, 1 - 1e-5).astype(xp.float32)
            rate = 1e-3 + 0.5 * (Z * Z).sum(0, dtype=xp.float64)
            power = (rng.standard_gamma(1e-3 + 0.5 * used) / rate).astype(xp.float32)
            power = xp.clip(power, 1e-6, 1e6)
        for i in range(c):
            s = slice(i * size * size, (i + 1) * size * size)
            count, square = m[:, s].sum(), (residual[:, s] ** 2 / m[:, s]).sum()
            precision[i] = xp.clip(count / xp.maximum(square, 1e-6 * count + 1e-12), 1e-2, 1e6)
        if sweep >= sweeps - keep:
            result += patches.average(Z @ D)
            kept += 1
    return result / kept, Dictionary(D, pi, power, precision)


def inpaint(maps, mask, guide=None, size=12, atoms=96, sweeps=40, use_gpu=True, check=None,
            progress=None, learn_frames=4, batch=1, seed=0, guide_weight=1.0):
    """Complete maps (elements, frames, rows, columns), and denoise the measured pixels.

    mask   (frames, rows, columns), True where the maps were measured
    guide  (frames, rows, columns) without gaps, or None
    size   side of a patch; larger bridges larger gaps
    guide_weight  how much the guide counts when patterns are chosen
    The patterns are learned from up to learn_frames frames and then used for all."""
    check = check or (lambda: None)
    xp = _xp(use_gpu)
    rng = xp.random.default_rng(seed)
    maps = np.nan_to_num(np.asarray(maps, np.float32))
    ne, nf, h, w = maps.shape
    if min(h, w) < size:
        raise ValueError('The maps are smaller than a patch')
    mask = np.broadcast_to(np.asarray(mask, bool), (nf, h, w))
    if not mask.any((1, 2)).all():
        raise ValueError('A frame has no measured pixel')
    data = np.concatenate([maps, np.asarray(guide, np.float32)[None]]) if guide is not None else maps
    seen = np.concatenate([np.broadcast_to(mask, maps.shape)]
                          + ([np.ones((1, nf, h, w), bool)] if guide is not None else []))
    # Every channel to mean 0 and noise-like scale 1 in its measured pixels.
    count = seen.sum((2, 3), keepdims=True)
    mean = (data * seen).sum((2, 3), keepdims=True) / count
    scale = np.sqrt((((data - mean) * seen) ** 2).sum((1, 2, 3), keepdims=True)
                    / count.sum(1, keepdims=True))
    scale = np.maximum(scale, 1e-12 + 1e-6 * np.abs(data).max((1, 2, 3), keepdims=True))
    if guide is not None:
        scale[-1] /= max(guide_weight, 1e-3)
    data = (data - mean) / scale
    # In the gaps the local mean counts a little. Without it, nothing holds the patterns
    # there if a scan is regular (every few rows) or very sparse.
    data[:ne] = np.where(mask, data[:ne], fill(data[:ne], mask))
    seen = np.where(seen, 1, max(ANCHOR[0] * mask.mean(), ANCHOR[1])).astype(np.float32)
    stride = max(1, size // 4)
    pick = np.unique(np.linspace(0, nf - 1, min(nf, learn_frames)).round().astype(int))
    patches = _Patches(xp, (len(data), len(pick), h, w), size, 2 if len(pick) == 1 else max(stride, 2))
    part, known = _sample(xp, rng, xp.asarray(data[:, pick]), xp.asarray(seen[:, pick], xp.float32),
                          patches, None, atoms, sweeps, max(sweeps // 4, 1), True, check)
    out = np.empty_like(maps)
    # Patterns that are never used only cost time.
    alive = known.use > 2e-4
    if int(alive.sum()) >= 8:
        known = Dictionary(known.atoms[alive], known.use[alive], known.power[alive], known.precision)
    if progress is not None:
        progress(0.0)
    if len(pick) == nf:
        result = part.get() if xp is not np else part
        out[:] = result[:ne] * scale[:ne] + mean[:ne]
    else:
        fewer = max(12, sweeps // 3)
        for i in range(0, nf, batch):
            s = slice(i, min(i + batch, nf))
            patches = _Patches(xp, (len(data), s.stop - s.start, h, w), size, max(stride, 2))
            result, _ = _sample(xp, rng, xp.asarray(data[:, s]), xp.asarray(seen[:, s], xp.float32),
                                patches, known, None, fewer, fewer // 2, False, check)
            result = result.get() if xp is not np else result
            out[:, s] = result[:ne] * scale[:ne] + mean[:ne, s]
            if progress is not None:
                progress(s.stop / nf)
    return np.maximum(out, 0) if (maps >= 0).all() else out
