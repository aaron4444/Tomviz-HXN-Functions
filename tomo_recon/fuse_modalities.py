"""Fuse X-ray fluorescence maps with the ptychographic phase of the same scans.

Follows the idea of fused multi-modal electron tomography (Schwartz et al., npj Comput.
Mater. 8, 16 (2022) and Nat. Commun. 15, 3555 (2024)), written for this data: the phase
takes the place of the HAADF image and the element maps that of the EDS maps. For every
projection it finds nonnegative maps x_i (one per element) that minimize

    1/2 sum_i |blur(x_i) - d_i|^2 / noise_i^2           the maps
  + influence * huber( F(sum_i w_i x_i - phase) / s )   the phase, fine detail only
  + smoothing * sum_i TV(x_i) / noise_i

- Phase adds up linearly along the beam. For HAADF the sum is that of w_i x_i ** gamma.
- w_i are fitted to the data. s is what that fit leaves over, so a phase that the maps
  explain badly has little influence on them.
- F removes the smooth part, which ptychography often loses.
- The Huber function limits the pull of detail that no map can explain: material without a
  fluorescence line, or phase artifacts.
"""
import copy
import re

import numpy as np

from probe_deconvolution import _tv_prox, _xp, estimate_noise

INNER = 8                # steps of every total variation denoising
SMOOTH = 12.0            # pixels: F removes structures wider than about this


def element_names(names):
    """Those that are emission lines (Cu_K, Au_L, ...), not scalers or fit quality."""
    return [n for n in names if re.fullmatch(r'[A-Z][a-z]?_[KLM]\w*', n)]


def _ndimage(xp):
    if xp is np:
        import scipy.ndimage as nd
    else:
        import cupyx.scipy.ndimage as nd
    return nd


def _gauss(xp, a, sigma):
    """Gaussian filter of the last two axes with mirrored borders."""
    if sigma <= 0:
        return a
    s = (0,) * (a.ndim - 2) + (float(sigma),) * 2
    return _ndimage(xp).gaussian_filter(a, s, mode='reflect')


class _ProbeBlur:
    """The measured probe of every frame as the blur, with mirrored borders."""

    def __init__(self, xp, kernels, shape):
        self.xp, self.shape = xp, shape
        k = kernels.shape[1]
        self.pad = p = k // 2 + 1
        from scipy.fft import next_fast_len
        self.full = tuple(next_fast_len(n + 2 * p, real=True) for n in shape)
        padded = np.zeros((len(kernels), *self.full), np.float32)
        padded[:, :k, :k] = kernels
        self.otf = xp.fft.rfft2(xp.asarray(np.roll(padded, (-(k // 2),) * 2, (1, 2))))

    def _apply(self, a, otf):
        xp, p = self.xp, self.pad
        after = [f - n - p for f, n in zip(self.full, self.shape)]
        wide = xp.pad(a, ((0, 0),) * (a.ndim - 2) + ((p, after[0]), (p, after[1])),
                      mode='symmetric')
        out = xp.fft.irfft2(xp.fft.rfft2(wide) * otf, s=self.full)
        return out[..., p:p + self.shape[0], p:p + self.shape[1]].astype(xp.float32)

    def blur(self, a):
        return self._apply(a, self.otf)

    def back(self, a):
        return self._apply(a, self.otf.conj())


class _GaussBlur:
    def __init__(self, xp, sigma):
        self.xp, self.sigma = xp, sigma

    def blur(self, a):
        return _gauss(self.xp, a, self.sigma)

    back = blur


def _fine(xp, a, mask, width=SMOOTH):
    """Without the smooth part, using only pixels where the phase was measured.

    width None: only the mean is removed, for images whose smooth part can be trusted."""
    if width is None:
        weight = xp.broadcast_to(mask, a.shape)
        mean = (a * weight).sum((-2, -1), keepdims=True) / xp.maximum(
            weight.sum((-2, -1), keepdims=True), 1)
        return (a - mean) * mask
    return (a - _gauss(xp, a, width)) * mask


def _power(xp, a, gamma):
    """a ** gamma of nonnegative values, quick and unchanged for gamma 1."""
    return a if gamma == 1 else xp.maximum(a, 0) ** gamma


def resample_phase(phase, pixel, shape, target):
    """Phase frames (frames, rows, columns) on the grid of the maps, centers matching.

    pixel and target are (row, column) pixel sizes. Returns the frames and a mask that is
    1 where the phase was measured."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    n, h, w = phase.shape
    ratio = np.asarray(target, float) / np.asarray(pixel, float)
    rows = (np.arange(shape[0]) - (shape[0] - 1) / 2) * ratio[0] + (h - 1) / 2
    columns = (np.arange(shape[1]) - (shape[1] - 1) / 2) * ratio[1] + (w - 1) / 2
    grid = np.meshgrid(rows, columns, indexing='ij')
    inside = ((grid[0] >= 2) & (grid[0] <= h - 3) & (grid[1] >= 2) & (grid[1] <= w - 3))
    out = np.empty((n, *shape), np.float32)
    for i, frame in enumerate(phase):
        frame = np.nan_to_num(np.asarray(frame, np.float32))
        frame = frame - np.median(frame)
        # Against aliasing when the maps have larger pixels.
        frame = gaussian_filter(frame, np.maximum(0.45 * (ratio - 1), 0))
        out[i] = map_coordinates(frame, grid, order=1, mode='nearest')
    return out, inside.astype(np.float32)


def _shift(a, by):
    from scipy.ndimage import shift
    return shift(a, by, order=1, mode='nearest')


def _find_shift(moving, fixed, limit):
    """(shift, correlation) of moving that matches fixed best, to a fraction of a pixel."""
    f = np.fft.ifft2(np.fft.fft2(fixed) * np.conj(np.fft.fft2(moving))).real
    f /= max(np.linalg.norm(fixed) * np.linalg.norm(moving), 1e-30)
    limit = int(np.ceil(limit))
    window = np.fft.fftshift(f)
    cy, cx = window.shape[0] // 2, window.shape[1] // 2
    part = window[cy - limit:cy + limit + 1, cx - limit:cx + limit + 1]
    y, x = np.unravel_index(part.argmax(), part.shape)
    best = part[y, x]
    found = []
    for c, line in ((y, part[:, x]), (x, part[y])):
        d = 0.0
        if 0 < c < len(line) - 1:
            a, b, e = line[c - 1:c + 2]
            d = 0.5 * (a - e) / min(a - 2 * b + e, -1e-12)
        found.append(c - limit + float(np.clip(d, -0.5, 0.5)))
    return tuple(found), float(best)


class Match:
    """How the phase relates to the maps: shifts, weights, blur and misfit."""

    def __init__(self, weights, sign, sigma, explained, shifts, correlation, blur, failed,
                 gamma=1.0, width=SMOOTH):
        self.weights, self.sign, self.sigma = weights, sign, sigma
        self.explained, self.shifts = explained, shifts
        self.correlation, self.blur = correlation, blur
        self.failed = failed        # frames whose phase does not look like the maps
        self.gamma, self.width = gamma, width


def _fit(maps, phase, mask, blur, width=SMOOTH):
    """Nonnegative weights so that sum(w_i maps_i) has the fine detail of the phase."""
    from scipy.optimize import nnls
    p = _fine(np, _gauss(np, phase, blur), mask, width)
    columns = [_fine(np, m, mask, width).ravel() for m in maps]
    norm = np.array([max(np.linalg.norm(c), 1e-30) for c in columns])
    w, rest = nnls(np.stack([c / n for c, n in zip(columns, norm)], 1).astype(float),
                   p.ravel().astype(float))
    return w / norm, 1 - rest ** 2 / max(float((p ** 2).sum()), 1e-30)


GAMMAS = (1.0, 1.25, 1.5, 1.75, 2.0)


def match(maps, phase, mask, max_shift=5.0, blur=-1.0, check=None, gamma=1.0, width=SMOOTH,
          sign=None):
    """Fit the phase to the maps (elements, frames, rows, columns), on the same grid.

    blur is the extra blur (Gaussian sigma, pixels) of the maps compared with the phase;
    negative = find it. gamma: the image is a sum of w_i x_i ** gamma, as in fused electron
    tomography; None = find it. width: see _fine(). sign: 1 if the image is known to be
    bright where material is. Returns a Match and the shifted, sign-corrected phase."""
    check = check or (lambda: None)
    maps, phase = np.asarray(maps, np.float32), np.asarray(phase, np.float32)
    noise = np.array([np.sqrt(np.mean(estimate_noise(m) ** 2)) for m in maps])
    use = [i for i, m in enumerate(maps) if m.any() and noise[i] > 0]
    if not use:
        raise ValueError('All element maps are empty')
    # Phase conventions differ: material can be positive or negative.
    total = sum(maps[i] / noise[i] for i in use)
    guess = _gauss(np, total, 1.0)
    if sign is None:
        start = _fine(np, _gauss(np, phase, 1.0), mask, width)
        peak = [[_find_shift(s * q, _fine(np, g, mask, width), max_shift)[1]
                 for q, g in zip(start, guess)] for s in (1, -1)]
        sign = 1 if np.mean(peak[0]) >= np.mean(peak[1]) else -1
    phase = sign * phase
    moved = phase
    pick = np.unique(np.linspace(0, len(phase) - 1, min(len(phase), 12)).astype(int))
    sigma_b = blur if blur >= 0 else 1.0
    weights = np.zeros(len(maps))
    weights[use] = 1 / noise[use]
    shifts = np.zeros((len(phase), 2))
    corr = np.zeros(len(phase))
    g = gamma or 1.0

    def powered(g):
        # A power of noisy pixels is biased, so noise is reduced first.
        return maps if g == 1 else _power(np, _gauss(np, maps, 1.0), g).astype(np.float32)

    used = powered(g)
    for step in range(3):
        check()
        model = _fine(np, _gauss(np, np.tensordot(weights, used, 1).astype(np.float32), 0.7),
                      mask, width)
        test = _fine(np, _gauss(np, phase, max(sigma_b, 0.7)), mask, width)
        for i in range(len(phase)):
            shifts[i], corr[i] = _find_shift(test[i], model[i], max_shift)
        moved = np.stack([_shift(p, s) for p, s in zip(phase, shifts)])
        if blur < 0:
            tries = [(_fit(used[:, pick], moved[pick], mask, b, width)[1], b)
                     for b in (0, 0.5, 1, 1.5, 2, 2.5)]
            sigma_b = max(tries)[1]
        if gamma is None and step > 0:
            g = max((_fit(powered(v)[:, pick], moved[pick], mask, sigma_b, width)[1], v)
                    for v in GAMMAS)[1]
            used = powered(g)
        weights, explained = _fit(used[:, pick], moved[pick], mask, sigma_b, width)
        if not weights.any():
            break
    model = np.tensordot(weights, used, 1).astype(np.float32)
    rest = _fine(np, model - _gauss(np, moved, sigma_b), mask, width)
    inside = mask > 0
    sigma = np.array([1.4826 * np.median(np.abs(r[inside])) for r in rest])
    sigma = np.maximum(sigma, 0.2 * max(np.median(sigma), 1e-30))
    # A failed ptychography frame does not look like the maps: give it no say.
    failed = corr < 0.5 * np.median(corr)
    sigma[failed] = 1e6 * sigma.max()
    return Match(weights, sign, sigma, float(explained), shifts, corr, float(sigma_b),
                 np.where(failed)[0], g, width), moved


def fuse(maps, phase, mask, found, influence=1.0, smoothing=0.5, iterations=40, use_gpu=True,
         check=None, batch=16, progress=None, noise=None, kernels=None):
    """Fused maps (elements, frames, rows, columns), same units as the input.

    influence: 1 = the statistical weight of the phase, 0 = ignore it. The best value differs
    between elements, see fuse_each(). Too much makes elements brighter: material that has no
    map of its own is then put into theirs.
    smoothing: total variation in units of each map's noise.
    kernels: measured probe of every frame (frames, k, k), instead of the Gaussian blur."""
    check = check or (lambda: None)
    xp = _xp(use_gpu)
    maps = np.asarray(maps, np.float32)
    ne, nf, h, w = maps.shape
    out = np.empty_like(maps)
    if noise is None:
        noise = np.stack([estimate_noise(m) for m in maps])
    # Empty or noise-free maps carry no information about their own scale.
    level = np.where(noise > 0, noise, np.maximum(maps.max((2, 3)), 1e-12))
    m = xp.asarray(mask, xp.float32)
    for i in range(0, nf, batch):
        s = slice(i, i + batch)
        n = xp.asarray(level[:, s, None, None], xp.float32)
        d = xp.asarray(maps[:, s]) / n
        sigma = xp.asarray(found.sigma[s], xp.float32)[None, :, None, None]
        gamma = found.gamma
        a = xp.asarray(found.weights, xp.float32)[:, None, None, None] * n ** gamma / sigma
        target = xp.asarray(phase[s], xp.float32)[None] / sigma
        # Steepest slope of the model, at the brightest pixels.
        top = 1.3 * _gauss(xp, d, 1.0).max((2, 3), keepdims=True)
        slope = a * gamma * _power(xp, top, gamma - 1) if gamma != 1 else a
        a2 = (slope * slope).sum(0, keepdims=True)
        lipschitz = 1 + influence * float(a2.max()) * 1.2
        threshold = xp.full((ne * d.shape[1], 1, 1), smoothing / lipschitz, xp.float32)
        op = _GaussBlur(xp, found.blur) if kernels is None else \
            _ProbeBlur(xp, np.asarray(kernels[s], np.float32), (h, w))
        x = d.copy()
        z, t = x, 1.0
        for _ in range(int(iterations)):
            check()
            gradient = op.back(op.blur(z) - d)
            if influence > 0:
                r = _fine(xp, (a * _power(xp, z, gamma)).sum(0, keepdims=True) - target, m,
                          found.width)
                r = _fine(xp, xp.clip(r, -2, 2) * m, m, found.width) if found.width is None \
                    else xp.clip(r, -2, 2) * m
                if found.width is not None:
                    r = r - _gauss(xp, r, found.width)
                step = a if gamma == 1 else a * gamma * xp.minimum(
                    _power(xp, z, gamma - 1), _power(xp, top, gamma - 1))
                gradient = gradient + influence * step * r
            v = (z - gradient / lipschitz).astype(xp.float32)
            if smoothing > 0:
                v = _tv_prox(xp, v.reshape(-1, h, w), threshold, INNER).reshape(v.shape)
            new = xp.maximum(v, 0)
            tn = (1 + (1 + 4 * t * t) ** 0.5) / 2
            z = new + (t - 1) / tn * (new - x)
            x, t = new, tn
        x = x * n
        out[:, s] = np.asarray(x.get() if xp is not np else x)
        if progress is not None:
            progress(min(i + batch, nf))
    return out


def split_counts(maps, seed=0):
    """Two independent halves of the counts of every map, to test predictions.

    The maps are in arbitrary units, so counts are estimated from noise^2 = gain * mean."""
    rng = np.random.default_rng(seed)
    noise = np.stack([estimate_noise(m) for m in maps])
    mean = np.maximum(maps.mean((2, 3)), 1e-30)
    gain = np.where(noise > 0, noise ** 2 / mean, 1)[..., None, None]
    counts = np.maximum(np.rint(maps / gain), 0).astype(np.int64)
    first = rng.binomial(counts, 0.5)
    scale = 2 * gain
    return (first * scale).astype(np.float32), ((counts - first) * scale).astype(np.float32)


def reblur(x, blur, kernels=None, use_gpu=True):
    """What the instrument would measure from sharp maps (elements, frames, rows, columns)."""
    if kernels is None:
        return _gauss(np, x, blur)
    xp = _xp(use_gpu)
    out = _ProbeBlur(xp, np.asarray(kernels, np.float32), x.shape[2:]).blur(xp.asarray(x))
    return out if xp is np else out.get()


def prediction_error(result, other, blur, kernels=None, use_gpu=True):
    """Squared error (elements, frames) in predicting the other half of the counts, in
    units of its noise. 1 = nothing but the noise of that half is left; lower is better."""
    noise = np.stack([estimate_noise(o) for o in other]) ** 2
    error = ((reblur(result, blur, kernels, use_gpu) - other) ** 2).mean((2, 3))
    return error / np.maximum(noise, 1e-30) * (noise > 0)


def fuse_each(maps, phase, mask, found, settings, kernels=None, progress=None, **kwargs):
    """fuse() with its own (influence, smoothing) for every element.

    A weak element can gain from an influence that would harm a strong one, so every
    different pair of settings is a run of its own, from which its elements are kept."""
    out = np.empty_like(np.asarray(maps, np.float32))
    groups = {}
    for i, pair in enumerate(settings):
        groups.setdefault(tuple(pair), []).append(i)
    for k, ((influence, smoothing), members) in enumerate(groups.items()):
        # Without the phase nothing connects the elements: leave the others out.
        used = members if influence == 0 else list(range(len(maps)))
        f = found
        if influence == 0:
            f = copy.copy(found)
            f.weights = found.weights[used]
        step = None if progress is None else (
            lambda done, k=k: progress((k + done / maps.shape[1]) / len(groups)))
        result = fuse(maps[used], phase, mask, f, influence, smoothing, kernels=kernels,
                      progress=step, **kwargs)
        for i in members:
            out[i] = result[used.index(i)]
    return out


INFLUENCES = (0.0, 0.03, 0.1, 0.3, 1.0)
SMOOTHINGS = (0.03, 0.1, 0.25, 0.5, 1.0, 2.0)


def suggest(maps, phase, mask, found, kernels=None, use_gpu=True, check=None, progress=None):
    """Best (influence, smoothing) of every element, tested on counts hidden from fuse().

    Returns a list with one dict per element: influence, smoothing, plain (the best
    smoothing without the phase), gain (drop of the error thanks to the phase, in units of
    the noise) and sure (that gain is at least twice its uncertainty between frames)."""
    first, other = split_counts(maps)
    n = maps.shape[1]
    errors = {}
    for k, (influence, smoothing) in enumerate(
            (a, b) for a in INFLUENCES for b in SMOOTHINGS):
        x = fuse(first, phase, mask, found, influence, smoothing, 40, use_gpu, check,
                 kernels=kernels)
        errors[influence, smoothing] = prediction_error(x, other, found.blur, kernels, use_gpu)
        if progress is not None:
            progress(k + 1, len(INFLUENCES) * len(SMOOTHINGS))

    def spread(a):
        return float(a.std(ddof=1) / n ** 0.5) if n > 1 else 0.0

    def choose(e, influence):
        """The smoothest result that is not clearly worse than the best: noise at details
        finer than the probe is hidden from this test."""
        best = min(SMOOTHINGS, key=lambda s: errors[influence, s][e].mean())
        for s in sorted(SMOOTHINGS, reverse=True):
            loss = errors[influence, s][e] - errors[influence, best][e]
            if loss.mean() <= max(spread(loss), 1e-9):
                return s

    out = []
    for e in range(len(maps)):
        plain = choose(e, 0.0)
        best = dict(influence=0.0, smoothing=plain, plain=plain, gain=0.0, sure=False)
        for influence in INFLUENCES[1:]:
            s = choose(e, influence)
            gain = errors[0.0, plain][e] - errors[influence, s][e]
            if gain.mean() > best['gain'] and gain.mean() > 2 * spread(gain):
                best.update(influence=influence, smoothing=s, gain=float(gain.mean()), sure=True)
        out.append(best)
    return out
