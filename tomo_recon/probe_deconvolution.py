"""Remove the blur of the X-ray probe from a stack of XRF maps.

Model of each frame:  data = sample(image * blur) + noise,  where the blur is the measured
probe intensity |P|^2 (from ptychography), resampled to the pixel size of the maps, and
`sample` takes every `scale`-th pixel when the result is upsampled.

`strength` means the same in every method: 1 removes detail about as weak as the noise
of that frame, 0 does not smooth. Frames are independent of each other.
"""
import numpy as np

METHODS = ['TV (ADMM)', 'TV (accelerated gradient)', 'BM3D (accelerated gradient)']


def _xp(use_gpu):
    if use_gpu:
        try:
            import cupy as cp
            cp.zeros(1) + 1
            return cp
        except Exception as exc:
            print('probe_deconvolution: no GPU (%s), using the CPU' % str(exc).split('\n')[0])
    return np


def estimate_noise(frames):
    """Noise standard deviation of every frame (frames, rows, columns), from its finest
    diagonal detail, which holds little of the image. Counting noise is larger where the
    map is brighter, so it is measured at several brightness levels and averaged."""
    f = np.asarray(frames, np.float64)
    corners = f[:, 1:, 1:], f[:, :-1, 1:], f[:, 1:, :-1], f[:, :-1, :-1]
    detail = (corners[0] - corners[1] - corners[2] + corners[3]) / 2
    mean = sum(corners) / 4
    out = np.zeros(len(f))
    for i in range(len(f)):
        d = np.abs(detail[i].ravel()[np.argsort(mean[i], axis=None)])
        parts = np.array_split(d, 12)
        out[i] = np.sqrt(np.mean([(1.4826 * np.median(p)) ** 2 for p in parts]))
    return out


def probe_kernels(probe, probe_pixel, pixel, energy=0.98, max_size=61, center=True):
    """Blur kernels (frames, k, k), sum 1, from probe amplitudes (frames, rows, columns).

    pixel is the (row, column) pixel size of the result, in the units of probe_pixel. The
    kernel is large enough for `energy` of the probe intensity, up to max_size. With
    center, the probe's centre of mass is put in the middle, so the maps do not shift.
    Returns the kernels and a dictionary describing them.
    """
    from scipy.ndimage import map_coordinates, uniform_filter1d
    intensity = np.asarray(probe, np.float64) ** 2
    if not np.isfinite(intensity).all() or not (intensity.sum((1, 2)) > 0).all():
        raise ValueError('The probe has empty or nonfinite frames')
    n, h, w = intensity.shape
    yy, xx = np.indices((h, w))
    total = intensity.sum((1, 2))
    # Centre of the bright part: weak speckle far out would pull a plain centroid.
    bright = np.where(intensity > 0.1 * intensity.max((1, 2), keepdims=True), intensity, 0)
    cy = (bright * yy).sum((1, 2)) / bright.sum((1, 2))
    cx = (bright * xx).sum((1, 2)) / bright.sum((1, 2))
    if not center:
        offset = (float(np.hypot(cy - h // 2, cx - w // 2).mean()) * probe_pixel)
        cy[:], cx[:] = h // 2, w // 2
    else:
        offset = 0.0
    step = np.asarray(pixel, float) / probe_pixel            # result pixel in probe pixels

    mean = intensity.mean(0)
    my, mx = cy.mean(), cx.mean()
    size = 3
    while size < max_size:
        inside = ((np.abs(yy - my) <= size / 2 * step[0]) &
                  (np.abs(xx - mx) <= size / 2 * step[1]))
        if mean[inside].sum() >= energy * mean.sum():
            break
        size += 2
    inside = ((np.abs(yy - my) <= size / 2 * step[0]) &
              (np.abs(xx - mx) <= size / 2 * step[1]))
    half = size // 2
    # Average over each result pixel rather than picking single speckles.
    smooth = intensity
    for axis, s in ((1, step[0]), (2, step[1])):
        if s > 1:
            smooth = uniform_filter1d(smooth, max(int(round(s)), 1), axis=axis, mode='constant')
    gy, gx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    kernels = np.empty((n, size, size), np.float32)
    for i in range(n):
        k = map_coordinates(smooth[i], [cy[i] + gy * step[0], cx[i] + gx * step[1]], order=1)
        kernels[i] = k / k.sum()
    radius = np.sqrt((((yy - my) * probe_pixel) ** 2 + ((xx - mx) * probe_pixel) ** 2))
    order = np.argsort(radius, axis=None)
    cumulative = np.cumsum(mean.ravel()[order]) / mean.sum()
    half_width = float(radius.ravel()[order][np.searchsorted(cumulative, 0.5)] * 2)
    return kernels, dict(size=size, energy=float(mean[inside].sum() / mean.sum()),
                         diameter=half_width, offset=offset)


def _tv_prox(xp, f, strength, iterations):
    """2D total variation denoising of every frame; strength has one value per frame."""
    p, q = xp.zeros_like(f), xp.zeros_like(f)
    pbar, qbar, t = p, q, 1.0
    limit = xp.maximum(strength, 1e-12)
    for _ in range(iterations):
        u = f + _div(xp, pbar, qbar)
        gx, gy = _grad(xp, u)
        pn, qn = pbar + gx / 8, qbar + gy / 8
        norm = xp.maximum(1, xp.sqrt(pn * pn + qn * qn) / limit)
        pn, qn = pn / norm, qn / norm
        tn = (1 + (1 + 4 * t * t) ** 0.5) / 2
        k = (t - 1) / tn
        pbar, qbar = pn + k * (pn - p), qn + k * (qn - q)
        p, q, t = pn, qn, tn
    return f + _div(xp, p, q)


def _grad(xp, u):
    a, b = xp.zeros_like(u), xp.zeros_like(u)
    a[:, :-1] = u[:, 1:] - u[:, :-1]
    b[:, :, :-1] = u[:, :, 1:] - u[:, :, :-1]
    return a, b


def _div(xp, p, q):
    out = xp.zeros_like(p)
    out[:, :-1] += p[:, :-1]
    out[:, 1:] -= p[:, :-1]
    out[:, :, :-1] += q[:, :, :-1]
    out[:, :, 1:] -= q[:, :, :-1]
    return out


class _Blur:
    """Blur and sampling of a batch, with a mirrored border so edges do not ring."""

    def __init__(self, xp, shape, kernels, scale):
        self.xp, self.scale = xp, scale
        k = kernels.shape[1]
        self.pad = p = k // 2 + 1
        self.size = [shape[1] * scale[0], shape[2] * scale[1]]
        full = [self.size[0] + 2 * p, self.size[1] + 2 * p]
        padded = np.zeros((len(kernels), *full), np.float32)
        padded[:, :k, :k] = kernels
        padded = np.roll(padded, (-(k // 2), -(k // 2)), (1, 2))
        self.otf = xp.fft.rfft2(xp.asarray(padded))
        self.full = full
        yes = xp.zeros(full, xp.float32)
        # Result pixel that each measured pixel looks at: the middle one.
        self.rows = slice(p + scale[0] // 2, p + self.size[0], scale[0])
        self.columns = slice(p + scale[1] // 2, p + self.size[1], scale[1])
        yes[self.rows, self.columns] = 1
        self.sampled = yes

    def blur(self, x):
        xp = self.xp
        return xp.fft.irfft2(xp.fft.rfft2(x) * self.otf, s=self.full).astype(xp.float32)

    def back(self, y):
        xp = self.xp
        return xp.fft.irfft2(xp.fft.rfft2(y) * self.otf.conj(), s=self.full).astype(xp.float32)

    def measure(self, x):
        return self.blur(x)[:, self.rows, self.columns]

    def gradient(self, x, data):
        r = self.xp.zeros_like(x)
        r[:, self.rows, self.columns] = self.measure(x) - data
        return self.back(r)

    def start(self, data):
        up = np.repeat(np.repeat(data, self.scale[0], 1), self.scale[1], 2)
        return np.pad(up, ((0, 0), (self.pad, self.pad), (self.pad, self.pad)), 'symmetric')

    def crop(self, x):
        p = self.pad
        return x[:, p:p + self.size[0], p:p + self.size[1]]


def _bm3d(frame, sigma):
    import bm3d
    return bm3d.bm3d(frame.astype(np.float64), sigma).astype(np.float32)


def deconvolve(frames, kernels, method=METHODS[1], strength=1.0, iterations=30, scale=1,
               nonnegative=True, noise=None, use_gpu=True, check=None, batch=32, progress=None):
    """Deconvolve (frames, rows, columns). Returns the result and, per frame, the misfit
    in units of the noise: about 1 is right, above 1 is too smooth, below 1 fits noise."""
    if method not in METHODS:
        raise ValueError('Unknown method %r' % method)
    check = check or (lambda: None)
    frames = np.asarray(frames, np.float32)
    kernels = np.asarray(kernels, np.float32)
    if not np.isfinite(frames).all():
        raise ValueError('The maps contain nonfinite values')
    if len(kernels) != len(frames):
        raise ValueError('%d maps but %d probes' % (len(frames), len(kernels)))
    scale = (int(scale),) * 2 if np.isscalar(scale) else tuple(int(s) for s in scale)
    if method == METHODS[0] and scale != (1, 1):
        raise ValueError('TV (ADMM) cannot upsample: use another method or upsampling 1')
    noise = estimate_noise(frames) if noise is None else np.asarray(noise, float)
    xp = _xp(use_gpu)
    out = np.empty((len(frames), frames.shape[1] * scale[0], frames.shape[2] * scale[1]),
                   np.float32)
    misfit = np.zeros(len(frames))
    batch = 1 if method == METHODS[2] else batch
    for i in range(0, len(frames), batch):
        s = slice(i, i + batch)
        # Work with every frame at about the same brightness: float32 and fixed steps.
        level = np.maximum(np.abs(frames[s]).max((1, 2)), 1e-12)
        data = frames[s] / level[:, None, None]
        op = _Blur(xp, data.shape, kernels[s], scale)
        x = xp.asarray(op.start(data), xp.float32)
        y = xp.asarray(data, xp.float32)
        lam = xp.asarray((strength * noise[s] / level)[:, None, None], xp.float32)
        if method == METHODS[0]:
            x = _admm(xp, op, x, lam, iterations, nonnegative, check)
        else:
            x = _gradient(xp, op, x, y, lam, method == METHODS[2], iterations, nonnegative,
                          check)
        r = op.measure(x) - y
        r = np.asarray(r.get() if xp is not np else r)
        misfit[s] = r.reshape(len(r), -1).std(1) * level / np.maximum(noise[s], 1e-12)
        x = op.crop(x)
        out[s] = np.asarray(x.get() if xp is not np else x) * level[:, None, None]
        if progress is not None:
            progress(min(i + batch, len(frames)))
    return out, misfit


def _gradient(xp, op, x, y, lam, bm3d, iterations, nonnegative, check):
    z, t = x, 1.0
    step = 1.0                       # the blur never amplifies, so 1 is a safe step
    for _ in range(iterations):
        check()
        v = z - step * op.gradient(z, y)
        if bm3d:
            f = v[0].get() if xp is not np else v[0]
            sigma = float(lam.ravel()[0])
            new = xp.asarray(_bm3d(f, sigma) if sigma > 0 else f, xp.float32)[None]
        else:
            new = _tv_prox(xp, v, lam * step, 20)
        if nonnegative:
            new = xp.maximum(new, 0)
        tn = (1 + (1 + 4 * t * t) ** 0.5) / 2
        z = new + (t - 1) / tn * (new - x)
        x, t = new, tn
    return x


def _admm(xp, op, y, lam, iterations, nonnegative, check):
    """Splits blur, gradient and positivity; each inner problem has a closed form."""
    rows, columns = op.full
    fy = xp.fft.fftfreq(rows).astype(xp.float32)[:, None]
    fx = xp.fft.rfftfreq(columns).astype(xp.float32)[None]
    lap = 4 * xp.sin(np.pi * fy) ** 2 + 4 * xp.sin(np.pi * fx) ** 2
    rho = xp.maximum(lam * 20, 1e-3)
    other = 0.05 if nonnegative else 0.0
    denominator = xp.abs(op.otf) ** 2 + rho * lap + other
    hy = op.back(y)
    x, u, v = y, None, None
    a = b = xp.zeros_like(y)
    c = xp.zeros_like(y)

    def forward(x):
        return xp.roll(x, -1, 1) - x, xp.roll(x, -1, 2) - x

    for _ in range(iterations):
        check()
        gx, gy = forward(x)
        u, v = gx + a, gy + b
        norm = xp.maximum(xp.sqrt(u * u + v * v), 1e-12)
        shrink = xp.maximum(1 - lam / rho / norm, 0)
        u, v = u * shrink, v * shrink
        w = xp.maximum(x + c, 0) if nonnegative else x
        a, b = a + gx - u, b + gy - v
        c = c + x - w if nonnegative else c
        p, q = u - a, v - b
        right = hy + rho * (xp.roll(p, 1, 1) - p + xp.roll(q, 1, 2) - q) + other * (w - c)
        x = xp.fft.irfft2(xp.fft.rfft2(right) / denominator, s=op.full).astype(xp.float32)
    return xp.maximum(x, 0) if nonnegative else x
