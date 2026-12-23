"""Fused multi-modal tomography: element volumes from element maps and a structural image.

The idea is that of Schwartz et al., Nat. Commun. 15, 3555 (2024): all element volumes are
reconstructed together, and their sum must also reproduce the projections of the HAADF
image, or here of the ptychographic phase. This is an independent implementation. It finds
nonnegative volumes x_i that minimize

    1/2 sum_i |blur(A x_i) - d_i|^2 / noise_i^2          the element projections
  + influence * huber( F(A' sum_i w_i x_i^gamma - s) / sigma )      the structural image
  + smoothing * sum_i TV(x_i) / noise_i                  3D total variation

A and A' project at the angles of the maps and of the structural image, which may differ:
HAADF is often recorded at many more tilts than EDS. w_i and gamma are fitted to the data,
F removes the smooth part if it cannot be trusted, and sigma is what the fit leaves over.
"""
import numpy as np

from fuse_modalities import (GAMMAS, SMOOTH, _find_shift, _fine, _fit, _gauss, _power, _shift,
                             estimate_noise)
from gpu_projector import GpuTiltedAxisProjector
from resire import largest_eigenvalue


def _tv3(xp, f, strength, iterations=6):
    """3D total variation denoising of one volume."""
    if strength <= 0:
        return f
    p = [xp.zeros_like(f) for _ in range(3)]
    q = [a.copy() for a in p]
    t = 1.0

    def divergence(q):
        out = xp.zeros_like(f)
        for axis, a in enumerate(q):
            a = xp.moveaxis(a, axis, 0)
            o = xp.moveaxis(out, axis, 0)
            o[:-1] += a[:-1]
            o[1:] -= a[:-1]
        return out
    for _ in range(iterations):
        u = f + strength * divergence(q)
        new = []
        for axis, a in enumerate(q):
            g = xp.zeros_like(f)
            xp.moveaxis(g, axis, 0)[:-1] = xp.diff(xp.moveaxis(u, axis, 0), axis=0)
            new.append(a + g / (12 * strength))
        size = xp.maximum(xp.sqrt(new[0] ** 2 + new[1] ** 2 + new[2] ** 2), 1)
        new = [a / size for a in new]
        tn = (1 + (1 + 4 * t * t) ** 0.5) / 2
        q = [a + (t - 1) / tn * (a - b) for a, b in zip(new, p)]
        p, t = new, tn
    return f + strength * divergence(p)


class Structure:
    """How the structural image relates to the element volumes."""

    def __init__(self, weights, gamma, sign, sigma, explained, shifts, blur, images):
        self.weights, self.gamma, self.sign, self.sigma = weights, gamma, sign, sigma
        self.explained, self.shifts, self.blur, self.images = explained, shifts, blur, images


class Problem:
    """Element maps (elements, angles, rows, columns) and structural images (angles, rows,
    columns), aligned, rows along the rotation axis."""

    def __init__(self, maps, angles, structure, structure_angles, center=None, axis_tilt=0.0,
                 reference_row=None, blur=0.0, gamma=1.0, width=SMOOTH, sign=None,
                 max_shift=2.0, check=None):
        import cupy as cp
        self.xp = cp
        self.check = check or (lambda: None)
        maps = np.nan_to_num(np.asarray(maps, np.float32))
        structure = np.nan_to_num(np.asarray(structure, np.float32))
        if maps.shape[2:] != structure.shape[1:]:
            raise ValueError('The maps (%d x %d) and the structural images (%d x %d) must have '
                             'the same pixels' % (*maps.shape[2:], *structure.shape[1:]))
        geometry = dict(rotation_center=center, axis_tilt_deg=axis_tilt,
                        axis_reference_row=reference_row, check=self.check)
        self.geometry = geometry
        self.A = GpuTiltedAxisProjector(maps.shape[2:], angles, **geometry)
        same = len(angles) == len(structure_angles) and np.allclose(angles, structure_angles)
        self.B = self.A if same else GpuTiltedAxisProjector(maps.shape[2:], structure_angles,
                                                            **geometry)
        self.noise = np.maximum(
            [np.sqrt(np.mean(estimate_noise(m) ** 2)) for m in maps],
            1e-6 * np.maximum(maps.max((1, 2, 3)), 1e-20))
        self.maps, self.structure = maps, structure
        # Alignment fills the borders of moved images with zeros.
        from scipy.ndimage import binary_erosion
        self.mask = np.stack([binary_erosion(s != 0, iterations=2, border_value=1)
                              if (s == 0).mean() < 0.9 else np.zeros(s.shape, bool)
                              for s in structure]).astype(np.float32)
        for s, m in zip(structure, self.mask):
            if (s == 0).mean() > 0.02 and m.mean() < 0.5:        # dark background, not a border
                m[:] = 1
        self.blur, self.gamma, self.width = float(blur), gamma, width
        self.sign, self.max_shift = sign, float(max_shift)
        ones = cp.ones((len(angles), *maps.shape[2:]), cp.float32)
        self.LA = 1.05 * largest_eigenvalue(self.A, ones)
        self.LB = self.LA if same else 1.05 * largest_eigenvalue(
            self.B, cp.ones((len(structure_angles), *maps.shape[2:]), cp.float32))

    def _gradient_maps(self, x, d):
        r = _gauss(self.xp, self.A.forward(x), self.blur) - d
        return self.A.adjoint(_gauss(self.xp, r, self.blur))

    def solve(self, maps=None, found=None, influence=0.0, smoothing=0.5, iterations=60,
              start=None, progress=None):
        """Volumes (elements, rows, depth, columns), as a CuPy array in units of the noise."""
        xp = self.xp
        maps = self.maps if maps is None else maps
        ne = len(maps)
        smoothing = np.broadcast_to(np.asarray(smoothing, float), (ne,))
        d = [xp.asarray(m / n) for m, n in zip(maps, self.noise)]
        x = [xp.zeros(self.A.volume_shape, xp.float32) for _ in d] if start is None else \
            [a.copy() for a in start]
        z, t = list(x), 1.0
        L = [self.LA] * ne
        fused = found is not None and influence > 0
        if fused:
            g = found.gamma
            sigma = xp.asarray(found.sigma, xp.float32)[:, None, None]
            s = xp.asarray(found.images)
            m = xp.asarray(self.mask)
            a = [float(w * n ** g) for w, n in zip(found.weights, self.noise)]
            top = [float(xp.percentile(v[::2, ::2, ::2], 99.9)) * 1.3 + 1e-6 for v in x]
            slope = [w * g * q ** (g - 1) for w, q in zip(a, top)]
            # A step of its own for every element (separable bound of the coupled term), so
            # that elements the image hardly shows are not slowed down by the others.
            both = influence * self.LB * sum(slope) / float((sigma ** 2).min())
            L = [self.LA + both * v for v in slope]
        for k in range(int(iterations)):
            self.check()
            back = None
            if fused:
                total = sum(w * _power(xp, v, g) for w, v in zip(a, z) if w > 0)
                r = _fine(xp, self.B.forward(total) - s, m, self.width) / sigma
                r = xp.clip(r, -2, 2) * m
                r = _fine(xp, r, m, None) if self.width is None else r - _gauss(xp, r, self.width)
                back = influence * self.B.adjoint(r / sigma)
            new = []
            for i in range(ne):
                gradient = self._gradient_maps(z[i], d[i])
                if fused and a[i] > 0:
                    gradient += a[i] * back if g == 1 else \
                        a[i] * g * xp.minimum(_power(xp, z[i], g - 1), top[i] ** (g - 1)) * back
                v = z[i] - gradient / L[i]
                new.append(xp.maximum(_tv3(xp, v, smoothing[i] * len(self.A.angles) ** .5 / L[i]), 0))
            tn = (1 + (1 + 4 * t * t) ** 0.5) / 2
            z = [b + (t - 1) / tn * (b - c) for b, c in zip(new, x)]
            x, t = new, tn
            if progress is not None:
                progress((k + 1) / iterations)
        return x

    def match(self, x):
        """Fit the structural images with projections of the volumes x (from solve())."""
        xp = self.xp
        pick = np.unique(np.linspace(0, len(self.B.angles) - 1, min(len(self.B.angles), 24))
                         .round().astype(int))
        cache = {}

        def projected(g):
            if g not in cache:
                cache[g] = np.stack([self.B.forward(_power(xp, v, g)).get() * n ** g
                                     for v, n in zip(x, self.noise)])
            return cache[g]
        gammas = GAMMAS if self.gamma is None else (float(self.gamma),)
        signs = (1, -1) if self.sign is None else (self.sign,)
        shifts, images = np.zeros((len(self.structure), 2)), self.structure
        best = None
        for step in range(2):
            self.check()
            trials = []
            for g in gammas:
                columns = projected(g)[:, pick]
                for sign in signs:
                    for b in (0.0, 1.0, 2.0) if self.blur == 0 else (self.blur,):
                        w, e = _fit(columns, sign * images[pick], self.mask[pick], b, self.width)
                        trials.append((e, -b, g, sign, tuple(w)))
            e, b, g, sign, w = max(trials)
            best = np.array(w), g, sign, e, -b
            model = np.tensordot(best[0], projected(g), 1).astype(np.float32)
            if step == 0 and self.max_shift > 0:
                a = _fine(np, _gauss(np, sign * self.structure, 0.7), self.mask, self.width)
                c = _fine(np, _gauss(np, model, 0.7), self.mask, self.width)
                shifts = np.array([_find_shift(p, q, self.max_shift)[0] for p, q in zip(a, c)])
                images = np.stack([_shift(p, s) for p, s in zip(self.structure, shifts)])
                signs, gammas = (sign,), gammas
        w, g, sign, explained, b = best
        images = (sign * images).astype(np.float32)
        rest = _fine(np, model - _gauss(np, images, b), self.mask, self.width)
        sigma = np.array([1.4826 * np.median(np.abs(r[m > 0])) if (m > 0).any() else np.inf
                          for r, m in zip(rest, self.mask)])
        good = np.isfinite(sigma)
        if not good.any():
            raise ValueError('The structural images are empty')
        sigma = np.maximum(sigma, 0.7 * max(np.median(sigma[good]), 1e-30))
        # Frames that do not look like the volumes get no say.
        corr = np.array([np.corrcoef(p[m > 0], q[m > 0])[0, 1] if (m > 0).sum() > 9 else 0
                         for p, q, m in zip(_fine(np, images, self.mask, self.width),
                                            _fine(np, model, self.mask, self.width), self.mask)])
        corr = np.nan_to_num(corr)
        failed = (corr < 0.5 * np.median(corr)) | ~good
        sigma[failed] = 1e6 * sigma[~failed].max() if (~failed).any() else 1.0
        found = Structure(w, g, sign, sigma, float(explained), shifts, b, images)
        found.failed, found.correlation = np.where(failed)[0], corr
        found.share = w * np.array([_fine(np, p, self.mask, self.width).std()
                                    for p in projected(g)])
        found.share = found.share / max(found.share.sum(), 1e-30)
        return found

    def physical(self, x):
        """NumPy volumes in the units of the maps per pixel."""
        return np.stack([v.get() * n for v, n in zip(x, self.noise)]).astype(np.float32)

    def prediction_error(self, x, maps, angles):
        """Squared error per element in predicting projections at other angles, in units of
        their noise. Lower is better; about 1 is what noise alone gives."""
        A = GpuTiltedAxisProjector(maps.shape[2:], angles, **self.geometry)
        return np.array([
            ((_gauss(self.xp, A.forward(v), self.blur).get() - m / n) ** 2).mean()
            for v, n, m in zip(x, self.noise, maps)])
