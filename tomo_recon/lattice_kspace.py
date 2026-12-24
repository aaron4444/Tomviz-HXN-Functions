"""Lattice peaks of a volume in k-space: find them, sort them into crystals (domains) with
their Miller indices, and filter each crystal back to real space.

Positions in k-space are cycles per unit of the voxel size (1/nm when voxels are in nm).
"""
import itertools

import cupy as cp
import cupyx.scipy.ndimage as cn
import numpy as np
from scipy.spatial.transform import Rotation

# One of each pair hkl, -h-k-l, by lattice type, from the longest spacing on.
FAMILIES = {
    'simple cubic': ((1, 0, 0), (1, 1, 0), (1, 1, 1)),
    'fcc': ((1, 1, 1), (2, 0, 0), (2, 2, 0)),
    'bcc': ((1, 1, 0), (2, 0, 0), (2, 1, 1)),
}
TYPES = list(FAMILIES)
PEAKS_ONLY = 'single peaks'          # no lattice: every peak is treated on its own


def _nothing():
    pass


def sample(volume, at):
    """Linear interpolation at positions (3, ...), 0 outside. CuPy's own reads past the end of
    the array at the border, which gives random values."""
    shape = at.shape[1:]
    at = cp.asarray(at, cp.float32).reshape(3, -1)
    ok = cp.ones(at.shape[1], bool)
    safe = []
    for q, n in zip(at, volume.shape):
        ok &= (q >= 0) & (q <= n - 1)
        safe.append(cp.clip(q, 0, n - 1.001))
    return (cn.map_coordinates(volume, cp.stack(safe), order=1) * ok).reshape(shape)


def reflections(kind):
    out = []
    for family in FAMILIES[kind]:
        found = set()
        for p in itertools.permutations(family):
            for signs in itertools.product((1, -1), repeat=3):
                v = tuple(s * k for s, k in zip(signs, p))
                if tuple(-k for k in v) not in found:
                    found.add(v)
        out += sorted(found, reverse=True)
    return np.array(out, float)


def shortest(kind):
    """Length of the first reflection, in units of 1/a."""
    return float(np.linalg.norm(FAMILIES[kind][0]))


def misorientation(a, b):
    """Smallest angle in degrees between two cubic crystals (matrices as in find_domains)."""
    def turn(m):
        u, _, v = np.linalg.svd(m)
        q = u @ v
        return q * np.sign(np.linalg.det(q))
    change = turn(a) @ turn(b).T
    group = Rotation.create_group('O').as_matrix()
    trace = np.einsum('nij,ji->n', group, change)
    return float(np.degrees(np.arccos(np.clip((trace.max() - 1) / 2, -1, 1))))


class Spectrum:
    """Fourier transform of a volume without its outline and slow changes."""

    def __init__(self, volume, spacing, spacing_guess):
        v = cp.asarray(np.nan_to_num(np.asarray(volume, np.float32), nan=0, posinf=0, neginf=0))
        self.spacing = np.asarray(spacing, float)
        width = [spacing_guess / s for s in self.spacing]
        slow = cn.gaussian_filter(v, [0.8 * w for w in width])
        body = cn.gaussian_filter(v, [1.0 * w for w in width])
        top = float(cp.percentile(body[::2, ::2, ::2], 99))
        if not top > 0:
            raise ValueError('The volume is empty')
        self.inside = cn.gaussian_filter((body > 0.4 * top).astype(cp.float32),
                                         [0.5 * w for w in width])
        self.shape = v.shape
        self.detail = (v - slow) * self.inside
        self.f = cp.fft.rfftn(self.detail)
        n = self.shape
        self.axes = [cp.fft.fftfreq(n[0], self.spacing[0]).astype(cp.float32),
                     cp.fft.fftfreq(n[1], self.spacing[1]).astype(cp.float32),
                     cp.fft.rfftfreq(n[2], self.spacing[2]).astype(cp.float32)]
        self.bin = np.array([1 / (k * s) for k, s in zip(n, self.spacing)])

    def radius(self):
        a, b, c = self.axes
        return cp.sqrt(a[:, None, None]**2 + b[None, :, None]**2 + c[None, None]**2)

    def cube(self, limit):
        """Power within |k| < limit, divided by its median at the same |k|, on a regular grid
        centered on zero. Returns (cube, step)."""
        step = float(self.bin.max())
        half = int(np.ceil(limit / step))
        r = self.radius()
        power = cp.abs(self.f)**2
        shell = (r / step).astype(cp.int32)
        flat = shell.ravel()
        order = cp.lexsort(cp.stack([power.ravel(), flat.astype(cp.float32)]))
        count = cp.bincount(flat)
        start = cp.cumsum(count) - count
        median = power.ravel()[order][cp.minimum(start + count // 2, flat.size - 1)]
        white = power / cp.maximum(median[shell], 1e-30)
        full = cp.concatenate([cp.fft.fftshift(white, (0, 1))], 0)
        # The grid is resampled so that its steps are equal in all directions.
        k = cp.arange(-half, half + 1, dtype=cp.float32) * step
        x, y, z = cp.meshgrid(k, k, k, indexing='ij')
        flip = z < 0
        at = []
        for q, n, b in ((cp.where(flip, -x, x), self.shape[0], self.bin[0]),
                        (cp.where(flip, -y, y), self.shape[1], self.bin[1])):
            at.append(q / b + n // 2)
        at.append(cp.abs(z) / self.bin[2])
        return sample(full, cp.stack(at)), step


def _score(cube, step, vectors):
    """Mean strength of the spots at vectors (candidates, spots, 3), strong ones limited."""
    half = cube.shape[0] // 2
    p = vectors / step + half
    return sample(cube, cp.moveaxis(p, -1, 0)).mean(1)


def find_domains(spectrum, kind='simple cubic', cell=0.0, cell_range=(40., 70.), count=8,
                 minimum=0.25, merge=12.0, seed=0, check=_nothing):
    """Crystals whose spots are in the spectrum, strongest first.

    Each is a dict: matrix (rows: a*, b*, c*), cell, score, and its spots (hkl, positions,
    strengths). A bent crystal has smeared spots; they are found as several crystals turned
    a little, and those within merge degrees become one, with more than one spot per hkl.
    minimum: weakest crystal to accept, as a share of the strongest.
    """
    hkl = reflections(kind)
    cells = [cell] if cell > 0 else list(np.linspace(cell_range[0], cell_range[1], 25))
    limit = 1.15 * np.linalg.norm(hkl, axis=1).max() / min(cells)
    cube, step = spectrum.cube(min(limit, 0.5 / spectrum.spacing.max()))
    # The logarithm keeps one bright spot from passing as a whole crystal.
    smooth = cp.log(cp.maximum(cn.gaussian_filter(cube, 1.0), 1.0))
    grid = cp.arange(cube.shape[0], dtype=cp.float32) - cube.shape[0] // 2
    turns = cp.asarray(Rotation.random(30000, random_state=seed).as_matrix(), cp.float32)
    base = cp.asarray(hkl, cp.float32)
    spots = cp.einsum('nij,kj->nki', turns, base)
    rng = np.random.default_rng(seed)
    out = []
    work = smooth.copy()
    turn_limit = 6 * count
    strongest = 0.0
    while turn_limit > 0:
        turn_limit -= 1
        check()
        best = None
        for a in cells:
            for i in range(0, len(turns), 6000):
                s = _score(work, step, spots[i:i + 6000] / a)
                j = int(s.argmax())
                if best is None or float(s[j]) > best[0]:
                    best = (float(s[j]), turns[i + j].get().T / a, a)
        value, m, a = best
        width = 0.05
        for r in range(40):        # refine, also the shape of the cell
            trial = m[None] + rng.normal(0, width / a, (400, 3, 3))
            trial[0] = m
            s = _score(work, step, cp.asarray(np.einsum('kj,nji->nki', hkl, trial), cp.float32))
            j = int(s.argmax())
            value, m = float(s[j]), trial[j]
            width *= 0.9
        strongest = max(strongest, value)
        if value < minimum * strongest:
            break
        k = hkl @ m
        real = np.linalg.inv(m).T
        lengths = np.linalg.norm(real, axis=1)
        if cell <= 0 and len(cells) > 1:
            cells = [float(np.mean(lengths))]
        strengths = cp.exp(_values(smooth, step, k)).get()
        same = [d for d in out if misorientation(d['matrix'], m) < merge]
        plausible = np.abs(lengths / cells[0] - 1).max() < 0.2
        if same and plausible:
            d = same[0]
            named = _same_names(d['matrix'], k, d['hkl'][:len(hkl)])
            for key, new in (('positions', named[1]), ('strengths', strengths),
                             ('hkl', named[0])):
                d[key] = np.concatenate([d[key], new])
        elif plausible and len(out) < count:
            out.append(dict(matrix=m, cell=lengths, score=value, positions=k,
                            hkl=hkl.astype(int), strengths=strengths))
        for q in np.concatenate([k, -k]):      # spots are used once
            c = q / step
            d = ((grid[:, None, None] - c[0])**2 + (grid[None, :, None] - c[1])**2
                 + (grid[None, None] - c[2])**2)
            work[d < 2.5**2] = 0
    return out, cube, step


def _same_names(matrix, k, hkl):
    """Names of the spots k in a crystal that is turned only a little: the nearest hkl."""
    names, signed = [], []
    for q in k:
        d = np.concatenate([hkl @ matrix, -hkl @ matrix])
        j = int(np.linalg.norm(d - q, axis=1).argmin())
        names.append(hkl[j % len(hkl)])
        signed.append(q if j < len(hkl) else -q)
    return np.array(names), np.array(signed)


def _values(cube, step, k):
    p = cp.asarray(k / step + cube.shape[0] // 2, cp.float32)
    return sample(cube, p.T)


def _same_direction(found, k, merge):
    for d in found:
        first = d['positions'][0]
        cos = first @ k / np.linalg.norm(first) / np.linalg.norm(k)
        if (np.degrees(np.arccos(min(abs(cos), 1))) < merge
                and abs(np.linalg.norm(k) / np.linalg.norm(first) - 1) < 0.35):
            return d, np.sign(cos)
    return None


def find_peaks(spectrum, longest, shortest_spacing, count=8, minimum=0.25, merge=12.0,
               separation=4.0):
    """The strongest spots between two spacings, without assuming a lattice. Same output as
    find_domains, with hkl 0 0 0. The parts of a smeared spot, which are within merge degrees
    and 35 % in length of a stronger one, go into the same entry."""
    limit = min(1.1 / shortest_spacing, 0.5 / spectrum.spacing.max())
    cube, step = spectrum.cube(limit)
    smooth = cn.gaussian_filter(cube, 1.0)
    grid = (cp.arange(cube.shape[0], dtype=cp.float32) - cube.shape[0] // 2) * step
    r = cp.sqrt(grid[:, None, None]**2 + grid[None, :, None]**2 + grid[None, None]**2)
    r[:, :, :cube.shape[0] // 2] = 0               # half of k-space is enough
    work = cp.where((r > 1 / longest) & (r < 1 / shortest_spacing), smooth, 0)
    out = []
    for _ in range(8 * count):
        i = np.unravel_index(int(work.argmax()), work.shape)
        value = float(work[i])
        if value <= 1 or (out and np.log(value) < minimum * out[0]['score']):
            break
        k = np.array([float(grid[j]) for j in i])
        near = _same_direction(out, k, merge)
        if near is not None:
            d, sign = near
            d['positions'] = np.concatenate([d['positions'], sign * k[None]])
            d['hkl'] = np.zeros((len(d['positions']), 3), int)
            d['strengths'] = np.append(d['strengths'], value)
        elif len(out) < count:
            out.append(dict(matrix=None, cell=np.array([1 / np.linalg.norm(k)]),
                            score=float(np.log(value)), positions=k[None],
                            hkl=np.zeros((1, 3), int), strengths=np.array([value])))
        near = [cp.abs(grid - q) for q in k]
        work[(near[0][:, None, None]**2 + near[1][None, :, None]**2
              + near[2][None, None]**2) < (separation * step)**2] = 0
        for q in (-k,):
            work[((grid[:, None, None] - q[0])**2 + (grid[None, :, None] - q[1])**2
                  + (grid[None, None] - q[2])**2) < (separation * step)**2] = 0
    if not out:
        raise ValueError('No peak was found between these two spacings')
    return out, cube, step


def label_cube(domains, cube, step, radius):
    """Balls around the spots. Returns (peak number, domain number, table). Both spots of a
    pair k, -k have the same number."""
    grid = cp.arange(cube.shape[0], dtype=cp.float32) - cube.shape[0] // 2
    peaks = cp.zeros(cube.shape, cp.float32)
    crystal = cp.zeros(cube.shape, cp.float32)
    r = max(radius / step, 1.0)
    table = []
    for d, domain in enumerate(domains, 1):
        for hkl, k, s in zip(domain['hkl'], domain['positions'], domain['strengths']):
            number = len(table) + 1
            for sign in (1, -1):
                c = sign * k / step
                ball = ((grid[:, None, None] - c[0])**2 + (grid[None, :, None] - c[1])**2
                        + (grid[None, None] - c[2])**2) <= r * r
                peaks[ball], crystal[ball] = number, d
            table.append(dict(peak=number, domain=d, h=int(hkl[0]), k=int(hkl[1]),
                              l=int(hkl[2]), kx=float(k[0]), ky=float(k[1]), kz=float(k[2]),
                              spacing=float(1 / np.linalg.norm(k)), strength=float(s)))
    return peaks.get(), crystal.get(), table


def filter_domains(spectrum, domains, radius, threshold=0.3, weakest=2.0, only=0,
                   check=_nothing):
    """Real space with only the lattice spots.

    radius: half width of the window around each spot; details of the domains finer than
    about 1/(2 radius) are lost. Returns (filtered, domain number, strength of the winner).
    """
    a, b, c = spectrum.axes
    filtered = cp.zeros(spectrum.shape, cp.float32)
    best = cp.zeros(spectrum.shape, cp.float32)
    label = cp.zeros(spectrum.shape, cp.int16)
    full = cp.fft.fftn(spectrum.detail)
    cz = cp.fft.fftfreq(spectrum.shape[2], spectrum.spacing[2]).astype(cp.float32)
    sigma = radius / 2
    for d, domain in enumerate(domains, 1):
        check()
        power = cp.zeros(spectrum.shape, cp.float32)
        used = 0
        for k, s in zip(domain['positions'], domain['strengths']):
            if s < weakest:
                continue
            w = [cp.exp(-(q - v)**2 / (2 * sigma**2)) for q, v in zip((a, b, cz), k)]
            wave = cp.fft.ifftn(full * w[0][:, None, None] * w[1][None, :, None]
                                * w[2][None, None])
            power += wave.real**2 + wave.imag**2
            if only in (0, d):
                filtered += 2 * wave.real
            used += 1
        if not used:
            continue
        power = cp.sqrt(power)
        win = power > best
        label[win] = d
        best = cp.maximum(best, power)
    inside = spectrum.inside > 0.5
    top = float(cp.percentile(best[inside], 95)) if bool(inside.any()) else 1.0
    label[(best < threshold * top) | ~inside] = 0
    return filtered.get(), label.get(), (best / max(top, 1e-30)).get()
