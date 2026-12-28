"""Separate the particles of a nanoparticle lattice, and find the lattice around each of them.

Volumes are (n0, n1, n2) arrays; positions are in the unit of the voxel size (nm), measured
from the middle of the volume. a is the lattice spacing (cell edge).
"""
import cupy as cp
import cupyx.scipy.ndimage as cn
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from skimage.segmentation import watershed

import lattice_kspace as K

METHODS = ['Particle fit, lattice seeds', 'Particle fit, blob seeds', 'Watershed, curvature seeds',
           'Watershed, blob seeds', 'Watershed, distance seeds', 'Local threshold only']


def _nothing():
    pass


def gauss(v, s):
    return cn.gaussian_filter(cp.asarray(v, cp.float32), s).get()


def norm(v):
    v = np.nan_to_num(np.asarray(v, np.float32), nan=0, posinf=0, neginf=0)
    if not (v > 0).any():
        raise ValueError('The volume has no positive values')
    return v / np.percentile(v[v > 0], 99)


def middle(shape):
    return (np.array(shape) - 1) / 2


# ---- finding the particles ------------------------------------------------------------

def solid(v, a):
    """Where there is sample at all. a in voxels from here on."""
    b = gauss(v, 0.6 * a)
    return b > 0.4 * np.percentile(b, 97)


def foreground(v, a):
    return (gauss(v, 0.5) > gauss(v, 0.5 * a)) & solid(v, a)


def _blobs(v, a):
    return -cn.gaussian_laplace(cp.asarray(v, cp.float32), 0.23 * a).get()


def _curvature(v, a):
    u = cn.gaussian_filter(cp.asarray(v, cp.float32), 0.2 * a)
    g = cp.gradient(u)
    h = [[cp.gradient(g[i], axis=j) for j in range(3)] for i in range(3)]
    d = (h[0][0] * (h[1][1] * h[2][2] - h[1][2]**2) - h[0][1] * (h[0][1] * h[2][2] - h[1][2]
         * h[0][2]) + h[0][2] * (h[0][1] * h[1][2] - h[1][1] * h[0][2]))
    return cp.where(h[0][0] + h[1][1] + h[2][2] < 0, cp.maximum(-d, 0), 0).get()


def _lattice(v, a):
    """Only the frequencies of a lattice with spacing a, where they stand out of the noise."""
    v = cp.asarray(v, cp.float32)
    f = cp.fft.rfftn(v - cn.gaussian_filter(v, 0.8 * a))
    axes = [cp.fft.fftfreq(n) for n in v.shape[:2]] + [cp.fft.rfftfreq(v.shape[2])]
    q = a * cp.sqrt(sum(k * k for k in cp.meshgrid(*axes, indexing='ij')))
    keep = sum(cp.exp(-((q - r) / 0.13)**2 / 2) for r in (1, 2**0.5, 3**0.5))
    power = cp.abs(f)**2
    shell = (20 * q).astype(int).ravel()
    mean = cp.bincount(shell, power.ravel()) / cp.maximum(cp.bincount(shell), 1)
    strong = cn.gaussian_filter(power / cp.maximum(mean[shell], 1e-30).reshape(power.shape), 1.0)
    return cp.fft.irfftn(f * keep * (strong > 1.3), v.shape).get()


def _distance(v, a):
    from scipy.ndimage import distance_transform_edt
    return gauss(distance_transform_edt(foreground(v, a)), 0.7)


def _peaks(response, a, allowed, separation=0.62):
    d = separation * a
    r = int(np.ceil(d))
    q = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
    response = cp.asarray(response, cp.float32)
    top = cn.maximum_filter(response, footprint=cp.asarray((q**2).sum(0) <= d * d))
    return cp.argwhere((response == top) & cp.asarray(allowed & (response.get() > 0))).get()


def _ball(radius):
    r = np.arange(-radius, radius + 1)
    return cp.asarray(np.stack(np.meshgrid(r, r, r, indexing='ij'), -1).reshape(-1, 3))


def _stamp(x, s, shape, ball):
    """Voxels and Gaussian values of the particles at x (voxels)."""
    n = cp.asarray(shape)
    i = cp.rint(x).astype(int)[:, None] + ball[None]
    ok = ((i >= 0) & (i < n)).all(-1)
    j = cp.minimum(cp.maximum(i, 0), n - 1)
    d = i - x[:, None]
    e = cp.exp(-(d**2).sum(-1) / (2 * s * s)) * ok
    return (j[..., 0] * n[1] + j[..., 1]) * n[2] + j[..., 2], d, e


def _fit(v, points, a, rounds=60, check=_nothing):
    """Positions and brightness of all particles together, so that neighbors do not pull."""
    s = 0.27 * a
    y = cp.asarray(v, cp.float32)
    ball = _ball(int(np.ceil(2.6 * s)))
    start = cp.asarray(points, cp.float32)
    x = start.copy()
    amount = cp.asarray(np.maximum(v[tuple(np.round(points).astype(int).T)], 0.05), cp.float32)
    for _ in range(rounds):
        check()
        f, d, e = _stamp(x, s, v.shape, ball)
        model = cp.bincount(f.ravel(), (amount[:, None] * e).ravel(), minlength=int(y.size))
        r = (y.ravel() - model)[f] * (e > 0)
        ee = cp.maximum((e * e).sum(1), 1e-6)
        amount = cp.maximum(amount + 0.5 * (r * e).sum(1) / ee, 0.02)
        g = (r[..., None] * e[..., None] * d).sum(1) / (s * s)
        x = x + 0.5 * cp.clip(g / (amount * ee / (2 * s * s))[:, None], -0.3, 0.3)
        x = start + cp.clip(x - start, -0.4 * a, 0.4 * a)
    return x.get(), amount.get()


def find_particles(v, a, method=METHODS[0], weakest=0.3, check=_nothing):
    """(labels, positions in voxels, brightness). v from norm(), a in voxels."""
    if a < 3:
        raise ValueError('The particle spacing must be at least 3 voxels, it is %.1f' % a)
    mask = foreground(v, a)
    if method == METHODS[5]:
        labels, n = cn.label(cp.asarray(mask))
        size = cp.bincount(labels.ravel(), minlength=n + 1)
        keep = size >= 0.03 * a**3
        keep[0] = False
        new = cp.cumsum(keep) * keep
        labels = new[labels].astype(cp.int32)
        n = int(labels.max())
        if not n:
            raise ValueError('No particle was found')
        from scipy.ndimage import center_of_mass
        labels = labels.get()
        at = np.array(center_of_mass(v, labels, np.arange(1, n + 1)))
        return labels, at, _brightness(v, at)
    if method == METHODS[4]:
        points = _peaks(_distance(v, a), a, mask, 0.5).astype(float)
    elif method == METHODS[0]:
        points = _peaks(_lattice(v, a), a, solid(v, a)).astype(float)
    elif method == METHODS[2]:
        points = _peaks(_curvature(v, a), a, solid(v, a)).astype(float)
    else:
        points = _peaks(_blobs(v, a), a, solid(v, a)).astype(float)
    if not len(points):
        raise ValueError('No particle was found. Is the lattice spacing right?')
    if method in METHODS[:2]:
        points, amount = _fit(v, points, a, check=check)
        keep = amount > weakest * np.median(amount)
        points, amount = points[keep], amount[keep]
        drop = set()
        for i, j in cKDTree(points).query_pairs(0.6 * a):
            drop.add(j if amount[i] >= amount[j] else i)
        points = np.delete(points, list(drop), 0)
        amount = np.delete(amount, list(drop))
    else:
        amount = _brightness(v, points)
    return grow(v, points, mask), points, amount


def _brightness(v, points):
    return K.sample(cp.asarray(v, cp.float32), cp.asarray(points.T, cp.float32)).get()


def grow(v, points, mask, reach=None):
    """Regions around the points inside the mask (seeded watershed)."""
    seeds = np.zeros(v.shape, np.int32)
    p = np.clip(np.round(points).astype(int), 0, np.array(v.shape) - 1)
    seeds[tuple(p.T)] = np.arange(1, len(p) + 1)
    if reach:
        from scipy.ndimage import distance_transform_edt
        mask = mask & (distance_transform_edt(seeds == 0) <= reach)
    return watershed(-gauss(v, 0.7), seeds, mask=mask | (seeds > 0))


# ---- the lattice around each particle --------------------------------------------------

def measure_spacing(volume, voxel, low, high):
    """Cell edge of a simple cubic lattice from the strongest crystal in k-space."""
    s = K.Spectrum(volume, voxel, (low + high) / 2)
    domains, _, _ = K.find_domains(s, 'simple cubic', 0, (low, high), count=1)
    # The search always returns its best guess. Simulated lattices score above 4, also with
    # as much noise as signal; noise and smooth shapes below 1.6. The edges of a block can
    # score high, but with a cell outside the range.
    cell = np.mean(domains[0]['cell']) if domains else 0
    if not domains or domains[0]['score'] < 2 or not 0.95 * low <= cell <= 1.05 * high:
        raise ValueError('No particle lattice was found with a spacing between %g and %g. Change '
                         'the smallest and largest spacing, or enter the spacing.' % (low, high))
    return float(cell)


def local_lattice(x, a, near=26):
    """Cell vectors (columns) at each particle and how well its neighbors follow them (0-1)."""
    x = np.asarray(x, float)
    near = min(near, len(x) - 1)
    cells, quality = np.zeros((len(x), 3, 3)), np.zeros(len(x))
    if near < 6:
        return cells, quality
    turns = cp.asarray(Rotation.random(1500, random_state=0).as_matrix(), cp.float32)
    _, index = cKDTree(x).query(x, near + 1, distance_upper_bound=2.1 * a)
    for s in range(0, len(x), 400):
        ii = index[s:s + 400, 1:]
        ok = ii < len(x)
        d = x[np.minimum(ii, len(x) - 1)] - x[s:s + 400, None]
        u = cp.einsum('rij,nki->nrkj', turns, cp.asarray(d, cp.float32)) / a
        gpu_ok = cp.asarray(ok)
        fit = ((cp.cos(2 * cp.pi * u).mean(-1) * gpu_ok[:, None]).sum(-1)
               / cp.maximum(gpu_ok.sum(-1), 1)[:, None])
        first, value = turns[fit.argmax(1)].get(), fit.max(1).get()
        for k in range(len(d)):
            m, share = first[k] * a, 0.0
            for tolerance in (0.35, 0.3, 0.25):
                n = np.linalg.solve(m, d[k][ok[k]].T).T
                r = np.round(n)
                use = ((abs(n - r).max(1) < tolerance) & (abs(r).max(1) > 0)
                       & (abs(r).max(1) <= 2))
                if use.sum() < 6 or np.linalg.matrix_rank(r[use]) < 3:
                    share = 0.0
                    break
                m = np.linalg.lstsq(r[use], d[k][ok[k]][use], rcond=None)[0].T
                share = use.sum() / ok[k].sum()
                if abs(np.linalg.det(m)) < 0.1 * a**3:
                    share = 0.0
                    break
            cells[s + k] = m
            regular = (abs(np.linalg.norm(m, axis=0) / a - 1) < 0.2).all()
            quality[s + k] = value[k] * share * regular
    return cells, quality


def write_table(path, table):
    names = list(table)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        f.write(','.join(names) + '\n')
        for row in zip(*(table[k] for k in names)):
            f.write(','.join('%d' % q if isinstance(q, (int, np.integer)) else
                             q if isinstance(q, str) else '%.6g' % q for q in row) + '\n')
