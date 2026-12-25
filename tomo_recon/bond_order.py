"""Local bond order (q4, q6) of particles, and the crystals (domains) their bonds belong to.

After J. A. Logan, A. Michelson, A. Pattammattel, H. Yan, O. Gang and A. V. Tkachenko,
"Symmetry-specific characterization of bond orientation order in DNA-assembled nanoparticle
lattices", J. Chem. Phys. 2023, arXiv:2309.15939. Written from the paper; "Eq." below are its
equations. A bond is the line between two neighbors. Positions are (n, 3) arrays in any unit.
"""
import cupy as cp
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# Bond directions of each lattice (one of each opposite pair), and the end of the first shell
# of neighbors in units of the nearest distance.
_AXES = np.eye(3)
_FACES = np.array([(1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)]) / 2**0.5
_CORNERS = np.array([(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)]) / 3**0.5
LATTICES = {
    'simple cubic': (_AXES, 1.207),
    'face-centered cubic': (_FACES, 1.207),
    'body-centered cubic': (_CORNERS, 1.077),
    'cubic diamond': (_CORNERS, 1.31),
}
NAMES = list(LATTICES)


def _nothing():
    pass


def cubic(b):
    """(b*4, b*6) of unit vectors given in the axes of the crystal: Eq. 5 and 9, with sign."""
    x, y, z = (b[..., i]**2 for i in range(3))
    four = x * x + y * y + z * z - 0.6
    six = x * y * z + four / 22 - 1 / 105
    return (7 / 12)**0.5 * four / 0.4, 8**-0.5 * six / (0.4 / 22 - 1 / 105)


def ideal(lattice):
    """(q4, q6) of the perfect lattice, with the sign of b*4 and b*6."""
    return tuple(float(q.mean()) for q in cubic(LATTICES[lattice][0]))


# ---- neighbors ------------------------------------------------------------------------

def nearest_distance(x):
    """Most frequent distance to the nearest neighbors, from the pair distribution."""
    d = cKDTree(x).query(x, min(7, len(x)))[0][:, 1:]
    rough = np.median(d[:, 0])
    pairs = cKDTree(x).query_pairs(2.5 * rough, output_type='ndarray')
    r = np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1)
    edges = np.linspace(0.5, 2.5, 101) * rough
    middle = (edges[1:] + edges[:-1]) / 2
    count = np.histogram(r, edges)[0] / middle**2
    count = np.convolve(np.pad(count, 4, 'edge'), np.hanning(11)[1:-1] / 5, 'valid')
    peaks = [i for i in range(1, 99) if count[i] >= max(count[i - 1], count[i + 1])
             and count[i] > 0.5 * count.max()]
    return float(middle[peaks[0] if peaks else count.argmax()])


def find_bonds(x, shortest, longest):
    """(pairs of particles, unit vectors)"""
    pairs = cKDTree(x).query_pairs(longest, output_type='ndarray')
    d = x[pairs[:, 1]] - x[pairs[:, 0]]
    r = np.linalg.norm(d, axis=1)
    keep = r > max(shortest, 1e-9)
    return pairs[keep], d[keep] / r[keep, None]


def steinhardt(pairs, b, n):
    """(q4, q6, number of neighbors) of each particle: the usual rotation-free values.
    From sums over pairs of bonds (addition theorem), which avoids spherical harmonics."""
    ends = np.concatenate([pairs[:, 0], pairs[:, 1]])
    both = np.concatenate([b, b])[np.argsort(ends, kind='stable')]
    count = np.bincount(ends, minlength=n)
    start = np.r_[0, np.cumsum(count)]
    q = np.full((2, n), np.nan)
    for k in np.unique(count[count > 0]):
        which = np.flatnonzero(count == k)
        v = both[start[which][:, None] + np.arange(k)]
        c = np.einsum('nik,njk->nij', v, v)**2
        p4 = (35 * c**2 - 30 * c + 3) / 8
        p6 = (231 * c**3 - 315 * c**2 + 105 * c - 5) / 16
        for row, p in zip(q, (p4, p6)):
            row[which] = np.sqrt(np.maximum(p.mean((1, 2)), 0))
    return q[0], q[1], count


# ---- orientation ----------------------------------------------------------------------

_TURNS = None


def _turns():
    global _TURNS
    if _TURNS is None:
        _TURNS = Rotation.random(6000, random_state=0).as_matrix()
    return _TURNS


def signal(b, turns, lattice):
    """How well bonds fit the lattice in each orientation: 1 is a perfect crystal, about 0
    no order. It is Eq. 11 for l = 4 and 6 together. Columns of a turn are the crystal axes."""
    want = ideal(lattice)
    size = want[0]**2 + want[1]**2
    out = []
    b = cp.asarray(b, cp.float32)
    for s in range(0, len(turns), 100):
        r = cp.asarray(turns[s:s + 100], cp.float32)
        four = six = 0
        for t in range(0, len(b), 50000):
            u = cp.einsum('ni,rij->rnj', b[t:t + 50000], r)
            f, g = cubic(u)
            four, six = four + f.sum(1), six + g.sum(1)
        out.append((four * want[0] + six * want[1]) / size / len(b))
    return cp.concatenate(out).get()


def _match(b, turn, lattice):
    """(index of the closest lattice direction with sign, angle to it in degrees)"""
    u = b @ turn
    c = u @ LATTICES[lattice][0].T
    i = np.abs(c).argmax(1)
    c = c[np.arange(len(c)), i]
    return i, np.sign(c), np.degrees(np.arccos(np.minimum(np.abs(c), 1)))


def _turn_from(m):
    """The rotation closest to a sum of (bond x lattice direction)."""
    u, _, v = np.linalg.svd(m)
    s = np.ones(m.shape[:-1])
    s[..., 2] = np.linalg.det(u @ v)
    return (u * s[..., None, :]) @ v


def best_turn(b, lattice, tolerance):
    """Orientation with the strongest signal, refined on the bonds that fit it."""
    # Where crystals are mixed the signal peaks between them, and a grid step is about 5
    # degrees. So follow several of the best, and keep the one that most bonds fit.
    turns = _turns()
    starts = []
    for k in np.argsort(-signal(b, turns, lattice)):
        if all(misorientation(turns[k], q) > 6 for q in starts):
            starts.append(turns[k])
            if len(starts) == 8:
                break
    directions = LATTICES[lattice][0]
    best, most = starts[0], -1
    for turn in starts:
        for limit in np.r_[np.linspace(max(12, tolerance), tolerance, 6), [tolerance] * 6]:
            i, sign, angle = _match(b, turn, lattice)
            use = angle < limit
            if use.sum() < 3:
                break
            turn = _turn_from(np.einsum('ni,nj->ij', b[use],
                                        sign[use, None] * directions[i[use]]))
        fitting = (_match(b, turn, lattice)[2] < tolerance).sum()
        if fitting > most:
            best, most = turn, fitting
    return best


def misorientation(a, b):
    """Smallest angle between two cubic crystals."""
    c = _SYMMETRY @ (a.T @ b)
    return float(np.degrees(np.arccos(np.clip((np.trace(c, axis1=1, axis2=2).max() - 1) / 2,
                                              -1, 1))))


_SYMMETRY = Rotation.create_group('O').as_matrix()


# ---- domains --------------------------------------------------------------------------

def _pieces(pairs, n):
    """Particles joined by bonds (percolation): (piece of each particle, sizes)"""
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (n, n))
    _, piece = connected_components(g, directed=False)
    return piece, np.bincount(piece)


def find_domains(pairs, b, n, lattice, tolerance=10.0, smallest=50, count=12, check=_nothing):
    """(domain of each particle from 1, list of domains).

    Repeats: strongest orientation of the bonds that are left; bonds along it; particles that
    these bonds join (percolation); take them out. Crystals that touch and are turned by less
    than about twice the tolerance can come out as one."""
    domain, found = np.zeros(n, int), []
    spent = np.zeros(len(pairs), bool)
    misses = 0
    while len(found) < count and misses < 3:
        check()
        left = (domain[pairs] == 0).all(1)
        if (left & ~spent).sum() < smallest:
            break
        turn = best_turn(b[left & ~spent], lattice, tolerance)
        fits = left & (_match(b, turn, lattice)[2] < tolerance)
        piece, size = _pieces(pairs[fits], n)
        large = [p for p in np.argsort(-size, kind='stable') if size[p] >= smallest]
        if not large:           # these bonds are scattered: look for another orientation
            spent |= fits
            misses += 1
            continue
        misses = 0
        for p in large[:count - len(found)]:
            domain[piece == p] = len(found) + 1
            found.append(dict(turn=turn, particles=int(size[p])))
    order = np.argsort([-d['particles'] for d in found], kind='stable')
    rename = np.zeros(len(found) + 1, int)
    rename[order + 1] = np.arange(1, len(found) + 1)
    return rename[domain], [found[i] for i in order]


def symmetric_order(pairs, b, domain, domains, lattice):
    """(s4, s6, match) of each particle: the mean of b*4 and b*6 over its bonds, in the
    orientation of its domain; match is 1 in the perfect lattice. Particles outside all domains
    take the domain that fits them best."""
    n, want = len(domain), ideal(lattice)
    size = want[0]**2 + want[1]**2
    ends = np.concatenate([pairs[:, 0], pairs[:, 1]])
    count = np.maximum(np.bincount(ends, minlength=n), 1)
    s4, s6, match = np.zeros(n), np.zeros(n), np.full(n, -np.inf)
    for k, d in enumerate(domains, 1):
        f, g = (np.bincount(ends, np.tile(q, 2), n) / count for q in cubic(b @ d['turn']))
        m = (f * want[0] + g * want[1]) / size
        take = (domain == k) | ((domain == 0) & (m > match))
        s4[take], s6[take], match[take] = f[take], g[take], m[take]
    return s4, s6, np.where(np.isfinite(match), match, 0)


def analyze(x, lattice='simple cubic', longest=0.0, tolerance=10.0, smallest=50, count=12,
            check=_nothing):
    """Everything above in one call: a dictionary with one value per particle, and the domains.
    longest is the longest bond (0: from the measured nearest distance)."""
    x = np.asarray(x, float)
    if len(x) < 20:
        raise ValueError('Only %d particles; at least 20 are needed' % len(x))
    nearest = nearest_distance(x)
    longest = longest or LATTICES[lattice][1] * nearest
    pairs, b = find_bonds(x, 0.5 * nearest, longest)
    if len(pairs) < 20:
        raise ValueError('Almost no particle has a neighbor within %.1f' % longest)
    q4, q6, neighbors = steinhardt(pairs, b, len(x))
    domain, domains = find_domains(pairs, b, len(x), lattice, tolerance, smallest, count, check)
    s4, s6, match = symmetric_order(pairs, b, domain, domains, lattice)
    return dict(nearest=nearest, longest=longest, pairs=pairs, directions=b, q4=q4, q6=q6,
                neighbors=neighbors, domain=domain, domains=domains, s4=s4, s6=s6, match=match)


def axis_map(b, lattice, height=91):
    """Signal for each direction of a crystal axis (rows: 0 to 180 degrees from the third
    array axis, columns: -180 to 180 degrees around it), at the best turn about it: Eq. 12."""
    theta, phi = np.meshgrid(np.linspace(0, np.pi, height),
                             np.linspace(-np.pi, np.pi, 2 * height - 1), indexing='ij')
    third = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                      np.cos(theta)], -1).reshape(-1, 3)
    first = np.stack([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi),
                      -np.sin(theta)], -1).reshape(-1, 3)
    second = np.cross(third, first)
    best = np.full(len(third), -np.inf)
    for turn in np.radians(np.arange(0, 90, 7.5)):
        c, s = np.cos(turn), np.sin(turn)
        frames = np.stack([c * first + s * second, c * second - s * first, third], -1)
        best = np.maximum(best, signal(b, frames, lattice))
    return best.reshape(theta.shape)
