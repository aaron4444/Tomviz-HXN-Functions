"""Element maps that contain a copy of a stronger element, and what is left without it.

In XRF the tail, the scatter or a neighboring line of a strong element is counted in the
window of a weak one. That false signal is a fixed share of the strong element, so in a plot
of one against the other it lies on a straight line through 0, and signal of the element
itself lies above that line. The share is read deep inside pieces of the strong element,
where blur from the surroundings does not reach.

After subtracting the copy, values below 0 can only be errors (blur, absorption, noise).
Their size, at each brightness of the strong element, says how far above 0 a value must be
to count as real.
"""
import numpy as np
from scipy import ndimage as ndi


def top(v, percent=99.9):
    """Brightness of the strong parts, without single hot voxels."""
    return float(np.percentile(v[::2, ::2, ::2] if v.size > 4e7 else v, percent))


def strongest(maps):
    return max(maps, key=lambda n: top(maps[n]))


def inside(source, level=0.35, depth=4, least=300):
    """Voxels deep inside pieces of the strong element, and how deep that is."""
    solid = source > level * top(source)
    for d in range(int(depth), -1, -1):
        core = ndi.binary_erosion(solid, iterations=d) if d else solid
        if core.sum() >= least:
            return core, d
    raise ValueError('The strong element has no solid part: lower "Solid above"')


def shares(maps, target, sources, cores, percentile=50.):
    """Share of each source that is copied into the target."""
    k = {s: 0. for s in sources}
    for _ in range(1 if len(sources) == 1 else 12):
        for s in sources:
            c = cores[s]
            rest = maps[target][c] - sum(k[o] * maps[o][c] for o in sources if o != s)
            k[s] = max(0., float(np.percentile(rest / maps[s][c], percentile)))
    return k


def error_size(rest, copy, bins=16):
    """Typical size of the values below 0, as a function of the size of the copy."""
    low = rest < 0
    if low.sum() < 200:
        return np.zeros(2), np.zeros(2)
    x, y = copy[low], rest[low]
    if len(x) > 2000000:
        step = len(x) // 1000000
        x, y = x[::step], y[::step]
    edges = np.linspace(0, float(np.percentile(copy, 99.95)) or 1., bins + 1)
    where = np.clip(np.digitize(x, edges) - 1, 0, bins - 1)
    middle, size = [], []
    for b in range(bins):
        q = y[where == b]
        if len(q) >= 50:
            middle.append((edges[b] + edges[b + 1]) / 2)
            size.append(float(np.sqrt(np.mean(q.astype(float)**2))))
    return np.array(middle or [0.]), np.array(size or [0.])


def without_specks(mask, voxels=8):
    label, n = ndi.label(mask)
    if not n:
        return mask
    keep = np.bincount(label.ravel()) >= voxels
    keep[0] = False
    return keep[label]


def separate(maps, target, sources, cores, percentile=50., certainty=3., given=None):
    """Own signal of one element: dict with the share(s), the rest and where it is certain."""
    k = shares(maps, target, sources, cores, percentile)
    if given is not None:
        k = {s: float(given) if s == sources[0] else k[s] for s in sources}
    q = maps[target]
    copy = np.zeros(q.shape, np.float32)
    for s in sources:
        copy += np.float32(k[s]) * maps[s]
    rest = q - copy
    x, size = error_size(rest, copy)
    limit = np.interp(copy, x, size).astype(np.float32) * certainty
    floor = 0.02 * top(q)               # where nothing is measured the error is 0
    certain = without_specks(rest > np.maximum(limit, floor))
    a, b = maps[sources[0]], q
    some = a > 0.02 * top(a)
    correlation = float(np.corrcoef(a[some][::7], b[some][::7])[0, 1])
    total = float(np.clip(q, 0, None).sum()) or 1.
    result = dict(target=target, shares=k, rest=rest, copy=copy, certain=certain,
                  errors=(x, size), correlation=correlation,
                  copied=min(1., float(np.minimum(copy, np.clip(q, 0, None)).sum()) / total),
                  own=float(rest[certain].sum()) / total,
                  strength=top(rest * certain, 99.99) / (top(copy) or 1.))
    result['verdict'] = verdict(result)
    return result


COPY, UNSURE, PARTLY, OWN = range(4)
VERDICTS = ('only a copy: do not segment it',
            'nearly a copy: what is left is weaker than the copy, do not rely on it',
            'partly a copy: use only the own signal',
            'mostly its own signal')


def verdict(r):
    if r['own'] < 0.02 or r['strength'] < 0.15:
        return COPY
    if r['strength'] < 1:
        return UNSURE
    return PARTLY if r['copied'] > 0.3 else OWN


def plot(source, target, slope, errors=None, certainty=3., copy_per_source=None, bins=220):
    """Picture of target (up) against source (right), log of the number of voxels, with the
    line of the copy (white) and the limit for own signal (dashed)."""
    x, y = source.ravel()[::3], target.ravel()[::3]
    a, b = 1.05 * top(source, 99.97), 1.05 * max(top(target, 99.97), slope * top(source))
    keep = (x > 0.01 * a) | (y > 0.01 * b)
    h = np.histogram2d(x[keep], y[keep], bins, ((0, a), (0, b)))[0]
    image = np.log1p(h)
    image = (0.75 * image / (image.max() or 1)).astype(np.float32)
    at = (np.arange(bins) + .5) * a / bins
    line = slope * at

    def draw(values, dashed):
        j = np.floor(values / b * bins).astype(int)
        for i in range(bins):
            if 0 <= j[i] < bins and not (dashed and (i // 5) % 2):
                image[i, max(0, j[i] - 1):j[i] + 1] = 1.
    draw(line, False)
    if errors is not None and certainty > 0:
        draw(line + certainty * np.interp(line, *errors), True)
    return image
