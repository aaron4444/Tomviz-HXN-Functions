"""Fast 3D segmentation: FastSAM on three sets of planes, and a random forest on 3D features.

Both start from the size of the objects, which the user knows: it sets how much FastSAM
enlarges the slices, how far the forest looks around a voxel, which specks are noise, and
where touching objects are split. Volumes are (n0, n1, n2) arrays and sizes are in voxels
here; the operators convert from nm. Needs PyTorch, scikit-learn and scikit-image, and
ultralytics for FastSAM.
"""
import os
import sys

if os.name == 'nt':
    # Tomviz starts this environment without its library folder on the path, and cuDNN, which
    # the 3D filters use, then ends the process because it can't find its own parts.
    _libraries = os.path.join(sys.prefix, 'Library', 'bin')
    if _libraries.lower() not in os.environ.get('PATH', '').lower():
        os.environ['PATH'] = _libraries + os.pathsep + os.environ.get('PATH', '')

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def _nothing(*_):
    pass


# ---- 3D filters -----------------------------------------------------------------------

def tensor(v):
    return torch.as_tensor(np.ascontiguousarray(v, np.float32), device=DEVICE)


def gauss(t, sigma):
    """Gaussian filter of a 3D tensor; the edge values continue outside."""
    if sigma < 0.2:
        return t
    r = max(1, int(3 * sigma + 0.5))
    x = torch.arange(-r, r + 1, device=t.device, dtype=torch.float32)
    k = torch.exp(-x * x / (2 * sigma * sigma))
    k = k / k.sum()
    t = t[None, None]
    for axis in range(3):
        shape, pad = [1, 1, 1, 1, 1], [0] * 6
        shape[2 + axis] = -1
        pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = r
        t = F.conv3d(F.pad(t, pad, mode='replicate'), k.view(shape))
    return t[0, 0]


def brightness_range(v):
    """Black and white level. The black level is the most common value, the white level the
    99.8th percentile of what lies above it, so mostly empty volumes work too."""
    s = np.asarray(v).ravel()
    s = s[::max(1, s.size // 2000000)]
    low, high = np.percentile(s, (0.5, 99.9))
    if not high > low:
        raise ValueError('The volume is empty or uniform')
    count, edge = np.histogram(s, 256, (low, high))
    black = edge[count.argmax()]
    above = s[s > black + 0.05 * (high - black)]
    return float(black), float(np.percentile(above, 99) if above.size else high)


# ---- what both operators need ---------------------------------------------------------

def prepare(data, object_size, largest_size=0):
    """(volume, object size, largest size) with the sizes in voxels."""
    v = data.active_scalars
    if v is None or v.ndim != 3 or min(v.shape) < 8:
        raise ValueError('Expected a 3D volume of at least 8 voxels in each direction')
    spacing = [abs(float(s)) for s in (data.spacing or (1., 1., 1.))]
    if max(spacing) / min(spacing) > 1.01:
        raise ValueError('The voxels must be cubic, they are %s' % (tuple(spacing),))
    if float(object_size) <= 0:
        raise ValueError('Enter the object size: about how wide one object of interest is, in nm '
                         '(or whatever unit the voxels have; here one voxel is %g)' % spacing[0])
    size = float(object_size) / spacing[0]
    if size < 2:
        raise ValueError('An object of %g is only %.1f voxels wide (one voxel is %g). At least 2 '
                         'are needed.' % (float(object_size), size, spacing[0]))
    if size > min(v.shape):
        raise ValueError('An object of %g is %.0f voxels wide (one voxel is %g), larger than the '
                         'volume. Check the unit.' % (float(object_size), size, spacing[0]))
    print('Object size %g = %.1f voxels' % (float(object_size), size))
    volume = np.nan_to_num(np.array(v, np.float32, order='C'), nan=0, posinf=0, neginf=0)
    return volume, size, float(largest_size) / spacing[0]


def normalized(volume, dark_objects=False):
    """Tensor in which the background is about 0 and bright objects about 1, and its scale."""
    if dark_objects:
        volume = -volume
    low, high = brightness_range(volume)
    return tensor((volume - low) / (high - low)), (low, high)


def pick(index, count):
    return count // 2 if index < 0 else min(index, count - 1)


def outlined(picture, labels, enlarge=4):
    """The picture with white borders around the labels."""
    big = np.kron(labels, np.ones((enlarge, enlarge), int))
    out = np.kron(picture * 0.75, np.ones((enlarge, enlarge), np.float32))
    edge = np.zeros(big.shape, bool)
    edge[1:] |= big[1:] != big[:-1]
    edge[:, 1:] |= big[:, 1:] != big[:, :-1]
    out[edge] = 1
    return out


def report(name, data, volumes):
    if not len(volumes):
        print('%s: nothing was found. Check the object size, and try other '
              'settings.' % name)
        return
    voxel = abs(float((data.spacing or (1.,))[0]))
    width = (6 / np.pi * volumes) ** (1 / 3) * voxel
    low, middle, high = np.percentile(width, (10, 50, 90))
    print('%s: %d objects, width of a sphere of the same volume: median %.3g, most between %.3g '
          'and %.3g' % (name, len(volumes), middle, low, high))


# ---- starting labels ------------------------------------------------------------------

def otsu(hist, centers):
    """Best threshold of each histogram (..., bins), and the mean on both sides."""
    w = torch.cumsum(hist, -1)
    m = torch.cumsum(hist * centers, -1)
    total, mean = w[..., -1:], m[..., -1:]
    low = m / w.clamp(min=1e-9)
    high = (mean - m) / (total - w).clamp(min=1e-9)
    k = (w * (total - w) * (high - low) ** 2).argmax(-1, keepdim=True)
    step = centers[1] - centers[0]
    take = lambda x: x.gather(-1, k)[..., 0]
    return centers[k[..., 0]] + step / 2, take(low), take(high)


def global_otsu(t, bins=256):
    s = t.flatten()[::max(1, t.numel() // 4000000)]
    low, high = float(s.min()), float(s.max())
    hist = torch.histc(s, bins, low, high)
    centers = low + (torch.arange(bins, device=t.device) + 0.5) * (high - low) / bins
    return [float(x) for x in otsu(hist, centers)]


def local_otsu(t, size, bins=64):
    """Otsu threshold in overlapping cubes four objects wide, interpolated between them.
    Cubes without clear contrast (only background, or inside an object) use the threshold
    of the whole volume. Returns the maps (threshold, dark mean, bright mean)."""
    g = global_otsu(t)
    width = int(min(max(4 * size, 12), 64))
    step = max(width // 2, 4)
    low, high = float(t.min()), float(t.max())
    centers = low + (torch.arange(bins, device=t.device) + 0.5) * (high - low) / bins
    code = ((t - low) / (high - low) * bins).long().clamp(0, bins - 1)
    # histogram of every cube: box sums of each bin's mask
    shape = [max(1, -(-n // step)) for n in t.shape]
    pad = []
    for n, m in zip(reversed(t.shape), reversed(shape)):
        extra = (m - 1) * step + width - n
        pad += [max(0, extra) // 2, max(0, extra) - max(0, extra) // 2]
    hist = torch.zeros(shape + [bins], device=t.device)
    for b in range(bins):
        one = F.pad((code == b).float()[None, None], pad)
        box = F.avg_pool3d(one, width, step)[0, 0]
        hist[..., b] = box[:shape[0], :shape[1], :shape[2]]
    maps = otsu(hist, centers)
    clear = maps[2] - maps[1] > 0.5 * (g[2] - g[1])
    clear &= maps[0] > g[1] + 0.5 * (g[0] - g[1])          # noise where there is no sample
    out = [torch.where(clear, m, torch.full_like(m, q)) for m, q in zip(maps, g)]
    return [F.interpolate(gauss(m, 0.7)[None, None], t.shape, mode='trilinear',
                          align_corners=False)[0, 0] for m in out]


def starting_labels(t, size, method='local', factor=1.0, level=None, margin=0.3):
    """1 where a voxel is clearly background, 2 where it is clearly object, 0 where it is
    too close to the threshold to say; the forest decides those."""
    s = gauss(t, min(0.12 * size, 1.0))
    if level is not None:
        _, dark, bright = global_otsu(s)
        dark, bright = min(dark, level * 0.5), max(bright, level * 1.2)
        threshold = level
    elif method == 'local':
        threshold, dark, bright = local_otsu(s, size)
        threshold = threshold * factor
    else:
        threshold, dark, bright = global_otsu(s)
        threshold = threshold * factor
    labels = torch.zeros(t.shape, dtype=torch.uint8, device=t.device)
    labels[s < threshold - margin * (threshold - dark)] = 1
    labels[s > threshold + margin * abs(bright - threshold)] = 2
    return labels, s > threshold


def labels_from_objects(numbers, size):
    """Object numbers, for example from FastSAM, as the two classes object and background.
    Voxels next to an object stay undecided."""
    inside = np.asarray(numbers) > 0
    if not inside.any():
        raise ValueError('The array with the labels is empty')
    far = ndi.distance_transform_edt(~inside) > max(1.0, 0.3 * size)
    return np.where(inside, 2, np.where(far, 1, 0)).astype(np.uint8)


# ---- random forest on 3D features -----------------------------------------------------

SCALES = (0.12, 0.25, 0.5, 1.0)          # Gaussian widths, as a share of the object size


def features(t, size):
    """(features, n0, n1, n2): for each scale the smoothed value, edge strength and the three
    curvatures (sorted, so the direction of an object does not matter), and the contrast
    with the surroundings."""
    out = [t]
    smooth = []
    for scale in SCALES:
        s = max(0.5, scale * size)
        g = gauss(t, s)
        smooth.append(g)
        d = torch.gradient(g)
        out += [g, s * torch.sqrt(sum(x * x for x in d))]
        h = [torch.gradient(d[i], dim=j)[0] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
        out += [s * s * e for e in _eigenvalues(*h)]
    out += [a - b for a, b in zip(smooth[:-1], smooth[1:])]
    out.append(torch.sqrt((gauss(t * t, max(0.8, 0.5 * size)) - smooth[2] ** 2).clamp(min=0)))
    return torch.stack(out)


def _eigenvalues(a, b, c, d, e, f):
    """Of the symmetric matrices [[a d e] [d b f] [e f c]], largest first."""
    q = (a + b + c) / 3
    a, b, c = a - q, b - q, c - q
    p = torch.sqrt(((a * a + b * b + c * c) + 2 * (d * d + e * e + f * f)) / 6).clamp(min=1e-12)
    det = a * (b * c - f * f) - d * (d * c - f * e) + e * (d * f - b * e)
    phi = torch.acos((det / (2 * p ** 3)).clamp(-1, 1)) / 3
    first = q + 2 * p * torch.cos(phi)
    last = q + 2 * p * torch.cos(phi + 2 * np.pi / 3)
    return first, 3 * q - first - last, last


def _blocks(shape, size, edge=160):
    """(inner, outer) slices: blocks with enough surroundings for the filters."""
    halo = int(3 * max(0.5, SCALES[-1] * size)) + 2
    for corner in np.ndindex(*[-(-n // edge) for n in shape]):
        start = [c * edge for c in corner]
        stop = [min(s + edge, n) for s, n in zip(start, shape)]
        a = [max(0, s - halo) for s in start]
        b = [min(n, s + halo) for s, n in zip(stop, shape)]
        yield (tuple(slice(s, e) for s, e in zip(start, stop)),
               tuple(slice(s, e) for s, e in zip(a, b)),
               tuple(slice(s - x, e - x) for s, e, x in zip(start, stop, a)))


class Forest:
    """A random forest as plain arrays: it runs on the GPU, and its file holds numbers only."""
    def __init__(self, classes, feature, threshold, children, share, scales=SCALES):
        self.classes, self.scales = np.asarray(classes), np.asarray(scales)
        self.arrays = dict(feature=feature, threshold=threshold, children=children, share=share)

    @classmethod
    def train(cls, x, y, trees=60, depth=14, seed=0, weights=None):
        from sklearn.ensemble import RandomForestClassifier
        f = RandomForestClassifier(trees, max_depth=depth, min_samples_leaf=5, n_jobs=-1,
                                   random_state=seed, oob_score=False,
                                   class_weight='balanced' if weights is None else None
                                   ).fit(x, y, weights)
        n = max(e.tree_.node_count for e in f.estimators_)
        feature = np.zeros((trees, n), np.int64)
        threshold = np.full((trees, n), np.inf, np.float32)
        children = np.zeros((trees, n, 2), np.int64)
        share = np.zeros((trees, n, len(f.classes_)), np.float32)
        for i, e in enumerate(f.estimators_):
            t, m = e.tree_, e.tree_.node_count
            leaf = t.children_left < 0
            here = np.arange(m)
            feature[i, :m] = np.where(leaf, 0, t.feature)
            threshold[i, :m] = np.where(leaf, np.inf, t.threshold)
            children[i, :m, 0] = np.where(leaf, here, t.children_left)
            children[i, :m, 1] = np.where(leaf, here, t.children_right)
            p = t.value[:, 0]
            share[i, :m] = p / p.sum(1, keepdims=True)
        out = cls(f.classes_, feature, threshold, children, share)
        out.importance, out.depth = f.feature_importances_, max(e.tree_.max_depth for e in f.estimators_)
        return out

    def save(self, path):
        with open(path, 'wb') as file:
            np.savez_compressed(file, classes=self.classes, scales=self.scales,
                                depth=self.depth, **self.arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            if tuple(d['scales']) != SCALES:
                raise ValueError('This forest was trained with other features')
            out = cls(d['classes'], d['feature'], d['threshold'], d['children'], d['share'])
            out.depth = int(d['depth'])
        return out

    def predict(self, x, chunk=400000):
        """x (features, voxels) -> share of the trees for each class (classes, voxels)."""
        if not hasattr(self, 'gpu'):
            trees, nodes = self.arrays['feature'].shape
            offset = (np.arange(trees) * nodes)[:, None]
            a = self.arrays
            put = lambda q: torch.as_tensor(q, device=DEVICE)
            self.gpu = (put(a['feature'].ravel()), put(a['threshold'].ravel()),
                        put((a['children'] + offset[..., None]).reshape(-1, 2)),
                        put(a['share'].reshape(trees * nodes, -1)), put(offset.ravel()))
        feature, threshold, children, share, roots = self.gpu
        out = torch.zeros((len(self.classes), x.shape[1]), device=x.device)
        for i in range(0, x.shape[1], chunk):
            part = x[:, i:i + chunk]
            column = torch.arange(part.shape[1], device=x.device)
            total = 0
            for tree in roots:
                node = tree.expand(part.shape[1])
                for _ in range(self.depth):
                    right = part[feature[node], column] > threshold[node]
                    node = children[node, right.long()]
                total = total + share[node]
            out[:, i:i + chunk] = (total / len(roots)).T
        return out


def train_forest(t, labels, size, samples=30000, trees=60, seed=0, check=_nothing, painted=None):
    """labels: 0 = not labeled, other numbers are classes. Draws the same number of voxels
    from each class, spread over the volume. painted: labels made by hand (same numbers), which
    replace the others, clear contradicting ones nearby, and count three times as much."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    by_hand = None
    if painted is not None:
        by_hand = np.asarray(painted) > 0
        labels = _with_painted(labels, painted, size)
    classes, counts = np.unique(labels[labels > 0], return_counts=True)
    if len(classes) < 2:
        raise ValueError('The training labels need at least two classes, such as 1 = background '
                         'and 2 = object')
    if len(classes) > 20:
        raise ValueError('%d different training labels: these look like object numbers, not '
                         'classes' % len(classes))
    chosen, weights = [], []
    for c in classes:
        groups = [labels == c]
        if by_hand is not None:
            groups = [groups[0] & ~by_hand, groups[0] & by_hand]
        found = [(np.flatnonzero(g), share) for g, share in zip(groups, (1, 3))]
        for where, share in ((w, s) for w, s in found if len(w)):
            some = rng.choice(where, min(samples, len(where)), replace=False)
            chosen.append(some)
            whole = sum(s for w, s in found if len(w))
            weights.append(np.full(len(some), share / whole / len(some)))
    chosen, weights = np.concatenate(chosen), np.concatenate(weights)
    order = np.argsort(chosen)
    chosen, weights = chosen[order], weights[order] * len(order) / len(classes)
    where = np.stack(np.unravel_index(chosen, labels.shape), 1)
    y = labels.ravel()[chosen]
    x = np.zeros((len(y), 5 * len(SCALES) + len(SCALES) + 1), np.float32)
    for inner, outer, _ in _blocks(t.shape, size):
        check()
        here = np.all([(where[:, i] >= s.start) & (where[:, i] < s.stop)
                       for i, s in enumerate(inner)], 0)
        if here.any():
            p = [torch.as_tensor(where[here, i] - s.start, device=t.device) for i, s in enumerate(outer)]
            x[here] = features(t[outer], size)[:, p[0], p[1], p[2]].T.cpu().numpy()
    forest = Forest.train(x, y, trees, seed=seed, weights=None if by_hand is None else weights)
    return forest, dict(zip(classes.tolist(), counts.tolist()))


def _with_painted(labels, painted, size):
    """Labels in which the painted ones come first."""
    painted, labels = np.asarray(painted), np.array(labels)
    for c in np.unique(painted[painted > 0]):
        where = np.argwhere(painted == c)
        reach = int(np.ceil(size / 2))
        box = tuple(slice(max(0, a - reach), b + reach + 1) for a, b in zip(where.min(0), where.max(0)))
        near = ndi.distance_transform_edt(painted[box] != c) <= size / 2
        part = labels[box]
        part[near & (part != c)] = 0
    return np.where(painted > 0, painted, labels).astype(np.uint8)


def apply_to_plane(forest, t, size, axis, index, check=_nothing):
    """As apply_forest for one plane, using its surroundings: (classes, a, b)."""
    halo = int(3 * max(0.5, SCALES[-1] * size)) + 2
    low = max(0, index - halo)
    slab = t.narrow(axis, low, min(t.shape[axis], index + halo + 1) - low)
    shape = [n for i, n in enumerate(t.shape) if i != axis]
    out = np.zeros([len(forest.classes)] + shape, np.float32)
    edge = 256
    for a in range(0, shape[0], edge):
        for b in range(0, shape[1], edge):
            check()
            outer, inner = [], []
            for start, n in ((a, shape[0]), (b, shape[1])):
                first = max(0, start - halo)
                outer.append(slice(first, min(n, start + edge + halo)))
                inner.append(slice(start - first, min(n, start + edge) - first))
            outer.insert(axis, slice(None))
            x = features(slab[tuple(outer)], size).select(axis + 1, index - low)[(slice(None), *inner)]
            out[:, a:a + edge, b:b + edge] = forest.predict(x.flatten(1)).view(
                (-1,) + x.shape[1:]).cpu().numpy()
    return out


def apply_to_voxels(forest, t, size, flat, check=_nothing):
    """As apply_forest for single voxels, given by their flat index: (classes, voxels)."""
    out = np.zeros((len(forest.classes), len(flat)), np.float32)
    where = np.stack(np.unravel_index(flat, tuple(t.shape)))
    for inner, outer, _ in _blocks(t.shape, size, 80):
        here = np.nonzero(np.all([(w >= s.start) & (w < s.stop) for w, s in zip(where, inner)], 0))[0]
        if len(here):
            check()
            i, j, k = (torch.as_tensor(w[here] - s.start, device=t.device)
                       for w, s in zip(where, outer))
            out[:, here] = forest.predict(features(t[outer], size)[:, i, j, k]).cpu().numpy()
    return out


def apply_forest(forest, t, size, check=_nothing, progress=_nothing):
    """Share of the trees for each class (classes, n0, n1, n2), on the CPU."""
    out = np.zeros((len(forest.classes),) + tuple(t.shape), np.float32)
    blocks = list(_blocks(t.shape, size))
    for i, (inner, outer, cut) in enumerate(blocks):
        check()
        x = features(t[outer], size)[(slice(None),) + cut]
        out[(slice(None),) + inner] = forest.predict(x.flatten(1)).view(
            (-1,) + x.shape[1:]).cpu().numpy()
        progress((i + 1) / len(blocks))
    return out


# ---- FastSAM --------------------------------------------------------------------------

def load_fastsam(path):
    # No usage reports, version checks or package installs by ultralytics.
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ.setdefault('YOLO_VERBOSE', 'false')
    from ultralytics import FastSAM
    if not os.path.isfile(path):
        raise ValueError('The FastSAM weights were not found: %s' % path)
    return FastSAM(path)


def _starts(n, tile, step):
    if n <= tile:
        return [0]
    count = -(-(n - tile) // step)
    return sorted({min(i * step, n - tile) for i in range(count + 1)})


def fastsam_votes(t, model, size, largest=0, confidence=0.2, overlap=0.7, contrast=0.12, pixels=40,
                  planes=3, outlines=False, batch=8, check=_nothing, progress=_nothing):
    """Outlines every slice along each axis. t: brightness 0 to 1. Returns votes (how many
    of the directions see an object at a voxel) and cuts (between how many pairs of
    neighbors FastSAM draws a border there). outlines=True returns outline numbers, not votes.

    Each slice is enlarged until an object is about `pixels` wide, in overlapping tiles if
    it no longer fits, because FastSAM misses objects of a few pixels."""
    votes = torch.zeros(t.shape, dtype=torch.uint8, device=t.device)
    cuts = torch.zeros(t.shape, dtype=torch.uint8, device=t.device)
    smallest = 0.2 * np.pi / 4 * size ** 2
    biggest = np.pi / 4 * largest ** 2 if largest > 0 else np.inf
    total, done = sum(t.shape[:planes]), 0
    for axis in range(planes):
        view = t.movedim(axis, 0)
        # neighbors in depth calm the noise, as the three colors do for SAM 3
        rows, cols = view.shape[1:]
        zoom = min(max(pixels / size, 1.0), 16.0)
        image = 640 if max(rows, cols) * zoom <= 640 else 1024
        tile = max(16, int(round(image / zoom)))
        if max(rows, cols) <= 1.25 * tile:
            tile = max(rows, cols)
        margin = min(int(np.ceil(1.0 * size)), tile // 4)
        # Objects many voxels wide are the same in the next slices.
        step = max(1, int(size / 5))
        slices = range(min(step // 2, view.shape[0] - 1), view.shape[0], step)
        jobs = [(k, r, c) for k in slices
                for r in _starts(rows, tile, tile - 2 * margin)
                for c in _starts(cols, tile, tile - 2 * margin)]
        # empty tiles are skipped
        found = torch.zeros_like(view, dtype=torch.int32 if outlines else torch.uint8)
        borders = torch.zeros_like(view, dtype=torch.uint8)
        for i in range(0, len(jobs), batch):
            check()
            part = [j for j in jobs[i:i + batch]
                    if float(view[j[0], j[1]:j[1] + tile, j[2]:j[2] + tile].max()) > 0.15]
            if part:
                pictures = torch.zeros((len(part), 1, tile, tile), device=t.device)
                for m, (k, r, c) in enumerate(part):
                    p = view[k, r:r + tile, c:c + tile]
                    pictures[m, 0, :p.shape[0], :p.shape[1]] = p
                big = F.interpolate(pictures, (image, image), mode='bicubic', align_corners=False)
                results = model(big.clamp(0, 1).expand(-1, 3, -1, -1), device=DEVICE, imgsz=image,
                                conf=confidence, iou=overlap, max_det=1000, verbose=False,
                                retina_masks=False, half=DEVICE == 'cuda')
                for (k, r, c), picture, result in zip(part, pictures, results):
                    if result.masks is None:
                        continue
                    label = _outlines(result.masks.data, picture[0], smallest, biggest, contrast)
                    h, w = min(tile, rows - r), min(tile, cols - c)
                    # leave the rim to the neighboring tile
                    a, b = (margin if r else 0), (h if r + h == rows else h - margin)
                    d, e = (margin if c else 0), (w if c + w == cols else w - margin)
                    label = label[a:b, d:e]
                    found[k, r + a:r + b, c + d:c + e] = (
                        torch.where(label > 0, label + 1000 * m, 0) if outlines
                        else (label > 0).to(torch.uint8))
                    edge = torch.zeros_like(label, dtype=torch.uint8)
                    for x, y in ((label[1:], label[:-1]), (label[:, 1:], label[:, :-1])):
                        differ = ((x != y) & (x > 0) & (y > 0)).to(torch.uint8)
                        if x.shape[0] < label.shape[0]:
                            edge[1:] += differ
                            edge[:-1] += differ
                        else:
                            edge[:, 1:] += differ
                            edge[:, :-1] += differ
                    borders[k, r + a:r + b, c + d:c + e] = edge
            progress((done + min(i + batch, len(jobs)) / len(jobs) * view.shape[0]) / total)
        if step > 1:
            near = (torch.arange(view.shape[0], device=t.device) // step).clamp(max=len(slices) - 1)
            near = near * step + slices[0]
            found, borders = found[near], borders[near]
        done += view.shape[0]
        if outlines:
            return found, borders
        votes += found.movedim(0, axis)
        cuts += borders.movedim(0, axis)
    return votes, cuts


def _outlines(masks, picture, smallest, biggest, contrast):
    """Label image from FastSAM's masks: small ones on top, without background."""
    m = F.adaptive_avg_pool2d(masks.float()[None], picture.shape)[0] > 0.5
    area = m.sum((1, 2)).float()
    inside = (m * picture).sum((1, 2)) / area.clamp(min=1)
    ring = F.max_pool2d(m.float()[None], 3, 1, 1)[0] > 0
    ring = F.max_pool2d(ring.float()[None], 3, 1, 1)[0].bool() & ~m
    around = (ring * picture).sum((1, 2)) / ring.sum((1, 2)).clamp(min=1)
    # Background masks are darker than what surrounds them, noise about the same.
    keep = (area >= smallest) & (area <= biggest) & (inside > around + contrast)
    keep &= area < 0.5 * picture.numel()                # the whole picture as one object
    m, area = m[keep], area[keep]
    if not len(m):
        return torch.zeros(picture.shape, dtype=torch.int32, device=picture.device)
    rank = torch.argsort(torch.argsort(area, descending=True)) + 1
    return (m * rank[:, None, None].int()).amax(0)


# ---- objects --------------------------------------------------------------------------

def number_objects(mask, size, split=True, brightness=None, cuts=None, smallest=0.15,
                   check=_nothing):
    """Give each object its own number. Without split, everything connected is one object.
    With split, each bulge of about the object size gets a seed, and a watershed divides
    the mask between them. Returns the numbers and the volumes in voxels. Objects below `smallest` of a sphere of that size are removed."""
    mask = np.asarray(mask, bool)
    least = max(2, smallest * np.pi / 6 * size ** 3)
    if split:
        from skimage.segmentation import watershed
        inside = mask if cuts is None else mask & (np.asarray(cuts) < 4)
        deep = ndi.distance_transform_edt(np.pad(inside, 1))[1:-1, 1:-1, 1:-1]
        check()
        height = tensor(np.minimum(deep, size / 2) / (size / 2))
        if brightness is not None:
            height = height * 0.5 + brightness.clamp(0, 1.5) * 0.5
        # a filter that answers most to blobs of the object size
        height = gauss(height, max(0.5, 0.25 * size)) - gauss(height, max(0.8, 0.4 * size))
        r = max(1, int(round(0.25 * size)))
        top = height
        for axis in range(3):
            kernel, pad = [1, 1, 1], [0, 0, 0]
            kernel[axis], pad[axis] = 2 * r + 1, r
            top = F.max_pool3d(top[None, None], kernel, 1, pad)[0, 0]
        inside = torch.as_tensor(mask, device=height.device)
        peak = ((height == top) & inside).cpu().numpy()
        seeds, count = ndi.label(peak, np.ones((3, 3, 3)))
        check()
        labels = watershed(-height.cpu().numpy(), seeds, mask=mask)
    else:
        labels, count = ndi.label(mask, np.ones((3, 3, 3)))
    volume = np.bincount(labels.ravel(), minlength=count + 1)
    keep = volume >= least
    keep[0] = False
    number = np.zeros(count + 1, np.int32)
    number[keep] = np.arange(1, keep.sum() + 1)
    return number[labels], volume[keep]
