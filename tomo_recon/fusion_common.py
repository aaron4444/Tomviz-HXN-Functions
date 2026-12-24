"""What the fusion and inpainting operators share: choice of arrays, frames and settings."""
import re

import numpy as np

import fuse_modalities as F

GUIDES = {'phase': 'Phase_on_maps', 'haadf': 'HAADF_on_maps'}
_NOT_ELEMENTS = re.compile(r'haadf|adf|dark.?field|phase|ampl|total|sum|bkg|background|mask|'
                           r'uncertainty|r_factor|sel_cnt|elastic|compton', re.I)


def element_names(data, selected, any_name=False):
    """Selected element maps. any_name: EDS maps can be called anything, such as "Au"."""
    names = [n for n in data.scalars_names if not _NOT_ELEMENTS.search(n)] if any_name else \
        F.element_names(data.scalars_names)
    if not names and len(data.scalars_names) == 1:       # a TIFF: "Tiff Scalars"
        names = list(data.scalars_names)
    if not names and 'Tiff Scalars' in data.scalars_names:   # the same, after a 2D fusion
        names = ['Tiff Scalars']
    if selected:
        names = [n for n in names if n in selected]
    if not names:
        raise ValueError('Select at least one element map (such as Cu_K). The arrays are: %s'
                         % ', '.join(data.scalars_names))
    return names


def guide_name(data, kind=None):
    """Name of the structural image among the arrays of data, or None."""
    for pattern in ([GUIDES[kind]] if kind else list(GUIDES.values())):
        if pattern in data.scalars_names:
            return pattern
    words = {'phase': ('phase',), 'haadf': ('haadf', 'adf', 'dark')}
    for k in ([kind] if kind else words):
        for n in data.scalars_names:
            if any(w in n.lower() for w in words[k]):
                return n
    return None


def amplitude_name(probe):
    """The probe's amplitude; the only array of a TIFF is taken for it."""
    names = probe.scalars_names
    name = next((n for n in names if 'ampl' in n.lower()), names[0] if len(names) == 1 else None)
    if name is None:
        raise ValueError('The probe input has no array with "amplitude" in its name. Its '
                         'arrays are: %s' % ', '.join(names))
    return name


def match_angles(first, second, within=0.5):
    """(i, j) of every image in first and the nearest in angle in second, if it is within
    some degrees. None if one of them has no tilt angles."""
    angles = []
    for data in (first, second):
        a = data.tilt_angles
        if a is None or len(a) != data.active_scalars.shape[2]:
            return None
        angles.append(np.asarray(a, float))
    a, b = angles
    near = np.abs(a[:, None] - b[None]).argmin(1)
    return [(i, int(j)) for i, j in enumerate(near) if abs(a[i] - b[j]) < within]


def match_probe(maps, probe):
    """(map, probe frame) for data without scan IDs, for example from a TIFF: by tilt angle,
    or one probe for every map."""
    pairs = match_angles(maps, probe)
    if pairs:
        print('No scan IDs: every map uses the probe recorded nearest to its tilt angle.')
        return pairs
    n, m = maps.active_scalars.shape[2], probe.active_scalars.shape[2]
    if n == m:
        return [(i, i) for i in range(n)]
    print('The maps have neither scan IDs nor tilt angles that match the probe: the middle one '
          'of its %d frames is used for every map.' % m)
    return [(i, m // 2) for i in range(n)]


def frames(array, indices=None, raw=False):
    """Tomviz (x, y, tilt) array as float32 (tilt, x, y); invalid values become 0 unless raw."""
    a = array if indices is None else array[:, :, list(indices)]
    a = np.asarray(a, np.float32).transpose(2, 0, 1)
    return a if raw else np.nan_to_num(a, nan=0, posinf=0, neginf=0)


def spacing(data):
    return [abs(float(s)) for s in (data.spacing or (1, 1, 1))[:2]]


def same_unit(a, b, what):
    """Pixel sizes of two images; 1 is Tomviz's value for "not known"."""
    if abs(b[0] - 1) < 1e-9 and abs(a[0] - 1) > 1e-9:
        raise ValueError('%s has no pixel size. Set its voxel size (the maps have %g).' % (what, a[0]))


class Canceled(Exception):
    pass


def checker(node):
    def check():
        if node.canceled:
            raise Canceled
    return check


def progress_of(node):
    node.progress.maximum = 100

    def progress(part):
        node.progress.value = int(100 * part)
    return progress


def element_settings(text, names, influence, smoothing):
    """(influence, smoothing) per element from text such as "Ag_L 0.3 0.5; Au_L 0.1 0.1"."""
    out = {n: (float(influence), float(smoothing)) for n in names}
    for part in (text or '').split(';'):
        words = part.replace(',', ' ').replace('=', ' ').split()
        if not words:
            continue
        try:
            name, values = words[0], tuple(float(w) for w in words[1:])
        except ValueError:
            values = ()
        if len(values) != 2 or min(values) < 0:
            raise ValueError('"Settings per element": "%s" is not a name, an influence and a '
                             'smoothing strength, such as Ag_L 0.3 0.5' % part.strip())
        if name in out:
            out[name] = values
    return [out[n] for n in names]


