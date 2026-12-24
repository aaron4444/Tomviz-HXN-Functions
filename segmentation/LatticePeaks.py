"""Label the lattice peaks in k-space and show the domains they come from.
See tomo_recon/lattice_kspace.py."""
import os
import sys

import numpy as np
import tomviz.nodes


def _load(code_dir, *modules):
    code_dir = (code_dir or '').strip()
    if code_dir:
        if not os.path.isdir(code_dir):
            raise ValueError('Code folder not found: %s' % code_dir)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
    return [__import__(m) for m in modules]


def _volume(data):
    v = data.active_scalars
    if v is None or v.ndim != 3 or min(v.shape) < 16:
        raise ValueError('Expected a 3D volume of at least 16 voxels in each direction')
    return np.nan_to_num(np.array(v, np.float32, order='C'), nan=0, posinf=0, neginf=0)


def _spacing(data):
    return tuple(float(s) for s in (data.spacing or (1., 1., 1.)))



def _numbers(text, count):
    try:
        numbers = sorted({int(q) for q in str(text or '').replace(',', ' ').split()})
    except ValueError:
        raise ValueError('Domains to keep must be numbers such as 1, 3; got "%s"' % text)
    if any(n < 1 or n > count for n in numbers):
        raise ValueError('Only the domains 1 to %d were found; got "%s"' % (count, text))
    return numbers or list(range(1, count + 1))


def _find(K, data, p, check):
    low, high = float(p['spacing_min']), float(p['spacing_max'])
    if low >= high:
        raise ValueError('The smallest cell must be smaller than the largest')
    cell = float(p['cell'])
    spectrum = K.Spectrum(_volume(data), _spacing(data), cell or (low + high) / 2)
    if int(p['lattice']) == len(K.TYPES):
        found = K.find_peaks(spectrum, high, low, int(p['count']), float(p['minimum']),
                             float(p['merge']))
    else:
        found = K.find_domains(spectrum, K.TYPES[int(p['lattice'])], cell, (low, high),
                               int(p['count']), float(p['minimum']), float(p['merge']),
                               check=check)
    return (spectrum,) + tuple(found)


def _text(domain):
    if domain['matrix'] is None:
        return 'spacing %.1f' % domain['cell'][0]
    return 'cell %.1f x %.1f x %.1f' % tuple(domain['cell'])


class LatticePeaks(tomviz.nodes.TransformNode):
    def transform(self, inputs, code_dir='', **p):
        T, K, L = _load(code_dir, 'operator_tools', 'lattice_kspace', 'particle_lattice')

        def check():
            if self.canceled:
                raise T.Canceled
        data = inputs['volume']
        radius = float(p['radius']) * 1e-3
        try:
            spectrum, domains, cube, step = _find(K, data, p, check)
            keep = _numbers(p.get('keep'), len(domains))
            filtered, label, strength = K.filter_domains(
                spectrum, [domains[i - 1] for i in keep], radius, float(p['threshold']),
                check=check)
        except T.Canceled:
            print('LatticePeaks: canceled')
            return None
        label = np.r_[0, keep][label]
        peaks, crystals, table = K.label_cube(domains, cube, step, max(radius / 2, 1.5 * step))
        inside = max(int((label > 0).sum()), 1)
        print('LatticePeaks: %d domains' % len(domains))
        for i, d in enumerate(domains, 1):
            print('  %2d: %s, strength %.2f, %.0f%% of the ordered volume' % (
                i, _text(d), d['score'], 100 * (label == i).sum() / inside))
        if p.get('table_file'):
            L.write_table(p['table_file'], {k: [row[k] for row in table] for k in table[0]})
        out = data.empty_copy()
        for name, array in (('Lattice only', filtered), ('Domain', label),
                            ('Lattice strength', strength)):
            out.set_scalars(name, np.asfortranarray(array.astype(np.float32)))
        out.set_scalars(data.active_name, data.active_scalars)
        out.active_name = 'Lattice only'
        k = data.empty_copy()
        for name, array in (('Strength (log)', np.log10(np.maximum(cube.get(), 1))),
                            ('Peak number', peaks), ('Domain of the peak', crystals)):
            k.set_scalars(name, np.asfortranarray(array.astype(np.float32)))
        k.active_name = 'Strength (log)'
        k.spacing = (step * 1e3,) * 3           # 1/um when the volume is in nm
        return {'volume': out, 'kspace': k}


def preview(action, inputs, parameters, controls, show, check):
    """Called by the panel. show() adds one image; see tomviz/python/OperatorPreviewWorker.py."""
    p = dict(parameters)
    K, = _load(p.get('code_dir'), 'lattice_kspace')
    data = inputs['volume']
    spectrum, domains, cube, step = _find(K, data, p, check)
    volume = _volume(data)
    keep = _numbers(p.get('keep') if action != 'domains' else '', len(domains))
    n = volume.shape[0]
    index = int(controls.get('slice', -1))
    index = n // 2 if index < 0 else min(index, n - 1)
    about = '%d domains. ' % len(domains)
    if action == 'peaks':
        image = np.log10(np.maximum(cube.max(0).get(), 1))
        half = image.shape[0] // 2
        r = max(8, int(half / float(controls.get('around', 1.0))))
        cut = (slice(half - r, half + r + 1),) * 2
        show(np.kron(image[cut], np.ones((4, 4))), 'k-space, brightest along the first axis',
             reference=True)
        for i, d in enumerate(domains, 1):
            marked = np.kron(image, np.ones((4, 4)))
            top = marked.max() * 1.15
            for k in np.concatenate([d['positions'], -d['positions']]) / step + half:
                y, x = (4 * k[1:] + 2).astype(int)
                for dy, dx in ((-7, None), (7, None), (None, -7), (None, 7)):
                    rows = slice(max(y - 7, 0), y + 8) if dy is None else y + dy
                    cols = slice(max(x - 7, 0), x + 8) if dx is None else x + dx
                    if all(isinstance(q, slice) or 0 <= q < marked.shape[0]
                           for q in (rows, cols)):
                        marked[rows, cols] = top
            show(marked[tuple(slice(4 * c.start, 4 * c.stop) for c in cut)], 'Domain %d' % i,
                 facts='%s, strength %.2f' % (_text(d), d['score']),
                 parameters={'keep': str(i)})
        return {'message': about + 'Boxes mark the peaks of each domain. Click a domain to keep '
                                   'only that one; clear "Keep only" to keep all.'}
    radius, threshold = float(p['radius']) * 1e-3, float(p['threshold'])
    if action == 'domains':
        show(volume[index], 'Slice %d' % index, reference=True)
        for i in keep:
            check()
            filtered, _, _ = K.filter_domains(spectrum, [domains[i - 1]], radius, threshold)
            size = np.abs(filtered).mean((1, 2))
            show(filtered[index], 'Domain %d' % i, facts='%s; strongest in slice %d'
                 % (_text(domains[i - 1]), size.argmax()), parameters={'keep': str(i)})
        return {'message': about + 'Each image has the peaks of one domain only.'}
    filtered, label, _ = K.filter_domains(spectrum, [domains[i - 1] for i in keep], radius,
                                          threshold)
    label = np.r_[0, keep][label]

    def as_bright_as_map(image):        # the panel shows all images on one scale
        low, high = np.percentile(image, (0.3, 99.7))
        return (image - low) / max(high - low, 1e-30) * max(keep)
    show(as_bright_as_map(volume[index]), 'Slice %d' % index, reference=True)
    show(as_bright_as_map(filtered[index]), 'Slice %d, lattice only' % index)
    for j in sorted({n // 4, index, 3 * n // 4}):
        there = [int(q) for q in np.unique(label[j]) if q]
        show(label[j].astype(np.float32), 'Domains in slice %d' % j,
             facts='domains %s' % ', '.join(map(str, there)) if there else 'none')
    return {'message': about + 'The brightness is the number of the domain.'}
