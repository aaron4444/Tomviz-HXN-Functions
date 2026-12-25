"""Local bond order (q4, q6) of particles and the crystals they belong to.
See tomo_recon/bond_order.py."""
import os
import sys

import numpy as np
import tomviz.nodes
import tomviz.utils

NUMBERS = 'Particle number'         # the array that 4.4 makes
_LAST = {}                          # the particles that the panel found last


def _load(code_dir, *modules):
    code_dir = (code_dir or '').strip()
    if code_dir:
        if not os.path.isdir(code_dir):
            raise ValueError('Code folder not found: %s' % code_dir)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
    return [__import__(m) for m in modules]


def _particles(L, data, p, check):
    """(positions from the middle of the volume, numbers, array with the number of each voxel or
    None, voxel size): from a table, or found in the volume in the same way as by 4.4."""
    voxel = tuple(float(s) for s in (data.spacing or (1., 1., 1.)))
    if max(voxel) / min(voxel) > 1.01:
        raise ValueError('The voxels must be cubic, they are %s' % (voxel,))
    path = (p.get('positions_file') or '').strip()
    if path:
        table = np.genfromtxt(path, delimiter=',', names=True, encoding='utf-8')
        if not {'x', 'y', 'z'} <= set(table.dtype.names or ()):
            raise ValueError('The table needs the columns x, y and z')
        x = np.stack([np.atleast_1d(table[c]) for c in 'xyz'], 1)
        numbers = (np.atleast_1d(table['number']).astype(int) if 'number' in table.dtype.names
                   else np.arange(1, len(x) + 1))
        good = np.isfinite(x).all(1)
        return x[good], numbers[good], None, voxel[0]
    name = data.active_name
    if name == NUMBERS:                             # the result of 4.4: use what it came from
        name = next((n for n in data.scalars_names if n != NUMBERS), name)
    v = data.scalars(name)
    if v is None or v.ndim != 3 or min(v.shape) < 16:
        raise ValueError('Expected a 3D volume of at least 16 voxels in each direction')
    v = np.nan_to_num(np.array(v, np.float32, order='C'), nan=0, posinf=0, neginf=0)
    a = float(p['spacing'])
    if a <= 0:
        a = L.measure_spacing(v, voxel, float(p['spacing_min']), float(p['spacing_max']))
    labels, points, _ = L.find_particles(L.norm(v), a / voxel[0], L.METHODS[int(p['method'])],
                                         float(p['weakest']), check)
    return ((points - L.middle(v.shape)) * voxel[0], np.arange(1, len(points) + 1), labels,
            voxel[0])


def _analyze(B, x, p, check, tolerance=None):
    return B.analyze(x, B.NAMES[int(p['lattice'])], float(p['longest']),
                     float(tolerance or p['tolerance']), int(p['smallest']), int(p['count']),
                     check)


def _painter(shape, x, labels, voxel, nearest):
    """A function that gives every voxel of a particle the value of the particle."""
    if labels is None:                              # balls around the positions of the table
        at = x / voxel + (np.array(shape) - 1) / 2
        r = 0.4 * nearest / voxel
        k = int(np.ceil(r))
        ball = np.stack(np.meshgrid(*[np.arange(-k, k + 1)] * 3, indexing='ij'), -1).reshape(-1, 3)
        ball = ball[(ball**2).sum(1) <= r * r]
        labels = np.zeros(shape, int)
        for i, c in enumerate(np.round(at).astype(int), 1):
            j = c + ball
            j = j[((j >= 0) & (j < shape)).all(1)]
            labels[tuple(j.T)] = i
        if not labels.any():
            raise ValueError('No particle of the table is inside the volume. Is it the table of '
                             'this volume?')
    return lambda values: np.r_[0, np.nan_to_num(values)][labels].astype(np.float32)


class BondOrder(tomviz.nodes.TransformNode):
    def transform(self, inputs, code_dir='', **p):
        T, B, L = _load(code_dir, 'operator_tools', 'bond_order', 'particle_lattice')

        def check():
            if self.canceled:
                raise T.Canceled
        data = inputs['volume']
        try:
            x, numbers, labels, voxel = _particles(L, data, p, check)
            r = _analyze(B, x, p, check)
        except T.Canceled:
            print('BondOrder: canceled')
            return None
        lattice = B.NAMES[int(p['lattice'])]
        inside = r['domain'] > 0
        print('BondOrder: %d particles, nearest neighbors at %.1f, bonds up to %.1f, median '
              '%d neighbors' % (len(x), r['nearest'], r['longest'], np.median(r['neighbors'])))
        print('  median q4 %.2f, q6 %.2f; perfect %s: %.2f, %.2f' % (
            (np.nanmedian(r['q4']), np.nanmedian(r['q6']), lattice)
            + tuple(abs(q) for q in B.ideal(lattice))))
        print('  %.0f%% of the particles are in %d domains' % (100 * inside.mean(),
                                                               len(r['domains'])))
        for i, d in enumerate(r['domains'], 1):
            print('  %2d: %d particles, match %.2f, turned by %.0f degrees against domain 1' % (
                i, d['particles'], np.median(r['match'][r['domain'] == i]),
                B.misorientation(r['domains'][0]['turn'], d['turn'])))
        columns = dict(number=numbers, x=x[:, 0], y=x[:, 1], z=x[:, 2],
                       neighbors=r['neighbors'], q4=r['q4'], q6=r['q6'], s4=r['s4'],
                       s6=r['s6'], match=r['match'], domain=r['domain'])
        if p.get('table_file'):
            L.write_table(p['table_file'], columns)
        paint = _painter(data.active_scalars.shape, x, labels, voxel, r['nearest'])
        out = data.empty_copy()
        for name in data.scalars_names:
            out.set_scalars(name, data.scalars(name))
        for name, values in (('Crystal domain', r['domain']), ('Match to lattice', r['match']),
                             ('q4', r['q4']), ('q6', r['q6'])):
            out.set_scalars(name, np.asfortranarray(paint(values)))
        out.active_name = 'Crystal domain'
        rows = np.stack([columns[c] for c in columns], 1).astype(float)
        table = tomviz.utils.make_spreadsheet(list(columns), np.nan_to_num(rows))
        return {'volume': out, 'particles': table}


def _density(u, v, ranges, marks, bins=110, zoom=4):
    """Two values of many particles as an image: v upward, u to the right; crosses mark points."""
    h = np.histogram2d(v, u, bins, ranges[::-1])[0]
    image = np.kron(np.log1p(h) / max(np.log1p(h).max(), 1e-9), np.ones((zoom, zoom)))
    for a, b in marks:
        i, j = (int(np.clip((q - lo) / (hi - lo), 0, 0.999) * bins * zoom)
                for q, (lo, hi) in ((b, ranges[1]), (a, ranges[0])))
        for k in (-1, 0, 1):
            image[np.clip(np.arange(i - 11, i + 12), 0, bins * zoom - 1),
                  np.clip(j + k, 0, bins * zoom - 1)] = 1.2
            image[np.clip(i + k, 0, bins * zoom - 1),
                  np.clip(np.arange(j - 11, j + 12), 0, bins * zoom - 1)] = 1.2
    return image[::-1]


def preview(action, inputs, parameters, controls, show, check):
    """Called by the panel. show() adds one image; see tomviz/python/OperatorPreviewWorker.py."""
    p = dict(parameters)
    B, L = _load(p.get('code_dir'), 'bond_order', 'particle_lattice')
    data = inputs['volume']
    # Finding the particles takes longest: keep them while only the bonds are changed.
    same = (id(data),) + tuple(str(p.get(k)) for k in (
        'method', 'spacing', 'spacing_min', 'spacing_max', 'weakest', 'positions_file'))
    if _LAST.get('for') != same:
        _LAST.clear()
        _LAST.update({'for': same, 'data': data, 'found': _particles(L, data, p, check)})
    x, numbers, labels, voxel = _LAST['found']
    lattice = B.NAMES[int(p['lattice'])]
    goal = tuple(abs(q) for q in B.ideal(lattice))
    r = _analyze(B, x, p, check)

    def about(r):
        return '%d domains hold %.0f%% of the particles' % (
            len(r['domains']), 100 * (r['domain'] > 0).mean())
    message = 'Nearest neighbors at %.1f, bonds up to %.1f. %s. ' % (
        r['nearest'], r['longest'], about(r))
    ranges = ((0, 1), (0, 1))
    if action == 'order':
        good = r['neighbors'] >= 3
        show(_density(r['q6'][good], r['q4'][good], ranges, [goal[::-1]]), 'All particles',
             facts='median q4 %.2f, q6 %.2f' % (np.median(r['q4'][good]), np.median(r['q6'][good])),
             reference=True)
        for i, d in enumerate(r['domains'][:3], 1):
            b4, b6 = B.cubic(r['directions'] @ d['turn'])
            mine = (r['domain'][r['pairs']] == i).all(1)
            show(_density(np.abs(b6[mine]), np.abs(b4[mine]), ranges, [goal[::-1]]),
                 'Bonds of domain %d' % i, facts='%d particles, match %.2f' % (
                     d['particles'], np.median(r['match'][r['domain'] == i])))
        return {'message': message + 'q6 from 0 to 1 to the right, q4 from 0 to 1 upward; the '
                                     'cross is the perfect %s lattice.' % lattice}
    if action == 'axes':
        def heat(b, label, facts='', **k):
            check()
            m = B.axis_map(b, lattice)
            show(np.kron(np.maximum(m, 0) / max(m.max(), 1e-9), np.ones((4, 4))), label,
                 facts=facts or 'strongest %.2f, 1 is a perfect crystal' % m.max(), **k)
        heat(r['directions'], 'Whole sample', reference=True)
        for i in range(1, min(len(r['domains']), 5) + 1):
            heat(r['directions'][(r['domain'][r['pairs']] == i).all(1)], 'Domain %d' % i)
        return {'message': message + 'Bright spots are directions of the crystal axes: angle from '
                                     'the third array axis downward (0 to 180 degrees), angle '
                                     'around it to the right (-180 to 180).'}
    paint = _painter(data.active_scalars.shape, x, labels, voxel, r['nearest'])
    n = data.active_scalars.shape[2]
    index = int(controls.get('slice', -1))
    index = n // 2 if index < 0 else min(index, n - 1)
    if action == 'tolerances':
        for t in (6., 9., 12., 15., 18.):
            check()
            q = _analyze(B, x, p, check, t)
            image = paint(q['domain'])[:, :, index]
            show(image / max(len(q['domains']), 1), 'Tolerance %g' % t,
                 facts='%s; largest %d' % (about(q), max([d['particles'] for d in q['domains']],
                                                         default=0)),
                 parameters={'tolerance': t})
        return {'message': 'Slice %d; the brightness is the number of the domain. Too small '
                           'loses particles, too large joins crystals.' % index}
    show(paint(r['domain'])[:, :, index] / max(len(r['domains']), 1), 'Domains', reference=True,
         facts=about(r))
    show(np.clip(paint(r['match'])[:, :, index], 0, 1), 'Match to lattice', facts='0 to 1')
    show(np.clip(paint(r['q4'])[:, :, index], 0, 1), 'q4', facts='perfect: %.2f' % goal[0])
    show(np.clip(paint(r['q6'])[:, :, index], 0, 1), 'q6', facts='perfect: %.2f' % goal[1])
    return {'message': message + 'Slice %d.' % index}
