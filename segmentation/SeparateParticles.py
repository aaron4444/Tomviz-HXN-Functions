"""Give every particle of a dense particle lattice its own number.
See tomo_recon/particle_lattice.py."""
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



def _settings(L, volume, voxel, p):
    if max(voxel) / min(voxel) > 1.01:
        raise ValueError('The voxels must be cubic, they are %s' % (voxel,))
    a = float(p['spacing'])
    if a <= 0:
        a = L.measure_spacing(volume, voxel, float(p['spacing_min']), float(p['spacing_max']))
        print('SeparateParticles: measured lattice spacing %.1f' % a)
    return a


class SeparateParticles(tomviz.nodes.TransformNode):
    def transform(self, inputs, code_dir='', **p):
        T, L = _load(code_dir, 'operator_tools', 'particle_lattice')

        def check():
            if self.canceled:
                raise T.Canceled
        data = inputs['volume']
        volume, voxel = _volume(data), _spacing(data)
        try:
            a = _settings(L, volume, voxel, p)
            labels, points, bright = L.find_particles(
                L.norm(volume), a / voxel[0], L.METHODS[int(p['method'])],
                float(p['weakest']), check)
        except T.Canceled:
            print('SeparateParticles: canceled')
            return None
        x = (points - L.middle(volume.shape)) * voxel[0]
        _, order = L.local_lattice(x, a)
        print('SeparateParticles: %d particles, lattice spacing %.1f; %.0f%% have regular '
              'neighbors' % (len(x), a, 100 * (order > 0.3).mean()))
        if p.get('table_file'):
            L.write_table(p['table_file'], dict(
                number=np.arange(1, len(x) + 1), x=x[:, 0], y=x[:, 1], z=x[:, 2],
                brightness=bright, order=order))
        out = data.empty_copy()
        out.set_scalars('Particle number', np.asfortranarray(labels.astype(np.float32)))
        out.set_scalars(data.active_name, np.asfortranarray(volume))
        out.active_name = 'Particle number'
        return {'volume': out}


def preview(action, inputs, parameters, controls, show, check):
    """Called by the panel. show() adds one image; see tomviz/python/OperatorPreviewWorker.py."""
    p = dict(parameters)
    L, = _load(p.get('code_dir'), 'particle_lattice')
    data = inputs['volume']
    volume, voxel = _volume(data), _spacing(data)
    a = _settings(L, volume, voxel, p)
    index = int(controls.get('slice', -1))
    index = volume.shape[2] // 2 if index < 0 else min(index, volume.shape[2] - 1)
    # A block is enough, and much faster than the volume.
    reach = int(3 * a / voxel[0]) + 2
    low = max(0, index - reach)
    where = np.argwhere(L.solid(volume, a / voxel[0]).any(2))
    if not len(where):
        raise ValueError('The volume is empty')
    middle = where.mean(0).astype(int)
    half = max(int(8 * a / voxel[0]), 24)
    cut = tuple(slice(max(0, m - half), m + half) for m in middle)
    block = L.norm(volume)[cut + (slice(low, index + reach + 1),)]
    level = index - low
    show(block[:, :, level], 'Slice %d' % index, reference=True)

    def add(label, method, a, change):
        check()
        try:
            labels, points, _ = L.find_particles(block, a / voxel[0], L.METHODS[method],
                                                 float(p['weakest']), check)
        except ValueError as error:
            show(block[:, :, level] * 0, label, facts=str(error))
            return 0
        big = np.kron(labels[:, :, level], np.ones((4, 4), int))
        image = np.kron(block[:, :, level], np.ones((4, 4), np.float32)).copy()
        edge = np.zeros(big.shape, bool)
        edge[1:] |= big[1:] != big[:-1]
        edge[:, 1:] |= big[:, 1:] != big[:, :-1]
        image[edge] = 1.4
        size = np.bincount(labels.ravel())[1:]
        volume_share = np.median(size) * voxel[0]**3 / a**3
        show(np.minimum(image, 1.4), label, facts='%d particles in the block, each fills %.0f%% '
             'of a cell' % (len(points), 100 * volume_share), parameters=change)
        return len(points)
    method = int(p['method'])
    if action == 'methods':
        for m, name in enumerate(L.METHODS):
            add(name, m, a, {'method': m, 'spacing': round(a, 2)})
    elif action == 'spacings':
        for f in (0.7, 0.85, 1.0, 1.15, 1.3):
            add('Spacing %.1f' % (f * a), method, f * a, {'spacing': round(f * a, 2)})
    else:
        add(L.METHODS[method], method, a, {'spacing': round(a, 2)})
    return {'message': 'Lattice spacing %.1f. White lines are the borders between particles; '
                       'each bright spot should have its own cell.' % a}
