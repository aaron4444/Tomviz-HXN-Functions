"""One label per material: XRF says which one, the phase gives the border.
See tomo_recon/material_map.py."""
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


def _array(data, name):
    if name not in data.scalars_names:
        raise ValueError('There is no array "%s". The arrays are: %s'
                         % (name, ', '.join(data.scalars_names)))
    v = data.scalars(name)
    if v.ndim != 3 or min(v.shape) < 16:
        raise ValueError('Expected 3D volumes of at least 16 voxels in each direction')
    return np.nan_to_num(np.array(v, np.float32, order='C'), nan=0, posinf=0, neginf=0)


def _start(G, inputs, p, message=print):
    """phase and main element scaled to 1 on the grid of the phase, and a function for others"""
    maps, other = inputs['volume'], inputs['phase']
    fine = tuple(float(s) for s in (other.spacing or (1., 1., 1.)))
    coarse = tuple(float(s) for s in (maps.spacing or (1., 1., 1.)))
    phase = _array(other, p['phase_array'] or other.active_name)
    main = _array(maps, p['main'])
    a, b = np.multiply(main.shape, coarse), np.multiply(phase.shape, fine)
    if (np.abs(a / b - 1) > 0.25).any():
        raise ValueError('The volumes cover different sizes, %s and %s: check the voxel sizes'
                         % (np.round(a).tolist(), np.round(b).tolist()))
    same = main.shape == phase.shape and np.allclose(coarse, fine, rtol=1e-3)
    shift = (0., 0., 0.)
    if p['align']:
        shift = G.find_shift(main, coarse, phase, fine)
        message('offset between XRF and phase: %s' % np.round(shift, 1).tolist())
        if max(map(abs, shift)) > 4 * max(coarse):
            raise ValueError('The offset between XRF and phase would be %s. That is large: align '
                             'the two series together first, or untick "Find the offset"'
                             % np.round(shift, 1).tolist())

    def on(v):
        return v if same and not any(shift) else G.onto(v, coarse, phase.shape, fine, shift)
    return G.unit_phase(phase), G.unit(on(main)), lambda n: G.unit(on(_array(maps, n))), fine


def _grow(G, main, phase, level, p):
    return G.grow_metal(main, phase, level * float(p['factor']), phase_metal=float(p['phase_metal']),
                        phase_empty=float(p['phase_empty']))


class MaterialsFromXRFAndPhase(tomviz.nodes.TransformNode):
    def transform(self, inputs, code_dir='', **p):
        G, = _load(code_dir, 'material_map')

        def message(text):
            print('MaterialsFromXRFAndPhase: ' + text)
            self.progress.message = text
        rules = G.read_rules(p['others'])
        missing = [n for n, _, _ in rules if n not in inputs['volume'].scalars_names]
        if missing:
            raise ValueError('No array %s. The arrays are: %s' % (
                ', '.join(missing), ', '.join(inputs['volume'].scalars_names)))
        phase, main, get, voxel = _start(G, inputs, p, message)
        field = G.circle(phase.shape, float(p['field']))
        label = np.zeros(phase.shape, np.float32)
        # From the last to the first, so that the first in the list wins.
        for i in range(len(rules), 0, -1):
            if self.canceled:
                print('MaterialsFromXRFAndPhase: canceled')
                return None
            name, low, high = rules[i - 1]
            message(name)
            label[G.by_level(get(name), low, high)] = i + 1
        message('growing ' + p['main'])
        metal, seeds = _grow(G, main, phase, G.level_of(main), p)
        if not metal.any():
            raise ValueError('No sure place of %s was found: lower "Threshold factor" or '
                             '"Phase of sure metal"' % p['main'])
        if self.canceled:
            print('MaterialsFromXRFAndPhase: canceled')
            return None
        label[metal] = 1
        label *= field
        pieces = G.number_pieces(metal & field, voxel, float(p['smallest']))
        names = [p['main']] + [n for n, _, _ in rules]
        for i, n in enumerate(names, 1):
            print('  %d %-22s %.4g cubic um (if the voxels are in nm)'
                  % (i, n, (label == i).sum() * np.prod(voxel) / 1e9))
        print('  %d separate pieces of %s' % (pieces.max(), p['main']))
        other = inputs['phase']
        out = other.empty_copy()
        title = 'Material (%s)' % ', '.join(
            '%d %s' % (i, n.replace(' own signal', '')) for i, n in enumerate(names, 1))
        for n, v in ((title, label), ('Piece number', pieces), ('Phase', phase), (p['main'], main)):
            out.set_scalars(n, np.asfortranarray(v.astype(np.float32)))
        out.active_name = title
        return {'volume': out}


def preview(action, inputs, parameters, controls, show, check):
    """Called by the panel. show() adds one image; see tomviz/python/OperatorPreviewWorker.py."""
    p = dict(parameters)
    G, = _load(p.get('code_dir'), 'material_map')
    rules = G.read_rules(p['others'])
    notes = []
    phase, main, get, voxel = _start(G, inputs, p, notes.append)
    level = G.level_of(main)
    axis = min(max(int(controls.get('axis', 1)), 1), 3) - 1
    size = phase.shape[axis]
    k = int(controls.get('slice', -1))
    k = size // 2 if k < 0 else min(k, size - 1)
    low = max(0, k - 12)
    slab = tuple(slice(low, k + 13) if a == axis else slice(None) for a in range(3))
    field = np.take(G.circle(phase.shape, float(p['field'])) & np.ones(phase.shape, bool), k, axis)

    def cut(v):
        return np.take(v, k - low, axis)
    back = np.clip(cut(phase[slab]), 0, 1)

    def outlined(mask):
        big = np.kron(mask.astype(np.int32), np.ones((2, 2), np.int32))
        image = np.kron(back, np.ones((2, 2), np.float32)) * 0.8
        edge = np.zeros(big.shape, bool)
        edge[1:] |= big[1:] != big[:-1]
        edge[:, 1:] |= big[:, 1:] != big[:, :-1]
        image[edge] = 1.
        return image

    def grown(change):
        check()
        return cut(_grow(G, main[slab], phase[slab], level, dict(p, **change))[0]) & field
    show(back, 'Phase', reference=True)
    if action in ('factors', 'phases'):
        name, values, title = (
            ('factor', (0.6, 0.8, 1., 1.25, 1.5), 'Threshold factor') if action == 'factors'
            else ('phase_metal', (0.2, 0.3, 0.35, 0.45, 0.6), 'Phase of sure metal'))
        for v in values:
            m = grown({name: v})
            show(outlined(m), '%s %g' % (title, v), facts='%.1f%% of the slice' % (100 * m.mean()),
                 parameters={name: v})
        return {'message': 'White lines are the borders of %s. Click the best one.' % p['main']}
    show(np.clip(cut(main[slab]), 0, 1), p['main'])
    label = np.zeros(back.shape, np.int32)
    for i in range(len(rules), 0, -1):
        check()
        name, a, b = rules[i - 1]
        label[np.take(G.by_level(get(name), a, b), k, axis)] = i + 1
    label[grown({})] = 1
    label *= field
    show(outlined(label == 1), 'Border of ' + p['main'])
    n = len(rules) + 1
    show(np.where(label > 0, 1 - 0.75 * (label - 1) / max(1, n - 1), 0).astype(np.float32),
         'Materials', facts='white is %s, then darker: %s'
         % (p['main'], ', '.join(q[0] for q in rules)))
    return {'message': ' '.join(notes + ['One slice, grown in 25 slices around it; the full run '
                                         'can differ a little.'])}
