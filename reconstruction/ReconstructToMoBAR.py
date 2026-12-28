"""Every ToMoBAR reconstruction method and a choice of regularizers.

The panel ("widget" in the json) reconstructs one slice with many of them and shows the
results side by side; the chosen one then runs on the whole volume. Input is the ALIGNED
tilt series, output a (x, y, z) volume like the other reconstruction operators.
"""
import json
import os
import sys
import time

import numpy as np
import tomviz.nodes


def _load(code_dir, module):
    code_dir = (code_dir or '').strip()
    if code_dir:
        if not os.path.isdir(code_dir):
            raise ValueError('Code folder not found: %s' % code_dir)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
    return __import__(module)


def _choice(value, names):
    return value if isinstance(value, str) and value in names else names[int(value)]


def _tilt_series(ds, rotation_axis):
    """float32 (tilt, rows, columns) with rows along the rotation axis, and the angles."""
    arr = ds.active_scalars
    if arr is None or arr.ndim != 3:
        raise ValueError('Expected a 3D tilt series (x, y, tilt)')
    order = (2, 1, 0) if int(rotation_axis) == 0 else (2, 0, 1)
    stack = np.array(arr.transpose(order), np.float32, order='C')
    if ds.tilt_angles is None or len(ds.tilt_angles) != len(stack):
        raise ValueError('Tilt angles for all %d projections are needed. A TIFF has '
                         'none: add them with Tomviz\'s Set Tilt Angles.'
                         % len(stack))
    np.nan_to_num(stack, copy=False, nan=0, posinf=0, neginf=0)
    return stack, np.asarray(ds.tilt_angles, float)


def _axis(shape, axis_file, rotation_center, axis_tilt_deg, axis_reference_row):
    _, h, w = shape
    if (axis_file or '').strip():
        with open(axis_file.strip()) as f:
            axis = json.load(f)
        c, t, r = (float(axis[k]) for k in
                   ('rotation_center', 'axis_tilt_deg', 'axis_reference_row'))
    else:
        c, t, r = float(rotation_center), float(axis_tilt_deg), float(axis_reference_row)
        c = (w - 1) / 2 if c < 0 else c
        r = h // 2 if r < 0 else r
    if not (np.isfinite([c, t, r]).all() and 0 <= c <= w - 1 and 0 <= r <= h - 1
            and abs(t) < 45):
        raise ValueError('Invalid axis: center %s, tilt %s, row %s (frames have %d rows and '
                         '%d columns)' % (c, t, r, h, w))
    return c, t, r


class Canceled(Exception):
    """Raised inside the calculation when the user cancels."""


class ReconstructToMoBAR(tomviz.nodes.TransformNode):
    def transform(self, inputs, **parameters):
        try:
            channels = _load(parameters.get('code_dir'), 'tomviz_channels')
            return channels.for_each_channel(self._run, inputs, **parameters)
        except Canceled:
            print('ReconstructToMoBAR: canceled')
            return None

    def _check(self):
        if self.canceled:
            raise Canceled

    def _run(self, inputs, rotation_axis=1, method=5, regularizer=1, strength=0.003,
             iterations=30, inner_iterations=50, subsets=1, nonnegative=True,
             axis_file='', rotation_center=-1.0, axis_tilt_deg=0.0, axis_reference_row=-1.0,
             pad=0, mask_radius=0.0, save_every=0, save_dir='', code_dir=''):
        T = _load(code_dir, 'tomobar_methods')
        ds = inputs['volume'] if 'volume' in inputs else next(iter(inputs.values()))
        saver = _load(code_dir, 'intermediate').make_saver(save_dir, save_every,
                                                           'ReconstructToMoBAR', ds.active_name)
        stack, angles = _tilt_series(ds, rotation_axis)
        c, t, r = _axis(stack.shape, axis_file, rotation_center, axis_tilt_deg,
                        axis_reference_row)
        method = _choice(method, T.METHODS)
        regularizer = _choice(regularizer, T.REGULARIZERS)
        print('ReconstructToMoBAR: %s%s, center %.3f, tilt %.3f deg, row %.1f'
              % (method, ' + %s, strength %g' % (regularizer, strength)
                 if method == 'FISTA' else '', c, t, r))
        if saver is not None and method != 'FISTA':
            print('  intermediate results are only saved for FISTA')
        stack = T.straighten(stack, c, t, r)
        self._check()
        volume = T.reconstruct(stack, angles, c, method, regularizer, float(strength),
                               int(iterations), int(inner_iterations), int(subsets),
                               bool(nonnegative), float(mask_radius), int(pad),
                               check=self._check, on_iteration=saver)
        if not np.isfinite(volume).all():
            raise RuntimeError('The reconstruction contains nonfinite values')
        print('  relative residual %.4f' % T.score(stack, volume, angles, c))
        arr = volume.transpose(2, 0, 1) if int(rotation_axis) == 0 else volume
        out = ds.empty_copy()
        out.set_scalars(ds.active_name, np.asfortranarray(arr))
        out.active_name = ds.active_name
        out.tilt_angles = None
        out.tilt_axis = None
        if ds.spacing is not None:       # depth has the detector's column spacing
            sx, sy = ds.spacing[:2]
            out.spacing = (sx, sy, sx if int(rotation_axis) == 0 else sy)
        return {'volume': out}


# --- Panel ----------------------------------------------------------------------------------

def _roughness(image):
    """Pixel-to-pixel variation relative to the image's spread: lower is smoother."""
    d = np.diff(image, axis=0)[:, :-1] ** 2 + np.diff(image, axis=1)[:-1] ** 2
    return float(np.sqrt(d.mean()) / max(image.std(), 1e-12))


def preview(action, inputs, parameters, controls, show, check):
    """Called by the panel. show() adds one image; see tomviz/python/OperatorPreviewWorker.py."""
    p = dict(parameters)
    T = _load(p.get('code_dir'), 'tomobar_methods')
    ds = inputs['volume'] if 'volume' in inputs else next(iter(inputs.values()))
    stack, angles = _tilt_series(ds, p['rotation_axis'])
    n, h, w = stack.shape

    if action == 'axis':
        W = _load(p.get('code_dir'), 'tomography_workflow')
        try:
            axis = W.estimate_rotation_axis(stack, angles)
        except RuntimeError as exc:
            raise RuntimeError('No reliable rotation axis found. Align the tilt series first, '
                               'or enter the axis. (%s)' % exc)
        c, t, r = (float(axis[k]) for k in
                   ('rotation_center', 'axis_tilt_deg', 'axis_reference_row'))
        volume = T.reconstruct(T.straighten(stack, c, t, r)[:, [int(r)]].repeat(3, 1),
                               angles, c, 'SIRT', iterations=30)
        show(volume[1], 'SIRT with the axis found', facts='slice %d' % int(r))
        status = axis.get('status', '')
        return {'message': 'Rotation axis: center %.2f, tilt %.3f deg at row %.0f%s.'
                % (c, t, r, ' (%s: check it)' % status if status == 'provisional' else ''),
                'parameters': {'axis_file': '', 'rotation_center': round(c, 4),
                               'axis_tilt_deg': round(t, 4), 'axis_reference_row': r}}

    c, t, r = _axis(stack.shape, p['axis_file'], p['rotation_center'], p['axis_tilt_deg'],
                    p['axis_reference_row'])
    index = int(controls.get('slice', -1))
    index = h // 2 if index < 0 else min(index, h - 1)
    first, last = max(index - 2, 0), min(index + 3, h)       # neighbours for 3D smoothing
    if abs(t) > 1e-6:
        stack = T.straighten(stack, c, t, r)
    data = stack[:, first:last]
    middle = index - first
    if not data.any():
        raise ValueError('Slice %d is empty: choose another one' % index)
    held = np.zeros(n, bool)
    if controls.get('hold_out', True) and n >= 30:
        held[4::9] = True

    method = _choice(p['method'], T.METHODS)
    regularizer = _choice(p['regularizer'], T.REGULARIZERS)
    strength = float(p['strength']) or 0.003
    iterations, subsets = int(p['iterations']), int(p['subsets'])

    def job(m, reg='None', s=0.0, it=None):
        return m, reg, float('%.3g' % s), int(it or iterations)

    regular = [x for x in T.REGULARIZERS if x != 'None']
    if action == 'methods':
        jobs = [job('FBP'), job('Fourier'), job('Landweber', it=40), job('SIRT', it=40),
                job('CGLS', it=5), job('FISTA', it=15)]
        jobs += [job('FISTA', x, strength) for x in regular]
    elif action == 'regularizers':
        jobs = [job('FISTA', x, strength * f) for x in regular for f in (0.3, 1, 3)]
    elif action == 'strengths':
        x = regularizer if regularizer != 'None' else 'TV'
        jobs = [job('FISTA', x, strength * f) for f in (0.03, 0.1, 0.3, 1, 3, 10)]
    elif action == 'iterations':
        if method in ('FBP', 'Fourier'):
            raise ValueError('%s has no iterations: choose another method' % method)
        jobs = [job(method, regularizer if method == 'FISTA' else 'None', strength, i)
                for i in ((2, 4, 6, 8, 12, 20) if method == 'CGLS' else (5, 10, 20, 40, 80, 160))]
    else:
        jobs = [job(method, regularizer if method == 'FISTA' else 'None', strength)]

    scores = []
    for i, (m, reg, s, it) in enumerate(jobs):
        check()
        run = dict(method=m, regularizer=reg, strength=s, iterations=it,
                   inner=int(p['inner_iterations']),
                   subsets=subsets if m == 'FISTA' else 1,
                   nonnegative=bool(p['nonnegative']), mask=float(p['mask_radius']),
                   pad=int(p['pad']), check=check)
        start = time.time()
        volume = T.reconstruct(data, angles, c, **run)
        seconds = time.time() - start
        image = volume[middle]
        if held.any():
            part = T.reconstruct(data[~held], angles[~held], c, **run)
            value = T.score(data[held], part, angles[held], c)
            facts = 'prediction error %.4f' % value
        else:
            value = T.score(data, volume, angles, c)
            facts = 'residual %.4f' % value
        label = m if reg == 'None' else reg if action == 'methods' else '%s %g' % (reg, s)
        if action == 'iterations':
            label = '%s, %d iterations' % (m, it)
        settings = {'method': T.METHODS.index(m), 'iterations': it}
        if m == 'FISTA':
            settings['regularizer'] = T.REGULARIZERS.index(reg)
            if reg != 'None':
                settings['strength'] = s
        show(image, label, facts='%s, roughness %.2f, %.1f s' % (facts, _roughness(image), seconds),
             parameters=settings, progress=(i + 1, len(jobs)),
             reference=action == 'methods' and m == 'SIRT')
        scores.append((value, label))

    notes = []
    if len(scores) > 1:
        best = min(scores)
        near = [x for v, x in sorted(scores) if v <= best[0] * 1.005]
        if held.any():
            notes.append('Best at predicting the %d projections left out: %s.' % (held.sum(), best[1]))
            if len(near) > 1:
                notes.append('Within 0.5%% of it, so judge by eye: %s.' % ', '.join(near[1:]))
        else:
            notes.append('The residual always favours less smoothing; judge by eye.')
    negative = -data[data < 0].sum() / max(np.abs(data).sum(), 1e-12)
    if p['nonnegative'] and negative > 0.05:
        notes.append('%.0f%% of the signal is negative (common for phase): untick "Keep '
                     'values positive" or normalize the projections first.' % (100 * negative))
    if p['rotation_center'] < 0 and not p['axis_file']:
        notes.append('The rotation axis is assumed to be in the middle: use "Find rotation '
                     'axis" or enter it.')
    return {'message': ' '.join(notes) or 'Slice %d.' % index,
            'best': min(scores)[1] if held.any() and len(scores) > 1 else None}
