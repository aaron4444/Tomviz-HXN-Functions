"""Sharpen and denoise X-ray maps with the probe measured by ptychography.

Inputs: the maps (x, y, tilt) and the ptychography probe amplitude (x, y, tilt). Frames
are matched by scan ID. The panel ("widget" in the json) calls preview() below; without
it the operator works with plain fields.
"""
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


def _inputs(inputs):
    maps, probe = inputs.get('volume'), inputs.get('probe')
    if maps is None or probe is None:
        raise ValueError('Connect both inputs: the maps and the ptychography probe')
    name = next((n for n in probe.scalars_names if 'ampl' in n.lower()), None)
    if name is None:
        raise ValueError('The probe input has no array with "amplitude" in its name. '
                         'Its arrays are: %s' % ', '.join(probe.scalars_names))
    return maps, probe, name


def _pairs(maps, probe, probe_name):
    """(map frame, probe frame) of every scan present in both."""
    n, m = maps.active_scalars.shape[2], probe.scalars(probe_name).shape[2]
    a, b = maps.scan_ids, probe.scan_ids
    if a is None or b is None or len(a) != n or len(b) != m:
        if n != m:
            raise ValueError('There are %d maps but %d probe frames, and no scan IDs to '
                             'match them' % (n, m))
        return [(i, i) for i in range(n)]
    where = {int(s): i for i, s in enumerate(b)}
    pairs = [(i, where[int(s)]) for i, s in enumerate(a) if int(s) in where]
    if not pairs:
        raise ValueError('The maps and the probe have no scan IDs in common')
    return pairs


def _settings(P, maps, probe, probe_pixel_size, kernel_size, center_probe, upsampling):
    pixel = [abs(float(s)) for s in (maps.spacing or (1, 1, 1))[:2]]
    size = float(probe_pixel_size)
    if size <= 0:
        spacing = [abs(float(s)) for s in (probe.spacing or (1, 1, 1))[:2]]
        if abs(spacing[0] - 1) < 1e-9:            # tomviz's value for "not known"
            raise ValueError(
                'Enter "Probe pixel size": the probe file does not contain it. It is the '
                'pixel size of the ptychography image of the same scans, in the unit of '
                'the maps (theirs is %g).' % pixel[0])
        size = spacing[0]
    up = int(upsampling)
    kwargs = dict(center=bool(center_probe))
    if int(kernel_size) > 0:
        kwargs.update(energy=2.0, max_size=int(kernel_size) | 1)
    return lambda frames: P.probe_kernels(frames, size, [p / up for p in pixel], **kwargs)


def _frames(array, indices):
    return np.nan_to_num(np.asarray(array[:, :, indices], np.float32).transpose(2, 0, 1),
                         nan=0, posinf=0, neginf=0)


class ProbeDeconvolution(tomviz.nodes.TransformNode):
    def transform(self, inputs, selected_scalars=None, method=1, strength=1.0, iterations=40,
                  upsampling=1, probe_pixel_size=0.0, kernel_size=0, center_probe=True,
                  nonnegative=True, code_dir=''):
        P = _load(code_dir, 'probe_deconvolution')
        method = _choice(method, P.METHODS)
        maps, probe, probe_name = _inputs(inputs)
        pairs = _pairs(maps, probe, probe_name)
        mine, theirs = [p[0] for p in pairs], [p[1] for p in pairs]
        if len(pairs) < maps.active_scalars.shape[2]:
            print('ProbeDeconvolution: %d maps without a probe are left out'
                  % (maps.active_scalars.shape[2] - len(pairs)))
        kernels, info = _settings(P, maps, probe, probe_pixel_size, kernel_size,
                                  center_probe, upsampling)(
            _frames(probe.scalars(probe_name), theirs))
        print('ProbeDeconvolution: %s, strength %g, blur %d x %d pixels with %.0f%% of the '
              'probe' % (method, strength, info['size'], info['size'], 100 * info['energy']))
        names = [n for n in (selected_scalars or [maps.active_name])
                 if n in maps.scalars_names] or [maps.active_name]

        class Canceled(Exception):
            pass

        def check():
            if self.canceled:
                raise Canceled

        self.progress.maximum = len(names) * len(pairs)
        out = maps.empty_copy()
        try:
            for k, name in enumerate(names):
                self.progress.message = name

                def progress(done):
                    self.progress.value = k * len(pairs) + done
                result, misfit = P.deconvolve(
                    _frames(maps.scalars(name), mine), kernels, method, float(strength),
                    int(iterations), int(upsampling), bool(nonnegative), check=check,
                    progress=progress)
                print('  %s: misfit %.2f x noise (median)' % (name, np.median(misfit)))
                out.set_scalars(name, np.asfortranarray(result.transpose(1, 2, 0)))
        except Canceled:
            print('ProbeDeconvolution: canceled')
            return None
        out.active_name = maps.active_name if maps.active_name in names else names[0]
        if maps.tilt_angles is not None:
            out.tilt_angles = np.asarray(maps.tilt_angles)[mine]
        if maps.scan_ids is not None:
            out.scan_ids = np.asarray(maps.scan_ids)[mine]
        if maps.spacing is not None:
            sx, sy, sz = maps.spacing
            out.spacing = (sx / int(upsampling), sy / int(upsampling), sz)
        return {'volume': out}


def preview(action, inputs, parameters, controls, show, check):
    """Called by the panel. show() adds one image; see tomviz/python/OperatorPreviewWorker.py."""
    p = dict(parameters)
    P = _load(p.get('code_dir'), 'probe_deconvolution')
    maps, probe, probe_name = _inputs(inputs)
    pairs = _pairs(maps, probe, probe_name)
    index = int(controls.get('frame', -1))
    frame = len(pairs) // 2 if index < 0 else min(index, len(pairs) - 1)
    mine, theirs = pairs[frame]
    names = p.get('selected_scalars') or [maps.active_name]
    name = maps.active_name if maps.active_name in names else names[0]
    data = _frames(maps.scalars(name), [mine])
    if not data.any():
        raise ValueError('Frame %d of %s is empty: choose another one' % (frame, name))
    amplitude = _frames(probe.scalars(probe_name), [theirs])
    method = _choice(p['method'], P.METHODS)
    noise = P.estimate_noise(data)
    kernel, info = _settings(P, maps, probe, p['probe_pixel_size'], p['kernel_size'],
                             p['center_probe'], p['upsampling'])(amplitude)
    total = len(pairs) * len(names)

    def run(method, strength, iterations=None):
        up = 1 if method == P.METHODS[0] else int(p['upsampling'])
        k = kernel
        if up != int(p['upsampling']):
            k = _settings(P, maps, probe, p['probe_pixel_size'], p['kernel_size'],
                          p['center_probe'], up)(amplitude)[0]
        start = time.time()
        out, misfit = P.deconvolve(data, k, method, strength,
                                   int(iterations or p['iterations']), up,
                                   bool(p['nonnegative']), noise, check=check)
        return out[0], float(misfit[0]), time.time() - start, up

    def add(method, strength):
        n = 10 if method == P.METHODS[2] and int(p['iterations']) > 10 else int(p['iterations'])
        out, misfit, seconds, up = run(method, strength, n)
        verdict = ('fits noise' if misfit < 0.85 else
                   'too smooth' if misfit > 1.25 else 'about right')
        show(out, '%s, strength %.3g' % (method.replace(' (accelerated gradient)', ''), strength),
             facts='misfit %.2f x noise (%s)' % (misfit, verdict),
             parameters={'method': P.METHODS.index(method), 'strength': float(strength),
                         'iterations': n, 'upsampling': up})
        return misfit, seconds

    def minutes(seconds, method):
        # The TV methods calculate 32 frames at once, about 8 times faster than one by one.
        guess = seconds * total / (1 if method == P.METHODS[2] or total < 32 else 8)
        return '%.0f s' % guess if guess < 90 else '%.0f min' % (guess / 60) \
            if guess < 5400 else '%.1f hours' % (guess / 3600)

    show(data[0], 'Measured %s' % name, facts='noise %.3g, maximum %.3g'
         % (noise[0], data.max()), reference=True)
    about = ('Probe: half its intensity is within %.3g (unit of the maps); the blur is %d '
             'pixels wide and holds %.0f%% of it.'
             % (info['diameter'], info['size'], 100 * info['energy']))
    if noise[0] <= 0:
        raise ValueError('The noise of this frame could not be measured (too few counts)')

    if action == 'suggest':
        # The strength that leaves about the noise, found with the quick method.
        low, high = 0.3, 3.0
        for _ in range(7):
            middle = (low * high) ** 0.5
            if run(P.METHODS[1], middle)[1] > 1:
                high = middle
            else:
                low = middle
        strength = float('%.2g' % ((low * high) ** 0.5))
        misfit, _ = add(method, strength)
        note = ''
        if misfit > 1.25:
            note = (' Even weak smoothing leaves more than the noise, so this probe does not '
                    'fully explain these maps; check the probe pixel size.')
        return {'message': 'Suggested strength %.2g. %s%s' % (strength, about, note),
                'parameters': {'strength': strength}}
    if action == 'strengths':
        base = max(float(p['strength']), 0.05)
        slow = method == P.METHODS[2]
        seconds = 0
        for factor in ((0.5, 1, 2) if slow else (0.1, 0.3, 0.6, 1, 2, 4)):
            seconds = add(method, base * factor)[1]
        return {'message': '%s All frames: about %s.' % (about, minutes(seconds, method))}
    if action == 'methods':
        times = []
        for m in P.METHODS:
            times.append('%s about %s' % (m, minutes(add(m, float(p['strength']))[1], m)))
        return {'message': '%s Time for all frames: %s.' % (about, '; '.join(times))}
    seconds = add(method, float(p['strength']))[1]
    return {'message': '%s All frames: about %s.' % (about, minutes(seconds, method))}
