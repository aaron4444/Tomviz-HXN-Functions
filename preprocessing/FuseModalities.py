"""Deconvolve X-ray fluorescence maps with the measured probe, helped by the phase.

Inputs: the element maps, the ptychography object and the ptychography probe (all x, y,
tilt) of the same scans. Frames are matched by scan ID, so run it before alignment. The method is described in
tomo_recon/fuse_modalities.py. The panel ("widget" in the json) calls preview() below;
without it the operator works with plain fields.
"""
import copy
import os
import sys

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


def _inputs(F, inputs, selected):
    maps, phase, probe = (inputs.get(n) for n in ('volume', 'phase', 'probe'))
    if maps is None or phase is None or probe is None:
        raise ValueError('Connect all three inputs: the element maps, the ptychography object '
                         'and the ptychography probe')
    name = next((n for n in phase.scalars_names if 'phase' in n.lower()), None)
    if name is None:
        raise ValueError('The phase input has no array with "phase" in its name. Its arrays '
                         'are: %s' % ', '.join(phase.scalars_names))
    amplitude = next((n for n in probe.scalars_names if 'ampl' in n.lower()), None)
    if amplitude is None:
        raise ValueError('The probe input has no array with "amplitude" in its name. Its '
                         'arrays are: %s' % ', '.join(probe.scalars_names))
    names = F.element_names(maps.scalars_names)
    if selected:
        names = [n for n in names if n in selected]
    if not names:
        raise ValueError('Select at least one element map (such as Cu_K or Au_L). The arrays '
                         'are: %s' % ', '.join(maps.scalars_names))
    return maps, phase, name, probe, amplitude, names


def _pairs(maps, phase, probe):
    """(map, phase, probe) frame of every scan present in all three."""
    data = (maps, phase, probe)
    counts = [d.active_scalars.shape[2] for d in data]
    ids = [d.scan_ids for d in data]
    if any(s is None or len(s) != n for s, n in zip(ids, counts)):
        if len(set(counts)) > 1:
            raise ValueError('There are %d maps, %d phase images and %d probes, and no scan '
                             'IDs to match them' % tuple(counts))
        return [(i, i, i) for i in range(counts[0])]
    where = [{int(s): i for i, s in enumerate(b)} for b in ids[1:]]
    pairs = [(i, where[0][int(s)], where[1][int(s)]) for i, s in enumerate(ids[0])
             if int(s) in where[0] and int(s) in where[1]]
    if not pairs:
        raise ValueError('The maps, the phase and the probe have no scan IDs in common')
    return pairs


def _frames(array, indices):
    return np.nan_to_num(np.asarray(array[:, :, list(indices)], np.float32).transpose(2, 0, 1),
                         nan=0, posinf=0, neginf=0)


def _prepare(F, code_dir, maps, phase, phase_name, probe, amplitude, names, pairs, measured):
    """Element maps and phase of these pairs on one grid, where the phase exists, and the
    probe as blur (None if it is not to be used)."""
    spacing = [[abs(float(s)) for s in (d.spacing or (1, 1, 1))[:2]] for d in (maps, phase)]
    if abs(spacing[1][0] - 1) < 1e-9 and abs(spacing[0][0] - 1) > 1e-9:
        raise ValueError('The phase has no pixel size. Set its voxel size (the maps have %g).'
                         % spacing[0][0])
    data = np.stack([np.maximum(_frames(maps.scalars(n), [p[0] for p in pairs]), 0)
                     for n in names])
    images, mask = F.resample_phase(_frames(phase.scalars(phase_name), [p[1] for p in pairs]),
                                    spacing[1], data.shape[2:], spacing[0])
    if mask.mean() < 0.2:
        raise ValueError('The phase covers only %.0f%% of the maps: check the pixel sizes '
                         '(maps %g, phase %g)' % (100 * mask.mean(), spacing[0][0], spacing[1][0]))
    kernels = None
    if measured:
        # The probe file has no pixel size, but it is that of the phase image.
        kernels, _ = _load(code_dir, 'probe_deconvolution').probe_kernels(
            _frames(probe.scalars(amplitude), [p[2] for p in pairs]), spacing[1][0], spacing[0])
    return data, images, mask, kernels


def _element_settings(text, names, influence, smoothing):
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


def _share(found, data):
    """Part of the phase that each element accounts for, 0 to 1."""
    part = found.weights * data.std((1, 2, 3))
    return part / max(part.sum(), 1e-30)


class FuseModalities(tomviz.nodes.TransformNode):
    def transform(self, inputs, selected_scalars=None, element_settings='', influence=0.1,
                  smoothing=0.25, measured_probe=True, iterations=40, max_shift=5.0,
                  code_dir=''):
        F = _load(code_dir, 'fuse_modalities')
        maps, phase, phase_name, probe, amplitude, names = _inputs(F, inputs, selected_scalars)
        settings = _element_settings(element_settings, names, influence, smoothing)
        pairs = _pairs(maps, phase, probe)
        if len(pairs) < maps.active_scalars.shape[2]:
            print('FuseModalities: %d maps without phase or probe are left out'
                  % (maps.active_scalars.shape[2] - len(pairs)))

        class Canceled(Exception):
            pass

        def check():
            if self.canceled:
                raise Canceled

        def progress(part):
            self.progress.value = int(100 * part)

        self.progress.maximum = 100
        self.progress.message = 'Matching the phase to the maps'
        try:
            data, images, mask, kernels = _prepare(F, code_dir, maps, phase, phase_name, probe,
                                                   amplitude, names, pairs, measured_probe)
            found, images = F.match(data, images, mask, float(max_shift), check=check)
            print('FuseModalities: the maps explain %.0f%% of the fine detail of the phase'
                  % (100 * found.explained))
            for name, share, pair in zip(names, _share(found, data), settings):
                print('  %s: %.0f%% of the phase, influence %g, smoothing %g'
                      % (name, 100 * share, *pair))
            if len(found.failed):
                print('  WARNING: the phase does not look like the maps, and is not used, in '
                      'frames ' + ', '.join(str(pairs[i][0]) for i in found.failed))
            edge = int((np.abs(found.shifts).max(1) >= float(max_shift) - 0.5).sum())
            if edge:
                print('  WARNING: %d frames reached the largest allowed shift' % edge)
            self.progress.message = 'Fusing'
            results = F.fuse_each(data, images, mask, found, settings, kernels, progress,
                                  iterations=int(iterations), check=check)
        except Canceled:
            print('FuseModalities: canceled')
            return None
        out = maps.empty_copy()
        for name, result in zip(names, results):
            out.set_scalars(name, np.asfortranarray(result.transpose(1, 2, 0)))
        out.active_name = maps.active_name if maps.active_name in names else names[0]
        mine = [p[0] for p in pairs]
        if maps.tilt_angles is not None:
            out.tilt_angles = np.asarray(maps.tilt_angles)[mine]
        if maps.scan_ids is not None:
            out.scan_ids = np.asarray(maps.scan_ids)[mine]
        return {'volume': out}


# --- Panel ----------------------------------------------------------------------------------

_matched = {}            # the last match: every button needs it and it does not change


def preview(action, inputs, parameters, controls, show, check):
    """Called by the panel. show() adds one image; see OperatorPreviewWorker.py."""
    p = dict(parameters)
    F = _load(p.get('code_dir'), 'fuse_modalities')
    maps, phase, phase_name, probe, amplitude, names = _inputs(F, inputs, p.get('selected_scalars'))
    pairs = _pairs(maps, phase, probe)
    index = int(controls.get('frame', -1))
    index = len(pairs) // 2 if index < 0 else min(index, len(pairs) - 1)
    others = {int(i) for i in np.linspace(0, len(pairs) - 1, min(len(pairs), 8))} - {index}
    chosen = [index] + sorted(others)
    key = (id(maps), id(phase), id(probe), tuple(names), index, bool(p['measured_probe']),
           float(p['max_shift']))
    if key not in _matched:
        data, images, mask, kernels = _prepare(
            F, p.get('code_dir'), maps, phase, phase_name, probe, amplitude, names,
            [pairs[i] for i in chosen], p['measured_probe'])
        found, images = F.match(data, images, mask, float(p['max_shift']), check=check)
        _matched.clear()
        _matched[key] = data, images, mask, kernels, found
    data, images, mask, kernels, found = _matched[key]
    share = _share(found, data)
    order = [int(i) for i in np.argsort(-share)]
    first = copy.copy(found)
    first.sigma = found.sigma[:1]
    blur = None if kernels is None else kernels[:1]

    def one(settings):
        """The chosen frame only."""
        return F.fuse_each(data[:, :1], images[:1], mask, first, settings, blur,
                           iterations=int(p['iterations']), check=check)[:, 0]

    def total(result, i):
        """Change of the summed signal: far from 0 means wrong amounts of the element."""
        change = 100 * (result[i].sum() / max(data[i, 0].sum(), 1e-30) - 1)
        return ', total %+.0f%%' % change + (' (too much phase?)' if change > 10 else '')

    about = ('The maps explain %.0f%% of the fine detail of the phase; most of it: %s. Phase '
             'moved by %.1f, %.1f pixels.' % (
                 100 * found.explained,
                 ', '.join('%s %.0f%%' % (names[i], 100 * share[i]) for i in order[:3]),
                 *found.shifts[0]))
    if np.abs(found.shifts[0]).max() >= float(p['max_shift']) - 0.5:
        about += ' That is the limit: check the pixel sizes or raise "Largest shift".'

    if 0 in found.failed:
        about += ' In this projection the phase does not look like the maps, so it is not used.'

    if action == 'match':
        model = np.tensordot(found.weights, data[:, 0], 1).astype(np.float32)
        a, b = (F._fine(np, x, mask) for x in (F._gauss(np, images[0], found.blur), model))
        show(a, 'Phase, fine detail', reference=True)
        show(b, 'Sum of the maps, fine detail',
             facts='correlation %.2f' % np.corrcoef(a[mask > 0], b[mask > 0])[0, 1])
        show(images[0] * mask, 'Phase, moved onto the maps')
        for i in order[:6]:
            show(data[i, 0], names[i], facts='%.0f%% of the phase' % (100 * share[i]))
        return {'message': about + ' The first two images should look alike.'}

    main = names.index(maps.active_name) if maps.active_name in names else order[0]
    if action == 'suggest':
        best = F.suggest(data, images, mask, found, kernels, check=check)
        settings = [(b['influence'], b['smoothing']) for b in best]
        fused = one(settings)
        alone = one([(0.0, b['plain']) for b in best])
        shown = list(dict.fromkeys([main] + sorted(range(len(names)),
                                                   key=lambda i: -best[i]['gain'])))[:6]
        for i in shown:
            show(data[i, 0], names[i] + ' measured', reference=i == main)
            show(alone[i], names[i] + ' without the phase', facts='smoothing %g' % best[i]['plain'])
            show(fused[i], names[i] + ' fused', facts='influence %g, smoothing %g%s%s' % (
                *settings[i], total(fused, i), ', hidden-count error lower by %.2g%%' % (100 * best[i]['gain'])
                if best[i]['sure'] else ': the phase does not help'))
        helped = [n for n, b in zip(names, best) if b['sure']]
        rest = [n for n, b in zip(names, best) if not b['sure']]
        text = 'The phase helps: %s.' % ', '.join(helped) if helped else \
            'The phase helps none of these maps, so they are only deconvolved.'
        if helped and rest:
            text += ' It does not help, and is not used for: %s.' % ', '.join(rest)
        return {'message': 'Tested on hidden counts of %d projections. %s %s'
                           % (data.shape[1], text, about),
                'parameters': {'element_settings': '; '.join(
                    '%s %g %g' % (n, *s) for n, s in zip(names, settings))}}

    settings = _element_settings(p.get('element_settings'), names, p['influence'], p['smoothing'])
    if action == 'influences':
        show(data[main, 0], names[main] + ' measured', reference=True)
        half, other = F.split_counts(data)
        for k, value in enumerate(F.INFLUENCES + (3.0,)):
            trial = list(settings)
            trial[main] = (value, settings[main][1])
            # Only this element is shown, so give all the same settings: one run.
            same = [trial[main]] * len(names)
            error = F.prediction_error(
                F.fuse_each(half, images, mask, found, same, kernels,
                            iterations=int(p['iterations']), check=check),
                other, found.blur, kernels)[main].mean()
            result = one(same)
            show(result[main], 'Influence %g' % value,
                 facts='hidden-count error %.4f%s' % (error, total(result, main)),
                 parameters={'element_settings': '; '.join(
                     '%s %g %g' % (n, *s) for n, s in zip(names, trial))},
                 progress=(k + 1, len(F.INFLUENCES) + 1))
        return {'message': '%s with more and more of the phase. A lower error on hidden counts '
                           'is better; influence 0 is deconvolution alone. %s'
                           % (names[main], about)}
    result = one(settings)
    for i in list(dict.fromkeys([main, *order]))[:8]:
        show(data[i, 0], names[i] + ' measured', reference=i == main)
        show(result[i], names[i] + ' fused', facts='influence %g, smoothing %g%s'
             % (*settings[i], total(result, i)))
    return {'message': about}
