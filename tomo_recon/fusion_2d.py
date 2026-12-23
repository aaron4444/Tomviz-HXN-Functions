"""The operators FuseModalities (XRF + phase + probe) and FuseHAADF (EDS or EELS + HAADF)."""
import copy

import numpy as np

import fuse_modalities as F
import fusion_common as C
import probe_deconvolution as P
import sparse_inpainting as I


class Setup:
    """The connected data, checked, and which frames belong together."""

    def __init__(self, kind, inputs, selected):
        self.kind = kind
        phase = kind == 'phase'
        self.what = 'phase' if phase else 'HAADF'
        self.maps, self.image = inputs.get('volume'), inputs.get('phase' if phase else 'haadf')
        self.probe = inputs.get('probe') if phase else None
        if self.maps is None or self.image is None or (phase and self.probe is None):
            raise ValueError('Connect all inputs: the element maps and %s' % (
                'the ptychography object and probe' if phase else 'the HAADF image'))
        self.name = C.guide_name(self.image, kind)
        if self.name is None and phase:
            raise ValueError('The phase input has no array with "phase" in its name. Its arrays '
                             'are: %s' % ', '.join(self.image.scalars_names))
        self.name = self.name or self.image.active_name
        if phase:
            self.amplitude = next((n for n in self.probe.scalars_names if 'ampl' in n.lower()), None)
            if self.amplitude is None:
                raise ValueError('The probe input has no array with "amplitude" in its name. Its '
                                 'arrays are: %s' % ', '.join(self.probe.scalars_names))
        self.names = C.element_names(self.maps, selected, not phase)
        self.pairs = self._pairs()

    def _pairs(self):
        """Frame numbers in every input, of what was recorded together."""
        data = [d for d in (self.maps, self.image, self.probe) if d is not None]
        counts = [d.active_scalars.shape[2] for d in data]
        ids = [d.scan_ids for d in data]
        if all(s is not None and len(s) == n for s, n in zip(ids, counts)):
            where = [{int(s): i for i, s in enumerate(b)} for b in ids[1:]]
            pairs = [(i, *(w[int(s)] for w in where)) for i, s in enumerate(ids[0])
                     if all(int(s) in w for w in where)]
            if not pairs:
                raise ValueError('The inputs have no scan IDs in common')
            return pairs
        angles = [d.tilt_angles for d in data]
        if self.kind == 'haadf' and all(a is not None and len(a) == n
                                        for a, n in zip(angles, counts)):
            # HAADF is often recorded at more tilts than the spectra: take the nearest.
            a, b = (np.asarray(v, float) for v in angles)
            near = np.abs(a[:, None] - b[None]).argmin(1)
            pairs = [(i, int(j)) for i, j in enumerate(near) if abs(a[i] - b[j]) < 0.5]
            if not pairs:
                raise ValueError('No HAADF image was recorded within 0.5 degrees of a map')
            return pairs
        if len(set(counts)) > 1:
            raise ValueError('The inputs have %s images, and no scan IDs%s to match them' % (
                ', '.join(map(str, counts)), '' if self.kind == 'phase' else ' or tilt angles'))
        return [(i,) * len(data) for i in range(counts[0])]

    def prepare(self, pairs, measured):
        """Maps and image of these pairs on one grid, where the image exists, and the probe
        as blur (None if it is not to be used)."""
        mine, theirs = C.spacing(self.maps), C.spacing(self.image)
        C.same_unit(mine, theirs, 'The %s' % self.what)
        first = [p[0] for p in pairs]
        data = np.stack([C.frames(self.maps.scalars(n), first, raw=True) for n in self.names])
        self.seen = I.find_mask(data)
        data = np.maximum(np.nan_to_num(data, nan=0, posinf=0, neginf=0), 0)
        images, mask = F.resample_phase(C.frames(self.image.scalars(self.name),
                                                 [p[1] for p in pairs]),
                                        theirs, data.shape[2:], mine)
        if mask.mean() < 0.2:
            raise ValueError('The %s covers only %.0f%% of the maps: check the pixel sizes (maps '
                             '%g, %s %g)' % (self.what, 100 * mask.mean(), mine[0], self.what,
                                             theirs[0]))
        kernels = None
        if self.probe is not None and measured:
            # The probe file has no pixel size, but it is that of the phase image.
            kernels, _ = P.probe_kernels(C.frames(self.probe.scalars(self.amplitude),
                                                  [p[2] for p in pairs]), theirs[0], mine)
        return data, images, mask, kernels

    def match(self, data, images, mask, max_shift, gamma, blur, check):
        """F.match(), on maps whose missing pixels are filled roughly."""
        sparse = float(self.seen.mean()) < 0.9
        used = I.fill(data, self.seen) if sparse else data
        options = dict(blur=-1.0, gamma=1.0) if self.kind == 'phase' else \
            dict(blur=blur, gamma=gamma if gamma > 0 else None, width=None, sign=1)
        found, images = F.match(used, images, mask, max_shift, check=check, **options)
        found.sparse, found.seen = sparse, self.seen
        return found, images

    def describe(self, found, share):
        order = np.argsort(-share)[:3]
        text = 'The maps explain %.0f%% of the %s%s; most of it: %s.' % (
            100 * found.explained, 'fine detail of the ' if self.kind == 'phase' else '', self.what,
            ', '.join('%s %.0f%%' % (self.names[i], 100 * share[i]) for i in order))
        if self.kind == 'haadf':
            text += ' Power %.2f, blur of the maps %.1f pixels.' % (found.gamma, found.blur)
        return text


def _share(found, data):
    """Part of the phase or HAADF image that each element accounts for, 0 to 1."""
    part = found.weights * (np.maximum(data, 0) ** found.gamma).std((1, 2, 3))
    return part / max(part.sum(), 1e-30)


def run(node, kind, inputs, selected_scalars=None, element_settings='', influence=0.1,
        smoothing=0.25, measured_probe=True, gamma=-1.0, blur=-1.0, iterations=40, max_shift=5.0,
        fuse_maps=True):
    title = type(node).__name__
    s = Setup(kind, inputs, selected_scalars)
    maps, names, pairs = s.maps, s.names, s.pairs
    settings = C.element_settings(element_settings, names, influence, smoothing)
    if len(pairs) < maps.active_scalars.shape[2]:
        print('%s: %d maps without %s are left out' % (
            title, maps.active_scalars.shape[2] - len(pairs),
            'phase or probe' if kind == 'phase' else 'a HAADF image'))
    check, progress = C.checker(node), C.progress_of(node)
    node.progress.message = 'Matching the %s to the maps' % s.what
    try:
        data, images, mask, kernels = s.prepare(pairs, measured_probe and fuse_maps)
        found, images = s.match(data, images, mask, float(max_shift), float(gamma), float(blur),
                                check)
        share = _share(found, data)
        print('%s: %s' % (title, s.describe(found, share)))
        if len(found.failed):
            print('  WARNING: the %s does not look like the maps, and is not used, in frames %s'
                  % (s.what, ', '.join(str(pairs[i][0]) for i in found.failed)))
        edge = int((np.abs(found.shifts).max(1) >= float(max_shift) - 0.5).sum())
        if edge:
            print('  WARNING: %d frames reached the largest allowed shift' % edge)
        results = data
        if fuse_maps:
            if found.sparse:
                raise ValueError('Most pixels of these maps are empty. Untick "Fuse the maps" to '
                                 'only add the %s to them, then use one of the inpainting '
                                 'operators.' % s.what)
            for name, part, pair in zip(names, share, settings):
                print('  %s: %.0f%% of the %s, influence %g, smoothing %g'
                      % (name, 100 * part, s.what, *pair))
            node.progress.message = 'Fusing'
            results = F.fuse_each(data, images, mask, found, settings, kernels, progress,
                                  iterations=int(iterations), check=check)
    except C.Canceled:
        print('%s: canceled' % title)
        return None
    out = maps.empty_copy()
    for name, result in zip(names, results):
        out.set_scalars(name, np.asfortranarray(result.transpose(1, 2, 0)))
    # For 3D fusion and inpainting: the image, shifted, on the pixels of the maps.
    guide = np.where(mask > 0, images, 0).astype(np.float32)
    out.set_scalars(C.GUIDES[kind], np.asfortranarray(guide.transpose(1, 2, 0)))
    out.active_name = maps.active_name if maps.active_name in names else names[0]
    mine = [p[0] for p in pairs]
    if maps.tilt_angles is not None:
        out.tilt_angles = np.asarray(maps.tilt_angles)[mine]
    if maps.scan_ids is not None:
        out.scan_ids = np.asarray(maps.scan_ids)[mine]
    return {'volume': out}


# --- Panel ----------------------------------------------------------------------------------

_matched = {}            # the last match: every button needs it and it does not change


def preview(kind, action, inputs, parameters, controls, show, check):
    """Called by the panel. show() adds one image; see OperatorPreviewWorker.py."""
    p = dict(parameters)
    s = Setup(kind, inputs, p.get('selected_scalars'))
    maps, names, pairs = s.maps, s.names, s.pairs
    index = int(controls.get('frame', -1))
    index = len(pairs) // 2 if index < 0 else min(index, len(pairs) - 1)
    others = {int(i) for i in np.linspace(0, len(pairs) - 1, min(len(pairs), 8))} - {index}
    chosen = [index] + sorted(others)
    measured, max_shift = bool(p.get('measured_probe')), float(p['max_shift'])
    gamma, gauss = float(p.get('gamma', 1)), float(p.get('blur', -1))
    key = (id(s.maps), id(s.image), id(s.probe), tuple(names), index, measured, max_shift, gamma,
           gauss)
    if key not in _matched:
        data, images, mask, kernels = s.prepare([pairs[i] for i in chosen], measured)
        found, images = s.match(data, images, mask, max_shift, gamma, gauss, check)
        _matched.clear()
        _matched[key] = data, images, mask, kernels, found
    data, images, mask, kernels, found = _matched[key]
    if found.sparse and action != 'match':
        raise ValueError('Most pixels of these maps are empty. Untick "Fuse the maps", apply, and '
                         'continue with one of the inpainting operators.')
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
        return ', total %+.0f%%' % change + (' (too much %s?)' % s.what if change > 10 else '')

    about = s.describe(found, share) + ' %s moved by %.1f, %.1f pixels.' % (
        s.what[0].upper() + s.what[1:], *found.shifts[0])
    if np.abs(found.shifts[0]).max() >= max_shift - 0.5:
        about += ' That is the limit: check the pixel sizes or raise "Largest shift".'

    if 0 in found.failed:
        about += ' In this projection it does not look like the maps, so it is not used.'

    if action == 'match':
        shown = I.fill(data[:, :1], found.seen[:1])[:, 0]
        if found.gamma != 1:
            shown = F._gauss(np, shown, 1.0)
        model = np.tensordot(found.weights, F._power(np, shown, found.gamma), 1).astype(np.float32)
        a, b = (F._fine(np, x, mask, found.width)
                for x in (F._gauss(np, images[0], found.blur), model))
        detail = ', fine detail' if found.width else ''
        title = s.what[0].upper() + s.what[1:]
        show(a, title + detail, reference=True)
        show(b, 'Sum of the maps' + detail,
             facts='correlation %.2f' % np.corrcoef(a[mask > 0], b[mask > 0])[0, 1])
        show(images[0] * mask, title + ' on the grid of the maps')
        for i in order[:6]:
            show(data[i, 0], names[i], facts='%.0f%% of the %s' % (100 * share[i], s.what))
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
            show(alone[i], names[i] + ' without the ' + s.what, facts='smoothing %g' % best[i]['plain'])
            show(fused[i], names[i] + ' fused', facts='influence %g, smoothing %g%s%s' % (
                *settings[i], total(fused, i), ', hidden-count error lower by %.2g%%' % (100 * best[i]['gain'])
                if best[i]['sure'] else ': the %s does not help' % s.what))
        helped = [n for n, b in zip(names, best) if b['sure']]
        rest = [n for n, b in zip(names, best) if not b['sure']]
        text = 'The %s helps: %s.' % (s.what, ', '.join(helped)) if helped else \
            'The %s helps none of these maps, so they are only deconvolved.' % s.what
        if helped and rest:
            text += ' It does not help, and is not used for: %s.' % ', '.join(rest)
        return {'message': 'Tested on hidden counts of %d projections. %s %s'
                           % (data.shape[1], text, about),
                'parameters': {'element_settings': '; '.join(
                    '%s %g %g' % (n, *v) for n, v in zip(names, settings))}}

    settings = C.element_settings(p.get('element_settings'), names, p['influence'], p['smoothing'])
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
                     '%s %g %g' % (n, *v) for n, v in zip(names, trial))},
                 progress=(k + 1, len(F.INFLUENCES) + 1))
        return {'message': '%s with more and more of the %s. A lower error on hidden counts '
                           'is better; influence 0 is deconvolution alone. %s'
                           % (names[main], s.what, about)}
    result = one(settings)
    for i in list(dict.fromkeys([main, *order]))[:8]:
        show(data[i, 0], names[i] + ' measured', reference=i == main)
        show(result[i], names[i] + ' fused', facts='influence %g, smoothing %g%s'
             % (*settings[i], total(result, i)))
    return {'message': about}
