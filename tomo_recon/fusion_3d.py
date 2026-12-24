"""The operators FuseTomography (XRF + phase) and FuseTomographyHAADF (EDS or EELS + HAADF)."""
import json
import os

import numpy as np

import fuse_modalities as F
import fuse_tomography as T
import fusion_common as C

ROWS = 32                # thickness of the slab that the panel reconstructs
TILTS = 91               # and the most tilts it uses, to answer quickly


def _view(array, rotation_axis):
    """Tomviz (x, y, tilt) -> (tilt, rows, columns), rows along the rotation axis."""
    a = np.asarray(array, np.float32)
    a = a.transpose(2, 1, 0) if int(rotation_axis) == 0 else a.transpose(2, 0, 1)
    return np.nan_to_num(np.ascontiguousarray(a), nan=0, posinf=0, neginf=0)


class Setup:
    def __init__(self, kind, inputs, p):
        self.kind, self.what = kind, 'phase' if kind == 'phase' else 'HAADF'
        self.maps = inputs.get('volume')
        self.image = self.maps if kind == 'phase' else inputs.get('haadf')
        if self.maps is None or self.image is None:
            raise ValueError('Connect the aligned element maps and the aligned HAADF images')
        name = C.guide_name(self.image, kind)
        if name is None and kind == 'phase':
            raise ValueError('The data has no phase. Run "Fuse XRF, Phase and Probe" first (it adds '
                             'the array "%s"), then align all arrays together.' % C.GUIDES[kind])
        name = name or self.image.active_name
        self.names = [n for n in C.element_names(self.maps, p.get('selected_scalars'),
                                                 kind == 'haadf')
                      if kind == 'haadf' or n != name]
        axis = p.get('rotation_axis', 1)
        self.axis = int(axis)
        self.angles, self.image_angles = (self._angles(d) for d in (self.maps, self.image))
        self.data = np.maximum(np.stack([_view(self.maps.scalars(n), axis) for n in self.names]), 0)
        self.images = _view(self.image.scalars(name), axis)
        a, b = C.spacing(self.maps), C.spacing(self.image)
        C.same_unit(a, b, 'The HAADF image')
        if self.data.shape[2:] != self.images.shape[1:] or not np.allclose(a, b, rtol=1e-3):
            order = (0, 1) if self.axis == 1 else (1, 0)
            self.images, mask = F.resample_phase(
                self.images, [b[i] for i in order], self.data.shape[2:], [a[i] for i in order])
            self.images *= mask
        rows, columns = self.data.shape[2:]
        file = (p.get('axis_file') or '').strip()
        if file:
            if not os.path.isfile(file):
                raise ValueError('Axis file not found: %s' % file)
            with open(file) as f:
                axis = json.load(f)
            self.center, self.tilt, self.row = (float(axis[k]) for k in (
                'rotation_center', 'axis_tilt_deg', 'axis_reference_row'))
        else:
            self.center = float(p.get('rotation_center', -1))
            self.center = (columns - 1) / 2 if self.center < 0 else self.center
            self.tilt = float(p.get('axis_tilt_deg', 0))
            self.row = float(p.get('axis_reference_row', -1))
            self.row = rows // 2 if self.row < 0 else self.row
        if not (0 <= self.center <= columns - 1 and abs(self.tilt) < 45):
            raise ValueError('The rotation center %g is outside the image (%d columns)'
                             % (self.center, columns))

    @staticmethod
    def _angles(data):
        n = data.active_scalars.shape[2]
        if data.tilt_angles is None or len(data.tilt_angles) != n:
            raise ValueError('Tilt angles for all %d images are needed' % n)
        return np.rad2deg(np.unwrap(np.deg2rad(np.asarray(data.tilt_angles, float))))

    def problem(self, p, check, rows=None, leave_out=False):
        a = b = slice(None)
        if rows is None:
            rows = slice(0, self.data.shape[2])
        else:
            a, b = (slice(None, None, -(-len(v) // TILTS)) for v in (self.angles,
                                                                     self.image_angles))
        self.used_angles = self.image_angles[b]
        a = np.arange(len(self.angles))[a]
        if leave_out:                  # some tilts of the maps, to test predictions
            self.left_out = a[2::5]
            a = np.setdiff1d(a, self.left_out)
        gamma = float(p.get('gamma', 1))
        options = dict(gamma=1.0) if self.kind == 'phase' else \
            dict(gamma=gamma if gamma > 0 else None, width=None, sign=1)
        return T.Problem(self.data[:, a, rows], self.angles[a], self.images[b, rows],
                         self.image_angles[b], center=self.center,
                         axis_tilt=self.tilt, reference_row=self.row - rows.start,
                         blur=float(p.get('blur', 0)), max_shift=float(p.get('max_shift', 2)),
                         check=check, **options)

    def describe(self, found):
        order = np.argsort(-found.share)[:3]
        text = 'The volumes explain %.0f%% of the %s%s; most of it: %s.' % (
            100 * found.explained, 'fine detail of the ' if self.kind == 'phase' else '',
            self.what, ', '.join('%s %.0f%%' % (self.names[i], 100 * found.share[i])
                                 for i in order))
        if self.kind == 'haadf':
            text += ' Power %.2f.' % found.gamma
        if len(found.failed):
            text += ' %d images that do not look like them are not used.' % len(found.failed)
        return text


def run(node, kind, inputs, **p):
    title = type(node).__name__
    s = Setup(kind, inputs, p)
    check, progress = C.checker(node), C.progress_of(node)
    iterations, smoothing = int(p.get('iterations', 150)), float(p.get('smoothing', 1.5))
    influence = float(p.get('influence', 0.3))
    print('%s: %s, %d map tilts, %d %s tilts, center %.2f, axis tilt %.2f degrees' % (
        title, ', '.join(s.names), len(s.angles), len(s.image_angles), s.what, s.center, s.tilt))
    try:
        node.progress.message = 'Reconstructing without the %s' % s.what
        problem = s.problem(p, check)
        first = max(iterations // 3, 10)
        x = problem.solve(influence=0, smoothing=smoothing, iterations=first,
                          progress=lambda v: progress(0.25 * v))
        if influence > 0:
            node.progress.message = 'Matching the %s' % s.what
            found = problem.match(x)
            print('  ' + s.describe(found))
            if found.explained < 0.3:
                print('  WARNING: a weak match. Check the alignment and the rotation axis.')
            node.progress.message = 'Fusing'
            x = problem.solve(found=found, influence=influence, smoothing=smoothing,
                              iterations=iterations, start=x,
                              progress=lambda v: progress(0.25 + 0.75 * v))
        volumes = problem.physical(x)
    except C.Canceled:
        print('%s: canceled' % title)
        return None
    out = s.maps.empty_copy()
    for name, v in zip(s.names, volumes):
        out.set_scalars(name, np.ascontiguousarray(v.transpose(2, 0, 1) if s.axis == 0 else v))
    out.active_name = s.maps.active_name if s.maps.active_name in s.names else s.names[0]
    out.tilt_angles = out.tilt_axis = None
    if s.maps.spacing is not None:
        sx, sy = s.maps.spacing[:2]
        out.spacing = (sx, sy, sx if s.axis == 0 else sy)
    return {'volume': out}


# --- Panel ----------------------------------------------------------------------------------

_ready = {}


def preview(kind, action, inputs, p, controls, show, check):
    key = (id(inputs.get('volume')), id(inputs.get('haadf')), int(controls.get('slice', -1))) + \
        tuple(str(p.get(k)) for k in ('selected_scalars', 'rotation_axis', 'axis_file',
                                      'rotation_center', 'axis_tilt_deg', 'axis_reference_row',
                                      'gamma', 'blur', 'max_shift'))
    if key not in _ready:
        s = Setup(kind, inputs, p)
        n = s.data.shape[2]
        row = int(controls.get('slice', -1))
        row = n // 2 if row < 0 else min(row, n - 1)
        start = min(max(row - ROWS // 2, 0), max(n - ROWS, 0))
        rows = slice(start, min(start + ROWS, n))
        problem = s.problem(p, check, rows)
        base = problem.solve(influence=0, smoothing=1.0, iterations=40)
        _ready.clear()
        _ready[key] = s, rows, row - start, problem, base, problem.match(base)
    s, rows, row, problem, base, found = _ready[key]
    names = s.names
    smoothing, influence = float(p['smoothing']), float(p['influence'])
    steps = min(int(p['iterations']), 40)      # they start from a solution
    about = s.describe(found)
    main = names.index(s.maps.active_name) if s.maps.active_name in names else \
        int(np.argmax(found.share))

    def image(x, i):
        return x[i][row].get() * float(problem.noise[i])

    def total(x, i):
        return 100 * float(x[i].sum() / max(float(base[i].sum()), 1e-20) - 1)

    if action == 'match':
        middle = int(np.argmin(np.abs(s.used_angles)))
        # Only for the picture: project once more.
        xp = problem.xp
        model = problem.B.forward(sum(
            float(w * n ** found.gamma) * F._power(xp, v, found.gamma)
            for w, v, n in zip(found.weights, base, problem.noise)))[middle].get()
        a, b = (F._fine(np, v, problem.mask[middle], problem.width)
                for v in (F._gauss(np, found.images[middle], found.blur), model))
        show(a, 'Measured %s' % s.what, reference=True, facts='tilt %.1f' % s.used_angles[middle])
        show(b, 'From the volumes', facts='correlation %.2f' % np.corrcoef(a.ravel(), b.ravel())[0, 1])
        for i in np.argsort(-found.share)[:6]:
            show(image(base, i), '%s without fusion' % names[i],
                 facts='%.0f%% of the %s' % (100 * found.share[i], s.what))
        return {'message': about + ' The first two images should look alike.'}

    if action == 'suggest':
        test = s.problem(p, check, rows, leave_out=True)
        others = s.data[:, s.left_out][:, :, rows]
        start = test.solve(influence=0, smoothing=1.0, iterations=40)
        relation = test.match(start)
        errors = {}
        trials = [(i, 1.0) for i in (0.0, 0.1, 0.3, 1.0)]

        def trial(i, q):
            x = test.solve(None, relation, i, q, 25, start=start)
            errors[i, q] = test.prediction_error(x, others, s.angles[s.left_out])
        for i, q in trials:
            trial(i, q)
        best = min(trials, key=lambda t: errors[t].mean())[0]
        for q in (0.5, 2.0, 4.0):
            if q == 4 and errors[best, 2.0].mean() >= errors[best, 1.0].mean():
                break
            trial(best, q)
            if best:
                trial(0.0, q)
        q = min((v for i, v in errors if i == best), key=lambda v: errors[best, v].mean())
        plain = np.min([errors[i, v] for i, v in errors if i == 0], 0)
        gain = plain - errors[best, q]
        helped = [n for n, g, e in zip(names, gain, plain) if g > 0.002 * e]
        if not helped:
            best = 0.0
        alone = problem.solve(influence=0, smoothing=q, iterations=steps)
        fused = problem.solve(found=found, influence=best, smoothing=q, iterations=steps, start=base)
        for i in list(dict.fromkeys([main, *np.argsort(-gain)]))[:6]:
            show(image(alone, i), names[i] + ' without the ' + s.what, reference=i == main)
            show(image(fused, i), names[i] + ' fused',
                 facts='prediction error %.2f, %s by %.2g%%, total %+.0f%%' % (
                     errors[best, q][i], 'lower' if gain[i] >= 0 else 'higher',
                     abs(100 * gain[i] / plain[i]), total(fused, i)))
        text = 'The %s helps: %s.' % (s.what, ', '.join(helped)) if best else \
            'The %s does not help here: leave the influence at 0.' % s.what
        return {'message': 'Tested by predicting %d tilts left out of %d slices. %s %s' % (
                    len(s.left_out), rows.stop - rows.start, text, about),
                'parameters': dict(influence=best, smoothing=q)}

    if action == 'influences':
        values = (0.0, 0.03, 0.1, 0.3, 1.0, 3.0)
        for k, v in enumerate(values):
            x = problem.solve(found=found, influence=v, smoothing=smoothing, iterations=steps,
                              start=base)
            show(image(x, main), 'Influence %g' % v, facts='total %+.0f%%' % total(x, main),
                 parameters=dict(influence=v), reference=v == 0, progress=(k + 1, len(values)))
        return {'message': '%s with more and more of the %s. If the total rises, material without '
                           'a map of its own is put into it. %s' % (names[main], s.what, about)}

    alone = problem.solve(influence=0, smoothing=smoothing, iterations=steps)
    fused = problem.solve(found=found, influence=influence, smoothing=smoothing, iterations=steps,
                          start=base)
    for i in list(dict.fromkeys([main, *np.argsort(-found.share)]))[:8]:
        show(image(alone, i), names[i] + ' without the ' + s.what, reference=i == main)
        show(image(fused, i), names[i] + ' fused', facts='total %+.0f%%' % total(fused, i))
    return {'message': about}
