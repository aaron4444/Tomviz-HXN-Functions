"""The operators SparseInpainting (dictionary learning) and DiffusionFusion (diffusion model)."""
import os
import time

import numpy as np

import fuse_modalities as F
import fusion_common as C
import scan_ids
import sparse_inpainting as I
from probe_deconvolution import estimate_noise


class Setup:
    def __init__(self, inputs, p):
        self.data = inputs.get('volume')
        if self.data is None:
            raise ValueError('Connect the element maps')
        self.guide = C.guide_name(self.data) if p.get('use_guide', True) else None
        mask = (p.get('mask_array') or '').strip()
        if mask and mask.lower() != 'all' and mask not in self.data.scalars_names:
            raise ValueError('There is no array "%s". The arrays are: %s'
                             % (mask, ', '.join(self.data.scalars_names)))
        self.mask_name = mask
        lines = F.element_names(self.data.scalars_names)
        self.names = [n for n in C.element_names(self.data, p.get('selected_scalars'), not lines)
                      if n not in (self.guide, mask)]
        self.count = self.data.active_scalars.shape[2]

    def load(self, frames):
        maps = np.stack([C.frames(self.data.scalars(n), frames, raw=True) for n in self.names])
        if self.mask_name.lower() == 'all':
            mask = np.ones(maps.shape[1:], bool)
        elif self.mask_name:
            mask = C.frames(self.data.scalars(self.mask_name), frames) > 0
        else:
            mask = I.find_mask(maps)
            if not np.isnan(maps).any() and I.mask_is_doubtful(np.maximum(maps, 0), mask):
                raise ValueError(
                    'It is not clear which pixels were scanned: pixels that are zero in every '
                    'map are more common where the maps are dark, so some were probably scanned '
                    'without a count. Guessing would make the maps too bright. Set pixels that '
                    'were not scanned to NaN, or name an array that is 1 where the beam was '
                    '("all" if every pixel was scanned).')
        maps = np.maximum(np.nan_to_num(maps, nan=0, posinf=0, neginf=0), 0)
        guide = None if self.guide is None else C.frames(self.data.scalars(self.guide), frames)
        return maps * mask, mask, guide


def _gain(maps, mask):
    """Units of the map per X-ray, per element, from the noise: its square is gain * mean."""
    out = []
    for m in maps:
        values = m[mask & (m > 0)][:20000]
        if values.size and np.allclose(values, np.rint(values)):
            out.append(1.0)                                       # these are counts
            continue
        found = []
        for f, k in zip(m, mask):
            if k.mean() > 0.9:
                level, noise = f.mean(), estimate_noise(f[None])[0] ** 2
            else:                       # neighbors that were both measured
                both = k[:, 1:] & k[:, :-1]
                a, b = f[:, 1:][both], f[:, :-1][both]
                if a.size < 30:
                    continue
                level, noise = (a.mean() + b.mean()) / 2, ((a - b) ** 2).mean() / 2
            if level > 0 and noise > 0:
                found.append(noise / level)
        out.append(float(np.median(found)) if found else 1.0)
    return np.array(out)


class Dictionary:
    name = 'dictionary learning'

    def __init__(self, p):
        self.options = dict(size=int(p['patch_size']), atoms=int(p['patterns']),
                            sweeps=int(p['sweeps']))
        self.p = p

    def restore(self, maps, mask, guide, check, progress=None):
        return I.inpaint(maps, mask, guide, check=check, progress=progress, **self.options), None


class Diffusion:
    name = 'the diffusion model'
    net = None

    def __init__(self, p):
        import fusion_diffusion as D
        import torch
        self.D, self.p = D, p
        folder = (p.get('model_dir') or '').strip()
        path = os.path.join(folder, D.FILE)
        if Diffusion.net is None or Diffusion.net[0] != path:
            Diffusion.net = path, D.load(path, 'cuda' if torch.cuda.is_available() else 'cpu')

    def restore(self, maps, mask, guide, check, progress=None):
        gain = _gain(maps, mask)
        counts = maps / gain[:, None, None, None]
        out, spread = np.empty_like(maps), np.empty_like(maps)
        for i in range(len(maps)):
            others = counts.sum(0) - counts[i]
            m, s = self.D.restore(
                Diffusion.net[1], counts[i], others, mask.astype(np.float32), guide,
                samples=int(self.p['samples']), steps=int(self.p['steps']), check=check,
                progress=None if progress is None else lambda v, i=i: progress((i + v) / len(maps)))
            out[i], spread[i] = m * gain[i], s * gain[i]
        return out, spread


def _method(kind, p):
    return Dictionary(p) if kind == 'dictionary' else Diffusion(p)


def run(node, kind, inputs, **p):
    title = type(node).__name__
    scan_ids.restore(inputs)
    s = Setup(inputs, p)
    check, progress = C.checker(node), C.progress_of(node)
    method = _method(kind, p)
    maps, mask, guide = s.load(range(s.count))
    print('%s: %s, %.0f%% of the pixels measured, %s' % (
        title, ', '.join(s.names), 100 * mask.mean(),
        'guided by "%s"' % s.guide if s.guide else 'no guide image'))
    try:
        result, spread = method.restore(maps, mask, guide, check, progress)
    except C.Canceled:
        print('%s: canceled' % title)
        return None
    if p.get('keep_measured'):
        result = np.where(mask, maps, result)
    out = s.data.empty_copy()
    for n in s.data.scalars_names:                    # phase, mask and unselected maps stay
        if n not in s.names:
            out.set_scalars(n, s.data.scalars(n))
    for i, n in enumerate(s.names):
        out.set_scalars(n, np.asfortranarray(result[i].transpose(1, 2, 0)))
        if spread is not None and p.get('save_uncertainty', True):
            out.set_scalars(n + '_uncertainty', np.asfortranarray(spread[i].transpose(1, 2, 0)))
    out.active_name = s.data.active_name if s.data.active_name in out.scalars_names else s.names[0]
    out.tilt_angles, out.scan_ids = s.data.tilt_angles, s.data.scan_ids
    return {'volume': out}


# --- Panel ----------------------------------------------------------------------------------

def hidden_error(result, truth, mask):
    """RMS error in the pixels that were left out, without their own noise, in percent of
    the contrast of the map. None if the map is too noisy to tell."""
    noise = float(estimate_noise(truth[None])[0]) ** 2
    contrast = float(truth.var()) - noise
    if contrast < 0.3 * noise:
        return None
    error = float(((result - truth) ** 2)[~mask].mean()) - noise
    return 100 * np.sign(error) * (abs(error) / contrast) ** 0.5


def _error_text(result, truth, mask):
    e = hidden_error(result, truth, mask)
    return 'too noisy to judge' if e is None else 'error in left-out pixels %.0f%%' % e


def preview(kind, action, inputs, p, controls, show, check):
    s = Setup(inputs, p)
    index = int(controls.get('frame', -1))
    index = s.count // 2 if index < 0 else min(index, s.count - 1)
    maps, mask, guide = s.load([index])
    main = s.names.index(s.data.active_name) if s.data.active_name in s.names else 0
    order = [main] + [i for i in np.argsort(-maps.mean((1, 2, 3))) if i != main]
    method = _method(kind, p)
    measured = mask.mean()
    with_guide = 'guided by "%s"' % s.guide if s.guide else \
        'without a guide image (Fuse XRF, Phase and Probe or Fuse EDS with HAADF can add one)'

    if action == 'current':
        start = time.time()
        result, spread = method.restore(maps, mask, guide, check)
        seconds = time.time() - start
        for i in order[:5]:
            show(maps[i, 0], s.names[i] + ' measured', reference=i == main)
            show(result[i, 0], s.names[i] + ' restored', facts='total %+.0f%%' % (
                100 * (result[i][mask].sum() / max(maps[i][mask].sum(), 1e-30) - 1)))
            if spread is not None:
                show(spread[i, 0], s.names[i] + ' uncertainty',
                     facts='where the model is guessing')
        if s.guide:
            show(guide[0], 'Guide')
        # The patterns of the dictionary are learned once and then only applied.
        minutes = s.count * seconds / 60 * (0.3 if kind == 'dictionary' else 1)
        return {'message': '%.0f%% of the pixels were measured. Restored by %s, %s. All %d '
                           'projections: about %.0f minutes.' % (
                               100 * measured, method.name, with_guide, s.count, max(minutes, 1))}

    if measured < 0.9:
        raise ValueError('Trials of sparse scans need complete maps; here only %.0f%% of the '
                         'pixels were measured.' % (100 * measured))
    pattern = controls.get('pattern', 0)
    pattern = I.PATTERNS.index(pattern) if pattern in I.PATTERNS else int(pattern)
    percent = float(controls.get('percent', 25))
    percents = [percent] if action == 'trial' else [50.0, 25.0, 12.5, 6.0]
    shown = order[:3] if action == 'trial' else [main]
    for i in shown:
        show(maps[i, 0], s.names[i] + ' complete', reference=i == main)
    for k, percent in enumerate(percents):
        keep = I.sampling_mask(maps.shape[2:], percent / 100, pattern, seed=1)
        sparse = maps * keep
        result, spread = method.restore(sparse, keep[None], guide, check)
        alone = method.restore(sparse, keep[None], None, check)[0] if s.guide else None
        for i in shown:
            label = '%s from %g%%' % (s.names[i], percent)
            show(sparse[i, 0], label + ', scanned')
            if alone is not None:
                show(alone[i, 0], label + ', no guide',
                     facts=_error_text(alone[i, 0], maps[i, 0], keep))
            show(result[i, 0], label + ', restored', facts=_error_text(result[i, 0], maps[i, 0], keep),
                 progress=(k + 1, len(percents)) if i == shown[-1] else None)
            if spread is not None and action == 'trial':
                show(spread[i, 0], label + ', uncertainty')
    return {'message': 'A trial of a sparse scan (%s): pixels of this complete projection were '
                       'left out and restored by %s, %s. The error is in percent of the contrast '
                       'of the map.' % (I.PATTERNS[pattern], method.name, with_guide)}
