"""GENFIRE-style pre-alignment: cross-correlation along the tilt axis, center of
mass perpendicular to it (the scheme described for the GENFIRE Mo3Si data; the
perpendicular step follows the center-of-mass idea of Scott et al., Nature 2012).

Assumes the tilt axis is VERTICAL (detector rows). Vertical: for a vertical axis
the row-sum profile of every projection is rotation invariant, so each frame is
cross-correlated against the common mean profile. Horizontal: the projected
center of mass must follow c + A cos(theta) + B sin(theta); each frame is moved
onto that robust fit. Original intensities are resampled once. Angles unchanged.
Truncated objects or strong self-absorption bias the center of mass.
"""
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import tomviz.nodes


def _load(code_dir, module):
    code_dir = (code_dir or '').strip()
    if code_dir:
        if not os.path.isdir(code_dir):
            raise ValueError('Code folder not found: %s' % code_dir)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
    try:
        return __import__(module)
    except ImportError as exc:
        raise ImportError(
            'Could not import %s. Set "Code folder" to the folder holding '
            'tomography_workflow.py, find_rotation_center.py, '
            'recon_tomo_tv_tilted.py and align_tomography_normalized.py '
            '(needs numpy, scipy, scikit-image, tifffile, opencv-python). '
            'Original error: %s' % (module, exc))


def _choice(value, names):
    if isinstance(value, str) and value in names:
        return value
    return names[int(value)]


def _first_input(inputs):
    if 'volume' in inputs:
        return 'volume', inputs['volume']
    key = next(iter(inputs))
    return key, inputs[key]


def _view(arr, rotation_axis=0):
    """tomviz (x, y, tilt) array -> (tilt, rows, columns); rows run ALONG the
    rotation axis. rotation_axis 0: axis along array y; 1: along array x."""
    return arr.transpose(2, 1, 0) if int(rotation_axis) == 0 else arr.transpose(2, 0, 1)


def _from_stack(stack, rotation_axis=0):
    """Inverse of _view: (tilt, rows, columns) -> tomviz (x, y, tilt)."""
    return stack.transpose(2, 1, 0) if int(rotation_axis) == 0 else stack.transpose(1, 2, 0)


def _replace_active(ds, array, tilt_angles=None):
    """New dataset (the input is never modified) with the active array replaced."""
    out = ds.empty_copy()
    for name in ds.scalars_names:
        out.set_scalars(name, ds.scalars(name))
    out.active_name = ds.active_name
    out.set_scalars(ds.active_name, array)
    if tilt_angles is not None:
        out.tilt_angles = np.asarray(tilt_angles, float)
    return out


def _tilt_series(ds, replace_nonfinite=True, rotation_axis=0):
    """float32 (tilt, y, x) copy and unwrapped angles in degrees."""
    arr = ds.active_scalars
    if arr is None or arr.ndim != 3:
        raise ValueError('Expected a 3D tilt series (x, y, tilt)')
    stack = np.array(_view(arr, rotation_axis), dtype=np.float32, order='C')
    angles = getattr(ds, 'tilt_angles', None)
    if angles is None or len(angles) != stack.shape[0]:
        raise ValueError('Tilt angles for all %d projections are needed. A TIFF has none: '
                         'add them with Tomviz\'s Set Tilt Angles.' % stack.shape[0])
    a = np.rad2deg(np.unwrap(np.deg2rad(np.asarray(angles, float))))
    if not np.isfinite(a).all() or np.unique(np.round(a, 7)).size < 6:
        raise ValueError('Need at least six distinct finite tilt angles')
    bad = ~np.isfinite(stack)
    if bad.any():
        if not replace_nonfinite:
            raise ValueError('%d nonfinite pixels in the tilt series' % bad.sum())
        stack[bad] = 0
    return stack, a


def _valid_mask(shape, transforms, margin=2.0):
    """True where output pixels map inside the original measured field of view."""
    n, h, w = shape
    m = np.asarray(transforms, float)
    if m.shape != (n, 3, 3) or not np.isfinite(m).all():
        raise ValueError('Transforms must have shape (%d, 3, 3)' % n)
    yy, xx = np.indices((h, w), dtype=float)
    mask = np.empty(shape, bool)
    for i, t in enumerate(m):
        x = t[0, 0] * xx + t[0, 1] * yy + t[0, 2]
        y = t[1, 0] * xx + t[1, 1] * yy + t[1, 2]
        mask[i] = ((x >= margin - 1e-8) & (x <= w - 1 - margin + 1e-8) &
                   (y >= margin - 1e-8) & (y <= h - 1 - margin + 1e-8))
    return mask


def _mask_from_file(path, shape, margin):
    if not path:
        return None
    if not os.path.isfile(path):
        raise ValueError('Transforms file not found: %s' % path)
    return _valid_mask(shape, np.load(path, allow_pickle=False), margin)


INTERPS = ['linear', 'cubic', 'spline5']


def _xcorr_shift_1d(ref, prof, max_shift):
    """Shift (px) to apply to prof so it best matches ref (subpixel parabola)."""
    n = len(ref)
    m = int(max_shift)
    s = n + 2 * m
    # Subtract a background floor, not the mean: a mean-subtracted profile has a
    # constant offset over the zero-padded area that biases the peak toward zero lag.
    a = ref - np.percentile(ref, 5)
    b = prof - np.percentile(prof, 5)
    cc = np.fft.irfft(np.fft.rfft(a, s) * np.conj(np.fft.rfft(b, s)), s)
    idx = np.r_[0:m + 1, s - m:s]
    k = int(np.argmax(cc[idx]))
    lag = int(idx[k]) if idx[k] <= m else int(idx[k]) - s
    c0, cm, cp = cc[lag % s], cc[(lag - 1) % s], cc[(lag + 1) % s]
    if min(cm, c0, cp) > 0:                       # log-parabola: broad smooth peaks
        cm, c0, cp = np.log(cm), np.log(c0), np.log(cp)
    den = cm - 2 * c0 + cp
    sub = 0.5 * (cm - cp) / den if den < 0 else 0.0
    return lag + float(np.clip(sub, -0.5, 0.5))


def vertical_shifts(stack, max_shift=20.0, iterations=4, sigma=1.0):
    """Per-frame shift (rows) from rotation-invariant row-sum profiles."""
    from scipy.ndimage import gaussian_filter1d, shift as nd_shift
    prof = gaussian_filter1d(stack.sum(2, dtype=np.float64), sigma, axis=1)
    prof /= np.maximum(prof.sum(1), 1e-12)[:, None]        # unit total signal per frame
    dy = np.zeros(len(stack))
    for _ in range(int(iterations)):
        moved = np.array([nd_shift(p, d, order=1, mode='nearest') for p, d in zip(prof, dy)])
        ref = np.median(moved, axis=0)
        dy += np.array([_xcorr_shift_1d(ref, nd_shift(p, d, order=1, mode='nearest'), max_shift)
                        for p, d in zip(prof, dy)])
    return dy - np.median(dy)


def com_shifts(stack, angles_deg, background='0', min_mass=0.01):
    """Per-frame x shift putting each center of mass on the cos/sin trajectory."""
    from scipy.optimize import least_squares
    s = np.maximum(stack.sum(1, dtype=np.float64), 0)           # (n, w) after y-sum
    if str(background).strip().lower() == 'edge':
        k = max(1, s.shape[1] // 20)
        s = np.maximum(s - np.median(np.c_[s[:, :k], s[:, -k:]], axis=1)[:, None], 0)
    elif float(background) != 0:
        s = np.maximum(s - float(background), 0)
    m = s.sum(1)
    ok = m > max(m.max() * min_mass, 1e-15)
    com = np.full(len(s), np.nan)
    com[ok] = (s[ok] @ np.arange(s.shape[1])) / m[ok]
    t = np.deg2rad(angles_deg)
    A = np.c_[np.ones(len(t)), np.cos(t), np.sin(t)]
    if ok.sum() < 6:
        raise ValueError('Too few projections with signal for a center-of-mass fit')
    init = np.linalg.lstsq(A[ok], com[ok], rcond=None)[0]
    fit = least_squares(lambda p: A[ok] @ p - com[ok], init, loss='soft_l1', f_scale=0.5)
    dx = np.zeros(len(s))
    dx[ok] = (A @ fit.x)[ok] - com[ok]
    rms = float(np.sqrt(np.mean(dx[ok] ** 2)))
    return dx, dict(fit=fit.x.tolist(), rms_before=rms, n_used=int(ok.sum()),
                    condition=float(np.linalg.cond(A[ok])))


class Canceled(Exception):
    """Raised inside the calculation when the user cancels."""


class AlignCoMCrossCorrelation(tomviz.nodes.TransformNode):
    def transform(self, inputs, **parameters):
        try:
            return self._run(inputs, **parameters)
        except Canceled:
            print('AlignCoMCrossCorrelation: canceled')
            return None

    def _check(self):
        if self.canceled:
            raise Canceled

    def _run(self, inputs, rotation_axis=1, align_vertical=True, align_horizontal=True,
             max_vertical_shift=20.0, vertical_iterations=4,
             background='0', interpolation=2, clip_nonnegative=True,
             replace_nonfinite=True, threads=2, code_dir='',
             save_transforms='', align_all_channels=True):
        atn = _load(code_dir, 'align_tomography_normalized')
        importlib.import_module('scan_ids').restore(inputs)
        channels = importlib.import_module('tomviz_channels')
        interpolation = _choice(interpolation, ['linear', 'cubic', 'spline5'])
        if atn.cv2 is not None:
            atn.cv2.setNumThreads(int(threads))
        key, ds = _first_input(inputs)
        stack, angles = _tilt_series(ds, replace_nonfinite, rotation_axis)
        channels.require_positive_frames(stack, 'Align CoM / Cross-Correlation')
        n = len(stack)
        dy = vertical_shifts(stack, float(max_vertical_shift), int(vertical_iterations)) \
            if align_vertical else np.zeros(n)
        self._check()
        dx, info = (com_shifts(stack, angles, background) if align_horizontal
                    else (np.zeros(n), {}))
        print('AlignCoMCrossCorrelation: max |dy| %.2f px, max |dx| %.2f px'
              % (np.abs(dy).max(), np.abs(dx).max()))
        if info:
            print('  COM trajectory RMS deviation %.3f px (%d/%d frames used)'
                  % (info['rms_before'], info['n_used'], n))
        M = np.tile(np.eye(3), (n, 1, 1))
        M[:, 0, 2] = -dx            # output -> input: out(x) = in(x - shift)
        M[:, 1, 2] = -dy
        aligned = atn.resample_aligned_stack(stack, M, interpolation=interpolation,
                                             clip_nonnegative=channels.clip_is_safe(
                                                 stack, clip_nonnegative),
                                             check=self._check)
        if save_transforms:
            path = str(save_transforms)
            path = path if path.lower().endswith('.npy') else path + '.npy'
            np.save(path, M)
            print('  saved transforms (output -> input, x/y):', path)
        out = _replace_active(ds, _from_stack(aligned, rotation_axis))
        if align_all_channels:
            channels.align_other_channels(out, ds, M, atn.resample_aligned_stack,
                                          _view, _from_stack, rotation_axis,
                                          interpolation, clip_nonnegative, self._check)
        return {'volume': out}
