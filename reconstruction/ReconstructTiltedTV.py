"""Tilted-axis SART/SIRT reconstruction with 3D TV (recon_tomo_tv_tilted).

Geometry comes from rotation_axis.json written by Find Rotation Axis, or from the
manual values. Optionally pass the alignment transforms .npy so padded/outside-FOV
pixels are excluded from the data term (same mask as the workflow). Input is the
ALIGNED tilt series; output is a (x, y, z) volume, z along detector rows.
"""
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


ALGORITHMS = ['sart', 'sirt', 'accelerated sirt']
DEVICES = ['auto', 'cpu', 'gpu']


class Canceled(Exception):
    """Raised inside the calculation when the user cancels."""


class ReconstructTiltedTV(tomviz.nodes.TransformNode):
    def transform(self, inputs, **parameters):
        try:
            channels = _load(parameters.get('code_dir'), 'tomviz_channels')
            return channels.for_each_channel(self._run, inputs, **parameters)
        except Canceled:
            print('ReconstructTiltedTV: canceled')
            return None

    def _check(self):
        if self.canceled:
            raise Canceled

    def _run(self, inputs, rotation_axis=1, algorithm=0, n_iter=30, relaxation=0.5,
             tv_weight=0.0001, tv_iterations=5, tv_step=0.05,
             positivity=True, output_size=0, device=0, axis_file='',
             manual_axis=False, rotation_center=-1.0, axis_tilt_deg=0.0,
             axis_reference_row=-1.0, transforms_file='', mask_margin=2.0,
             replace_nonfinite=True, save_every=0, save_dir='', code_dir=''):
        rec = _load(code_dir, 'recon_tomo_tv_tilted')
        make_saver = _load(code_dir, 'intermediate').make_saver
        algorithm = _choice(algorithm, ALGORITHMS)
        use_gpu = {'auto': 'auto', 'cpu': False, 'gpu': True}[_choice(device, DEVICES)]
        key, ds = _first_input(inputs)
        stack, angles = _tilt_series(ds, replace_nonfinite, rotation_axis)
        n, h, w = stack.shape

        if manual_axis:
            c, t = float(rotation_center), float(axis_tilt_deg)
            r = (h // 2) if float(axis_reference_row) < 0 else float(axis_reference_row)
            c = (w - 1) / 2 if c < 0 else c
        elif not (axis_file or '').strip():
            c, t, r = (w - 1) / 2, 0.0, h // 2
            print('ReconstructTiltedTV: no rotation_axis.json selected, so the axis is taken to be in the middle '
                  'of the image (%g) and not tilted' % c)
        else:
            if not os.path.isfile(axis_file):
                raise ValueError('File not found: %s. Select the rotation_axis.json that Find '
                                 'Rotation Axis saved, or leave it blank to use the middle of '
                                 'the image' % axis_file)
            with open(axis_file) as f:
                axis = json.load(f)
            c, t, r = (float(axis[k]) for k in
                       ('rotation_center', 'axis_tilt_deg', 'axis_reference_row'))
            if axis.get('status') == 'provisional':
                print('ReconstructTiltedTV: WARNING axis calibration is provisional')
        if not (np.isfinite([c, t, r]).all() and 0 <= c <= w - 1 and 0 <= r <= h - 1
                and abs(t) < 90):
            raise ValueError('Invalid axis geometry: center %s, tilt %s, row %s '
                             '(detector is %d rows x %d columns)' % (c, t, r, h, w))
        mask = _mask_from_file(transforms_file, stack.shape, float(mask_margin))
        if mask is not None and not mask.reshape(n, -1).any(1).all():
            raise RuntimeError('A frame has no valid detector pixels')
        print('ReconstructTiltedTV: %s, %d it, center %.3f, tilt %.3f deg, row %.1f, '
              '%s' % (algorithm.upper(), int(n_iter), c, t, r,
                      'masked' if mask is not None else 'no mask'))

        save = make_saver(save_dir, save_every, 'ReconstructTiltedTV', ds.active_name)
        if algorithm == 'accelerated sirt':
            if use_gpu is False:
                raise ValueError('Accelerated SIRT needs the GPU')
            try:
                import cupy  # noqa: F401
            except ImportError:
                raise ValueError('Accelerated SIRT needs an NVIDIA GPU and the "tomobar" environment '
                                 '(README, Setup). Choose SART or SIRT.') from None
            M = _load(code_dir, 'projection_matching')
            measured = np.ones(stack.shape, bool) if mask is None else mask
            volume, p = M.reconstruct(
                stack, angles, measured, int(n_iter), self._check, tv=float(tv_weight),
                on_iteration=save, positivity=bool(positivity), rotation_center=c,
                axis_tilt_deg=t, axis_reference_row=r,
                output_size=int(output_size) if int(output_size) > 0 else None)
            d = (p - stack)[measured]
            rmse = float(np.sqrt(np.mean(d ** 2)))
            info = dict(used_gpu=True, rmse_history=[rmse], relative_residual=float(
                np.linalg.norm(d) / max(np.linalg.norm(stack[measured]), 1e-12)))
        else:
            volume, info = rec.tomography_reconstruction(
                stack, angles, algorithm=algorithm, n_iter=int(n_iter),
                relaxation=float(relaxation),
                output_size=int(output_size) if int(output_size) > 0 else None,
                positivity=bool(positivity), order=1, mode='constant', use_gpu=use_gpu,
                tv_weight=float(tv_weight), tv_iterations=int(tv_iterations),
                tv_step=float(tv_step), verbose=True, rotation_center=c,
                axis_tilt_deg=t, axis_reference_row=r, valid_mask=mask, return_info=True,
                check=self._check, on_iteration=save)
        if not np.isfinite(volume).all():
            raise RuntimeError('Reconstruction contains nonfinite values')
        print('  relative residual %.4f | GPU used: %s | final RMSE %.5g'
              % (info['relative_residual'], info['used_gpu'], info['rmse_history'][-1]))

        vol = np.asarray(volume, dtype=np.float32)       # (rows, depth, columns)
        # Rotation axis along array y: rows -> y, columns -> x, depth -> z.
        # Along array x: tomviz's own convention (slices along axis 0).
        arr = vol.transpose(2, 0, 1) if int(rotation_axis) == 0 else vol
        out = ds.empty_copy()
        out.set_scalars(ds.active_name, np.ascontiguousarray(arr))
        out.active_name = ds.active_name
        out.tilt_angles = None
        out.tilt_axis = None
        if ds.spacing is not None:       # depth has the detector's column spacing, not the tilt step
            sx, sy = ds.spacing[:2]
            out.spacing = (sx, sy, sx if int(rotation_axis) == 0 else sy)
        return {'volume': out}
