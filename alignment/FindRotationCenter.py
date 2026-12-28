"""Find the rotation center of ONE detector slice (data is not modified).

Wraps find_rotation_center.find_rotation_center: opposite-angle symmetry, centroid
sine fit and held-out FBP scores, combined by cross-family consensus. The result
is printed to the tomviz Python console; optionally a diagnostics PNG is saved.
Center is a zero-based detector column in the (tilt, y, x) frame.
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



class Canceled(Exception):
    """Raised inside the calculation when the user cancels."""


class FindRotationCenter(tomviz.nodes.TransformNode):
    def transform(self, inputs, **parameters):
        try:
            return self._run(inputs, **parameters)
        except Canceled:
            print('FindRotationCenter: canceled')
            return None

    def _check(self):
        if self.canceled:
            raise Canceled

    def _run(self, inputs, rotation_axis=1, slice_index=-1, slice_half_width=2,
             center_guess=-1.0, search_radius=25.0, coarse_step=1.0,
             fine_step=0.2, max_recon_angles=60, agreement_tol=1.5,
             background='0', nonnegative=True, replace_nonfinite=True,
             code_dir='', diagnostics_png=''):
        frc = _load(code_dir, 'find_rotation_center')
        _load(code_dir, 'scan_ids').restore(inputs)
        key, ds = _first_input(inputs)
        stack, angles = _tilt_series(ds, replace_nonfinite, rotation_axis)
        bg = 'edge' if str(background).strip().lower() == 'edge' else float(background)
        center, info = frc.find_rotation_center(
            stack, angles, slice_index=None if int(slice_index) < 0 else int(slice_index),
            angle_unit='degree', slice_half_width=int(slice_half_width),
            center_guess=None if float(center_guess) < 0 else float(center_guess),
            search_radius=float(search_radius), coarse_step=float(coarse_step),
            fine_step=float(fine_step), max_recon_angles=int(max_recon_angles),
            background=bg, nonnegative=bool(nonnegative),
            agreement_tol=float(agreement_tol), return_info=True, verbose=False,
            check=self._check)
        print('FindRotationCenter: slice %s -> center %.3f (detector middle %.3f)'
              % (info['slice_index'], center, info['reference_center']))
        for name, e in info['estimates'].items():
            print('  %-13s %.3f%s' % (name, e['center'],
                                      '  (boundary)' if e['at_boundary'] else ''))
        print('  consensus:', ', '.join(info['consensus_methods']),
              '| spread %.3f px' % info['method_spread'])
        for w in info['warnings']:
            print('  WARNING:', w)
        if diagnostics_png:
            import matplotlib
            matplotlib.use('Agg')
            frc.plot_center_diagnostics(info, filename=str(diagnostics_png), show=False)
            print('  saved diagnostics:', diagnostics_png)
        return {'volume': _replace_active(ds, ds.active_scalars)}
