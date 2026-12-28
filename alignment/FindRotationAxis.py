"""Calibrate the rotation axis (center AND detector-plane tilt) of a tilt series.

Runs tomography_workflow.estimate_rotation_axis (centers at several detector rows,
robust straight-line fit) and, like the workflow, the full-image opposite-angle
reflection refinement. Run it on the ALIGNED stack. The data is not modified.
Optionally writes rotation_axis.json / rotation_centers.csv / rotation_axis.png
into an output folder; point "Reconstruct" at that rotation_axis.json.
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


class FindRotationAxis(tomviz.nodes.TransformNode):
    def transform(self, inputs, **parameters):
        try:
            return self._run(inputs, **parameters)
        except Canceled:
            print('FindRotationAxis: canceled')
            return None

    def _check(self):
        if self.canceled:
            raise Canceled

    def _run(self, inputs, rotation_axis=1, n_calibration_slices=10, calibration_rows='',
             slice_half_width=2, center_guess=-1.0, search_radius=25.0,
             coarse_step=1.0, fine_step=0.2, max_recon_angles=60,
             agreement_tol=1.5, fit_tolerance=1.5, axis_reference_row=-1.0,
             opposite_axis_refinement=True, allow_provisional=True,
             transforms_file='', mask_margin=2.0, replace_nonfinite=True,
             code_dir='', output_dir=''):
        wf = _load(code_dir, 'tomography_workflow')
        _load(code_dir, 'scan_ids').restore(inputs)
        key, ds = _first_input(inputs)
        stack, angles = _tilt_series(ds, replace_nonfinite, rotation_axis)
        rows = [int(t) for t in str(calibration_rows).replace(',', ' ').split()] or None
        opts = dict(search_radius=float(search_radius), coarse_step=float(coarse_step),
                    fine_step=float(fine_step), max_recon_angles=int(max_recon_angles),
                    agreement_tol=float(agreement_tol))
        if float(center_guess) >= 0:
            opts['center_guess'] = float(center_guess)
        ref = None if float(axis_reference_row) < 0 else float(axis_reference_row)
        axis = wf.estimate_rotation_axis(
            stack, angles, rows=rows, n_slices=int(n_calibration_slices),
            slice_half_width=int(slice_half_width), center_options=opts,
            axis_reference_row=ref, fit_tolerance=float(fit_tolerance),
            allow_provisional=True, verbose=True, check=self._check)
        if opposite_axis_refinement:
            mask = _mask_from_file(transforms_file, stack.shape, float(mask_margin))
            r = wf.refine_axis_opposite_images(stack, angles, axis, mask,
                                               check=self._check)
            axis['opposite_image_refinement'] = r
            if r['accepted']:
                axis['row_fit_center'] = axis['rotation_center']
                axis['row_fit_tilt_deg'] = axis['axis_tilt_deg']
                axis['rotation_center'] = r['center']
                axis['axis_tilt_deg'] = r['tilt_deg']
                axis['slope'] = float(np.tan(np.deg2rad(axis['axis_tilt_deg'])))
                axis['intercept'] = axis['rotation_center'] - axis['slope'] * axis['axis_reference_row']
                for row in axis['rows']:
                    if row['center'] is not None:
                        row['residual'] = float(row['center'] - axis['intercept'] - axis['slope'] * row['row'])
                axis['row_fit_rms_pixels'] = axis['fit_rms_pixels']
                axis['fit_rms_pixels'] = float(np.sqrt(np.mean(
                    [row['residual'] ** 2 for row in axis['rows'] if row['used']])))
                if (axis['fit_rms_pixels'] > float(fit_tolerance) or
                        abs(axis['axis_tilt_deg'] - axis['row_fit_tilt_deg']) > 2):
                    axis['status'] = 'provisional'
                    axis['warnings'].append('Full-image reflection and row fit disagree; '
                                            'verify geometry before quantitative use.')
            elif r.get('pairs_used', 0):
                axis['warnings'].append('Full-image opposite-angle refinement rejected: '
                                        + r['reason'])
        print('FindRotationAxis: center %.4f at row %.1f, tilt %.4f deg (%s), '
              'fit RMS %.3f px' % (axis['rotation_center'], axis['axis_reference_row'],
                                   axis['axis_tilt_deg'], axis['status'],
                                   axis.get('fit_rms_pixels', float('nan'))))
        for w in axis['warnings']:
            print('  WARNING:', w)
        if axis['status'] == 'provisional' and not allow_provisional:
            raise RuntimeError('Provisional rotation axis: ' + '; '.join(axis['warnings']))
        if output_dir:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            import matplotlib
            matplotlib.use('Agg')
            wf._write_calibration(out, axis, True)
            print('  saved calibration to', out)
        return {'volume': _replace_active(ds, ds.active_scalars)}
