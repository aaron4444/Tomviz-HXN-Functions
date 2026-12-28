"""Apply saved output->input transforms to the ORIGINAL tilt series.

Companion to AlignTomographyStack (its "Save transforms" file). No registration
is performed. Run it on the original, unaligned data, not on an aligned stack.
Tomviz stores the tilt series as (x, y, tilt); the alignment code uses (tilt, y, x).
"""
import importlib
import json
import os
import sys

import numpy as np
import tomviz.nodes

INTERPS = ['linear', 'cubic', 'spline5']


def _load_module(code_dir):
    code_dir = (code_dir or '').strip()
    if code_dir:
        if not os.path.isdir(code_dir):
            raise ValueError('Code folder not found: %s' % code_dir)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
    try:
        import align_tomography_normalized as atn
    except ImportError as exc:
        raise ImportError(
            'Could not import align_tomography_normalized (needs numpy, scipy, '
            'opencv-python). Set "Code folder" to the folder that contains '
            'align_tomography_normalized.py. Original error: %s' % exc)
    return atn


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
    arr = ds.active_scalars
    if arr is None or arr.ndim != 3:
        raise ValueError('Expected a 3D tilt series (x, y, tilt)')
    stack = np.array(_view(arr, rotation_axis), dtype=np.float32, order='C')
    angles = getattr(ds, 'tilt_angles', None)
    if angles is not None and len(angles) != stack.shape[0]:
        raise ValueError('%d tilt angles but %d projections along the third axis'
                         % (len(angles), stack.shape[0]))
    bad = ~np.isfinite(stack)
    n_bad = int(bad.sum())
    if n_bad:
        if not replace_nonfinite:
            raise ValueError('%d nonfinite pixels in the tilt series' % n_bad)
        stack[bad] = 0
    return stack, n_bad


class Canceled(Exception):
    """Raised inside the calculation when the user cancels."""


class ResampleSavedTransforms(tomviz.nodes.TransformNode):
    def transform(self, inputs, **parameters):
        try:
            return self._run(inputs, **parameters)
        except Canceled:
            print('ResampleSavedTransforms: canceled')
            return None

    def _check(self):
        if self.canceled:
            raise Canceled

    def _run(self, inputs, rotation_axis=1, transforms_file='', interpolation=2,
             clip_nonnegative=True, normalize_sum=False,
             normalization_target='mean', replace_nonfinite=True,
             threads=2, code_dir='', align_all_channels=True):
        atn = _load_module(code_dir)
        importlib.import_module('scan_ids').restore(inputs)
        channels = importlib.import_module('tomviz_channels')
        interpolation = _choice(interpolation, INTERPS)
        if not transforms_file or not os.path.isfile(transforms_file):
            raise ValueError('Transforms file not found: %r' % (transforms_file,))
        transforms = np.load(transforms_file, allow_pickle=False)
        if atn.cv2 is not None:
            atn.cv2.setNumThreads(int(threads))

        key, ds = _first_input(inputs)
        if getattr(ds, 'tilt_angles', None) is None:
            raise ValueError('Expected a tilt series, but this data has no tilt angles')
        stack, n_bad = _tilt_series(ds, replace_nonfinite, rotation_axis)
        if transforms.shape != (len(stack), 3, 3):
            raise ValueError('Transforms have shape %s but the tilt series has %d '
                             'projections (expected (%d, 3, 3)). They must come '
                             'from this exact original stack.'
                             % (transforms.shape, len(stack), len(stack)))
        # Shifts are in pixels: images of another size need other shifts.
        report = os.path.splitext(transforms_file)[0] + '_report.json'
        if os.path.isfile(report):
            with open(report) as f:
                shape = json.load(f).get('frame_shape')
            if shape and tuple(shape) != stack.shape[1:]:
                raise ValueError('The transforms were made on projections of %d x %d pixels, but '
                                 'these have %d x %d' % (*shape, *stack.shape[1:]))
        aligned, info = atn.resample_aligned_stack(
            stack, transforms, interpolation=interpolation,
            clip_nonnegative=channels.clip_is_safe(stack, clip_nonnegative),
            normalize_sum=bool(normalize_sum),
            normalization_target=normalization_target, return_info=True,
            check=self._check)
        print('ResampleSavedTransforms: applied %s with %s interpolation'
              % (os.path.basename(transforms_file), interpolation))
        out = _replace_active(ds, _from_stack(aligned, rotation_axis))
        if align_all_channels:
            channels.align_other_channels(out, ds, transforms, atn.resample_aligned_stack,
                                          _view, _from_stack, rotation_axis,
                                          interpolation, clip_nonnegative, self._check)
        return {'volume': out}
