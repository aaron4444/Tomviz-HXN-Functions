"""Align a tilt series with align_tomography_normalized.align_tomography_stack.

Tomviz new node API (tomviz.nodes.TransformNode). Tomviz stores a tilt series as
(x, y, tilt); the alignment code expects (tilt, y, x), so the array is transposed
in and back out. Tilt angles are not changed: no frame is added, dropped or
reordered. Transforms map OUTPUT -> INPUT (x, y) coordinates of the ORIGINAL data.
"""
import importlib
import json
import os
import sys

import numpy as np
import tomviz.nodes

METHODS = ['translation', 'event_affine', 'event_full_affine']
STRATEGIES = ['preserve_smooth', 'full']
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


def _ints(text):
    parts = str(text).replace(',', ' ').split()
    return [int(p) for p in parts]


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
    """Return a float32 (tilt, y, x) copy and the number of nonfinite pixels."""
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


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.generic):
        return _jsonable(x.item())
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


class Canceled(Exception):
    """Raised inside the calculation when the user cancels."""


class AlignTomographyStack(tomviz.nodes.TransformNode):
    def transform(self, inputs, **parameters):
        try:
            return self._run(inputs, **parameters)
        except Canceled:
            print('AlignTomographyStack: canceled')
            return None

    def _check(self):
        if self.canceled:
            raise Canceled

    def _run(self, inputs, rotation_axis=1, method=1, translation_strategy=0, events='',
             smooth_spacing=35, lags='1,2,4', registration_sigma=1.4,
             scale_threshold=0.015, shear_threshold=0.012, max_scale=0.08,
             max_shear=0.035, max_shift=60.0, interpolation=2,
             clip_nonnegative=True, normalize_sum=False,
             normalization_target='mean', replace_nonfinite=True,
             threads=2, code_dir='', save_transforms='',
             align_all_channels=True):
        atn = _load_module(code_dir)
        importlib.import_module('scan_ids').restore(inputs)
        channels = importlib.import_module('tomviz_channels')
        method = _choice(method, METHODS)
        strategy = _choice(translation_strategy, STRATEGIES)
        interpolation = _choice(interpolation, INTERPS)
        events = _ints(events) or None
        lags = tuple(_ints(lags)) or (1, 2, 4)
        if atn.cv2 is not None:
            atn.cv2.setNumThreads(int(threads))

        key, ds = _first_input(inputs)
        # The json accepts ImageData, not only TiltSeries: Tomviz labels the output of older
        # operators ImageData, and silently skips this one if it asks for TiltSeries.
        if getattr(ds, 'tilt_angles', None) is None:
            raise ValueError('Expected a tilt series, but this data has no tilt angles')
        self.progress.maximum = 3
        stack, n_bad = _tilt_series(ds, replace_nonfinite, rotation_axis)
        if n_bad:
            print('AlignTomographyStack: set %d nonfinite pixels to 0' % n_bad)
        self.progress.value = 1
        self._check()

        print('AlignTomographyStack: %s, %s, %d projections of %d x %d (y, x)'
              % (method, interpolation, *stack.shape))
        aligned, info = atn.align_tomography_stack(
            stack, method=method, translation_strategy=strategy, events=events,
            smooth_spacing=int(smooth_spacing), lags=lags,
            registration_sigma=float(registration_sigma),
            scale_threshold=float(scale_threshold),
            shear_threshold=float(shear_threshold), max_scale=float(max_scale),
            max_shear=float(max_shear), max_shift=float(max_shift),
            interpolation=interpolation, return_info=True,
            normalize_sum=bool(normalize_sum),
            normalization_target=normalization_target,
            clip_nonnegative=channels.clip_is_safe(stack, clip_nonnegative),
            check=self._check)
        self.progress.value = 2

        metrics = {}
        try:
            metrics = dict(before=atn.sinogram_metrics(stack, info['coverage']),
                           after=atn.sinogram_metrics(aligned, info['coverage']))
            for tag in ('before', 'after'):
                m = metrics[tag]
                print('  %-6s angular diff RMS %.4f | 2nd diff RMS %.4f | highpass %.4f'
                      % (tag, m['angular_diff_rms'], m['angular_second_rms'],
                         m['spatial_highpass_rms']))
        except ValueError as exc:
            print('  sinogram metrics unavailable: %s' % exc)
        print('  geometry events:', info['events'] or 'none')
        if info['unconfirmed_events']:
            print('  ignored scale changes at frame(s) %s: within the noise, not lasting, or beyond the limits'
                  % info['unconfirmed_events'])
        if info['isolated_frames']:
            print('  WARNING: frame(s) %s do not match either neighbor and got no scale or '
                  'shear correction. Inspect them, and consider removing them.'
                  % info['isolated_frames'])
        corr = info['correction_xy']
        print('  max |correction| x %.2f px, y %.2f px'
              % (np.abs(corr[:, 0]).max(), np.abs(corr[:, 1]).max()))

        if save_transforms:
            path = str(save_transforms)
            if not path.lower().endswith('.npy'):
                path += '.npy'
            np.save(path, info['transforms'])
            report = dict(frame_shape=stack.shape[1:], method=method,
                          translation_strategy=strategy,
                          interpolation=interpolation, events=info['events'],
                          translation_jumps=info['translation_jumps'],
                          correction_xy=corr, metrics=metrics,
                          coverage_fraction=float(np.mean(info['coverage'])),
                          normalization=info['normalization'])
            with open(path[:-4] + '_report.json', 'w') as f:
                json.dump(_jsonable(report), f, indent=2)
            print('  saved transforms (output -> input, x/y):', path)

        out = _replace_active(ds, _from_stack(aligned, rotation_axis))
        if align_all_channels:
            channels.align_other_channels(out, ds, info['transforms'], atn.resample_aligned_stack,
                                          _view, _from_stack, rotation_axis,
                                          interpolation, clip_nonnegative, self._check)
        self.progress.value = 3
        return {'volume': out}
