"""Scale every projection so its full-frame sum equals a common target.

Uses align_tomography_normalized.normalize_frame_sums. Only valid when the total
projected signal should be constant versus angle. No clipping or filtering.
"""
import importlib
import os
import sys

import numpy as np
import tomviz.nodes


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
            'Could not import align_tomography_normalized. Set "Code folder" to '
            'the folder that contains align_tomography_normalized.py. '
            'Original error: %s' % exc)
    return atn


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


class NormalizeFrameSums(tomviz.nodes.TransformNode):
    def transform(self, inputs, rotation_axis=1, target='mean', code_dir=''):
        atn = _load_module(code_dir)
        importlib.import_module('scan_ids').restore(inputs)
        key, ds = _first_input(inputs)
        if getattr(ds, 'tilt_angles', None) is None:
            raise ValueError('Expected a tilt series, but this data has no tilt angles')
        arr = ds.active_scalars
        if arr is None or arr.ndim != 3:
            raise ValueError('Expected a 3D tilt series (x, y, tilt)')
        stack = np.array(_view(arr, rotation_axis), dtype=np.float32, order='C')
        importlib.import_module('tomviz_channels').require_positive_frames(
            stack, 'Normalize Frame Sums')
        normalized, info = atn.normalize_frame_sums(stack, target=target,
                                                    return_info=True)
        f = info['factors']
        print('NormalizeFrameSums: target sum %.6g | sums before %.6g..%.6g | '
              'factors %.4f..%.4f' % (info['target_sum'], info['sums_before'].min(),
                                      info['sums_before'].max(), f.min(), f.max()))
        return {'volume': _replace_active(ds, _from_stack(normalized, rotation_axis))}
