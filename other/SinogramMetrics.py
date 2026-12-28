"""Report angular-smoothness metrics for a tilt series (data is not modified).

Run on the original stack and again on the aligned stack with the same edge
margin to compare. Lower angular residual means smoother, not proof of correct
registration. Results are printed to the tomviz Python console and, optionally,
written to a JSON file.
"""
import json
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


class SinogramMetrics(tomviz.nodes.TransformNode):
    def transform(self, inputs, rotation_axis=1, edge_margin=10, sigma=1.0, code_dir='',
                  save_report=''):
        atn = _load_module(code_dir)
        import scan_ids                # in the code folder, which _load_module() has made known
        scan_ids.restore(inputs)
        key, ds = _first_input(inputs)
        if getattr(ds, 'tilt_angles', None) is None:
            raise ValueError('Expected a tilt series, but this data has no tilt angles')
        arr = ds.active_scalars
        if arr is None or arr.ndim != 3:
            raise ValueError('Expected a 3D tilt series (x, y, tilt)')
        stack = np.asarray(_view(arr, rotation_axis), dtype=np.float32)
        m = int(edge_margin)
        coverage = np.zeros(stack.shape[1:], bool)
        coverage[m:stack.shape[1] - m, m:stack.shape[2] - m] = True
        metrics = atn.sinogram_metrics(stack, coverage, sigma=float(sigma))
        for k, v in metrics.items():
            print('SinogramMetrics: %-22s %.6g' % (k, v))
        if save_report:
            with open(str(save_report), 'w') as f:
                json.dump(metrics, f, indent=2)
        return {'volume': _replace_active(ds, ds.active_scalars)}
