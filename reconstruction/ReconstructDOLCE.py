"""Reconstruction from a limited tilt range with the DOLCE diffusion model.

The method is described in tomo_recon/dolce.py. Needs a clone of github.com/wustl-cig/DOLCE,
the authors' weights and an NVIDIA GPU. Input is the ALIGNED tilt series.
"""
import json
import os
import sys

import numpy as np
import tomviz.nodes


def _load(code_dir, *modules):
    code_dir = (code_dir or '').strip()
    if code_dir:
        if not os.path.isdir(code_dir):
            raise ValueError('Code folder not found: %s' % code_dir)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
    return [__import__(m) for m in modules]


def _axis(shape, axis_file, manual, center, tilt, row):
    _, h, w = shape
    if manual:
        axis = center if center >= 0 else (w - 1) / 2, tilt, row if row >= 0 else h // 2
    elif not (axis_file or '').strip():
        axis = (w - 1) / 2, 0.0, h // 2
        print('ReconstructDOLCE: no rotation_axis.json selected, so the axis is taken to be in the '
              'middle of the image (%g) and not tilted' % axis[0])
    else:
        if not os.path.isfile(axis_file):
            raise ValueError('File not found: %s. Select the rotation_axis.json that Find Rotation '
                             'Axis saved, or leave it blank to use the middle of the image'
                             % axis_file)
        with open(axis_file) as f:
            found = json.load(f)
        axis = [float(found[k]) for k in ('rotation_center', 'axis_tilt_deg', 'axis_reference_row')]
        if found.get('status') == 'provisional':
            print('ReconstructDOLCE: WARNING axis calibration is provisional')
    c, t, r = axis
    if not (np.isfinite(axis).all() and 0 <= c <= w - 1 and 0 <= r <= h - 1 and abs(t) < 90):
        raise ValueError('Invalid axis geometry: center %s, tilt %s, row %s (detector is %d rows x '
                         '%d columns)' % (c, t, r, h, w))
    return c, t, r


class ReconstructDOLCE(tomviz.nodes.TransformNode):
    def transform(self, inputs, code_dir='', **parameters):
        T, D, M, C = _load(code_dir, 'operator_tools', 'dolce', 'projection_matching',
                           'tomviz_channels')
        try:
            return C.for_each_channel(
                lambda one, **p: self._run(T, D, M, next(iter(one.values())), **p),
                inputs, **parameters)
        except T.Canceled:
            print('ReconstructDOLCE: canceled')
            return None

    def _run(self, T, D, M, data, rotation_axis=1, samples=1, first_slice=0, last_slice=-1,
             tv=0.003, weight=0.1, brightness=0.1, steps=40, turn=True, seed=0, batch_size=2,
             output_size=0, axis_file='', manual_axis=False, rotation_center=-1.0,
             axis_tilt_deg=0.0, axis_reference_row=-1.0, transforms_file='', mask_margin=2.0,
             dolce_dir='', dolce_weights=''):
        def check():
            if self.canceled:
                raise T.Canceled

        angles = T.tilt_angles(data)
        stack = T.stack_of(data, data.active_name, rotation_axis)
        c, t, r = _axis(stack.shape, axis_file, manual_axis, float(rotation_center),
                        float(axis_tilt_deg), float(axis_reference_row))
        mask = np.ones(stack.shape, bool)
        if transforms_file:
            if not os.path.isfile(transforms_file):
                raise ValueError('Transforms file not found: %s' % transforms_file)
            transforms = np.load(transforms_file, allow_pickle=False)
            if transforms.shape != (len(stack), 3, 3):
                raise ValueError('Transforms must have shape (%d, 3, 3)' % len(stack))
            mask = M.inside(stack.shape, transforms, margin=float(mask_margin))
        rows = stack.shape[1]
        a, b = int(first_slice), int(last_slice) if int(last_slice) >= 0 else rows - 1
        if not 0 <= a <= b < rows:
            raise ValueError('First and last slice must lie between 0 and %d' % (rows - 1))
        # A tilted axis needs neighbouring slices: compute a few more and drop them again.
        extra = int(np.ceil(abs(np.tan(np.deg2rad(t))) * stack.shape[2] / 2))
        low, high = max(a - extra, 0), min(b + extra + 1, rows)
        stack, mask = stack[:, low:high], mask[:, low:high]

        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('DOLCE needs an NVIDIA GPU: a slice would take many minutes without')
        begin, size = D.tilt_range(angles)
        print('ReconstructDOLCE: %d projections over %.0f degrees from %.1f, slices %d to %d, '
              'center %.3f, tilt %.3f deg' % (len(angles), size, begin, a, b, c, t), flush=True)
        if size > 150:
            print('  WARNING only %.0f degrees are missing. DOLCE is meant for 60 to 120 measured '
                  'degrees; here 3.1 does the same, faster and without a network.' % (180 - size))
        net = D.load(dolce_dir, dolce_weights)
        self.progress.maximum = int(samples) * int(steps)

        def progress(i):
            self.progress.value = i

        volume, spread, _, misfit = D.reconstruct(
            stack, angles, net, mask, tv=float(tv), weight=float(weight),
            brightness=float(brightness), samples=int(samples), steps=int(steps), seed=int(seed),
            batch=int(batch_size), turn=bool(turn), output_size=int(output_size) or None,
            check=check, progress=progress, rotation_center=c, axis_tilt_deg=t,
            axis_reference_row=r - low)
        print('  misfit to the measured projections: %.4f, with TV alone %.4f'
              % (misfit[1], misfit[0]))
        if not np.isfinite(volume).all():
            raise RuntimeError('Reconstruction contains nonfinite values')
        out = data.empty_copy()
        arrays = {data.active_name: volume}
        if spread is not None:
            arrays[data.active_name + '_uncertainty'] = spread
        for name, v in arrays.items():
            v = v[a - low:b - low + 1]                       # (rows, depth, columns)
            v = v.transpose(2, 0, 1) if int(rotation_axis) == 0 else v
            out.set_scalars(name, np.asfortranarray(v))
        out.active_name = data.active_name
        out.tilt_angles = None
        out.tilt_axis = None
        if data.spacing is not None:     # depth has the spacing of the columns, not the tilt step
            x, y = data.spacing[:2]
            out.spacing = (x, y, x if int(rotation_axis) == 0 else y)
        return {'volume': out}
