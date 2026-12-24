"""Refine an alignment against its own reconstruction (projection matching).

Give it a series that is roughly aligned already, for example by Align Tomography Stack. The
result has its rotation axis in the middle column. See tomo_recon/projection_matching.py.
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


class ProjectionMatching(tomviz.nodes.TransformNode):
    def transform(self, inputs, code_dir='', **parameters):
        T, M = _load(code_dir, 'operator_tools', 'projection_matching')
        try:
            return self._run(T, M, inputs['volume'], **parameters)
        except T.Canceled:
            print('ProjectionMatching: canceled')
            return None

    def _run(self, T, M, data, rotation_axis=1, start=0, axis_file='', tilt_range=6.0, rounds=10,
             iterations=30, max_step=2.0, clip_nonnegative=True, save_dir=''):
        def check():
            if self.canceled:
                raise T.Canceled

        angles = T.tilt_angles(data)
        stack = T.stack_of(data, data.active_name, rotation_axis)
        if not stack.reshape(len(stack), -1).any(1).all():
            raise ValueError('The active array has empty projections: remove them first')
        n, h, w = stack.shape
        middle, row = (w - 1) / 2, (h - 1) / 2
        moves = np.stack([np.eye(3)] * n)
        self.progress.maximum = int(rounds) + 2

        def misfit(transforms, its):
            a = M.warp(stack, transforms, check=check)
            m = M.inside(stack.shape, transforms)
            _, p = M.reconstruct(a, angles, m, its, check)
            return float(np.linalg.norm((p - a) * m) / np.linalg.norm(a * m))

        first = misfit(moves, int(iterations))
        start = int(start)
        if start == 0:
            moves = M.center_of_mass(stack, moves)
        elif start == 1:
            if not axis_file or not os.path.isfile(axis_file):
                raise ValueError('Select the rotation_axis.json from Find Rotation Axis, or '
                                 'start from the center of mass')
            with open(axis_file) as f:
                axis = json.load(f)
            moves = M.upright(moves, stack.shape, float(axis['rotation_center']),
                              float(axis['axis_tilt_deg']), float(axis['axis_reference_row']))
        self.progress.value = 1
        if float(tilt_range) > 0:
            def turned(tilt):
                return M.upright(moves, stack.shape, middle, tilt, row)
            tilts, step = np.linspace(-float(tilt_range), float(tilt_range), 7), None
            best = 0.0
            for _ in range(3):
                errors = [misfit(turned(t), 15) for t in tilts]
                best, step = float(tilts[int(np.argmin(errors))]), tilts[1] - tilts[0]
                tilts = best + np.linspace(-step, step, 5)
            print('ProjectionMatching: the axis is turned by %.2f degrees in the image' % best)
            moves = turned(best)
        self.progress.value = 2

        def report(text):
            print(text)
            self.progress.value += 1
        moves, history = M.refine(stack, angles, moves, rounds=int(rounds),
                                  iterations=int(iterations), limit=float(max_step),
                                  check=check, report=report)
        last = misfit(moves, int(iterations))
        print('ProjectionMatching: misfit %.4f -> %.4f. The rotation axis is now the middle '
              'column (%.1f).' % (first, last, middle))
        if last > first:
            print('  WARNING: this did not improve the alignment. Keep the input, or start from '
                  'a rotation_axis.json if the sample is wider than the image.')
        arrays = {}
        for name in data.scalars_names:
            source = T.stack_of(data, name, rotation_axis)
            a = M.warp(source, moves, order=3, check=check)
            if clip_nonnegative and source.min() >= 0:     # signed data keeps its sign
                a = np.maximum(a, 0)
            arrays[name] = T.array_of(a, rotation_axis)
        if (save_dir or '').strip():
            os.makedirs(save_dir, exist_ok=True)
            np.save(os.path.join(save_dir, 'transforms_matching.npy'), moves)
            with open(os.path.join(save_dir, 'rotation_axis.json'), 'w') as f:
                json.dump(dict(rotation_center=middle, axis_tilt_deg=0.0,
                               axis_reference_row=row, status='accepted',
                               method='projection matching'), f, indent=1)
        return {'volume': T.new_series(data, arrays)}
