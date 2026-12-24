"""Correct weak, soft X-ray lines for absorption inside the sample, tilt by tilt, with the
reconstruction of a hard line of the absorbing element. See tomo_recon/self_absorption.py.
"""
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


class SelfAbsorption(tomviz.nodes.TransformNode):
    def transform(self, inputs, code_dir='', **parameters):
        T, A = _load(code_dir, 'operator_tools', 'self_absorption')
        try:
            return self._run(T, A, inputs['volume'], **parameters)
        except T.Canceled:
            print('SelfAbsorption: canceled')
            return None

    def _run(self, T, A, data, rotation_axis=1, selected_scalars=None, absorber='Au_L', side=0,
             strength=0.0):
        def check():
            if self.canceled:
                raise T.Canceled

        angles = T.tilt_angles(data)
        if absorber not in data.scalars_names:
            raise ValueError('There is no array "%s" for the absorber. The arrays are: %s'
                             % (absorber, ', '.join(data.scalars_names)))
        names = [n for n in (selected_scalars or [data.active_name])
                 if n in data.scalars_names and n != absorber]
        if not names:
            raise ValueError('Select the maps to correct, other than the absorber (%s)' % absorber)
        heavy = np.maximum(T.stack_of(data, absorber, rotation_axis), 0)
        # Empty borders come from the alignment: they were not measured.
        mask = np.zeros(heavy.shape, bool)
        for n in data.scalars_names:
            mask |= T.stack_of(data, n, rotation_axis) != 0
        arrays = {n: data.scalars(n) for n in data.scalars_names}
        self.progress.maximum = len(names)
        side = {0: 0, 1: 1, 2: -1}[int(side)]
        for k, name in enumerate(names):
            print('SelfAbsorption: %s, absorbed by %s' % (name, absorber))
            stack = np.maximum(T.stack_of(data, name, rotation_axis), 0)
            result, e, found, used = A.fit(stack, heavy, angles, mask, side, float(strength),
                                           check=check)
            print('  strength %.2f, %.0f%% escape at the most absorbed pixel, total signal '
                  'x %.2f' % (used, 100 * e.min(), result.sum() / max(stack.sum(), 1e-9)))
            arrays[name] = T.array_of(result, rotation_axis)
            self.progress.value = k + 1
        return {'volume': T.new_series(data, arrays)}
