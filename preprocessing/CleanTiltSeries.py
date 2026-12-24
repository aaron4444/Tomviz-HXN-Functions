"""Prepare a tilt series for alignment and reconstruction: flat phase, equal brightness, and
without the tilts at which the sample leaves the scan. See tomo_recon/projection_cleanup.py.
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


class CleanTiltSeries(tomviz.nodes.TransformNode):
    def transform(self, inputs, rotation_axis=1, flatten_phase=True, smooth_along=6.0,
                  equalize=True, remove_cut_off=False, cut_off_limit=0.15, code_dir=''):
        T, C = _load(code_dir, 'operator_tools', 'projection_cleanup')
        data = inputs['volume']
        names = data.scalars_names
        phases = [n for n in names if 'phase' in n.lower()]
        # The cleaning functions want (along the axis, across it, tilt).
        stacks = {n: T.stack_of(data, n, rotation_axis).transpose(1, 2, 0) for n in names}
        self.progress.maximum = len(names) + 1
        if flatten_phase:
            for n in phases:
                stacks[n], _ = C.flatten_phase(stacks[n], float(smooth_along))
                print('CleanTiltSeries: %s is now relative to the air next to the sample' % n)
        if self.canceled:
            return None
        lead = data.active_name
        keep = np.ones(stacks[lead].shape[2], bool)
        share, cut = C.cut_off(stacks[lead], float(cut_off_limit))
        if cut.any():
            angles = data.tilt_angles
            print('  the sample seems to leave the scan at: %s' % ', '.join(
                ('%g deg' % angles[k]) if angles is not None else 'image %d' % k
                for k in np.flatnonzero(cut)))
        if remove_cut_off:
            keep = ~cut
            if keep.sum() < 6:
                raise ValueError('Fewer than six tilts would be left: raise "Limit"')
        # Counts share the beam, so they get the factors of the active map. The phase does not
        # depend on the beam and gets its own.
        if equalize:
            shared = None
            for n in names:
                if n in phases:
                    factor, before, after = C.intensity_factors(stacks[n][:, :, keep])
                else:
                    if shared is None:
                        source = lead if lead not in phases else n
                        shared = C.intensity_factors(stacks[source][:, :, keep])
                    factor, before, after = shared
                if not np.isfinite(factor).all():
                    raise ValueError('%s has empty projections: remove them first' % n)
                full = np.ones(len(keep), np.float32)
                full[keep] = factor
                stacks[n] = stacks[n] * full
                print('  %s: brightness factors %.2f to %.2f, variation of the line totals '
                      '%.1f%% -> %.1f%%' % (n, factor.min(), factor.max(), 100 * before,
                                            100 * after))
        self.progress.value = len(names)
        arrays = {n: T.array_of(s.transpose(2, 0, 1), rotation_axis) for n, s in stacks.items()}
        return {'volume': T.new_series(data, arrays, np.flatnonzero(keep))}
