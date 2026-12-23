"""Deconvolve X-ray fluorescence maps with the measured probe, helped by the phase.

Inputs: the element maps, the ptychography object and the ptychography probe (all x, y,
tilt) of the same scans. Frames are matched by scan ID, so run it before alignment. The
method is described in tomo_recon/fuse_modalities.py, the operator is in fusion_2d.py.
"""
import os
import sys

import tomviz.nodes


def _load(code_dir, module):
    code_dir = (code_dir or '').strip()
    if code_dir:
        if not os.path.isdir(code_dir):
            raise ValueError('Code folder not found: %s' % code_dir)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
    return __import__(module)


class FuseModalities(tomviz.nodes.TransformNode):
    def transform(self, inputs, code_dir='', **parameters):
        return _load(code_dir, 'fusion_2d').run(self, 'phase', inputs, **parameters)


def preview(action, inputs, parameters, controls, show, check):
    """Called by the panel. show() adds one image; see OperatorPreviewWorker.py."""
    return _load(parameters.get('code_dir'), 'fusion_2d').preview('phase', action, inputs, parameters, controls,
                                                                  show, check)
